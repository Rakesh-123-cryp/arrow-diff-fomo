import os
import random
import logging
import numpy as np
import torch
from torch_geometric.data import Data
from transformers import BertConfig

from arrow_diff.data import load_data, train_val_test_split_graph
from arrow_diff.utils import read_config_file, initialize_logging, save_config_to_file
from arrow_diff.dm_trainer import DiffusionModelTrainer
from arrow_diff.bert import RwBERT

from arrow_diff.dfm_trainer import FlowMatchingTrainer


def load_pretrained_encoder(model, model_id):
    """
    Transfer pretrained BERT encoder weights into RwBERT, leaving all
    graph-specific layers randomly initialised.

    Transferred:   encoder (all attention + FFN layers)
    Reinitialised: embeddings.vocab          — WordPiece tokens → graph nodes
                   embeddings.position_embeddings  — may differ in vocab size
                   embeddings.time_embeddings      — graph-specific, no HF equivalent
                   embeddings.LayerNorm            — depends on embedding distribution
                   mlm_transform                   — graph-specific prediction head
    """
    logging.info(f"Loading pretrained encoder weights from '{model_id}'...")
    hf_model   = BertModel.from_pretrained(model_id)
    hf_state   = hf_model.state_dict()

    # Only copy keys that belong to the encoder and exist in both models
    # with matching shapes. Everything else stays randomly initialised.
    our_state  = model.state_dict()
    transferred, skipped = [], []

    for hf_key, hf_val in hf_state.items():
        # BertModel keys are e.g. "encoder.layer.0.attention.self.query.weight"
        # Our keys have the same structure under the same name.
        if hf_key not in our_state:
            skipped.append(hf_key)
            continue
        if our_state[hf_key].shape != hf_val.shape:
            skipped.append(f"{hf_key} (shape mismatch: "
                           f"ours={tuple(our_state[hf_key].shape)} "
                           f"hf={tuple(hf_val.shape)})")
            continue
        our_state[hf_key] = hf_val
        transferred.append(hf_key)

    model.load_state_dict(our_state)

    logging.info(f"Transferred {len(transferred)} parameter tensors from HuggingFace.")
    if skipped:
        logging.info(f"Skipped (reinitialised) {len(skipped)} tensors:")
        for s in skipped:
            logging.info(f"  ✗ {s}")

    return model


def save_checkpoint(model, bert_config, save_path, name):
    os.makedirs(save_path, exist_ok=True)
    torch.save(model.state_dict(), f'{save_path}/{name}.pt')
    bert_config.save_pretrained(f'{save_path}/{name}_bert_config')
    logging.info(f"Saved checkpoint '{name}' to {save_path}/")


def load_checkpoint(checkpoint_dir, name, num_nodes, config):
    bert_config_path = f'{checkpoint_dir}/{name}_bert_config'
    weights_path     = f'{checkpoint_dir}/{name}.pt'

    if not os.path.isdir(bert_config_path):
        raise FileNotFoundError(
            f"No saved bert_config at '{bert_config_path}'.\n"
            f"Retrain with the current main.py to produce an architecture-safe checkpoint."
        )

    bert_config = BertConfig.from_pretrained(bert_config_path)
    logging.info(
        f"Loaded bert_config from checkpoint "
        f"(layers={bert_config.num_hidden_layers}, hidden={bert_config.hidden_size})"
    )
    model = build_model(bert_config, num_nodes, config)
    model.load_state_dict(torch.load(weights_path, map_location='cpu'))
    logging.info(f"Loaded weights from {weights_path}")
    return model, bert_config


def _run_training(config, model, data_train):
    """
    Dispatch to the correct trainer based on config['trainer'].
 
    Returns (loss_history, embeddings, model) — same signature as both
    DiffusionModelTrainer.train() and FlowMatchingTrainer.train().
    """
    trainer_name = config.get('trainer', 'diffusion')
 
    if trainer_name == 'flow_matching':
        import logging
        logging.info("=== Trainer: Discrete Flow Matching (dfm_trainer) ===")
        trainer = FlowMatchingTrainer(config['fm_training'])
        return trainer.train(model, data_train)
 
    elif trainer_name == 'diffusion':
        import logging
        logging.info("=== Trainer: Absorbing-State Diffusion (dm_trainer) ===")
        from arrow_diff.dm_trainer import DiffusionModelTrainer
        trainer = DiffusionModelTrainer(config['dm_training'])
        return trainer.train(model, data_train)
 
    else:
        raise ValueError(
            f"Unknown trainer '{trainer_name}'. "
            f"Expected 'diffusion' or 'flow_matching'."
        )
 
 
def build_model(bert_config, num_nodes, config):
    from arrow_diff.bert import RwBERT
 
    trainer_name = config.get('trainer', 'diffusion')
    is_dfm       = (trainer_name == 'flow_matching')
 
    if is_dfm:
        # fm_training has no num_diffusion_steps — not needed for continuous time
        fm_cfg = config.get('fm_training', {})
        nds    = None                                          # signals continuous mode
        wl     = fm_cfg.get('random_walks', {}).get('walk_length', 16)
    else:
        dm_cfg = config.get('dm_training', {})
        nds    = dm_cfg.get('num_diffusion_steps', 1000)
        wl     = dm_cfg.get('random_walks', {}).get('walk_length', 16)
 
    return RwBERT(
        config=bert_config,
        num_nodes=num_nodes,
        num_diffusion_steps=nds,               # None → ContinuousTimeEmbedding
        walk_length=wl,
        continuous_time=is_dfm,
    )
 
def main():
 
    BERT_MODELS = {
        'tiny':   'gaunernst/bert-tiny-uncased',
        'mini':   'gaunernst/bert-mini-uncased',
        'small':  'gaunernst/bert-small-uncased',
        'medium': 'gaunernst/bert-medium-uncased',
        'base':   'google-bert/bert-base-uncased',
    }
 
    config = read_config_file('configs/config_cora.yaml')
 
    dataset_name = config['data']['dataset']
    exp_name     = config['experiment']
    save_path    = f'./results/{exp_name.lower()}'
    os.makedirs(save_path, exist_ok=True)
 
    initialize_logging(save_path, experiment_name='logging')
    save_config_to_file(config, save_path)
 
    seed = config['seed']
    if seed:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
 
    data      = load_data(dataset_name, path=config['data']['path'], seed=seed)
    num_nodes = data.num_nodes
 
    train_edge_index, *_ = train_val_test_split_graph(data, seed=seed)
    data_train = Data(edge_index=train_edge_index, num_nodes=num_nodes)
 
    mode = config.get('mode', 'train')
 
    if mode == 'train':
        bert_size   = config.get('bert_size', 'small')
        model_id    = BERT_MODELS[bert_size]
        bert_config = BertConfig.from_pretrained(model_id)
        logging.info(f"Training from scratch — bert-{bert_size}")
        model = build_model(bert_config, num_nodes, config)
 
    elif mode == 'pretrained':
        bert_size   = config.get('bert_size', 'small')
        model_id    = BERT_MODELS[bert_size]
        bert_config = BertConfig.from_pretrained(model_id)
        model = build_model(bert_config, num_nodes, config)
        model = load_pretrained_encoder(model, model_id)
 
    elif mode == 'finetune':
        ft_config       = config.get('finetune', {})
        checkpoint_dir  = ft_config.get('checkpoint_dir', save_path)
        checkpoint_name = ft_config.get('checkpoint_name', 'model')
        model, bert_config = load_checkpoint(
            checkpoint_dir, checkpoint_name, num_nodes, config
        )
 
    else:
        raise ValueError(f"Unknown mode '{mode}'.")
 
    # ── Dispatch to trainer ──────────────────────────────────────────────────
    loss_history, embeddings, model = _run_training(config, model, data_train)
 
    trainer_tag = config.get('trainer', 'diffusion')
    mode_name   = {'train': 'model', 'pretrained': 'model', 'finetune': 'finetune'}[mode]
    name        = f"{mode_name}_{trainer_tag}"
 
    save_checkpoint(model, bert_config, save_path, name)
    torch.save(loss_history, f'{save_path}/{name}_loss.pt')
 
    if embeddings is not None:
        torch.save(embeddings, f'{save_path}/embeddings.pt')
        logging.info(f"Saved embeddings: {embeddings.shape}")
 
    logging.info(f"Results saved to {save_path}")
 
 
if __name__ == "__main__":
    main()