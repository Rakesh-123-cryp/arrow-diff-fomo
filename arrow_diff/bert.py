from transformers import BertPreTrainedModel
from transformers.models.bert.modeling_bert import BertPredictionHeadTransform, BertEncoder
from transformers.masking_utils import create_bidirectional_mask, create_causal_mask
from torch import nn
import torch
import math


# ---------------------------------------------------------------------------
# Time embedding  — discrete (diffusion) vs continuous (DFM)
# ---------------------------------------------------------------------------

class DiscreteTimeEmbedding(nn.Module):
    """
    Original lookup-table time embedding for absorbing diffusion.
    t is an integer in {0, ..., T-1}.
    Used when the model is built for the diffusion trainer.
    """
    def __init__(self, num_diffusion_steps: int, hidden_size: int):
        super().__init__()
        self.table = nn.Embedding(num_diffusion_steps, hidden_size)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t : (B,) int64  →  (B, hidden_size)
        return self.table(t)


class ContinuousTimeEmbedding(nn.Module):

    def __init__(self, hidden_size: int, num_freqs: int = None):
        super().__init__()
        if num_freqs is None:
            num_freqs = hidden_size // 2

        self.num_freqs = num_freqs

        # Logarithmically spaced frequencies cover both low and high rates
        freqs = torch.exp(
            torch.linspace(
                math.log(1.0),
                math.log(1000.0),
                num_freqs,
            )
        )                                              # (num_freqs,)
        self.register_buffer("freqs", freqs, persistent=True)

        self.mlp = nn.Sequential(
            nn.Linear(num_freqs * 2, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t : (B,) float32 in [0, 1]  — continuous time
        Returns:
            (B, hidden_size) float32
        """
        
        angles = t.unsqueeze(1) * self.freqs.unsqueeze(0) * 2 * math.pi
        phi    = torch.cat([angles.sin(), angles.cos()], dim=-1)  # (B, num_freqs*2)
        return self.mlp(phi)                                       # (B, hidden_size)


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

class BertEmbeddings(nn.Module):
    """
    Token + position + time embeddings for RwBERT. TODO: Change to relative position embeddings

    The time embedding module is selected at construction time:

        continuous_time=False  (default, backward-compatible)
            → DiscreteTimeEmbedding(num_diffusion_steps, hidden_size)
            → forward expects t : (B,) int64

        continuous_time=True   (for DFM / Flow Matching)
            → ContinuousTimeEmbedding(hidden_size)
            → forward expects t : (B,) float32 in [0, 1]

    Everything else (vocab, position, LayerNorm, dropout) is unchanged.
    """

    def __init__(
        self,
        config,
        num_nodes:            int,
        num_diffusion_steps:  int  = None,
        continuous_time:      bool = False,
    ):
        super().__init__()

        self.num_nodes      = num_nodes
        self.MASK_TOKEN_IDX = num_nodes
        self.PAD_TOKEN_IDX  = num_nodes + 1

        self.vocab = nn.Embedding(
            num_nodes + 2, config.hidden_size,
            padding_idx=self.PAD_TOKEN_IDX,
        )
        self.position_embeddings = nn.Embedding(
            config.max_position_embeddings, config.hidden_size,
        )

        # ── Time embedding: discrete or continuous ─────────────────────
        self.continuous_time = continuous_time
        if continuous_time:
            self.time_embedding = ContinuousTimeEmbedding(config.hidden_size)
        else:
            assert num_diffusion_steps is not None, (
                "num_diffusion_steps required for discrete time embedding"
            )
            self.time_embedding = DiscreteTimeEmbedding(
                num_diffusion_steps, config.hidden_size
            )

        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout   = nn.Dropout(config.hidden_dropout_prob)

        self.register_buffer(
            "position_ids",
            torch.arange(config.max_position_embeddings).expand((1, -1)),
            persistent=False,
        )

    def forward(
        self,
        nodes,
        time_steps=None,
        position_ids=None,
        past_key_values_length=0,
    ):
        embeddings = self.vocab(nodes)                         # (B, L, H)

        seq_length = nodes.size(1)
        if position_ids is None:
            position_ids = self.position_ids[
                :, past_key_values_length: seq_length + past_key_values_length
            ]
        embeddings = embeddings + self.position_embeddings(position_ids)

        if time_steps is not None:
            embeddings = embeddings + self.time_embedding(time_steps).unsqueeze(1)

        return self.dropout(self.LayerNorm(embeddings))


class RwBERT(BertPreTrainedModel):
    """
    Random-walk BERT for graph node embedding via discrete generative modelling.

    Supports two time-conditioning modes, selected at construction:

        continuous_time=False  (default)
            Discrete diffusion (DiffusionModelTrainer).
            time_steps : (B,) int64, range [0, num_diffusion_steps-1].

        continuous_time=True
            Discrete Flow Matching (FlowMatchingTrainer).
            time_steps : (B,) float32, range [0.0, 1.0].
            No quantisation, no lookup table — smooth sinusoidal conditioning.
    """

    def __init__(
        self,
        config,
        num_nodes:           int,
        num_diffusion_steps: int  = None,
        walk_length:         int  = 16,
        continuous_time:     bool = False,
    ):
        super().__init__(config)

        self.walk_length = walk_length

        self.embeddings = BertEmbeddings(
            config,
            num_nodes=num_nodes,
            num_diffusion_steps=num_diffusion_steps,
            continuous_time=continuous_time,
        )

        self.encoder = BertEncoder(config)

        self.mlm_transform = BertPredictionHeadTransform(config)
        self.log_softmax   = nn.LogSoftmax(dim=-1)

        self.post_init()

    def get_output_embeddings(self):
        return None

    def forward(
        self,
        nodes,
        time_steps=None,
        position_ids=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        use_cache=None,
        past_key_values=None,
        return_embeddings: bool = False,
        **kwargs,
    ):
        node_embeddings = self.embeddings(
            nodes, time_steps=time_steps, position_ids=position_ids,
        )

        pad_mask = (nodes != self.embeddings.PAD_TOKEN_IDX)

        attention_mask, encoder_attention_mask = self._create_attention_masks(
            attention_mask=pad_mask,
            encoder_attention_mask=encoder_attention_mask,
            embedding_output=node_embeddings,
            encoder_hidden_states=encoder_hidden_states,
            past_key_values=past_key_values,
        )

        kwargs.pop("attention_mask", None)
        kwargs.pop("position_ids",   None)

        out = self.encoder(
            node_embeddings,
            attention_mask=attention_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            **kwargs,
        )
        last_hidden = out.last_hidden_state                    # (B, L, H)

        hidden   = self.mlm_transform(last_hidden)             # (B, L, H)

        vocab_weight = self.embeddings.vocab.weight[:self.embeddings.num_nodes]
        logits       = hidden @ vocab_weight.t()               # (B, L, num_nodes)
        log_probs    = self.log_softmax(logits)

        if return_embeddings:
            pad_mask_f = pad_mask.unsqueeze(-1).float()
            node_embs  = (hidden * pad_mask_f).sum(1) / pad_mask_f.sum(1).clamp(min=1)
            return log_probs, node_embs

        return log_probs

    def _create_attention_masks(
        self, attention_mask, encoder_attention_mask,
        embedding_output, encoder_hidden_states, past_key_values,
    ):
        if self.config.is_decoder:
            attention_mask = create_causal_mask(
                config=self.config,
                inputs_embeds=embedding_output,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
            )
        else:
            attention_mask = create_bidirectional_mask(
                config=self.config,
                inputs_embeds=embedding_output,
                attention_mask=attention_mask,
            )

        if encoder_attention_mask is not None:
            encoder_attention_mask = create_bidirectional_mask(
                config=self.config,
                inputs_embeds=embedding_output,
                attention_mask=encoder_attention_mask,
                encoder_hidden_states=encoder_hidden_states,
            )

        return attention_mask, encoder_attention_mask