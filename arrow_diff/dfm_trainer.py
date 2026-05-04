from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch_geometric.data import Data
from arrow_diff.dm_trainer import RandomWalkSampler

@dataclass
class FlowMatchingConfig:
    #   beta_alpha < 1 - U-shaped (up-weights extremes)
    #   beta_alpha = 1 - uniform
    #   beta_alpha > 1 - bell-shaped (up-weights mid-t)
    t_mode:     str   = 'beta'
    beta_alpha: float = 1.5

    # Hybrid noise
    mask_ratio: float = 1.0

    # Random walks
    walk_length:         int   = 16
    walks_per_node:      int   = 4
    walk_p:              float = 1.0
    walk_q:              float = 1.0
    restart_prob:        float = 0.0
    walk_resample_every: int   = 1

    # Training
    num_epochs:    int   = 200
    batch_size:    int   = 512
    learning_rate: float = 3e-4
    weight_decay:  float = 1e-2
    warmup_epochs: int   = 10
    grad_clip:     float = 1.0
    num_cycles:    int   = 5

    # Logging
    extract_embeddings_every: int = 50
    log_every:                int = 10

    # Accuracy metrics
    # Top-k: list of k values; true token must be in the top-k predictions.
    top_k: list = field(default_factory=lambda: [3, 5])
    top_p: list = field(default_factory=lambda: [0.5, 0.9])

    @classmethod
    def from_dict(cls, d: dict) -> "FlowMatchingConfig":
        rw = d.get("random_walks", {})
        return cls(
            t_mode                   = d.get("t_mode",                   "beta"),
            beta_alpha               = d.get("beta_alpha",               1.5),
            mask_ratio               = d.get("mask_ratio",               1.0),
            walk_length              = rw.get("walk_length",             16),
            walks_per_node           = rw.get("walks_per_node",          4),
            walk_p                   = rw.get("p",                       1.0),
            walk_q                   = rw.get("q",                       1.0),
            restart_prob             = rw.get("restart_prob",            0.0),
            walk_resample_every      = d.get("walk_resample_every",      1),
            num_epochs               = d.get("num_epochs",               200),
            batch_size               = d.get("batch_size",               512),
            learning_rate            = d.get("learning_rate",            3e-4),
            weight_decay             = d.get("weight_decay",             1e-2),
            warmup_epochs            = d.get("warmup_epochs",            10),
            grad_clip                = d.get("grad_clip",                1.0),
            num_cycles               = d.get("num_cycles",               5),
            extract_embeddings_every = d.get("extract_embeddings_every", 50),
            log_every                = d.get("log_every",                10),
            top_k                    = d.get("top_k",                    [3, 4]),
            top_p                    = d.get("top_p",                    [0.2, 0.3]),
        )


def sample_t(
    batch_size: int,
    device,
    mode:       str   = 'beta',
    beta_alpha: float = 1.5,
) -> Tensor:
    """
    Sample continuous t ∈ [0, 1] for a batch.
    Returns (B,) float32 on `device`.  The values are passed directly to
    RwBERT.forward() as `time_steps` — no quantisation is applied.

    Modes:
        'uniform' : t ~ U[0, 1]
        'beta'    : t ~ Beta(alpha, alpha), symmetric about 0.5

    Beta(1.5, 1.5) is a mild bell: it concentrates mass near t=0.5
    (roughly half the tokens masked — the most informative training signal)
    while still exploring the full [0, 1] range every epoch.
    """
    if mode == 'beta':
        dist = torch.distributions.Beta(
            torch.tensor(beta_alpha), torch.tensor(beta_alpha),
        )
        return dist.sample((batch_size,)).to(device)
    else:
        return torch.rand(batch_size, device=device)


def apply_flow_noise(
    x0:             Tensor,
    t:              Tensor,
    mask_token_idx: int,
    pad_token_idx:  int,
    num_nodes:      int,
    mask_ratio:     float = 1.0,
) -> tuple[Tensor, Tensor]:
    """
    Sample x_t from the DFM absorbing flow conditional path:
        p_t(x_i | x0_i) = t · δ(x_i = x0_i) + (1-t) · δ(x_i = MASK)
    Token i is kept clean with probability t and masked with probability (1-t).
    PAD tokens are never corrupted.

    Args:
        x0            : (B, L) int64
        t             : (B,)   float32 in [0, 1]
        mask_token_idx: int
        pad_token_idx : int
        num_nodes     : int
        mask_ratio    : float — 1.0 = pure absorbing (recommended for DFM)

    Returns:
        xt        : (B, L) int64  — noised sequences
        corrupted : (B, L) bool   — True at every changed position
    """
    B, L = x0.shape
    t_expanded = t.unsqueeze(1).expand(B, L)             # (B, L)
    noise      = torch.rand(B, L, device=x0.device)
    is_pad     = (x0 == pad_token_idx)

    # Mask if U(0,1) > t  →  with probability (1 - t)
    corrupted = (noise > t_expanded) & ~is_pad            # (B, L) bool
    xt = x0.clone()

    if mask_ratio >= 1.0:
        xt[corrupted] = mask_token_idx
    else:
        split   = torch.rand(B, L, device=x0.device)
        do_mask = corrupted & (split < mask_ratio)
        do_swap = corrupted & (split >= mask_ratio)
        xt[do_mask] = mask_token_idx
        if do_swap.any():
            offsets     = torch.randint(1, num_nodes, (B, L), device=x0.device)
            rand_tokens = (x0 + offsets) % num_nodes
            xt[do_swap] = rand_tokens[do_swap]

    return xt, corrupted



def flow_loss_and_acc(
    model,
    x0:    Tensor,
    t:     Tensor,
    cfg:   FlowMatchingConfig,
) -> tuple[Tensor, float, float, dict[int, float], dict[float, float]]:
    """
    Compute NLL loss and accuracy for a batch under the DFM objective.
    t is passed as float32 directly to model.forward() — no quantisation.
    The ContinuousTimeEmbedding in bert.py handles the float → hidden_size
    projection via sinusoidal features + MLP.

    Returns:
        loss       : scalar Tensor (with grad)
        corr_ratio : float — fraction of non-PAD tokens corrupted (diagnostic)
        accuracy   : float — top-1 accuracy on corrupted positions
        topk_accs  : dict[int, float]   — top-k accuracies for each k in cfg.top_k
        topp_accs  : dict[float, float] — top-p accuracies for each p in cfg.top_p

    Top-k: hit if true token is among the k highest-logit predictions.
    Top-p (nucleus): hit if true token falls inside the smallest prefix of the
    sorted distribution whose cumulative probability >= p.  Fully vectorised
    via argsort + cumsum; no Python loop over positions.
    """
    MASK      = model.embeddings.MASK_TOKEN_IDX
    PAD       = model.embeddings.PAD_TOKEN_IDX
    num_nodes = model.embeddings.num_nodes

    xt, corrupted = apply_flow_noise(
        x0, t, MASK, PAD, num_nodes, mask_ratio=cfg.mask_ratio,
    )

    non_pad    = (x0 != PAD).float()
    corr_ratio = (corrupted.float().sum() / non_pad.sum().clamp(min=1)).item()

    if not corrupted.any():
        return (
            torch.tensor(0.0, device=x0.device, requires_grad=True),
            0.0,
            1.0,
            {k: 1.0 for k in cfg.top_k},
            {p: 1.0 for p in cfg.top_p},
        )

    log_probs = model(xt, time_steps=t)                   # (B, L, V)
    B, L, V   = log_probs.shape

    nll_all = F.nll_loss(
        log_probs.view(B * L, V),
        x0.view(B * L),
        reduction='none',
    ).view(B, L)
    nll_all     = nll_all * corrupted.float()
    nll_per_seq = nll_all.sum(1) / corrupted.float().sum(1).clamp(min=1)
    loss        = nll_per_seq.mean()

    with torch.no_grad():
        num_corrupted   = corrupted.float().sum().clamp(min=1)
        corrupted_flat  = corrupted.view(B * L)           # (N,)  N = B*L
        targets_flat_1d = x0.view(B * L)                  # (N,)

        # --- Top-1 accuracy -------------------------------------------
        preds    = log_probs.argmax(-1)
        correct  = (preds == x0) & corrupted
        accuracy = (correct.float().sum() / num_corrupted).item()

        # --- Top-k accuracies (single topk call for all k) ------------
        topk_accs: dict[int, float] = {}
        if cfg.top_k:
            max_k      = max(cfg.top_k)
            topk_preds = torch.topk(
                log_probs.view(B * L, V), k=min(max_k, V), dim=-1
            ).indices                                      # (N, max_k)
            targets_flat_2d = targets_flat_1d.unsqueeze(1)  # (N, 1)
            for k in cfg.top_k:
                in_topk = (topk_preds[:, :k] == targets_flat_2d).any(dim=-1)
                hits    = (in_topk & corrupted_flat).float().sum()
                topk_accs[k] = (hits / num_corrupted).item()

        # --- Top-p (nucleus) accuracies --------------------------------
        topp_accs: dict[float, float] = {}
        if cfg.top_p:
            probs_flat = log_probs.view(B * L, V).exp()        # (N, V)
            sorted_probs, sorted_idx = probs_flat.sort(dim=-1, descending=True)
            cumprobs    = sorted_probs.cumsum(dim=-1)           # (N, V)

            # rank of each true token in the sorted-descending order
            rank_of_true = torch.argsort(sorted_idx, dim=-1)   # (N, V)
            true_ranks   = rank_of_true.gather(
                1, targets_flat_1d.unsqueeze(1)
            ).squeeze(1)                                        # (N,)

            for p_thresh in cfg.top_p:
                prev_cumprob = torch.where(
                    true_ranks == 0,
                    torch.zeros_like(true_ranks, dtype=torch.float32),
                    cumprobs.gather(
                        1, (true_ranks - 1).clamp(min=0).unsqueeze(1)
                    ).squeeze(1),
                )                                               # (N,)
                in_nucleus = prev_cumprob < p_thresh
                hits       = (in_nucleus & corrupted_flat).float().sum()
                topp_accs[p_thresh] = (hits / num_corrupted).item()

    return loss, corr_ratio, accuracy, topk_accs, topp_accs


class FlowMatchingTrainer:

    def __init__(self, config: dict):
        self.cfg = FlowMatchingConfig.from_dict(config)

    def train(
        self,
        model,
        data:   Data,
        device: Optional[torch.device] = None,
    ) -> tuple[list[dict], Optional[Tensor], object]:

        cfg = self.cfg
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Verify the model was built with the correct time embedding type
        if not getattr(model.embeddings, 'continuous_time', False):
            raise RuntimeError(
                "FlowMatchingTrainer requires a model built with continuous_time=True.\n"
                "In build_model() / main.py, pass continuous_time=True when constructing "
                "RwBERT, or set trainer: 'flow_matching' in your config so that "
                "main.py selects the correct build path."
            )

        model = model.to(device)

        sampler = RandomWalkSampler(
            data=data,
            walk_length=cfg.walk_length,
            walks_per_node=cfg.walks_per_node,
            pad_token_idx=model.embeddings.PAD_TOKEN_IDX,
            p=cfg.walk_p,
            q=cfg.walk_q,
            restart_prob=cfg.restart_prob,
        )

        optimizer = AdamW(
            model.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )

        T_0       = max(1, cfg.num_epochs // cfg.num_cycles)
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=T_0, T_mult=1)

        logging.info(
            f"Starting Discrete Flow Matching training — "
            f"t_mode={cfg.t_mode}"
            + (f", beta_alpha={cfg.beta_alpha}" if cfg.t_mode == 'beta' else "")
            + f", mask_ratio={cfg.mask_ratio:.0%}"
            f", walk_length={cfg.walk_length}, walks_per_node={cfg.walks_per_node}"
            f", epochs={cfg.num_epochs}, batch_size={cfg.batch_size}"
            f", num_cycles={cfg.num_cycles} (T_0={T_0})"
            f", walk_p={cfg.walk_p}, walk_q={cfg.walk_q}"
            f", top_k={cfg.top_k}, top_p={cfg.top_p}"
            f", device={device}"
        )

        loss_history: list[dict]       = []
        embeddings:   Optional[Tensor] = None
        cached_walks: Optional[Tensor] = None

        for epoch in range(1, cfg.num_epochs + 1):

            model.train()

            if epoch <= cfg.warmup_epochs:
                lr_scale = epoch / max(cfg.warmup_epochs, 1)
                for pg in optimizer.param_groups:
                    pg["lr"] = cfg.learning_rate * lr_scale

            if cached_walks is None or (epoch - 1) % cfg.walk_resample_every == 0:
                cached_walks = sampler.sample_walks()

            loader = torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(cached_walks),
                batch_size=cfg.batch_size,
                shuffle=True,
                drop_last=False,
                pin_memory=(device.type == "cuda"),
                num_workers=0,
            )

            epoch_losses: list[float]            = []
            epoch_masks:  list[float]            = []
            epoch_accs:   list[float]            = []
            epoch_topk:   dict[int,   list[float]] = {k: [] for k in cfg.top_k}
            epoch_topp:   dict[float, list[float]] = {p: [] for p in cfg.top_p}

            for (x0_batch,) in loader:
                x0_batch = x0_batch.to(device, non_blocking=True)
                B        = x0_batch.size(0)

                # Float t — passed directly to model, no quantisation
                t = sample_t(B, device, mode=cfg.t_mode, beta_alpha=cfg.beta_alpha)

                optimizer.zero_grad()
                loss, corr_ratio, acc, topk_accs, topp_accs = flow_loss_and_acc(
                    model, x0_batch, t, cfg,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()

                epoch_losses.append(loss.item())
                epoch_masks.append(corr_ratio)
                epoch_accs.append(acc)
                for k in cfg.top_k:
                    epoch_topk[k].append(topk_accs[k])
                for p in cfg.top_p:
                    epoch_topp[p].append(topp_accs[p])

            if epoch > cfg.warmup_epochs:
                scheduler.step()

            mean_loss = float(np.mean(epoch_losses))
            mean_mask = float(np.mean(epoch_masks))
            mean_acc  = float(np.mean(epoch_accs))
            mean_topk = {k: float(np.mean(epoch_topk[k])) for k in cfg.top_k}
            mean_topp = {p: float(np.mean(epoch_topp[p])) for p in cfg.top_p}

            history_entry = {'loss': mean_loss, 'acc': mean_acc}
            history_entry.update({f'acc@{k}':  v for k, v in mean_topk.items()})
            history_entry.update({f'acc@p{p}': v for p, v in mean_topp.items()})
            loss_history.append(history_entry)

            if epoch % cfg.log_every == 0 or epoch == 1:
                topk_log = " | ".join(f"acc@{k}={mean_topk[k]:.2%}"  for k in cfg.top_k)
                topp_log = " | ".join(f"acc@p{p}={mean_topp[p]:.2%}" for p in cfg.top_p)
                extra    = (" | " + topk_log) if topk_log else ""
                extra   += (" | " + topp_log) if topp_log else ""
                logging.info(
                    f"[DFM] Epoch {epoch:5d}/{cfg.num_epochs} | "
                    f"loss={mean_loss:.4f} | "
                    f"acc@1={mean_acc:.2%}"
                    f"{extra} | "
                    f"corrupt={mean_mask:.1%} | "
                    f"lr={optimizer.param_groups[0]['lr']:.2e}"
                )

            if cfg.extract_embeddings_every > 0 and epoch % cfg.extract_embeddings_every == 0:
                embeddings = self._extract_embeddings(
                    model, data, sampler, device, cached_walks,
                )
                logging.info(f"[DFM] Extracted embeddings at epoch {epoch}: {embeddings.shape}")

        embeddings = self._extract_embeddings(model, data, sampler, device)
        model.cpu()
        return loss_history, embeddings, model

    @torch.no_grad()
    def _extract_embeddings(
        self,
        model,
        data:    Data,
        sampler: RandomWalkSampler,
        device:  torch.device,
        walks:   Optional[Tensor] = None,
    ) -> Tensor:
        """
        Node embeddings via mean-pooled encoder output, evaluated at t=1.0
        (fully clean end of the flow — no tokens are masked).
        t=1.0 passed as float32 directly; ContinuousTimeEmbedding handles it
        without any quantisation or special-casing.

        Returns: (num_nodes, hidden_size) float32 on CPU.
        """
        model.eval()
        cfg = self.cfg

        if walks is None:
            walks = sampler.sample_walks()

        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(walks),
            batch_size=cfg.batch_size,
            shuffle=False,
            pin_memory=(device.type == "cuda"),
        )

        num_nodes  = data.num_nodes
        hidden_dim = model.config.hidden_size
        emb_sum    = torch.zeros(num_nodes, hidden_dim)
        emb_count  = torch.zeros(num_nodes)

        for (x0_batch,) in loader:
            x0_batch = x0_batch.to(device, non_blocking=True)
            B = x0_batch.size(0)

            # t=1.0: clean end of the flow; no masking in apply_flow_noise
            t = torch.ones(B, device=device)              # (B,) float32

            _, walk_embs = model(x0_batch, time_steps=t, return_embeddings=True)
            walk_embs = walk_embs.cpu()                   # (B, H)

            start_nodes = x0_batch[:, 0].cpu()
            valid_mask  = start_nodes < num_nodes
            if valid_mask.any():
                valid_nodes = start_nodes[valid_mask]
                valid_embs  = walk_embs[valid_mask]
                idx = valid_nodes.unsqueeze(1).expand(-1, hidden_dim)
                emb_sum.scatter_add_(0, idx, valid_embs)
                ones = torch.ones(valid_mask.sum(), dtype=torch.float32)
                emb_count.scatter_add_(0, valid_nodes, ones)

        valid = emb_count > 0
        emb_sum[valid] /= emb_count[valid].unsqueeze(1)
        return emb_sum