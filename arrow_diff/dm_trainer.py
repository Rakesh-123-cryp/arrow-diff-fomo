from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch_geometric.data import Data
from torch_geometric.utils import to_networkx
import networkx as nx

@dataclass
class DiffusionConfig:
    # Diffusion
    num_diffusion_steps: int   = 1000

    # Hybrid corruption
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
    curriculum_patience:   int   = 100
    curriculum_min_delta:  float = 0.002

    t_sampling: str = 'low_noise'

    extract_embeddings_every: int = 50
    log_every:                int = 10

    # Top-k accuracy: list of k values to track alongside top-1
    top_k: list = field(default_factory=lambda: [3, 5])

    # Top-p (nucleus) accuracy: list of p thresholds in (0, 1].
    # cumulative probability mass >= p.  Lower p = tighter nucleus = harder.
    top_p: list = field(default_factory=lambda: [0.5, 0.9])

    @classmethod
    def from_dict(cls, d: dict) -> "DiffusionConfig":
        rw = d.get("random_walks", {})
        return cls(
            num_diffusion_steps      = d.get("num_diffusion_steps",      1000),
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
            t_sampling               = d.get("t_sampling",               "low_noise"),
            extract_embeddings_every = d.get("extract_embeddings_every", 50),
            log_every                = d.get("log_every",                10),
            curriculum_patience      = d.get("curriculum_patience",      100),
            curriculum_min_delta     = d.get("curriculum_min_delta",     0.002),
            top_k                    = d.get("top_k",                    [3, 5]),
            top_p                    = d.get("top_p",                    [0.5, 0.9]),
        )

class PlateauCurriculumSampler:
    """
    Starts in 'low_noise' mode; switches permanently to 'uniform' once
    accuracy stagnates for `patience` epochs.
    """
    def __init__(self, patience: int = 100, min_delta: float = 0.002):
        self.patience    = patience
        self.min_delta   = min_delta
        self._mode       = 'low_noise'
        self._best       = -float('inf')
        self._no_improve = 0
        self.switched    = False

    @property
    def mode(self) -> str:
        return self._mode

    def step(self, accuracy: float) -> bool:
        if self.switched:
            return False
        if accuracy > self._best + self.min_delta:
            self._best       = accuracy
            self._no_improve = 0
        else:
            self._no_improve += 1
        if self._no_improve >= self.patience:
            self._mode    = 'uniform'
            self.switched = True
            return True
        return False

class AbsorbingSchedule:
    """
    Linear absorbing schedule (0-indexed).

        mask_prob(t) = (t+1)/T
        t=0  -> 1/T   (nearly clean)
        t=T-1 -> 1.0  (fully corrupted)
    """

    def __init__(self, T: int):
        self.T = T
        t_vals = torch.arange(T, dtype=torch.float32)
        self.alpha_bar = (t_vals + 1.0) / T          # (T,)

        weights       = torch.arange(T, 0, -1, dtype=torch.float64)
        self._probs   = (weights / weights.sum()).float()   # (T,)
        self._iw      = (1.0 / T) / self._probs            # (T,)

    def mask_prob(self, t: Tensor) -> Tensor:
        return self.alpha_bar.to(t.device)[t]

    def sample_t(
        self, batch_size: int, device, mode: str = 'low_noise'
    ) -> tuple[Tensor, Tensor]:
        """
        OPT 3: draw B samples from a 1-D distribution with a single
        multinomial call instead of expanding to (B, T).
        """
        if mode == 'low_noise':
            t = torch.multinomial(
                self._probs, num_samples=batch_size, replacement=True,
            ).to(device)
            w = self._iw.to(device)[t]
        else:
            t = torch.randint(0, self.T, (batch_size,), device=device)
            w = torch.ones(batch_size, device=device)
        return t, w
    

def apply_hybrid_noise(
    x0: Tensor,
    t: Tensor,
    schedule: AbsorbingSchedule,
    mask_token_idx: int,
    pad_token_idx:  int,
    num_nodes:      int,
    mask_ratio:     float = 1.0,
) -> tuple[Tensor, Tensor]:
    """
    Hybrid D3PM forward process.

    OPT 4: collision avoidance for swap tokens is now a single vectorised
    op — draw a random offset in [1, num_nodes) and add it modulo
    num_nodes.  This guarantees rand_tokens ≠ x0 in one shot, with no
    Python loop and no device synchronisation (item() call removed).
    """
    B, L = x0.shape
    alpha_bar = schedule.mask_prob(t).unsqueeze(1).expand(B, L)   # (B, L)

    noise     = torch.rand(B, L, device=x0.device)
    is_pad    = (x0 == pad_token_idx)
    corrupted = (noise < alpha_bar) & ~is_pad

    split_noise = torch.rand(B, L, device=x0.device)
    do_mask     = corrupted & (split_noise < mask_ratio)
    do_swap     = corrupted & (split_noise >= mask_ratio)

    # Guaranteed-distinct random tokens: offset in [1, num_nodes) added mod num_nodes
    if do_swap.any():
        offsets     = torch.randint(1, num_nodes, (B, L), device=x0.device)
        rand_tokens = (x0 + offsets) % num_nodes

    xt = x0.clone()
    xt[do_mask] = mask_token_idx
    if do_swap.any():
        xt[do_swap] = rand_tokens[do_swap]

    return xt, corrupted


class RandomWalkSampler:
    """
    Samples random walks with optional node2vec (p, q) biased transitions.

    OPT 1: Walk steps are generated with vectorised numpy operations
    instead of a per-step Python loop.
    """

    def __init__(
        self,
        data: Data,
        walk_length:    int,
        walks_per_node: int,
        pad_token_idx:  int,
        p:            float = 1.0,
        q:            float = 1.0,
        restart_prob: float = 0.0,
    ):
        self.walk_length    = walk_length
        self.walks_per_node = walks_per_node
        self.pad_token_idx  = pad_token_idx
        self.p              = p
        self.q              = q
        self.restart_prob   = restart_prob
        self.num_nodes      = data.num_nodes

        G = to_networkx(data, to_undirected=True)
        adj_list: list[list[int]] = [sorted(G.neighbors(n)) for n in range(data.num_nodes)]

        # Build CSR-style flat adjacency for vectorised indexing
        degrees         = np.array([len(a) for a in adj_list], dtype=np.int64)
        self._adj_ptr   = np.zeros(data.num_nodes + 1, dtype=np.int64)
        np.cumsum(degrees, out=self._adj_ptr[1:])
        self._adj_flat  = np.concatenate(adj_list).astype(np.int64) if self._adj_ptr[-1] > 0 \
                          else np.empty(0, dtype=np.int64)
        self._degrees   = degrees

        self._use_node2vec = not (math.isclose(p, 1.0) and math.isclose(q, 1.0))
        if self._use_node2vec:
            logging.info(f"Precomputing node2vec transition probs (p={p}, q={q})...")
            self._trans = self._precompute(G, adj_list)
            logging.info("Done precomputing transition probs.")

    def _precompute(self, G: nx.Graph, adj_list: list[list[int]]) -> dict:
        trans = {}
        for cur in range(self.num_nodes):
            for prev in adj_list[cur]:
                nbrs    = adj_list[cur]
                prev_nb = set(adj_list[prev])
                weights = []
                for nbr in nbrs:
                    if nbr == prev:
                        weights.append(1.0 / self.p)
                    elif nbr in prev_nb:
                        weights.append(1.0)
                    else:
                        weights.append(1.0 / self.q)
                total = sum(weights)
                trans[(prev, cur)] = (
                    np.array(nbrs,    dtype=np.int64),
                    np.array([w / total for w in weights], dtype=np.float32),
                )
        return trans

    def sample_walks(self) -> Tensor:
        """Return (N*walks_per_node, walk_length) int64 tensor."""
        if self._use_node2vec:
            walks = self._sample_walks_node2vec()
        else:
            walks = self._sample_walks_uniform()
        return torch.from_numpy(walks)

    def _sample_walks_uniform(self) -> np.ndarray:
        N  = self.num_nodes
        W  = self.walks_per_node
        L  = self.walk_length
        total = N * W

        starts = np.repeat(np.arange(N, dtype=np.int64), W)
        walks = np.empty((total, L), dtype=np.int64)
        walks[:, 0] = starts

        cur  = starts.copy()
        prev = np.full(total, -1, dtype=np.int64)
        dead = self._degrees[cur] == 0

        for step in range(1, L):
            if dead.all():
                walks[:, step:] = self.pad_token_idx
                break

            nxt = cur.copy()
            active = ~dead
            if active.any():
                cur_active  = cur[active]
                deg_active  = self._degrees[cur_active]

                if self.restart_prob > 0:
                    restart_mask = np.random.random(active.sum()) < self.restart_prob
                    nxt_active   = np.where(
                        restart_mask,
                        starts[active],
                        self._random_neighbour(cur_active, deg_active),
                    )
                else:
                    nxt_active = self._random_neighbour(cur_active, deg_active)

                nxt[active] = nxt_active

            walks[:, step] = nxt
            dead = dead | (self._degrees[nxt] == 0)
            prev = cur.copy()
            cur  = nxt.copy()

        return walks

    def _random_neighbour(self, nodes: np.ndarray, degrees: np.ndarray) -> np.ndarray:
        offsets  = (np.random.random(len(nodes)) * degrees).astype(np.int64)
        flat_idx = self._adj_ptr[nodes] + offsets
        return self._adj_flat[flat_idx]

    def _sample_walks_node2vec(self) -> np.ndarray:
        N  = self.num_nodes
        W  = self.walks_per_node
        L  = self.walk_length
        total = N * W

        starts = np.repeat(np.arange(N, dtype=np.int64), W)
        walks  = np.empty((total, L), dtype=np.int64)
        walks[:, 0] = starts

        cur  = starts.copy()
        prev = np.full(total, -1, dtype=np.int64)

        for step in range(1, L):
            nxt = np.empty(total, dtype=np.int64)
            for i in range(total):
                c = int(cur[i])
                p = int(prev[i])
                deg = self._degrees[c]
                if deg == 0:
                    nxt[i] = self.pad_token_idx
                    continue
                if self.restart_prob > 0 and np.random.random() < self.restart_prob:
                    nxt[i] = int(starts[i])
                    continue
                if p >= 0 and (p, c) in self._trans:
                    nbrs_arr, probs_arr = self._trans[(p, c)]
                    idx = np.searchsorted(
                        np.cumsum(probs_arr),
                        np.random.random(),
                        side='right',
                    )
                    idx    = min(idx, len(nbrs_arr) - 1)
                    nxt[i] = int(nbrs_arr[idx])
                else:
                    nxt[i] = self._random_neighbour(
                        np.array([c], dtype=np.int64),
                        np.array([deg], dtype=np.int64),
                    )[0]
            walks[:, step] = nxt
            prev = cur.copy()
            cur  = nxt.copy()

        return walks


def diffusion_loss_and_acc(
    model,
    x0:                 Tensor,
    t:                  Tensor,
    importance_weights: Tensor,
    schedule:           AbsorbingSchedule,
    mask_ratio:         float = 1.0,
    top_k:              list  = None,
    top_p:              list  = None,
) -> tuple[Tensor, float, float, dict[int, float], dict[float, float]]:
    """
    Importance-weighted NLL loss + accuracy on all corrupted positions.

    Returns:
        loss       : scalar Tensor
        corr_ratio : float — fraction of non-PAD tokens corrupted (diagnostic)
        accuracy   : float — top-1 accuracy on corrupted positions
        topk_accs  : dict[int, float]   — top-k accuracies for each k in `top_k`
        topp_accs  : dict[float, float] — top-p accuracies for each p in `top_p`

    Top-k: hit if true token is among the k highest-logit predictions.

    Top-p (nucleus): the model's log-probs are converted to probabilities,
    sorted descending, and the cumulative sum is computed.  The nucleus for
    threshold p is the smallest prefix whose cumulative probability >= p.
    A position is a hit if the true token falls inside that nucleus.
    Lower p → smaller nucleus → harder metric (closer to top-1).
    p=1.0 → the entire vocabulary is always the nucleus → trivially 100%.
    """
    if top_k is None:
        top_k = []
    if top_p is None:
        top_p = []

    MASK      = model.embeddings.MASK_TOKEN_IDX
    PAD       = model.embeddings.PAD_TOKEN_IDX
    num_nodes = model.embeddings.num_nodes

    xt, corrupted = apply_hybrid_noise(
        x0, t, schedule, MASK, PAD, num_nodes, mask_ratio=mask_ratio,
    )

    non_pad    = (x0 != PAD).float()
    corr_ratio = (corrupted.float().sum() / non_pad.sum().clamp(min=1)).item()

    if not corrupted.any():
        return (
            torch.tensor(0.0, device=x0.device, requires_grad=True),
            0.0,
            0.0,
            {k: 0.0 for k in top_k},
            {p: 0.0 for p in top_p},
        )

    log_probs = model(xt, time_steps=t)   # (B, L, V)
    B, L, V   = log_probs.shape

    nll_all = F.nll_loss(
        log_probs.view(B * L, V), x0.view(B * L), reduction='none'
    ).view(B, L)
    nll_all = nll_all * corrupted.float()

    nll_per_seq = nll_all.sum(dim=1) / corrupted.float().sum(dim=1).clamp(min=1)
    loss = (importance_weights.to(x0.device) * nll_per_seq).mean()

    with torch.no_grad():
        num_corrupted = corrupted.float().sum().clamp(min=1)

        # --- Top-1 accuracy -------------------------------------------
        preds    = log_probs.argmax(dim=-1)          # (B, L)
        correct  = (preds == x0) & corrupted
        accuracy = (correct.float().sum() / num_corrupted).item()

        # --- Top-k accuracies (single topk call for all k) ------------
        topk_accs: dict[int, float] = {}
        if top_k:
            max_k = max(top_k)
            topk_preds = torch.topk(
                log_probs.view(B * L, V), k=min(max_k, V), dim=-1
            ).indices                                # (B*L, max_k)

            targets_flat    = x0.view(B * L, 1)         # (B*L, 1)
            corrupted_flat  = corrupted.view(B * L)      # (B*L,)

            for k in top_k:
                # A position is a hit if the true token is among the top-k
                in_topk = (topk_preds[:, :k] == targets_flat).any(dim=-1)  # (B*L,)
                hits    = (in_topk & corrupted_flat).float().sum()
                topk_accs[k] = (hits / num_corrupted).item()

        topp_accs: dict[float, float] = {}
        if top_p:
            probs_flat = log_probs.view(B * L, V).exp()        # (N, V)  N = B*L

            # Sort probs descending; keep track of original indices
            sorted_probs, sorted_idx = probs_flat.sort(dim=-1, descending=True)
            cumprobs = sorted_probs.cumsum(dim=-1)             # (N, V)

            # rank of each true token in the sorted order: (N,)
            targets_flat_1d = x0.view(B * L)                   # (N,)
            corrupted_flat  = corrupted.view(B * L)             # (N,)

            # For each position, find the sorted rank of the true token.
            rank_of_true = torch.argsort(sorted_idx, dim=-1)   # (N, V)
            
            # Gather the rank for each position's true token
            true_ranks = rank_of_true.gather(
                1, targets_flat_1d.unsqueeze(1)
            ).squeeze(1)                                        # (N,)

            for p_thresh in top_p:
                prev_cumprob = torch.where(
                    true_ranks == 0,
                    torch.zeros_like(true_ranks, dtype=torch.float32),
                    cumprobs.gather(1, (true_ranks - 1).clamp(min=0).unsqueeze(1)).squeeze(1),
                )                                               # (N,)
                in_nucleus = prev_cumprob < p_thresh            # (N,) bool
                hits = (in_nucleus & corrupted_flat).float().sum()
                topp_accs[p_thresh] = (hits / num_corrupted).item()

    return loss, corr_ratio, accuracy, topk_accs, topp_accs


class DiffusionModelTrainer:
    """
    Trains RwBERT under the hybrid absorbing+uniform discrete diffusion objective.

    Usage:
        trainer = DiffusionModelTrainer(config_dict)
        loss_history, embeddings, model = trainer.train(model, data)

    loss_history entries: {'loss': float, 'acc': float, 'acc@k': float, ...}
    """

    def __init__(self, config: dict):
        self.cfg = DiffusionConfig.from_dict(config)

    def train(
        self,
        model,
        data: Data,
        device: Optional[torch.device] = None,
    ) -> tuple[list[dict], Optional[Tensor], object]:

        cfg = self.cfg
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model    = model.to(device)
        schedule = AbsorbingSchedule(cfg.num_diffusion_steps)
        curriculum = PlateauCurriculumSampler(
            patience=cfg.curriculum_patience,
            min_delta=cfg.curriculum_min_delta,
        )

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

        T_0 = max(1, cfg.num_epochs // cfg.num_cycles)
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=T_0, T_mult=1)

        topk_str = ", ".join(f"acc@{k}" for k in cfg.top_k) if cfg.top_k else "—"
        topp_str = ", ".join(f"acc@p{p}" for p in cfg.top_p) if cfg.top_p else "—"
        logging.info(
            f"Starting hybrid diffusion training — "
            f"T={cfg.num_diffusion_steps}, epochs={cfg.num_epochs}, "
            f"mask_ratio={cfg.mask_ratio:.0%} mask / {1-cfg.mask_ratio:.0%} swap, "
            f"walk_length={cfg.walk_length}, walks_per_node={cfg.walks_per_node}, "
            f"t_sampling={cfg.t_sampling}, num_cycles={cfg.num_cycles} "
            f"(T_0={T_0}), walk_p={cfg.walk_p}, walk_q={cfg.walk_q}, "
            f"top_k={cfg.top_k}, top_p={cfg.top_p}, device={device}"
        )

        loss_history: list[dict]       = []
        embeddings:   Optional[Tensor] = None
        cached_walks: Optional[Tensor] = None

        for epoch in range(1, cfg.num_epochs + 1):

            model.train()

            # Linear LR warmup
            if epoch <= cfg.warmup_epochs:
                lr_scale = epoch / max(cfg.warmup_epochs, 1)
                for pg in optimizer.param_groups:
                    pg["lr"] = cfg.learning_rate * lr_scale

            if cached_walks is None or (epoch - 1) % cfg.walk_resample_every == 0:
                cached_walks = sampler.sample_walks()

            loader = torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(cached_walks),
                batch_size=cfg.batch_size, shuffle=True, drop_last=False,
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
                B = x0_batch.size(0)

                t, iw = schedule.sample_t(B, device, mode=curriculum.mode)

                optimizer.zero_grad()
                loss, corr_ratio, acc, topk_accs, topp_accs = diffusion_loss_and_acc(
                    model, x0_batch, t, iw, schedule,
                    mask_ratio=cfg.mask_ratio,
                    top_k=cfg.top_k,
                    top_p=cfg.top_p,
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

            mean_loss  = float(np.mean(epoch_losses))
            mean_mask  = float(np.mean(epoch_masks))
            mean_acc   = float(np.mean(epoch_accs))
            mean_topk  = {k: float(np.mean(epoch_topk[k])) for k in cfg.top_k}
            mean_topp  = {p: float(np.mean(epoch_topp[p])) for p in cfg.top_p}

            history_entry = {'loss': mean_loss, 'acc': mean_acc}
            history_entry.update({f'acc@{k}':    v for k, v in mean_topk.items()})
            history_entry.update({f'acc@p{p}':   v for p, v in mean_topp.items()})
            loss_history.append(history_entry)

            switched = curriculum.step(mean_acc)
            if switched:
                logging.info(
                    f"Epoch {epoch}: curriculum switched low_noise → uniform "
                    f"(best acc={curriculum._best:.2%}, "
                    f"stagnant for {cfg.curriculum_patience} epochs)"
                )

            if epoch % cfg.log_every == 0 or epoch == 1:
                # Build top-k and top-p portions of the log string
                topk_log = " | ".join(f"acc@{k}={mean_topk[k]:.2%}"   for k in cfg.top_k)
                topp_log = " | ".join(f"acc@p{p}={mean_topp[p]:.2%}"  for p in cfg.top_p)
                extra    = (" | " + topk_log) if topk_log else ""
                extra   += (" | " + topp_log) if topp_log else ""
                logging.info(
                    f"Epoch {epoch:5d}/{cfg.num_epochs} | "
                    f"loss={mean_loss:.4f} | "
                    f"acc@1={mean_acc:.2%}"
                    f"{extra} | "
                    f"corrupt={mean_mask:.1%} | "
                    f"lr={optimizer.param_groups[0]['lr']:.2e}"
                )

            if cfg.extract_embeddings_every > 0 and epoch % cfg.extract_embeddings_every == 0:
                embeddings = self._extract_embeddings(
                    model, data, sampler, device, walks=cached_walks
                )
                logging.info(f"Extracted embeddings at epoch {epoch}: {embeddings.shape}")

        embeddings = None  # self._extract_embeddings(model, data, sampler, device) ## Uncomment when required, but commenting to save time
        model.cpu()
        return loss_history, embeddings, model

    @torch.no_grad()
    def _extract_embeddings(
        self,
        model,
        data: Data,
        sampler: RandomWalkSampler,
        device: torch.device,
        walks: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Node embeddings: mean-pool encoder output over walks per node, at t=0.
        Returns (num_nodes, hidden_size) float32 on CPU.

        OPT 5: accumulation via scatter_add_ instead of Python loop.
        """
        model.eval()
        cfg = self.cfg

        if walks is None:
            walks = sampler.sample_walks()

        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(walks),
            batch_size=cfg.batch_size, shuffle=False,
            pin_memory=(device.type == "cuda"),
        )

        num_nodes  = data.num_nodes
        hidden_dim = model.config.hidden_size
        emb_sum    = torch.zeros(num_nodes, hidden_dim)
        emb_count  = torch.zeros(num_nodes)

        for (x0_batch,) in loader:
            x0_batch = x0_batch.to(device, non_blocking=True)
            B = x0_batch.size(0)
            t = torch.zeros(B, dtype=torch.long, device=device)

            _, walk_embs = model(x0_batch, time_steps=t, return_embeddings=True)
            walk_embs = walk_embs.cpu()   # (B, H)

            start_nodes = x0_batch[:, 0].cpu()    # (B,)
            valid_mask  = start_nodes < num_nodes
            if valid_mask.any():
                valid_nodes = start_nodes[valid_mask]                  # (K,)
                valid_embs  = walk_embs[valid_mask]                    # (K, H)
                idx = valid_nodes.unsqueeze(1).expand(-1, hidden_dim)  # (K, H)
                emb_sum.scatter_add_(0, idx, valid_embs)
                ones = torch.ones(valid_mask.sum(), dtype=torch.float32)
                emb_count.scatter_add_(0, valid_nodes, ones)

        valid = emb_count > 0
        emb_sum[valid] /= emb_count[valid].unsqueeze(1)
        return emb_sum