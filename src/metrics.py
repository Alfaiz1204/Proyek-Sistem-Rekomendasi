"""HR@K dan NDCG@K, dipisah untuk ground truth cold dan warm."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader


def _ranks_to_metrics(ranks: np.ndarray, k: int) -> tuple:
    hit = ranks <= k
    ndcg = np.where(hit, 1.0 / np.log2(ranks + 1.0), 0.0)
    return hit.astype(np.float64), ndcg


@torch.no_grad()
def rank_targets(model, loader: DataLoader, device: str,
                 forbid_items: torch.Tensor | None = None,
                 exclude_seen: bool = True,
                 amp: bool = False) -> np.ndarray:
    """Peringkat (mulai dari 1) item ground truth tiap sampel.

    forbid_items : mask bool [n_items]; item bernilai True tidak boleh direkomendasikan.
    exclude_seen : buang item yang sudah ada di riwayat input dari kandidat.
    """
    model.eval()
    all_ranks = []
    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device == "cuda")

    for seq, target in loader:
        seq = seq.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        with autocast:
            hidden = model.encode(seq)[:, -1, :]      # state setelah item terakhir
        logits = model.full_logits(hidden.float(), forbid_items)

        if exclude_seen:
            logits.scatter_(1, seq, -torch.inf)
            logits[:, 0] = -torch.inf

        target_score = logits.gather(1, target.unsqueeze(1))
        ranks = (logits > target_score).sum(dim=1) + 1
        all_ranks.append(ranks.cpu().numpy())

    return np.concatenate(all_ranks)


def summarize(ranks: np.ndarray, is_cold: np.ndarray, k: int = 10) -> dict:
    """Pecah metrik menjadi cold GT / warm GT / total."""
    hit, ndcg = _ranks_to_metrics(ranks, k)
    out = {}
    for name, sel in (("cold", is_cold), ("warm", ~is_cold), ("total", np.ones_like(is_cold))):
        sel = sel.astype(bool)
        if sel.sum() == 0:
            out[f"hr@{k}_{name}"] = float("nan")
            out[f"ndcg@{k}_{name}"] = float("nan")
            out[f"n_{name}"] = 0
            continue
        out[f"hr@{k}_{name}"] = float(hit[sel].mean())
        out[f"ndcg@{k}_{name}"] = float(ndcg[sel].mean())
        out[f"n_{name}"] = int(sel.sum())
    return out


def ndcg_only(ranks: np.ndarray, k: int = 10) -> float:
    """Dipakai untuk early stopping pada validation."""
    _, ndcg = _ranks_to_metrics(ranks, k)
    return float(ndcg.mean())


def ndcg_per_sample(ranks: np.ndarray, k: int = 10) -> np.ndarray:
    _, ndcg = _ranks_to_metrics(ranks, k)
    return ndcg


def bootstrap_diff(ndcg_a: np.ndarray, ndcg_b: np.ndarray, n_boot: int = 10_000,
                   seed: int = 0) -> dict:
    """Bootstrap berpasangan selisih NDCG dua model (CI 95% dan p satu arah)."""
    rng = np.random.default_rng(seed)
    diff = ndcg_a - ndcg_b
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return {
        "n": int(len(diff)),
        "diff_mean": float(diff.mean()),
        "ci95_low": float(np.percentile(means, 2.5)),
        "ci95_high": float(np.percentile(means, 97.5)),
        "p_one_sided": float(np.mean(means <= 0.0)),
    }
