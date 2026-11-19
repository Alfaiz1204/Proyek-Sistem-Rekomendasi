"""Training dan evaluasi satu kombinasi (mode, seed).

Hyperparameter mengikuti paper Bagian 4.1.3: full cross-entropy, batch 128,
Adam lr 1e-3, 2 blok transformer, 1 attention head, dropout 0.3, dim 128.
Early stopping memakai NDCG@10 pada validation.
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from baselines import content_knn_ranks
from config import (PROCESSED_DIR, RESULTS_DIR, data_cfg, ensure_dirs,
                    eval_cfg, model_cfg)
from data import EvalSequences, TrainSequences, build_splits
from metrics import ndcg_only, rank_targets, summarize
from models import SASRec
from progress import bar

SPLITS_CACHE = PROCESSED_DIR / "splits.pkl"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_splits(max_len: int, rebuild: bool = False):
    """Split di-cache karena dipakai ulang oleh semua mode dan seed."""
    if SPLITS_CACHE.exists() and not rebuild:
        with SPLITS_CACHE.open("rb") as fh:
            return pickle.load(fh)
    splits = build_splits(data_cfg, max_len=max_len)
    with SPLITS_CACHE.open("wb") as fh:
        pickle.dump(splits, fh)
    return splits


def fit(mode: str, seed: int, splits, cfg=model_cfg, device: str = "cuda",
        top_k: int = 10):
    """Latih sampai early stopping, kembalikan model terbaik beserta perangkat
    evaluasinya. Dipisah dari pelaporan metrik supaya pemanggilnya bebas memilih
    mau ringkasan atau rank per sampel."""
    set_seed(seed)

    model = SASRec(splits.n_items, cfg,
                   content=None if mode == "random" else splits.content,
                   mode=mode).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    train_loader = DataLoader(TrainSequences(splits.train_seqs, cfg.max_len),
                              batch_size=cfg.batch_size, shuffle=True,
                              drop_last=False, num_workers=0)
    val_loader = DataLoader(EvalSequences(splits.val_inputs, splits.val_targets, cfg.max_len),
                            batch_size=cfg.eval_batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(EvalSequences(splits.test_inputs, splits.test_targets, cfg.max_len),
                             batch_size=cfg.eval_batch_size, shuffle=False, num_workers=0)

    cold = torch.from_numpy(splits.cold_mask).to(device)

    # Item cold dikeluarkan dari penyebut softmax, di semua mode. Di paper
    # (Bagian 3.2) embedding konten item cold disisipkan ke model yang sudah
    # selesai dilatih, jadi item itu memang tidak pernah menerima gradien.
    # Kalau ikut jadi negative sample, skornya tertekan tiap batch dan metrik
    # cold-nya runtuh; menyamakan penyebut juga membuat loss keempat mode
    # dihitung atas kandidat yang sama.
    forbid_train = cold

    # Saat evaluasi, hanya SASRec biasa yang dilarang menyentuh item cold -
    # embeddingnya masih acak, tidak pernah dilatih dan tidak punya konten.
    # Inilah yang menghasilkan baris 0.0000 di kolom cold Tabel 2 paper.
    forbid_eval = cold if mode == "random" else None

    use_amp = cfg.amp and device == "cuda"
    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp)

    best_ndcg, best_state, best_epoch, bad_epochs = -1.0, None, -1, 0
    t0 = time.time()

    ep_bar = bar(cfg.max_epochs, f"  {mode} seed={seed}", unit="epoch",
                 leave=False, position=1)
    for epoch in range(cfg.max_epochs):
        model.train()
        total_loss, n_batch = 0.0, 0
        for seq, target in train_loader:
            seq = seq.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with autocast:
                loss = model.loss(seq, target, forbid=forbid_train)
            loss.backward()
            opt.step()
            if mode == "delta":
                model.item_emb.project()

            total_loss += loss.item()
            n_batch += 1

        val_ranks = rank_targets(model, val_loader, device, forbid_items=forbid_eval, amp=use_amp)
        val_ndcg = ndcg_only(val_ranks, top_k)

        if val_ndcg > best_ndcg:
            best_ndcg, best_epoch, bad_epochs = val_ndcg, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1

        ep_bar.update(1)
        ep_bar.set_postfix_str(
            f"loss={total_loss / max(n_batch, 1):.4f} "
            f"val={val_ndcg:.4f} terbaik={best_ndcg:.4f}@{best_epoch} "
            f"sabar={bad_epochs}/{cfg.patience}")

        if bad_epochs >= cfg.patience:
            break
    ep_bar.close()

    if best_state is not None:
        model.load_state_dict(best_state)

    meta = {"model": mode, "seed": seed, "best_epoch": best_epoch,
            "val_ndcg": best_ndcg, "train_minutes": round((time.time() - t0) / 60, 2)}

    if mode == "delta":
        norms = model.item_emb.delta_norms().cpu().numpy()
        warm = ~splits.cold_mask
        warm[0] = False  # lewati PAD
        meta["delta_norm_mean_warm"] = float(norms[warm].mean())
        meta["delta_at_cap_pct_warm"] = float(
            100.0 * np.mean(norms[warm] >= cfg.max_delta_norm - 1e-6))
        # Harus tepat 0.0. Kalau tidak, item cold ikut menerima gradien.
        meta["delta_norm_max_cold"] = float(norms[splits.cold_mask].max())

    return model, forbid_eval, test_loader, use_amp, meta


def run_single(mode: str, seed: int, splits, cfg=model_cfg, device: str = "cuda",
               top_k: int = 10) -> tuple[dict, np.ndarray]:
    """Latih lalu kembalikan (metrik ringkas, rank ground truth per sampel)."""
    model, forbid_eval, test_loader, use_amp, meta = fit(
        mode, seed, splits, cfg, device, top_k)
    ranks = rank_targets(model, test_loader, device, forbid_items=forbid_eval, amp=use_amp)
    result = summarize(ranks, splits.test_is_cold, top_k)
    result.update(meta)
    return result, ranks


def run_content_knn(splits, cfg=model_cfg, device: str = "cuda",
                    top_k: int = 10) -> tuple[dict, np.ndarray]:
    ranks = content_knn_ranks(splits, cfg.max_len, device=device)
    result = summarize(ranks, splits.test_is_cold, top_k)
    result.update(model="content_knn", seed=0, best_epoch=0, val_ndcg=float("nan"),
                  train_minutes=0.0)
    return result, ranks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", default="delta",
                    choices=["random", "content_init", "delta", "content_knn"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-delta-norm", type=float, default=model_cfg.max_delta_norm)
    ap.add_argument("--max-epochs", type=int, default=model_cfg.max_epochs)
    ap.add_argument("--batch-size", type=int, default=model_cfg.batch_size)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--rebuild-splits", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    ensure_dirs()
    model_cfg.max_delta_norm = args.max_delta_norm
    model_cfg.max_epochs = args.max_epochs
    model_cfg.batch_size = args.batch_size

    splits = get_splits(model_cfg.max_len, rebuild=args.rebuild_splits)
    print("Statistik data:")
    for key, value in splits.stats.items():
        print(f"  {key:22s} {value}")
    print()

    if args.mode == "content_knn":
        result, _ = run_content_knn(splits, model_cfg, args.device, eval_cfg.top_k)
    else:
        result, _ = run_single(args.mode, args.seed, splits, model_cfg,
                               args.device, eval_cfg.top_k)

    print("\nHasil test:")
    for key, value in result.items():
        print(f"  {key:22s} {value}")

    out = args.out or RESULTS_DIR / f"{args.mode}_seed{args.seed}.json"
    out.write_text(json.dumps({"stats": splits.stats, "result": result},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\ntersimpan -> {out}")


if __name__ == "__main__":
    main()
