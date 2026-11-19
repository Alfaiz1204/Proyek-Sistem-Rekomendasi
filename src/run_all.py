"""Seluruh eksperimen utama: 4 model x 5 seed, disusun seperti Tabel 2 paper.

Content-based KNN deterministik, jadi cukup dijalankan sekali (std = 0).
Selain tabel, skrip ini juga menguji apakah selisih delta terhadap content init
bertahan di luar ragam antar seed, lewat bootstrap berpasangan atas user test.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from config import RESULTS_DIR, SEEDS, ensure_dirs, eval_cfg, model_cfg
from metrics import bootstrap_diff, ndcg_per_sample
from progress import StageTimer, bar
from train import get_splits, run_content_knn, run_single

MODELS = [
    ("content_knn", "Content-based KNN"),
    ("random", "SASRec"),
    ("content_init", "SASRec with c.i."),
    ("delta", "SASRec with t.d. (ours)"),
]


def aggregate(runs: list, metric: str) -> tuple:
    values = np.array([r[metric] for r in runs if not np.isnan(r[metric])])
    if values.size == 0:
        return float("nan"), float("nan")
    return float(values.mean()), float(values.std())


def markdown_table(by_model: dict, k: int) -> str:
    lines = [
        "| Metric | Model | Cold GT | Warm GT | Total |",
        "|---|---|---|---|---|",
    ]
    for metric in (f"hr@{k}", f"ndcg@{k}"):
        for mode, name in MODELS:
            if mode not in by_model:
                continue
            cells = []
            for part in ("cold", "warm", "total"):
                mean, std = aggregate(by_model[mode], f"{metric}_{part}")
                cells.append(f"{mean:.4f}±{std:.3f}")
            lines.append(f"| {metric.upper()} | {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def significance(ranks_by_model: dict, is_cold: np.ndarray, k: int) -> dict:
    """Bootstrap selisih NDCG delta terhadap content_init.

    NDCG per sampel dirata-ratakan antar seed lebih dulu, lalu user test
    di-resample. Jadi angka yang diuji adalah performa rata-rata model, bukan
    performa satu seed yang kebetulan bagus.
    """
    if not {"delta", "content_init"} <= set(ranks_by_model):
        return {}
    per_sample = {
        mode: np.mean([ndcg_per_sample(r, k) for r in runs], axis=0)
        for mode, runs in ranks_by_model.items()
    }
    parts = (("cold", is_cold), ("warm", ~is_cold),
             ("total", np.ones(len(is_cold), dtype=bool)))
    return {name: bootstrap_diff(per_sample["delta"][sel],
                                 per_sample["content_init"][sel])
            for name, sel in parts}


def markdown_significance(sig: dict, k: int) -> str:
    if not sig:
        return ""
    lines = [
        f"## Uji bootstrap: selisih NDCG@{k} (t.d. - c.i.)",
        "",
        "| Bagian | n | Selisih | CI 95% | p (satu arah) |",
        "|---|---|---|---|---|",
    ]
    for name in ("cold", "warm", "total"):
        s = sig[name]
        lines.append(f"| {name} | {s['n']} | {s['diff_mean']:+.4f} | "
                     f"[{s['ci95_low']:+.4f}, {s['ci95_high']:+.4f}] | "
                     f"{s['p_one_sided']:.4f} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--models", nargs="+", default=[m for m, _ in MODELS])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-epochs", type=int, default=model_cfg.max_epochs)
    ap.add_argument("--rebuild-splits", action="store_true")
    ap.add_argument("--max-delta-norm", type=float, default=model_cfg.max_delta_norm,
                    help="delta_max untuk mode delta; pilih dari hasil sweep_delta.py")
    ap.add_argument("--tag", default="", help="akhiran nama file luaran")
    args = ap.parse_args()

    ensure_dirs()
    model_cfg.max_epochs = args.max_epochs
    model_cfg.max_delta_norm = args.max_delta_norm
    splits = get_splits(model_cfg.max_len, rebuild=args.rebuild_splits)

    print("Statistik data:")
    for key, value in splits.stats.items():
        print(f"  {key:22s} {value}")
    print()

    by_model: dict = {}
    ranks_by_model: dict = {}
    all_runs: list = []
    timer = StageTimer()

    total_runs = sum(1 if m == "content_knn" else len(args.seeds) for m in args.models)
    overall = bar(total_runs, "eksperimen", unit="run", position=0)

    for mode in args.models:
        runs, ranks = [], []
        if mode == "content_knn":
            overall.set_description(f"eksperimen [{mode}]")
            res, rk = run_content_knn(splits, model_cfg, args.device, eval_cfg.top_k)
            runs.append(res)
            ranks.append(rk)
            overall.update(1)
        else:
            for seed in args.seeds:
                overall.set_description(f"eksperimen [{mode} s{seed}]")
                res, rk = run_single(mode, seed, splits, model_cfg,
                                     args.device, eval_cfg.top_k)
                runs.append(res)
                ranks.append(rk)
                overall.update(1)
        by_model[mode] = runs
        ranks_by_model[mode] = ranks
        all_runs.extend(runs)
        timer.mark(mode)

        mean, std = aggregate(runs, f"ndcg@{eval_cfg.top_k}_cold")
        # overall.write() mencetak tanpa merusak tampilan progress bar.
        overall.write(f"--> {mode}: NDCG@{eval_cfg.top_k} cold = {mean:.4f} +- {std:.3f}")
        if mode == "delta":
            overall.write(f"    norm delta item cold (harus 0) = "
                          f"{max(r['delta_norm_max_cold'] for r in runs):.2e}")

    overall.close()
    timer.report()

    table = markdown_table(by_model, eval_cfg.top_k)
    sig = significance(ranks_by_model, splits.test_is_cold, eval_cfg.top_k)
    sig_table = markdown_significance(sig, eval_cfg.top_k)

    print("\n" + table + "\n")
    if sig_table:
        print(sig_table + "\n")

    body = ("# Hasil utama (replikasi struktur Tabel 2)\n\n"
            f"delta_max = {model_cfg.max_delta_norm}\n\n"
            "## Statistik data\n\n"
            + "\n".join(f"- {k}: {v}" for k, v in splits.stats.items())
            + "\n\n## Hasil\n\n" + table + "\n")
    if sig_table:
        body += "\n" + sig_table + "\n"
    (RESULTS_DIR / f"table2{args.tag}.md").write_text(body, encoding="utf-8")

    (RESULTS_DIR / f"all_runs{args.tag}.json").write_text(
        json.dumps({"stats": splits.stats, "delta_max": model_cfg.max_delta_norm,
                    "runs": all_runs, "bootstrap": sig},
                   indent=2, ensure_ascii=False),
        encoding="utf-8")

    print(f"tersimpan -> {RESULTS_DIR / ('table2' + args.tag + '.md')}")
    print(f"tersimpan -> {RESULTS_DIR / ('all_runs' + args.tag + '.json')}")


if __name__ == "__main__":
    main()
