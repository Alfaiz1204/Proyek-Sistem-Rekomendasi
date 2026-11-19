"""Gambar 3, 4, dan 5 dari CSV yang dihasilkan sweep_delta.py dan analysis.py.

Hanya membaca berkas, tidak melatih apa pun, jadi aman dijalankan berulang
sambil menyetel tampilannya.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # tanpa jendela, langsung tulis PNG

import matplotlib.pyplot as plt
import pandas as pd

from config import RESULTS_DIR, ensure_dirs

LABELS = {"random": "SASRec", "content_init": "SASRec + content init",
          "delta": "SASRec + trainable delta"}
COLORS = {"random": "#888888", "content_init": "#1f77b4", "delta": "#d62728"}


def fig3_delta_sweep(path):
    df = pd.read_csv(RESULTS_DIR / "delta_sweep.csv")
    fig, (ax_total, ax_cold) = plt.subplots(2, 1, figsize=(6.5, 6.5), sharex=True)

    for ax, part, title in ((ax_total, "total", "Semua ground truth"),
                            (ax_cold, "cold", "Ground truth cold")):
        ax.errorbar(df["delta_max"], df[f"ndcg_{part}_mean"],
                    yerr=df[f"ndcg_{part}_std"], marker="o", capsize=3,
                    color=COLORS["delta"], label=LABELS["delta"])
        ax.axhline(df[f"ref_ci_{part}"].iloc[0], ls="--", lw=1.2,
                   color=COLORS["content_init"], label=LABELS["content_init"])
        ax.set_ylabel("NDCG@10")
        ax.set_title(title, fontsize=10, loc="left")
        ax.grid(alpha=0.3)

    # Rentang yang direkomendasikan paper, supaya mudah dibandingkan.
    for ax in (ax_total, ax_cold):
        ax.axvspan(0.3, 0.6, color="black", alpha=0.06, lw=0)
    ax_cold.set_xlabel(r"$\delta_{max}$")
    ax_total.legend(fontsize=8)
    fig.suptitle(r"Gambar 3: NDCG@10 terhadap $\delta_{max}$"
                 "\n(area abu-abu = rentang 0,3-0,6 yang direkomendasikan paper)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _grouped_bars(ax, df, value_cols):
    width = 0.8 / len(value_cols)
    x = range(len(df))
    for i, col in enumerate(value_cols):
        offset = (i - (len(value_cols) - 1) / 2) * width
        ax.bar([xi + offset for xi in x], df[col], width,
               label=LABELS.get(col, col), color=COLORS.get(col))
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{b}\n(n={n})" for b, n in zip(df["bucket"], df["n"])],
                       fontsize=8)
    ax.grid(axis="y", alpha=0.3)


def fig4_input_warm(path):
    df = pd.read_csv(RESULTS_DIR / "fig4_by_input_warm_fraction.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    _grouped_bars(ax, df, ["random", "content_init", "delta"])
    ax.set_xlabel("Proporsi item warm di input sequence")
    ax.set_ylabel("NDCG@10")
    ax.set_title("Gambar 4: NDCG@10 per proporsi item warm di riwayat user",
                 fontsize=10, loc="left")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig5_gt_frequency(path):
    df = pd.read_csv(RESULTS_DIR / "fig5_by_gt_frequency.csv")
    rel = pd.read_csv(RESULTS_DIR / "fig5_relative_to_sasrec.csv")
    fig, (ax_abs, ax_rel) = plt.subplots(2, 1, figsize=(7.5, 7))

    _grouped_bars(ax_abs, df, ["random", "content_init", "delta"])
    ax_abs.set_ylabel("NDCG@10")
    ax_abs.set_title("NDCG@10 per frekuensi item ground truth di data train",
                     fontsize=10, loc="left")
    ax_abs.legend(fontsize=8)

    # Bucket cold tidak punya rasio: SASRec bernilai nol di situ.
    plot = rel.dropna(subset=["delta_rel"])
    for col, mode in (("content_init_rel", "content_init"), ("delta_rel", "delta")):
        ax_rel.plot(plot["bucket"], plot[col], marker="o",
                    color=COLORS[mode], label=LABELS[mode])
    ax_rel.axhline(1.0, ls="--", lw=1.2, color=COLORS["random"], label=LABELS["random"])
    ax_rel.set_xlabel("Frekuensi item ground truth di data train")
    ax_rel.set_ylabel("NDCG@10 relatif terhadap SASRec")
    ax_rel.grid(alpha=0.3)
    ax_rel.legend(fontsize=8)
    ax_rel.tick_params(labelsize=8)

    fig.suptitle("Gambar 5: perbaikan terbesar ada di item langka", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    jobs = [
        ("delta_sweep.csv", "fig3_delta_sweep.png", fig3_delta_sweep),
        ("fig4_by_input_warm_fraction.csv", "fig4_input_warm.png", fig4_input_warm),
        ("fig5_by_gt_frequency.csv", "fig5_gt_frequency.png", fig5_gt_frequency),
    ]
    for source, out, draw in jobs:
        if not (RESULTS_DIR / source).exists():
            print(f"lewati {out}: {source} belum ada")
            continue
        path = RESULTS_DIR / out
        draw(path)
        print(f"tersimpan -> {path}")


if __name__ == "__main__":
    main()
