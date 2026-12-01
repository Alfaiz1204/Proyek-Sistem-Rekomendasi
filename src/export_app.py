"""Latih model untuk aplikasi Streamlit lalu ekspor bobotnya ke numpy.

Aplikasi sengaja tidak memakai torch: di Streamlit Cloud, torch versi Linux
standar ikut menarik pustaka CUDA berukuran beberapa GB. Jadi model dilatih di
sini dengan kode yang sama dengan eksperimen, bobotnya disimpan sebagai array
numpy, lalu forward pass-nya dijalankan ulang oleh app/rekomender.py.

Sebelum disimpan, peringkat dari numpy dibandingkan dengan torch untuk seluruh
user test. Ekspor dibatalkan kalau hasilnya tidak sama.

Luaran di app/assets/:
    sasrec_<varian>.npz   bobot tiap varian SASRec
    konten.npy            embedding konten ternormalisasi, untuk Content KNN
    katalog.parquet       satu baris per video: judul Mandarin/Inggris, course, status cold
    user_test.parquet     riwayat dan jawaban benar tiap user test
    info.json             statistik data, metrik rata-rata tiap model, hasil verifikasi

Butuh data/interim/katalog_video.json dari translate_titles.py.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd
import torch

from config import INTERIM_DIR, RESULTS_DIR, ROOT, model_cfg
from metrics import rank_targets
from progress import bar
from train import fit, get_splits

APP_DIR = ROOT / "app"
ASSETS = APP_DIR / "assets"
sys.path.insert(0, str(APP_DIR))
import rekomender  # noqa: E402  (modul yang sama dengan yang dipakai aplikasi)

# (nama berkas, mode di train.py, delta_max)
VARIANTS = [
    ("random", "random", None),
    ("content_init", "content_init", None),
    ("delta_0.2", "delta", 0.2),
    ("delta_0.5", "delta", 0.5),
]
CASE_USER = "U_7139166"  # user studi kasus di presentasi


def to_np(t: torch.Tensor) -> np.ndarray:
    return t.detach().float().cpu().numpy()


def export_weights(model, path) -> None:
    arr = {
        "item_emb": to_np(model.item_weight()),
        "pos_emb": to_np(model.pos_emb.weight),
        "num_blocks": np.array(len(model.attns)),
        "num_heads": np.array(model.attns[0].num_heads),
        "last_norm_w": to_np(model.last_norm.weight),
        "last_norm_b": to_np(model.last_norm.bias),
    }
    for i, (an, at, fn, ff) in enumerate(zip(model.attn_norms, model.attns,
                                             model.ffn_norms, model.ffns)):
        arr.update({
            f"b{i}_attn_norm_w": to_np(an.weight), f"b{i}_attn_norm_b": to_np(an.bias),
            f"b{i}_in_w": to_np(at.in_proj_weight), f"b{i}_in_b": to_np(at.in_proj_bias),
            f"b{i}_out_w": to_np(at.out_proj.weight), f"b{i}_out_b": to_np(at.out_proj.bias),
            f"b{i}_ffn_norm_w": to_np(fn.weight), f"b{i}_ffn_norm_b": to_np(fn.bias),
            f"b{i}_fc1_w": to_np(ff.fc1.weight), f"b{i}_fc1_b": to_np(ff.fc1.bias),
            f"b{i}_fc2_w": to_np(ff.fc2.weight), f"b{i}_fc2_b": to_np(ff.fc2.bias),
        })
    np.savez_compressed(path, **arr)


def numpy_ranks(score_fn, splits, max_len: int) -> np.ndarray:
    ranks = []
    for seq, tgt in zip(splits.test_inputs, splits.test_targets):
        logits = rekomender.exclude_seen(score_fn(seq), seq, max_len)
        ranks.append(rekomender.rank_of(logits, int(tgt)))
    return np.array(ranks)


def summarize(ranks: np.ndarray, is_cold: np.ndarray, k: int) -> dict:
    hit = ranks <= k
    ndcg = np.where(hit, 1.0 / np.log2(ranks + 1.0), 0.0)
    out = {}
    for name, sel in (("cold", is_cold), ("warm", ~is_cold), ("total", np.ones_like(is_cold))):
        out[f"hr_{name}"] = round(float(hit[sel].mean()), 4)
        out[f"ndcg_{name}"] = round(float(ndcg[sel].mean()), 4)
    return out


def referensi_eksperimen(seed: int) -> dict:
    """Rata-rata 5 seed dari results/all_runs*.json, per delta_max.

    Aplikasi hanya memuat model dari satu seed, dan satu seed bisa menyimpang:
    pada delta_max 0,5, seed 42 adalah satu-satunya dari lima seed tempat
    content init mengungguli trainable delta di video cold. Angka rata-rata ini
    ditampilkan di samping angka seed tunggal supaya pembacanya tidak salah tangkap.
    """
    out = {}
    for path in sorted(RESULTS_DIR.glob("all_runs*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if "delta_max" not in data:
            continue
        runs = data["runs"]
        per_model = {}
        for m in ("content_knn", "random", "content_init", "delta"):
            rr = [r for r in runs if r["model"] == m]
            per_model[m] = {
                f"{key}_{part}": round(float(np.mean([r[f"{key}@10_{part}"] for r in rr])), 4)
                for key in ("hr", "ndcg") for part in ("cold", "warm", "total")}
        ci = {r["seed"]: r["ndcg@10_cold"] for r in runs if r["model"] == "content_init"}
        td = {r["seed"]: r["ndcg@10_cold"] for r in runs if r["model"] == "delta"}
        out[str(data["delta_max"])] = {
            "metrik": per_model,
            "n_seed": len(td),
            "delta_menang_cold": sum(td[s] > ci[s] for s in td),
            "seed_app_menang_cold": bool(td.get(seed, 0) > ci.get(seed, 0)),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--top-k", type=int, default=10)
    args = ap.parse_args()

    meta_path = INTERIM_DIR / "katalog_video.json"
    if not meta_path.exists():
        raise SystemExit("katalog_video.json belum ada. Jalankan translate_titles.py dulu.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    ASSETS.mkdir(parents=True, exist_ok=True)
    splits = get_splits(model_cfg.max_len)
    is_cold = splits.test_is_cold
    k = args.top_k
    case_row = splits.test_users.index(CASE_USER) if CASE_USER in splits.test_users else None

    metrics, checks, all_ranks = {}, {}, {}

    content = splits.content / np.clip(
        np.linalg.norm(splits.content, axis=1, keepdims=True), 1e-12, None)
    content = content.astype(np.float32)
    np.save(ASSETS / "konten.npy", content)
    knn_ranks = numpy_ranks(
        lambda s: rekomender.knn_scores(content, s, model_cfg.max_len), splits, model_cfg.max_len)
    metrics["content_knn"] = summarize(knn_ranks, is_cold, k)
    all_ranks["content_knn"] = knn_ranks

    pbar = bar(len(VARIANTS), "latih + ekspor", unit="model")
    for name, mode, delta in VARIANTS:
        if delta is not None:
            model_cfg.max_delta_norm = delta
        model, forbid_eval, test_loader, _, meta_fit = fit(
            mode, args.seed, splits, model_cfg, args.device, k)
        path = ASSETS / f"sasrec_{name}.npz"
        export_weights(model, path)

        np_model = rekomender.SASRecNumpy(path)
        forbid = splits.cold_mask if mode == "random" else None
        r_np = numpy_ranks(lambda s: np_model.scores(s, forbid), splits, model_cfg.max_len)
        r_fp32 = rank_targets(model, test_loader, args.device, forbid_items=forbid_eval, amp=False)
        r_bf16 = rank_targets(model, test_loader, args.device, forbid_items=forbid_eval, amp=True)

        # Ambang ketat: implementasi numpy harus menghasilkan peringkat yang sama
        # dengan torch fp32. Selisih bf16 hanya dicatat, karena itu soal presisi
        # autocast saat evaluasi eksperimen, bukan soal benar-salahnya kode.
        beda = int((r_np != r_fp32).sum())
        checks[name] = {
            "best_epoch": meta_fit["best_epoch"],
            "beda_peringkat_vs_torch_fp32": beda,
            "beda_peringkat_vs_torch_bf16": int((r_np != r_bf16).sum()),
            "peringkat_studi_kasus": None if case_row is None else int(r_np[case_row]),
        }
        if beda > 0:
            raise SystemExit(f"{name}: {beda} peringkat numpy berbeda dari torch fp32. "
                             "Implementasi rekomender.py tidak sama dengan models.py.")
        metrics[name] = summarize(r_np, is_cold, k)
        all_ranks[name] = r_np
        pbar.update(1)
    pbar.close()

    rows = []
    for idx in range(1, splits.n_items):
        vid = splits.idx2item[idx]
        m = meta.get(vid, {})
        rows.append({
            "idx": idx, "video_id": vid,
            "judul_zh": m.get("judul_zh", ""), "judul_en": m.get("judul_en", ""),
            "chapter": m.get("chapter", ""), "course_id": m.get("course_id", ""),
            "course_zh": m.get("course_zh", ""), "course_en": m.get("course_en", ""),
            "cold": bool(splits.cold_mask[idx]),
            "frek_train": int(splits.item_train_freq[idx]),
        })
    pd.DataFrame(rows).to_parquet(ASSETS / "katalog.parquet", index=False)

    # Peringkat jawaban benar tiap model ikut disimpan, supaya aplikasi bisa
    # menghitung rata-rata HR/NDCG untuk K berapa pun tanpa menjalankan ulang
    # 511 forward pass setiap kali slider K digeser.
    users = pd.DataFrame({
        "user_id": splits.test_users,
        "riwayat": [list(map(int, s)) for s in splits.test_inputs],
        "target": splits.test_targets.astype(int),
        "target_cold": is_cold,
    })
    for name, r in all_ranks.items():
        users[f"rank_{name}"] = r.astype(int)
    users.to_parquet(ASSETS / "user_test.parquet", index=False)

    info = {
        "seed": args.seed,
        "top_k": k,
        "max_len": model_cfg.max_len,
        "delta_options": [v[2] for v in VARIANTS if v[2] is not None],
        "user_studi_kasus": CASE_USER,
        "stats": splits.stats,
        "metrik": metrics,
        "referensi_5_seed": referensi_eksperimen(args.seed),
        "verifikasi": checks,
    }
    (ASSETS / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False),
                                      encoding="utf-8")

    print("\nverifikasi numpy vs torch:")
    for name, c in checks.items():
        print(f"  {name:13s} epoch={c['best_epoch']:3d}  beda vs fp32={c['beda_peringkat_vs_torch_fp32']}"
              f"  beda vs bf16={c['beda_peringkat_vs_torch_bf16']:3d}"
              f"  peringkat {CASE_USER}={c['peringkat_studi_kasus']}")
    print(f"\nNDCG@{k} (seed {args.seed}, numpy):")
    for name, m in metrics.items():
        print(f"  {name:13s} cold={m['ndcg_cold']:.4f}  warm={m['ndcg_warm']:.4f}  total={m['ndcg_total']:.4f}")
    print(f"\ntersimpan -> {ASSETS}")


if __name__ == "__main__":
    main()
