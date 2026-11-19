"""Uji cepat seluruh rantai kode dengan data sintetis.

Tidak menyentuh data asli: semua berkas ditulis ke direktori sementara dan path
di modul `data` di-patch. Selain memastikan tidak ada error, uji ini mengunci
dua perilaku yang gampang rusak tanpa terlihat di metrik:

  1. embedding item cold tidak boleh bergeser sedikit pun selama training,
  2. norm koreksi delta tidak boleh melewati delta_max setelah diproyeksikan.

Jalankan: python smoke_test.py
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import data as data_mod
from baselines import content_knn_ranks
from config import DataConfig, ModelConfig
from metrics import summarize
from models import SASRec
from prepare_sequences import parse_line
from train import fit, run_single

N_USERS, N_ITEMS, N_COLD, DIM = 400, 300, 40, 32


def check_parse_line() -> None:
    """Penyaringan durasi dan dedup berurutan di prepare_sequences."""
    def seg(start, end, ts):
        return {"start_point": start, "end_point": end, "speed": 1.0,
                "local_start_time": ts}

    line = json.dumps({"user_id": "U_1", "seq": [
        # 90 detik dalam dua segmen, timestamp paling awal yang dipakai.
        {"video_id": "V_a", "segment": [seg(0, 60, 2000), seg(60, 90, 1000)]},
        # 5 detik, harus terbuang pada ambang 60.
        {"video_id": "V_b", "segment": [seg(0, 5, 1100)]},
        # Sama dengan V_a dan berurutan setelahnya, harus kena dedup.
        {"video_id": "V_a", "segment": [seg(0, 120, 1200)]},
        {"video_id": "V_c", "segment": [seg(0, 300, 1300)]},
    ]})

    # Dengan ambang 60: V_b terbuang, dua V_a jadi berurutan lalu kena dedup.
    user, events = parse_line(line, allowed=None, min_watch=60.0)
    assert user == "U_1"
    assert events == [("V_a", 1000), ("V_c", 1300)], events

    # Tanpa ambang: V_b terselip di antara dua V_a, jadi keduanya tidak
    # berurutan dan dedup tidak menggabungkannya.
    _, semua = parse_line(line, allowed=None, min_watch=0.0)
    assert [v for v, _ in semua] == ["V_a", "V_b", "V_a", "V_c"], semua

    # `allowed` menyaring lebih dulu, sebelum ambang durasi.
    assert parse_line(line, allowed={"V_b"}, min_watch=60.0) is None
    print("parse_line: filter durasi, dedup berurutan, dan allowed bekerja")


def make_synthetic(tmp: Path, seed: int = 0):
    """Dataset kecil yang dijamin punya item cold setelah split temporal."""
    rng = np.random.default_rng(seed)
    warm_items = [f"V_{i}" for i in range(N_ITEMS - N_COLD)]
    cold_items = [f"V_{i}" for i in range(N_ITEMS - N_COLD, N_ITEMS)]

    rows = []
    for u in range(N_USERS):
        n = int(rng.integers(8, 25))
        # Riwayat awal: hanya item warm, timestamp 1000..1900.
        ts = np.sort(rng.integers(1000, 1900, size=n))
        items = rng.choice(warm_items, size=n, replace=True)
        for item, t in zip(items, ts):
            rows.append((f"U_{u}", item, int(t)))
        # Awal periode test: masih item warm, 1900..1950.
        for t in sorted(rng.integers(1900, 1950, size=2)):
            rows.append((f"U_{u}", str(rng.choice(warm_items)), int(t)))
        # Interaksi terakhir di 1990..2000, jauh di atas kuantil 90%, supaya
        # item cold dijamin hanya muncul di periode test.
        pool = cold_items if rng.random() < 0.5 else warm_items
        rows.append((f"U_{u}", str(rng.choice(pool)), int(rng.integers(1990, 2000))))

    df = pd.DataFrame(rows, columns=["user_id", "item_id", "ts"])

    all_items = warm_items + cold_items
    content = rng.normal(size=(len(all_items), DIM)).astype(np.float32)
    content /= np.linalg.norm(content, axis=1, keepdims=True)

    inter_path = tmp / "interactions.parquet"
    content_path = tmp / "content_emb.npy"
    items_path = tmp / "content_items.json"
    df.to_parquet(inter_path, index=False)
    np.save(content_path, content)
    items_path.write_text(json.dumps(all_items), encoding="utf-8")
    return inter_path, content_path, items_path


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    check_parse_line()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        inter, cont, items = make_synthetic(tmp)

        # Path di-patch di modul `data`, bukan di `config`, karena nama-nama itu
        # sudah terikat saat import.
        data_mod.INTERACTIONS_PATH = inter
        data_mod.CONTENT_PATH = cont
        data_mod.CONTENT_ITEMS_PATH = items

        cfg_data = DataConfig(n_users=N_USERS, min_seq_len=3, k_core=3,
                              test_quantile=0.90, val_user_frac=0.10, seed=0)
        splits = data_mod.build_splits(cfg_data, max_len=32)

        print("\nstatistik split")
        for k, v in splits.stats.items():
            print(f"  {k:22s} {v}")

        assert splits.stats["n_items_cold"] > 0, "tidak ada item cold terbentuk"
        assert splits.test_is_cold.any(), "tidak ada ground truth cold"
        assert not splits.test_is_cold.all(), "semua ground truth cold"
        assert splits.content.shape[0] == splits.n_items
        assert np.allclose(splits.content[0], 0.0), "baris PAD harus nol"

        cfg_model = ModelConfig(hidden_dim=DIM, num_blocks=2, num_heads=1,
                                dropout=0.1, max_len=32, batch_size=64,
                                eval_batch_size=64, lr=1e-3, max_epochs=3,
                                patience=2, max_delta_norm=0.5,
                                amp=(device == "cuda"))

        knn_ranks = content_knn_ranks(splits, cfg_model.max_len, device=device)
        knn = summarize(knn_ranks, splits.test_is_cold, 10)
        print(f"\ncontent_knn  cold NDCG@10={knn['ndcg@10_cold']:.4f}  "
              f"total={knn['ndcg@10_total']:.4f}")

        for mode in ("random", "content_init", "delta"):
            res, _ = run_single(mode, 42, splits, cfg_model, device, 10)
            print(f"{mode:13s} cold HR@10={res['hr@10_cold']:.4f}  "
                  f"warm HR@10={res['hr@10_warm']:.4f}  "
                  f"total NDCG@10={res['ndcg@10_total']:.4f}")
            assert not np.isnan(res["ndcg@10_total"]), f"{mode}: metrik NaN"
            if mode == "random":
                assert res["hr@10_cold"] == 0.0, \
                    "SASRec biasa seharusnya mustahil mengenai item cold"
            if mode == "delta":
                assert res["delta_norm_max_cold"] == 0.0, \
                    ("koreksi item cold tidak nol, berarti item cold ikut "
                     "menerima gradien sebagai negative sample")
                print(f"              delta warm: norm rata2="
                      f"{res['delta_norm_mean_warm']:.4f} "
                      f"mentok batas={res['delta_at_cap_pct_warm']:.1f}%, "
                      f"norm maks item cold={res['delta_norm_max_cold']:.1e}")

        # Pada mode content_init, item cold juga tidak boleh bergeser: paper
        # menyisipkan embedding kontennya ke model yang sudah selesai dilatih.
        model, *_ = fit("content_init", 42, splits, cfg_model, device, 10)
        learned = model.item_emb.weight().detach().cpu().numpy()
        cold = splits.cold_mask
        assert np.allclose(learned[cold], splits.content[cold], atol=1e-6), \
            "embedding item cold bergeser di mode content_init"
        assert not np.allclose(learned[~cold][1:], splits.content[~cold][1:], atol=1e-6), \
            "embedding item warm tidak bergeser sama sekali, training tidak jalan"
        print("\nitem cold tetap di embedding kontennya, item warm bergeser")

        # Item cold harus -inf untuk SASRec biasa dan berhingga untuk mode delta.
        cold_idx = torch.from_numpy(np.where(splits.cold_mask)[0]).to(device)
        forbid = torch.from_numpy(splits.cold_mask).to(device)
        probe = torch.from_numpy(
            np.stack([data_mod.left_pad(s, cfg_model.max_len)
                      for s in splits.test_inputs[:8]])).to(device)
        for mode, forbidden in (("random", True), ("delta", False)):
            m = SASRec(splits.n_items, cfg_model,
                       None if mode == "random" else splits.content, mode).to(device).eval()
            with torch.no_grad():
                hidden = m.encode(probe)[:, -1, :].float()
                logits = m.full_logits(hidden, forbid if forbidden else None)
                cold_scores = logits[:, cold_idx]
            if forbidden:
                assert torch.isinf(cold_scores).all(), \
                    "item cold seharusnya mustahil dipilih SASRec biasa"
            else:
                assert torch.isfinite(cold_scores).all(), \
                    "item cold seharusnya punya skor berhingga di mode delta"
        print("item cold: -inf untuk random, berhingga untuk delta")

        # Proyeksi norm. Uji versi lama memeriksa nilai yang sudah di-clamp
        # terhadap batas clamp-nya sendiri, jadi mustahil gagal. Di sini
        # normnya dipaksa lewat batas dulu, dan itu ikut diperiksa.
        model = SASRec(splits.n_items, cfg_model, splits.content, "delta")
        with torch.no_grad():
            model.item_emb.delta.normal_(0, 10.0)
        before = model.item_emb.delta_norms()[1:].max().item()
        assert before > cfg_model.max_delta_norm, "uji proyeksi tidak menguji apa pun"
        model.item_emb.project()
        after = model.item_emb.delta_norms()[1:].max().item()
        assert after <= cfg_model.max_delta_norm + 1e-5, "proyeksi norm tidak bekerja"
        assert torch.allclose(model.item_emb.weight()[0], torch.zeros(DIM)), \
            "baris PAD harus tetap nol"
        print(f"proyeksi norm: {before:.2f} -> {after:.4f} "
              f"(batas {cfg_model.max_delta_norm})")

    print("\nSEMUA UJI LULUS")


if __name__ == "__main__":
    main()
