"""Forward pass SASRec dan perhitungan skor rekomendasi, dalam numpy.

Bobotnya diekspor dari model torch oleh src/export_app.py. Kode ini meniru
src/models.py baris demi baris, termasuk kebiasaan SASRec asli yang menolkan
posisi padding setelah tiap blok alih-alih memakai key_padding_mask. Karena
itu panjang input harus tetap max_len dengan padding di kiri, sama seperti
saat training: token padding ikut di-attend lewat bias key/value-nya.

Kesamaan hasilnya dengan torch diperiksa saat ekspor untuk seluruh user test.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

BLOCK_KEYS = ("attn_norm_w", "attn_norm_b", "in_w", "in_b", "out_w", "out_b",
              "ffn_norm_w", "ffn_norm_b", "fc1_w", "fc1_b", "fc2_w", "fc2_b")


def left_pad(seq, max_len: int) -> np.ndarray:
    seq = np.asarray(seq, dtype=np.int64)[-max_len:]
    out = np.zeros(max_len, dtype=np.int64)
    out[max_len - len(seq):] = seq
    return out


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


class SASRecNumpy:
    """Satu varian SASRec yang sudah dilatih: random, content init, atau delta.

    Ketiganya hanya berbeda di matriks embedding item; arsitektur transformer-nya
    sama. Untuk mode delta, matriks yang disimpan sudah berupa e_i = c_i + d_i.
    """

    def __init__(self, path: Path):
        z = np.load(path)
        self.item_emb = z["item_emb"]
        self.pos_emb = z["pos_emb"]
        self.num_heads = int(z["num_heads"])
        self.blocks = [{k: z[f"b{i}_{k}"] for k in BLOCK_KEYS}
                       for i in range(int(z["num_blocks"]))]
        self.last_w, self.last_b = z["last_norm_w"], z["last_norm_b"]
        self.max_len, self.dim = self.pos_emb.shape
        self.causal = np.triu(np.ones((self.max_len, self.max_len), dtype=bool), k=1)

    def _attention(self, q: np.ndarray, kv: np.ndarray, blk: dict) -> np.ndarray:
        D, H = self.dim, self.num_heads
        hd = D // H
        w, b = blk["in_w"], blk["in_b"]
        Q = q @ w[:D].T + b[:D]
        K = kv @ w[D:2 * D].T + b[D:2 * D]
        V = kv @ w[2 * D:].T + b[2 * D:]
        L = q.shape[0]
        Q, K, V = (m.reshape(L, H, hd).transpose(1, 0, 2) for m in (Q, K, V))
        att = Q @ K.transpose(0, 2, 1) / np.sqrt(hd)
        att = np.where(self.causal, -np.inf, att)
        out = (_softmax(att) @ V).transpose(1, 0, 2).reshape(L, D)
        return out @ blk["out_w"].T + blk["out_b"]

    def user_state(self, seq) -> np.ndarray:
        """h_u: hidden state di posisi terakhir, setelah item terbaru."""
        s = left_pad(seq, self.max_len)
        pad = (s == 0)[:, None]
        x = self.item_emb[s] * np.sqrt(self.dim) + self.pos_emb
        x = np.where(pad, 0.0, x)
        for blk in self.blocks:
            q = _layer_norm(x, blk["attn_norm_w"], blk["attn_norm_b"])
            x = q + self._attention(q, x, blk)
            h = _layer_norm(x, blk["ffn_norm_w"], blk["ffn_norm_b"])
            h = np.maximum(h @ blk["fc1_w"].T + blk["fc1_b"], 0.0)
            x = x + (h @ blk["fc2_w"].T + blk["fc2_b"])
            x = np.where(pad, 0.0, x)
        return _layer_norm(x, self.last_w, self.last_b)[-1]

    def scores(self, seq, forbid: np.ndarray | None = None) -> np.ndarray:
        """Skor h_u · e_i untuk seluruh katalog. Item di `forbid` dibuat -inf."""
        logits = self.item_emb @ self.user_state(seq)
        logits[0] = -np.inf
        if forbid is not None:
            logits[forbid] = -np.inf
        return logits


def knn_scores(content: np.ndarray, seq, max_len: int) -> np.ndarray:
    """Content-based KNN: cosine antara rata-rata konten riwayat dan tiap item.

    `content` sudah dinormalisasi per baris, baris 0 (PAD) bernilai nol.
    """
    s = np.asarray(seq, dtype=np.int64)[-max_len:]
    s = s[s > 0]
    user = content[s].mean(0)
    user = user / max(np.linalg.norm(user), 1e-12)
    out = content @ user
    out[0] = -np.inf
    return out


def exclude_seen(logits: np.ndarray, seq, max_len: int) -> np.ndarray:
    """Video yang sudah ditonton tidak boleh direkomendasikan lagi.

    Sama dengan protokol evaluasi proyek: hanya max_len item terakhir yang
    dikeluarkan, karena hanya itu yang dilihat model.
    """
    out = logits.copy()
    out[np.asarray(seq, dtype=np.int64)[-max_len:]] = -np.inf
    out[0] = -np.inf
    return out


def rank_of(logits: np.ndarray, target: int) -> int:
    """Peringkat (mulai dari 1) item target: jumlah item berskor lebih tinggi, plus satu."""
    return int((logits > logits[target]).sum()) + 1


def top_k(logits: np.ndarray, k: int) -> np.ndarray:
    idx = np.argpartition(-logits, k)[:k]
    return idx[np.argsort(-logits[idx], kind="stable")]


def hr_ndcg(rank: int, k: int) -> tuple[int, float]:
    if rank <= k:
        return 1, float(1.0 / np.log2(rank + 1))
    return 0, 0.0
