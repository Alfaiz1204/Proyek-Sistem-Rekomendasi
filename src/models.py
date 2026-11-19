"""SASRec dengan tiga cara membangun embedding item.

    random        embedding acak, dilatih penuh. Tidak punya representasi apa pun
                  untuk item yang belum muncul di data latih.
    content_init  embedding diisi dari embedding konten, lalu dilatih penuh.
    delta         usulan Pembek et al. (RecSys '25): konten dibekukan, yang
                  dilatih hanya koreksi d_i dengan norm dibatasi delta_max.

Pada mode delta, e_i = c_i + d_i dengan ||c_i|| = 1 dan ||d_i|| <= delta_max,
sehingga cos(c_i, e_i) >= sqrt(1 - delta_max^2). Jadi representasi item boleh
bergeser mengikuti data interaksi, tapi tidak lepas dari struktur semantiknya.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RandomItemEmbedding(nn.Module):
    """Embedding acak. Skala inisialisasinya dibuat setara embedding konten
    (norm sekitar 1) supaya perbandingan antar mode tidak timpang."""

    def __init__(self, n_items: int, dim: int):
        super().__init__()
        self.emb = nn.Embedding(n_items, dim, padding_idx=0)
        nn.init.normal_(self.emb.weight, mean=0.0, std=1.0 / math.sqrt(dim))
        with torch.no_grad():
            self.emb.weight[0].zero_()

    def weight(self) -> torch.Tensor:
        return self.emb.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.emb(idx)


class ContentInitEmbedding(nn.Module):
    """Diisi dari konten lalu dilatih penuh, tanpa batasan apa pun."""

    def __init__(self, content: torch.Tensor):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(content.clone(), freeze=False,
                                                padding_idx=0)

    def weight(self) -> torch.Tensor:
        return self.emb.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.emb(idx)


class DeltaItemEmbedding(nn.Module):
    """Konten beku ditambah koreksi terlatih yang norm-nya dibatasi delta_max."""

    def __init__(self, content: torch.Tensor, max_delta_norm: float):
        super().__init__()
        # Konten disimpan sebagai buffer, bukan Parameter, jadi tidak pernah
        # ikut dilatih.
        self.register_buffer("content", F.normalize(content.clone(), dim=-1))
        self.delta = nn.Parameter(torch.zeros_like(content))
        self.max_delta_norm = float(max_delta_norm)

        pad = torch.ones(content.shape[0], 1)
        pad[0] = 0.0
        self.register_buffer("pad_mask", pad)

    def weight(self) -> torch.Tensor:
        return (self.content + self.delta) * self.pad_mask

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return F.embedding(idx, self.weight())

    @torch.no_grad()
    def project(self) -> None:
        """Potong norm tiap koreksi ke delta_max. Dipanggil setelah opt.step().

        Paper (Bagian 3.3) memang menyebut clipping, bukan rescale yang ikut
        terdiferensiasi di dalam weight(). Bedanya nyata: kalau rescale-nya masuk
        graph, gradien terhadap d_i jadi murni tangensial begitu normnya lewat
        batas, sehingga ||d_i|| hanya bisa tumbuh dan item yang sekali mentok
        terkunci di batas sampai training selesai.
        """
        self.delta.renorm_(2, 0, self.max_delta_norm)
        self.delta[0].zero_()

    @torch.no_grad()
    def delta_norms(self) -> torch.Tensor:
        """Norm koreksi apa adanya, tanpa clamp, supaya bisa dipakai memeriksa
        apakah proyeksinya benar-benar bekerja."""
        return self.delta.norm(dim=-1)


class PointWiseFFN(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop2(self.fc2(self.drop1(F.relu(self.fc1(x)))))


class SASRec(nn.Module):
    def __init__(self, n_items: int, cfg, content: np.ndarray | None = None,
                 mode: str = "random"):
        super().__init__()
        self.mode = mode
        self.n_items = n_items
        self.dim = cfg.hidden_dim
        self.max_len = cfg.max_len

        if mode == "random":
            self.item_emb = RandomItemEmbedding(n_items, self.dim)
        else:
            if content is None:
                raise ValueError(f"mode '{mode}' membutuhkan matriks konten")
            content_t = torch.from_numpy(np.ascontiguousarray(content)).float()
            if content_t.shape[1] != self.dim:
                raise ValueError(
                    f"dimensi konten {content_t.shape[1]} != hidden_dim {self.dim}")
            if mode == "content_init":
                self.item_emb = ContentInitEmbedding(content_t)
            elif mode == "delta":
                self.item_emb = DeltaItemEmbedding(content_t, cfg.max_delta_norm)
            else:
                raise ValueError(f"mode tidak dikenal: {mode}")

        self.pos_emb = nn.Embedding(cfg.max_len, self.dim)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        self.emb_dropout = nn.Dropout(cfg.dropout)

        self.attn_norms = nn.ModuleList()
        self.attns = nn.ModuleList()
        self.ffn_norms = nn.ModuleList()
        self.ffns = nn.ModuleList()
        for _ in range(cfg.num_blocks):
            self.attn_norms.append(nn.LayerNorm(self.dim, eps=1e-8))
            self.attns.append(nn.MultiheadAttention(self.dim, cfg.num_heads,
                                                    dropout=cfg.dropout,
                                                    batch_first=True))
            self.ffn_norms.append(nn.LayerNorm(self.dim, eps=1e-8))
            self.ffns.append(PointWiseFFN(self.dim, cfg.dropout))
        self.last_norm = nn.LayerNorm(self.dim, eps=1e-8)

    def encode(self, seq: torch.Tensor) -> torch.Tensor:
        """seq: [B, L] indeks item (0 = PAD) -> hidden state [B, L, D]."""
        B, L = seq.shape
        x = self.item_emb(seq) * math.sqrt(self.dim)
        positions = torch.arange(L, device=seq.device).unsqueeze(0).expand(B, L)
        x = self.emb_dropout(x + self.pos_emb(positions))

        # Posisi padding dinolkan setelah tiap blok. Cara ini mengikuti
        # implementasi SASRec asli dan menghindari NaN yang muncul kalau
        # key_padding_mask membuat satu baris ter-mask seluruhnya.
        pad = (seq == 0).unsqueeze(-1)
        x = x.masked_fill(pad, 0.0)

        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=seq.device),
                            diagonal=1)
        for attn_norm, attn, ffn_norm, ffn in zip(
                self.attn_norms, self.attns, self.ffn_norms, self.ffns):
            q = attn_norm(x)
            out, _ = attn(q, x, x, attn_mask=causal, need_weights=False)
            x = q + out
            x = x + ffn(ffn_norm(x))
            x = x.masked_fill(pad, 0.0)

        return self.last_norm(x)

    def item_weight(self) -> torch.Tensor:
        return self.item_emb.weight()

    def full_logits(self, hidden: torch.Tensor,
                    forbid: torch.Tensor | None = None) -> torch.Tensor:
        """Skor terhadap seluruh katalog.

        PAD selalu dibuat mustahil terpilih. `forbid` (mask bool [n_items])
        memberi perlakuan sama pada item lain, dipakai untuk mengeluarkan item
        cold dari kandidat maupun dari penyebut softmax saat training.
        """
        logits = hidden @ self.item_weight().t()
        logits[..., 0] = -torch.inf
        if forbid is not None:
            logits = logits.masked_fill(forbid, -torch.inf)
        return logits

    def loss(self, seq: torch.Tensor, target: torch.Tensor,
             forbid: torch.Tensor | None = None) -> torch.Tensor:
        """Full cross-entropy atas katalog (paper 4.1.3).

        Logits hanya dihitung di posisi non-padding; itu memangkas pemakaian
        VRAM kira-kira setengah dan mempercepat satu langkah training.
        """
        hidden = self.encode(seq)
        valid = target != 0
        logits = self.full_logits(hidden[valid], forbid)
        return F.cross_entropy(logits, target[valid])
