"""Terjemahkan judul video dan nama course dari Mandarin ke Inggris untuk aplikasi.

Model: Helsinki-NLP/opus-mt-zh-en. Hasilnya di-cache per potongan judul.
"""
from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

import argparse
import json
import re
from pathlib import Path

import torch
from transformers import MarianMTModel, MarianTokenizer

from build_content import clean_titles
from config import CONTENT_ITEMS_PATH, COURSE_JSON, INTERIM_DIR, ensure_dirs
from progress import bar

CACHE_PATH = INTERIM_DIR / "terjemahan_zh_en.json"
META_PATH = INTERIM_DIR / "katalog_video.json"
CJK = re.compile(r"[㐀-鿿]")


def load_meta(course_path: Path, keep: set[str]) -> dict:
    """Metadata tiap video, aturannya sama dengan build_content.build_texts()."""
    meta: dict = {}
    with course_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                course = json.loads(line)
            except json.JSONDecodeError:
                continue
            for res in course.get("resource") or []:
                vid = res.get("resource_id")
                if not vid or vid in meta or vid not in keep:
                    continue
                judul = clean_titles(res.get("titles"))
                meta[vid] = {
                    "segmen": [s for s in judul.split(" / ") if s],
                    "chapter": (res.get("chapter") or "").strip(),
                    "course_id": course.get("id", ""),
                    "course": (course.get("name") or "").strip(),
                }
    return meta


@torch.no_grad()
def translate(texts: list[str], model_name: str, revision: str, device: str,
              batch_size: int) -> dict:
    tokenizer = MarianTokenizer.from_pretrained(model_name, revision=revision)
    model = MarianMTModel.from_pretrained(model_name, revision=revision).to(device).eval()

    # urutkan menurut panjang agar padding per batch minimal
    order = sorted(texts, key=len)
    out: dict = {}
    pbar = bar(len(order), "terjemahkan zh->en", unit="teks")
    for i in range(0, len(order), batch_size):
        batch = order[i:i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True,
                        max_length=128).to(device)
        gen = model.generate(**enc, num_beams=4, max_new_tokens=96)
        for src, tgt in zip(batch, tokenizer.batch_decode(gen, skip_special_tokens=True)):
            out[src] = tgt.strip()
        pbar.update(len(batch))
    pbar.close()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Helsinki-NLP/opus-mt-zh-en")
    # refs/pr/12 berisi bobot safetensors; cabang main hanya punya pytorch_model.bin.
    ap.add_argument("--revision", default="refs/pr/12")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    ensure_dirs()
    keep = set(json.loads(CONTENT_ITEMS_PATH.read_text(encoding="utf-8")))
    meta = load_meta(COURSE_JSON, keep)
    print(f"{len(meta):,} dari {len(keep):,} video punya metadata")

    perlu = set()
    for m in meta.values():
        perlu.update(s for s in m["segmen"] if CJK.search(s))
        if CJK.search(m["course"]):
            perlu.add(m["course"])

    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {}
    belum = sorted(perlu - cache.keys())
    print(f"{len(perlu):,} potongan unik berhuruf Mandarin, {len(belum):,} belum diterjemahkan")
    if belum:
        cache.update(translate(belum, args.model, args.revision, args.device, args.batch_size))
        CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=0), encoding="utf-8")

    def en(s: str) -> str:
        return cache.get(s, s)

    katalog = {}
    for vid, m in meta.items():
        katalog[vid] = {
            "judul_zh": " / ".join(m["segmen"]),
            "judul_en": " / ".join(en(s) for s in m["segmen"]),
            "chapter": m["chapter"],
            "course_id": m["course_id"],
            "course_zh": m["course"],
            "course_en": en(m["course"]),
        }
    META_PATH.write_text(json.dumps(katalog, ensure_ascii=False), encoding="utf-8")
    print(f"tersimpan -> {CACHE_PATH}")
    print(f"tersimpan -> {META_PATH}")


if __name__ == "__main__":
    main()
