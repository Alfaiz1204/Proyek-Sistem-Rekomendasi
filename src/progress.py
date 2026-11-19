"""Progress bar dengan format seragam untuk seluruh pipeline."""
from __future__ import annotations

import sys
import time
from pathlib import Path

from tqdm import tqdm

BAR = "{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}{postfix}]"


def bar(total, desc: str, unit: str = "it", **kw) -> tqdm:
    return tqdm(total=total, desc=desc, unit=unit, bar_format=BAR,
                file=sys.stdout, dynamic_ncols=True, **kw)


def file_bar(path: Path, desc: str) -> tqdm:
    """Progress diukur dari byte, bukan baris.

    Dipakai untuk JSON Lines yang jumlah barisnya tidak diketahui di muka
    (user-video.json 3,18 GB); menghitung barisnya lebih dulu berarti membaca
    file sebesar itu dua kali.
    """
    return tqdm(total=path.stat().st_size, desc=desc, unit="B", unit_scale=True,
                unit_divisor=1024, bar_format=BAR, file=sys.stdout,
                dynamic_ncols=True)


class StageTimer:
    """Pencatat waktu per tahap, dicetak sebagai ringkasan di akhir."""

    def __init__(self) -> None:
        self.stages: list = []
        self._t0 = time.time()

    def mark(self, name: str) -> None:
        now = time.time()
        self.stages.append((name, now - self._t0))
        self._t0 = now

    def report(self) -> None:
        if not self.stages:
            return
        total = sum(d for _, d in self.stages)
        print("\nWaktu per tahap:")
        for name, dur in self.stages:
            print(f"  {name:36s} {dur / 60:7.2f} menit")
        print(f"  {'TOTAL':36s} {total / 60:7.2f} menit")
