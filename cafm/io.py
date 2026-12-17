"""Read Asylum Research .ibw c-AFM files (challenge 1.24, UC Merced)."""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field

import numpy as np
from igor2 import binarywave

CHANNELS = ["HeightTrace", "HeightRetrace", "DeflectionTrace", "DeflectionRetrace",
            "ZSensorTrace", "ZSensorRetrace", "CurrentTrace", "CurrentRetrace"]


def parse_note(note: bytes) -> dict:
    txt = note.decode("latin-1")
    out = {}
    for line in re.split(r"[\r\n]+", txt):
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def _f(d, k, default=np.nan):
    try:
        return float(d[k])
    except (KeyError, ValueError):
        return default


@dataclass
class Scan:
    path: str
    number: int
    bias: float            # SurfaceVoltage, V
    scan_size: float       # m
    x_offset: float        # m
    y_offset: float        # m
    scan_down: int         # 1 = slow axis top->bottom
    seconds: float         # Igor timestamp (s), end of scan
    scan_rate: float       # Hz (lines per second)
    data: dict = field(repr=False)   # channel name -> 2D array, rows = slow scan lines, image orientation
    note: dict = field(repr=False, default_factory=dict)

    @property
    def px_nm(self):
        return self.scan_size * 1e9 / self.data["CurrentTrace"].shape[1]


def load_scan(path: str) -> Scan:
    w = binarywave.load(path)["wave"]
    arr = np.asarray(w["wData"], dtype=np.float64)          # (x, y, ch)
    labels = [l.decode() if isinstance(l, bytes) else l for l in w["labels"][2]][1:]
    note = parse_note(w["note"])
    data = {}
    for i, name in enumerate(labels[: arr.shape[2]]):
        # transpose -> rows = slow scan (y); flip so row 0 is the top of the image
        data[name] = arr[:, :, i].T[::-1].copy()
    num = int(re.search(r"(\d+)\.ibw$", os.path.basename(path)).group(1))
    return Scan(path=path, number=num, bias=_f(note, "SurfaceVoltage"),
                scan_size=_f(note, "ScanSize"), x_offset=_f(note, "XOffset"),
                y_offset=_f(note, "YOffset"), scan_down=int(_f(note, "ScanDown", 0)),
                seconds=_f(note, "Seconds"), scan_rate=_f(note, "ScanRate"),
                data=data, note=note)


def load_dataset(folder: str) -> list[Scan]:
    files = sorted(glob.glob(os.path.join(folder, "*.ibw")))
    return [load_scan(f) for f in files]
