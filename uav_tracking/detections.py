"""Helpers for reading the per-frame detection CSVs written by scripts/detect.py."""
from __future__ import annotations

import numpy as np
import pandas as pd


def load_detections(csv_path: str, width: int, height: int, n_frames: int):
    """Return a list with one normalized (x1, y1, x2, y2) box per frame, or None.

    When several detections exist for a frame, the most confident one is used.
    """
    df = pd.read_csv(csv_path)
    boxes = [None] * n_frames
    if df.empty:
        return boxes
    best = df.sort_values("Conf", ascending=False).drop_duplicates("Frame")
    scale = np.array([width, height, width, height], dtype=np.float32)
    for row in best.itertuples():
        f = int(row.Frame)
        if 0 <= f < n_frames:
            boxes[f] = np.array([row.X1, row.Y1, row.X2, row.Y2], dtype=np.float32) / scale
    return boxes
