"""Pixel-level IoU and Dice for segmentation masks.

For each class we add up true positives, false positives and false negatives over every
pixel of every test frame, then compute

    IoU  = TP / (TP + FP + FN)
    Dice = 2 TP / (2 TP + FP + FN)

This dataset-level ("micro") number is the headline result. A per-frame mean is also kept,
counting only frames where the tool is present or predicted, because frames with no tool
and no prediction would otherwise inflate the average with perfect scores.
"""
from __future__ import annotations

import numpy as np


def counts(pred: np.ndarray, gt: np.ndarray) -> tuple[int, int, int]:
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))
    return tp, fp, fn


def iou(tp: int, fp: int, fn: int) -> float:
    d = tp + fp + fn
    return tp / d if d else float("nan")


def dice(tp: int, fp: int, fn: int) -> float:
    d = 2 * tp + fp + fn
    return 2 * tp / d if d else float("nan")


class SegScores:
    """Accumulates scores over frames for several classes plus an 'any tool' class."""

    def __init__(self, class_names: list[str]):
        self.names = list(class_names) + ["any tool"]
        self.total = {n: [0, 0, 0] for n in self.names}
        self.per_frame = {n: [] for n in self.names}

    def add(self, pred: np.ndarray, gt: np.ndarray) -> None:
        """pred, gt: boolean arrays (num_classes, H, W)."""
        layers = list(zip(pred, gt)) + [(pred.any(0), gt.any(0))]
        for name, (p, g) in zip(self.names, layers):
            tp, fp, fn = counts(p, g)
            t = self.total[name]
            t[0] += tp; t[1] += fp; t[2] += fn
            if tp + fp + fn:
                self.per_frame[name].append(iou(tp, fp, fn))

    def summary(self) -> dict:
        out = {}
        for n in self.names:
            tp, fp, fn = self.total[n]
            pf = self.per_frame[n]
            out[n] = {
                "iou": iou(tp, fp, fn),
                "dice": dice(tp, fp, fn),
                "mean_frame_iou": float(np.mean(pf)) if pf else float("nan"),
                "frames_scored": len(pf),
            }
        return out
