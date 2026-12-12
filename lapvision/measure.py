"""Steps 3 and 4: pixel-to-millimetre scale from the instrument shaft, and the tip proximity check.

Scale. Laparoscopic graspers and hooks used in cholecystectomy usually have a 5 mm shaft. If
the shaft is W pixels wide in the image, one pixel is about 5 / W mm *at the depth of the
shaft*. The width is measured across the shaft, perpendicular to its main axis, at many
points along it, and the median is used so the jaws and the image edge do not distort it.

Proximity. The tip is the end of the instrument farthest from where it enters the frame.
The distance from the tip to the nearest pixel of a marked structure is converted to mm with
the scale above, and an alert is raised below a threshold.

These are estimates: the scale is only right for objects at the same depth as the shaft.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class ToolGeometry:
    width_px: float          # median shaft width
    length_px: float         # visible length along the main axis
    tip: tuple[int, int]     # (x, y)
    entry: tuple[int, int]   # (x, y), where it comes into view
    axis: np.ndarray         # unit vector from entry to tip


def largest_component(mask: np.ndarray) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask, dtype=bool)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == k


def tool_geometry(mask: np.ndarray, scope: np.ndarray | None = None, min_area: int = 1500,
                  bins: int = 30) -> ToolGeometry | None:
    """`scope` is the round field of view; instruments enter through its edge, not the image edge."""
    comp = largest_component(mask)
    if comp.sum() < min_area:
        return None
    h, w = comp.shape
    ys, xs = np.nonzero(comp)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    c = pts.mean(0)
    evals, evecs = np.linalg.eigh(np.cov((pts - c).T))
    u = evecs[:, np.argmax(evals)]
    p = np.array([-u[1], u[0]])
    t, s = (pts - c) @ u, (pts - c) @ p

    # distance of every tool pixel to the edge of the view (scope circle, or the image border)
    if scope is not None:
        edge_dist = cv2.distanceTransform(scope.astype(np.uint8), cv2.DIST_L2, 3)[ys, xs]
    else:
        edge_dist = np.minimum.reduce([pts[:, 0], pts[:, 1], w - 1 - pts[:, 0], h - 1 - pts[:, 1]])

    # the end nearer the edge of the view is where the instrument enters
    def border_dist(sel):
        return np.min(edge_dist[sel])
    lo_end, hi_end = t <= np.quantile(t, 0.02), t >= np.quantile(t, 0.98)
    if border_dist(hi_end) < border_dist(lo_end):  # make t increase from entry to tip
        t, u = -t, -u

    t0, t1 = np.quantile(t, [0.03, 0.97])
    edges = np.linspace(t0, t1, bins + 1)
    near_edge = edge_dist <= 3
    centers, widths, touches = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (t >= a) & (t < b)
        if sel.sum() > 5:
            centers.append((a + b) / 2)
            widths.append(s[sel].max() - s[sel].min() + 1)
            touches.append(near_edge[sel].any())
    centers, widths, touches = np.array(centers), np.array(widths), np.array(touches)
    # shaft = skip the first 10% (cut by the image edge) and the last 20% (the jaws)
    shaft = (centers > t0 + 0.10 * (t1 - t0)) & (centers < t0 + 0.80 * (t1 - t0))
    if shaft.sum() < 4:
        return None
    if touches[shaft].mean() > 0.3:  # shaft runs along the image edge, so its full width is not visible
        return None
    med = float(np.median(widths[shaft]))
    if (t1 - t0) / med < 3:  # not elongated enough to be a visible shaft (e.g. only the jaws)
        return None
    # The shaft looks wider where it is nearer the camera. Fit width along the shaft and read it
    # off where the jaws start, which is at about the same depth as the tissue at the tip.
    slope, icpt = np.polyfit(centers[shaft], widths[shaft], 1)
    width = float(np.clip(slope * centers[shaft].max() + icpt, 0.5 * med, 1.5 * med))

    tip = pts[np.argmax(t)].astype(int)
    entry = pts[np.argmin(t)].astype(int)
    return ToolGeometry(width, float(t1 - t0), (int(tip[0]), int(tip[1])), (int(entry[0]), int(entry[1])), u)


def mm_per_pixel(geom: ToolGeometry, shaft_mm: float = 5.0) -> float:
    return shaft_mm / geom.width_px


def tip_to_structure(tip: tuple[int, int], structure: np.ndarray) -> tuple[float, tuple[int, int]] | None:
    """Pixel distance from the tip to the nearest structure pixel, and that pixel."""
    if not structure.any():
        return None
    ys, xs = np.nonzero(structure)
    d2 = (xs - tip[0]) ** 2 + (ys - tip[1]) ** 2
    k = int(np.argmin(d2))
    return float(np.sqrt(d2[k])), (int(xs[k]), int(ys[k]))
