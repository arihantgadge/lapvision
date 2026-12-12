"""Step 6: how fast is each per-frame step on this machine?

    python scripts/benchmark.py --data-dir data/cholecseg8k_yolo --weights runs/seg/best_epoch33.pt

Times segmentation, depth and measurement separately on test frames, after a warm-up, with the
GPU synchronised so that queued work is counted. Phase recognition is left out: it runs once per
clip through a remote API, not once per frame.
"""
import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_frames import predict_tools  # noqa: E402
from lapvision.cholecseg8k import TOOL_NAMES  # noqa: E402
from lapvision.depth import DepthEstimator, scope_mask  # noqa: E402
from lapvision.measure import mm_per_pixel, tool_geometry  # noqa: E402


def timed(fn):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return out, (time.perf_counter() - t) * 1000


def stats(ms):
    ms = np.asarray(ms)
    return {"median_ms": round(float(np.median(ms)), 1), "p90_ms": round(float(np.percentile(ms, 90)), 1),
            "mean_ms": round(float(ms.mean()), 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("results/benchmark.json"))
    a = ap.parse_args()

    from ultralytics import YOLO
    rows = [r for r in csv.DictReader(open(a.data_dir / "manifest.csv", encoding="utf-8")) if r["split"] == "test"]
    rows = [rows[i] for i in np.linspace(0, len(rows) - 1, a.frames + a.warmup, dtype=int)]
    images = [cv2.imread(r["image"]) for r in rows]

    seg = YOLO(str(a.weights))
    depth = DepthEstimator()
    times = {"segmentation": [], "depth": [], "measurement": [], "total": []}

    for i, image in enumerate(images):
        tools, t_seg = timed(lambda: predict_tools(seg, image))
        _, t_depth = timed(lambda: depth(image))

        def measure():
            scope = scope_mask(image)
            geoms = [tool_geometry(tools[c], scope) for c in range(len(TOOL_NAMES))]
            return [mm_per_pixel(g) for g in geoms if g is not None]

        _, t_meas = timed(measure)
        if i >= a.warmup:
            for k, v in zip(times, (t_seg, t_depth, t_meas, t_seg + t_depth + t_meas)):
                times[k].append(v)

    result = {k: stats(v) for k, v in times.items()}
    result["fps_from_median_total"] = round(1000 / result["total"]["median_ms"], 1)
    result["frames"] = a.frames
    result["frame_size"] = f"{images[0].shape[1]}x{images[0].shape[0]}"
    result["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
