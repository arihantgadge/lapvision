"""Pixel-level IoU / Dice of a trained model on the held-out test videos.

    python scripts/eval_seg.py --weights runs/seg/yolov8n_seg/weights/best.pt --data-dir data/cholecseg8k_yolo

Ground truth comes from the original CholecSeg8k masks (via manifest.csv), not from the
polygon labels, so polygon simplification cannot flatter the score.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lapvision.cholecseg8k import TOOL_NAMES, read_class_mask, tool_masks  # noqa: E402
from lapvision.metrics import SegScores  # noqa: E402

COLORS = [(50, 140, 255), (255, 160, 80)]  # BGR: grasper orange, hook blue


def predict_masks(model, image, imgsz, conf, device) -> tuple[np.ndarray, dict]:
    h, w = image.shape[:2]
    r = model.predict(image, imgsz=imgsz, conf=conf, retina_masks=True, device=device, verbose=False)[0]
    pred = np.zeros((len(TOOL_NAMES), h, w), dtype=bool)
    if r.masks is not None:
        masks = r.masks.data.cpu().numpy()
        for m, c in zip(masks, r.boxes.cls.cpu().numpy().astype(int)):
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            pred[c] |= m > 0.5
    return pred, r.speed


def overlay(image, pred, gt):
    out = image.copy()
    for c, color in enumerate(COLORS):
        layer = np.zeros_like(out)
        layer[pred[c]] = color
        out = np.where(pred[c][..., None], cv2.addWeighted(out, 0.45, layer, 0.55, 0), out)
    contours, _ = cv2.findContours(gt.any(0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (80, 220, 120), 2)  # ground truth outline in green
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--data-dir", required=True, type=Path, help="output folder of prepare_cholecseg8k.py")
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0")
    ap.add_argument("--examples", type=int, default=6, help="overlay images to save")
    ap.add_argument("--out", type=Path, default=Path("results/segmentation"))
    a = ap.parse_args()

    with open(a.data_dir / "manifest.csv", newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == a.split]
    if not rows:
        raise SystemExit(f"no frames in split '{a.split}'")

    model = YOLO(str(a.weights))
    scores = SegScores(TOOL_NAMES)
    speeds = []
    a.out.mkdir(parents=True, exist_ok=True)
    pick = set(np.linspace(0, len(rows) - 1, a.examples, dtype=int).tolist()) if a.examples else set()

    for i, row in enumerate(rows):
        image = cv2.imread(row["image"])
        gt = tool_masks(read_class_mask(Path(row["mask"])))
        pred, speed = predict_masks(model, image, a.imgsz, a.conf, a.device)
        scores.add(pred, gt)
        if i > 0:  # first call includes warm-up
            speeds.append(speed)
        if i in pick:
            cv2.imwrite(str(a.out / f"{row['name']}.jpg"), overlay(image, pred, gt))

    summary = scores.summary()
    result = {
        "weights": str(a.weights),
        "split": a.split,
        "frames": len(rows),
        "videos": sorted({r["video"] for r in rows}),
        "scores": summary,
        "model_ms_per_frame": {k: float(np.mean([s[k] for s in speeds])) for k in speeds[0]} if speeds else {},
    }
    (a.out / "metrics.json").write_text(json.dumps(result, indent=2))

    print(f"\n{len(rows)} {a.split} frames from videos {', '.join(result['videos'])}\n")
    print("| Class | IoU | Dice | Mean per-frame IoU |")
    print("|---|---|---|---|")
    for name, s in summary.items():
        print(f"| {name} | {s['iou']:.3f} | {s['dice']:.3f} | {s['mean_frame_iou']:.3f} |")
    print(f"\nsaved {a.out / 'metrics.json'} and {len(pick)} overlay images")


if __name__ == "__main__":
    main()
