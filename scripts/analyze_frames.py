"""Steps 2 to 4 on held-out frames: depth map, mm scale from the instrument, proximity alert.

    python scripts/analyze_frames.py --data-dir data/cholecseg8k_yolo --weights runs/seg/yolov8n_seg/weights/best.pt

Without --weights the true instrument masks from CholecSeg8k are used instead of model
predictions (useful to test steps 2 to 4 on their own).

The "marked structure" stands in for a structure a surgeon would mark (by default the hepatic
vein or cystic duct). Its mask comes from the CholecSeg8k labels.

Two checks are reported because the dataset has no millimetre ground truth:
  depth check  - in how many frames the instrument is estimated nearer than the tissue around it
  scale check  - when grasper and hook are both visible (both 5 mm shafts) with their tips at a
                 similar estimated depth, how closely their two scale estimates agree
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lapvision.cholecseg8k import CLASS_VALUES, TOOL_NAMES, read_class_mask, tool_masks  # noqa: E402
from lapvision.depth import DepthEstimator, colorize, scope_mask  # noqa: E402
from lapvision.measure import mm_per_pixel, tip_to_structure, tool_geometry  # noqa: E402

VALUE_OF = {name: v for v, name in CLASS_VALUES.items()}
ORANGE, PURPLE, RED, GREEN, WHITE = (50, 140, 255), (200, 90, 170), (60, 60, 235), (120, 200, 80), (255, 255, 255)


def text(img, s, org, scale=0.6, color=WHITE, bg=(20, 20, 20)):
    (tw, th), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x, y = org
    cv2.rectangle(img, (x - 4, y - th - 6), (x + tw + 4, y + 6), bg, -1)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def tint(img, mask, color, alpha=0.45):
    out = img.copy()
    out[mask] = (out[mask] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--weights", type=Path, help="segmentation model; omit to use true instrument masks")
    ap.add_argument("--split", default="test")
    ap.add_argument("--structures", default="hepatic vein,cystic duct", help="vital structures to guard; first one present is used")
    ap.add_argument("--shaft-mm", type=float, default=5.0)
    ap.add_argument("--alert-mm", type=float, default=5.0)
    ap.add_argument("--frames", type=int, default=150, help="frames to analyse (evenly spaced)")
    ap.add_argument("--examples", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("results/analysis"))
    a = ap.parse_args()

    rows = [r for r in csv.DictReader(open(a.data_dir / "manifest.csv", encoding="utf-8")) if r["split"] == a.split]
    rows = [rows[i] for i in np.linspace(0, len(rows) - 1, min(a.frames, len(rows)), dtype=int)]
    structures = [VALUE_OF[s.strip()] for s in a.structures.split(",")]

    seg = None
    if a.weights:
        from ultralytics import YOLO
        seg = YOLO(str(a.weights))
    depth_model = DepthEstimator()

    a.out.mkdir(parents=True, exist_ok=True)
    records, timings = [], {"segmentation": [], "depth": [], "measure": []}
    depth_nearer, depth_scored, scale_pairs = 0, 0, []
    has_struct = [any((read_class_mask(Path(r["mask"])) == v).sum() > 200 for v in structures) for r in rows]
    with_s = [i for i, h in enumerate(has_struct) if h]
    without = [i for i, h in enumerate(has_struct) if not h]
    half = min(len(with_s), a.examples // 2)
    pick = lambda idx, k: [idx[j] for j in np.linspace(0, len(idx) - 1, k, dtype=int)] if k and idx else []
    example_ids = set(pick(with_s, half) + pick(without, a.examples - half))

    for i, row in enumerate(rows):
        image = cv2.imread(row["image"])
        cm = read_class_mask(Path(row["mask"]))

        t0 = time.perf_counter()
        if seg is not None:
            tools = predict_tools(seg, image)
        else:
            tools = tool_masks(cm)
        t1 = time.perf_counter()
        depth = depth_model(image)
        t2 = time.perf_counter()

        scope = scope_mask(image)
        geoms = {TOOL_NAMES[c]: tool_geometry(tools[c], scope) for c in range(len(TOOL_NAMES))}
        geoms = {k: g for k, g in geoms.items() if g is not None}
        scale_tool = max(geoms, key=lambda k: geoms[k].length_px) if geoms else None
        mmpp = mm_per_pixel(geoms[scale_tool], a.shaft_mm) if scale_tool else None
        if len(geoms) == 2:
            g1, g2 = geoms.values()
            if abs(float(depth[g1.tip[1], g1.tip[0]]) - float(depth[g2.tip[1], g2.tip[0]])) < 0.1:
                s = [mm_per_pixel(g, a.shaft_mm) for g in (g1, g2)]
                scale_pairs.append(max(s) / min(s))

        struct_name, struct = None, None
        for v in structures:
            if (cm == v).sum() > 200:
                struct_name, struct = CLASS_VALUES[v], cm == v
                break
        nearest = None
        if struct is not None and mmpp:
            best = None
            for name, g in geoms.items():
                r = tip_to_structure(g.tip, struct)
                if r and (best is None or r[0] < best[1]):
                    best = (name, r[0], r[1], g.tip)
            if best:
                nearest = {"tool": best[0], "px": best[1], "mm": best[1] * mmpp, "point": best[2], "tip": best[3]}
        t3 = time.perf_counter()

        any_tool = tools.any(0)
        if any_tool.sum() > 1500:
            ring = cv2.dilate(any_tool.astype(np.uint8), np.ones((41, 41), np.uint8)).astype(bool) & ~any_tool & (depth > 0)
            depth_scored += 1
            depth_nearer += float(depth[any_tool].mean()) > float(depth[ring].mean())

        if i > 0:
            timings["segmentation"].append((t1 - t0) * 1000)
            timings["depth"].append((t2 - t1) * 1000)
            timings["measure"].append((t3 - t2) * 1000)

        alert = bool(nearest and nearest["mm"] < a.alert_mm)
        records.append({
            "name": row["name"], "video": row["video"],
            "scale_tool": scale_tool, "shaft_width_px": geoms[scale_tool].width_px if scale_tool else None,
            "mm_per_px": mmpp, "structure": struct_name,
            "tip_to_structure_mm": nearest["mm"] if nearest else None, "alert": alert,
        })

        if i in example_ids:
            vis = image.copy()
            if struct is not None:
                vis = tint(vis, struct, PURPLE)
            vis = tint(vis, any_tool, ORANGE, 0.5)
            for name, g in geoms.items():
                cv2.circle(vis, g.tip, 6, WHITE, -1)
            if nearest:
                col = RED if alert else GREEN
                cv2.line(vis, nearest["tip"], nearest["point"], col, 3)
                mid = ((nearest["tip"][0] + nearest["point"][0]) // 2 + 8, (nearest["tip"][1] + nearest["point"][1]) // 2)
                text(vis, f"{nearest['mm']:.1f} mm", mid, 0.7, WHITE, col)
            if mmpp:
                text(vis, f"scale: {a.shaft_mm:g} mm shaft = {geoms[scale_tool].width_px:.0f} px", (12, 28))
            if struct_name:
                text(vis, f"marked: {struct_name}", (12, 58), 0.6, WHITE, PURPLE)
            if alert:
                text(vis, f"TOO CLOSE (< {a.alert_mm:g} mm)", (12, vis.shape[0] - 16), 0.9, WHITE, RED)
            dep = colorize(depth)
            text(dep, "relative depth (bright = near)", (12, 28))
            cv2.imwrite(str(a.out / f"{row['name']}.jpg"), np.hstack([vis, dep]))

    def stats(xs):
        return {"mean": float(np.mean(xs)), "median": float(np.median(xs))} if xs else None

    summary = {
        "split": a.split,
        "frames": len(rows),
        "instrument_source": "model" if seg is not None else "ground truth masks",
        "depth_check": {"frames_scored": depth_scored,
                        "instrument_nearer_than_surroundings": depth_nearer / depth_scored if depth_scored else None},
        "scale_check": {"frames_with_both_tools_at_similar_depth": len(scale_pairs),
                        "median_ratio_between_tool_scales": float(np.median(scale_pairs)) if scale_pairs else None},
        "frames_with_scale": sum(r["mm_per_px"] is not None for r in records),
        "frames_with_structure_distance": sum(r["tip_to_structure_mm"] is not None for r in records),
        "alerts": sum(r["alert"] for r in records),
        "ms_per_frame": {k: stats(v) for k, v in timings.items()},
    }
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    with open(a.out / "frames.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    print(json.dumps(summary, indent=2))


def predict_tools(model, image):
    h, w = image.shape[:2]
    r = model.predict(image, retina_masks=True, verbose=False)[0]
    out = np.zeros((len(TOOL_NAMES), h, w), dtype=bool)
    if r.masks is not None:
        for m, c in zip(r.masks.data.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h))
            out[c] |= m > 0.5
    return out


if __name__ == "__main__":
    main()
