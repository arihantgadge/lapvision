"""Run the per-frame pipeline over consecutive frames of one clip and save an animated GIF.

    python scripts/make_demo.py --clip data/raw/CholecSeg8k/video12/video12_15750 --weights runs/seg/best_epoch33.pt

Left: instruments from the model (orange), the marked structure (purple, from the CholecSeg8k
labels), the tip distance. Right: relative depth. If step 5 has been run, the phase Gemini gave
for this clip is shown too. Values are per frame, with no smoothing between frames.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_frames import GREEN, ORANGE, PURPLE, RED, WHITE, predict_tools, text, tint  # noqa: E402
from lapvision.cholecseg8k import CLASS_VALUES, read_class_mask  # noqa: E402
from lapvision.depth import DepthEstimator, colorize, scope_mask  # noqa: E402
from lapvision.measure import mm_per_pixel, tip_to_structure, tool_geometry  # noqa: E402

VALUE_OF = {name: v for v, name in CLASS_VALUES.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", required=True, type=Path)
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--structures", default="hepatic vein,cystic duct")
    ap.add_argument("--alert-mm", type=float, default=5.0)
    ap.add_argument("--step", type=int, default=3, help="use every Nth frame")
    ap.add_argument("--fps", type=float, default=5)
    ap.add_argument("--width", type=int, default=854, help="output width; 854 keeps the original resolution")
    ap.add_argument("--side-by-side", action="store_true", help="panels next to each other instead of stacked")
    ap.add_argument("--phase-cache", type=Path, default=Path("results/phase/responses.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("assets/demo.gif"))
    a = ap.parse_args()

    from ultralytics import YOLO
    seg, depth_model = YOLO(str(a.weights)), DepthEstimator()
    structures = [VALUE_OF[s.strip()] for s in a.structures.split(",")]

    phase = None
    if a.phase_cache.exists():
        for line in a.phase_cache.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["clip"] == a.clip.name and r["result"]:
                phase = r["result"]["phase"]

    frames = sorted(a.clip.glob("frame_*_endo.png"), key=lambda p: int(p.stem.split("_")[1]))[:: a.step]
    out = []
    for p in frames:
        image = cv2.imread(str(p))
        cm = read_class_mask(p.with_name(p.stem + "_watershed_mask.png"))
        tools = predict_tools(seg, image)
        depth = depth_model(image)
        scope = scope_mask(image)
        geoms = {n: g for n, g in ((n, tool_geometry(tools[c], scope)) for c, n in enumerate(["grasper", "hook"])) if g}
        scale_tool = max(geoms, key=lambda k: geoms[k].length_px) if geoms else None
        mmpp = mm_per_pixel(geoms[scale_tool]) if scale_tool else None

        struct = next(((CLASS_VALUES[v], cm == v) for v in structures if (cm == v).sum() > 200), None)
        vis = image.copy()
        if struct:
            vis = tint(vis, struct[1], PURPLE)
        vis = tint(vis, tools.any(0), ORANGE, 0.5)
        best = None
        if struct and mmpp:
            for g in geoms.values():
                r = tip_to_structure(g.tip, struct[1])
                if r and (best is None or r[0] < best[0]):
                    best = (r[0], r[1], g.tip)
        for g in geoms.values():
            cv2.circle(vis, g.tip, 6, WHITE, -1)
        if best:
            mm = best[0] * mmpp
            col = RED if mm < a.alert_mm else GREEN
            cv2.line(vis, best[2], best[1], col, 3)
            text(vis, f"{mm:.1f} mm", ((best[2][0] + best[1][0]) // 2 + 8, (best[2][1] + best[1][1]) // 2), 0.7, WHITE, col)
            if mm < a.alert_mm:
                text(vis, f"TOO CLOSE (< {a.alert_mm:g} mm)", (12, vis.shape[0] - 16), 0.9, WHITE, RED)
        text(vis, f"scale: 5 mm shaft = {geoms[scale_tool].width_px:.0f} px" if mmpp else "scale: no usable shaft", (12, 28))
        if struct:
            text(vis, f"marked: {struct[0]}", (12, 58), 0.6, WHITE, PURPLE)
        dep = colorize(depth)
        text(dep, "relative depth (bright = near)", (12, 28))
        if phase:
            text(dep, f"phase (Gemini, whole clip): {phase}", (12, dep.shape[0] - 16), 0.6)
        # stacked by default: a README page is about 850 px wide, so side by side halves the resolution
        both = np.hstack([vis, dep]) if a.side_by_side else np.vstack([vis, dep])
        if both.shape[1] != a.width:
            h = int(both.shape[0] * a.width / both.shape[1])
            both = cv2.resize(both, (a.width, h), interpolation=cv2.INTER_AREA)
        rgb = Image.fromarray(cv2.cvtColor(both, cv2.COLOR_BGR2RGB))
        # GIF allows 256 colours per frame: an adaptive palette with dithering avoids banding in the depth map
        out.append(rgb.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG))

    a.out.parent.mkdir(parents=True, exist_ok=True)
    out[0].save(a.out, save_all=True, append_images=out[1:], duration=int(1000 / a.fps), loop=0)
    print(f"saved {a.out} ({len(out)} frames, {a.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

