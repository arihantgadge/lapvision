"""Convert CholecSeg8k into a YOLO segmentation dataset, split by video.

    python scripts/prepare_cholecseg8k.py --src data/raw/cholecseg8k --out data/cholecseg8k_yolo
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lapvision.cholecseg8k import prepare  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="folder containing video01, video09, ...")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--val-videos", type=int, default=3)
    ap.add_argument("--test-videos", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-area", type=float, default=50.0, help="drop mask regions smaller than this (pixels)")
    a = ap.parse_args()

    info = prepare(a.src, a.out, a.val_videos, a.test_videos, a.seed, a.min_area)
    print(json.dumps(info, indent=2))
    if info["unknown_mask_values"]:
        print("WARNING: mask values not in the CholecSeg8k class table were found; check CLASS_VALUES.")
    print(f"dataset written to {a.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
