"""Reading CholecSeg8k and converting its masks to YOLO segmentation labels.

CholecSeg8k (Hong et al., 2020) has 8,080 frames from 17 Cholec80 videos, stored as

    <root>/videoNN/videoNN_XXXXX/frame_<n>_endo.png                  RGB frame, 854 x 480
    <root>/videoNN/videoNN_XXXXX/frame_<n>_endo_watershed_mask.png   one class value per pixel

In the watershed mask every pixel holds a class value. The two instrument classes are
31 (grasper) and 32 (L-hook electrocautery). The full table is in CLASS_VALUES so the
other classes can be used later (for example the gallbladder or cystic duct as the
"vital structure" in the proximity step).
"""
from __future__ import annotations

import csv
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

CLASS_VALUES = {
    50: "background",
    11: "abdominal wall",
    21: "liver",
    13: "gastrointestinal tract",
    12: "fat",
    31: "grasper",
    23: "connective tissue",
    24: "blood",
    25: "cystic duct",
    32: "l-hook electrocautery",
    22: "gallbladder",
    33: "hepatic vein",
    5: "liver ligament",
    # not classes: 255 is a 1-pixel border drawn around most masks, 0 appears in a few frames
    255: "unlabelled border",
    0: "unlabelled",
}

# mask value -> YOLO class id
TOOL_CLASSES = {31: 0, 32: 1}
TOOL_NAMES = ["grasper", "hook"]


@dataclass
class Frame:
    video: str
    image: Path
    mask: Path

    @property
    def name(self) -> str:
        # e.g. video01_00080_frame_80 (unique across the dataset)
        return f"{self.image.parent.name}_{self.image.stem.replace('_endo', '')}"


def find_frames(root: Path) -> list[Frame]:
    frames = []
    for mask in sorted(Path(root).rglob("*_endo_watershed_mask.png")):
        image = mask.with_name(mask.name.replace("_watershed_mask", ""))
        if not image.exists():
            continue
        video = mask.parent.parent.name  # videoNN
        frames.append(Frame(video, image, mask))
    return frames


def read_class_mask(path: Path) -> np.ndarray:
    """Return the watershed mask as a 2D array of class values."""
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    if m.ndim == 3:  # stored as RGB/RGBA with equal channels
        m = m[..., 0]
    return m


def tool_masks(class_mask: np.ndarray) -> np.ndarray:
    """Boolean array (num_tool_classes, H, W): one layer per instrument class."""
    out = np.zeros((len(TOOL_NAMES),) + class_mask.shape, dtype=bool)
    for value, cls in TOOL_CLASSES.items():
        out[cls] |= class_mask == value
    return out


def mask_to_polygons(mask: np.ndarray, min_area: float = 50.0, epsilon: float = 1.0) -> list[np.ndarray]:
    """Outer contours of a boolean mask as (N, 2) pixel polygons, dropping tiny specks."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys = []
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        c = cv2.approxPolyDP(c, epsilon, True).reshape(-1, 2)
        if len(c) >= 3:
            polys.append(c)
    return polys


def yolo_label_lines(class_mask: np.ndarray, min_area: float = 50.0) -> list[str]:
    h, w = class_mask.shape
    lines = []
    for cls, m in enumerate(tool_masks(class_mask)):
        for poly in mask_to_polygons(m, min_area):
            coords = " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in poly)
            lines.append(f"{cls} {coords}")
    return lines


def split_videos(videos: list[str], val: int, test: int, seed: int = 0) -> dict[str, str]:
    """Assign whole videos to splits so frames of one surgery never appear in two splits."""
    videos = sorted(set(videos))
    if val + test >= len(videos):
        raise ValueError(f"only {len(videos)} videos: cannot hold out {val} val + {test} test")
    shuffled = videos[:]
    random.Random(seed).shuffle(shuffled)
    split = {v: "test" for v in shuffled[:test]}
    split.update({v: "val" for v in shuffled[test:test + val]})
    split.update({v: "train" for v in shuffled[test + val:]})
    return split


def prepare(root: Path, out: Path, val_videos: int = 3, test_videos: int = 3, seed: int = 0,
            min_area: float = 50.0) -> dict:
    """Convert CholecSeg8k to a YOLO segmentation dataset under `out`.

    Writes images/<split>, labels/<split>, data.yaml and manifest.csv (which keeps the link
    from every converted frame back to its original mask, used for pixel-level evaluation).
    """
    root, out = Path(root), Path(out)
    frames = find_frames(root)
    if not frames:
        raise SystemExit(f"no *_endo_watershed_mask.png files found under {root}")
    split = split_videos([f.video for f in frames], val_videos, test_videos, seed)

    unknown: dict[int, int] = {}
    counts = {"train": 0, "val": 0, "test": 0}
    tool_frames = {"train": 0, "val": 0, "test": 0}
    rows = []
    for f in frames:
        s = split[f.video]
        cm = read_class_mask(f.mask)
        for v in np.unique(cm):
            if int(v) not in CLASS_VALUES:
                unknown[int(v)] = unknown.get(int(v), 0) + 1
        lines = yolo_label_lines(cm, min_area)
        img_dir, lbl_dir = out / "images" / s, out / "labels" / s
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f.image, img_dir / f"{f.name}.png")
        (lbl_dir / f"{f.name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        counts[s] += 1
        tool_frames[s] += bool(lines)
        rows.append({"split": s, "video": f.video, "name": f.name, "image": str(f.image), "mask": str(f.mask)})

    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(TOOL_NAMES))
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n")

    return {
        "frames": counts,
        "frames_with_tools": tool_frames,
        "videos": {s: sorted(v for v, sp in split.items() if sp == s) for s in ("train", "val", "test")},
        "unknown_mask_values": unknown,
    }
