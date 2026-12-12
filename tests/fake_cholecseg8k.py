"""A tiny fake dataset with the same folder layout and mask values as CholecSeg8k."""
from pathlib import Path

import cv2
import numpy as np


def make_fake_dataset(root: Path, videos=("video01", "video09", "video12", "video17", "video20", "video24"),
                      frames_per_video: int = 4, size=(480, 854), seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    h, w = size
    for v in videos:
        clip = Path(root) / v / f"{v}_00080"
        clip.mkdir(parents=True, exist_ok=True)
        for k in range(frames_per_video):
            n = 80 + k
            mask = np.full((h, w), 21, np.uint8)  # liver everywhere
            mask[:, :60] = 50  # black border
            # grasper: a thick slanted bar from the bottom-right corner
            x0, y0 = int(rng.integers(300, 500)), int(rng.integers(150, 300))
            cv2.line(mask, (w - 1, h - 1), (x0, y0), 31, 40)
            # hook: a thinner bar from the top-right, only in some frames
            if k % 2 == 0:
                cv2.line(mask, (w - 1, 0), (int(rng.integers(450, 650)), int(rng.integers(120, 220))), 32, 22)
            image = np.full((h, w, 3), (90, 90, 180), np.uint8)
            image[mask == 31] = (160, 160, 165)
            image[mask == 32] = (200, 200, 205)
            image = cv2.GaussianBlur(image, (5, 5), 0)
            cv2.imwrite(str(clip / f"frame_{n}_endo.png"), image)
            cv2.imwrite(str(clip / f"frame_{n}_endo_watershed_mask.png"), cv2.merge([mask, mask, mask]))
    return Path(root)
