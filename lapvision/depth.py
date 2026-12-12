"""Step 2: relative depth with Depth Anything V2.

The model predicts relative inverse depth: larger values are closer to the camera. It has no
real scale, so each map is rescaled to 0..1 per frame (1 = nearest). It can say that one
region is nearer than another, not how many millimetres away it is.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

# keep model downloads inside the repo (on D:) instead of the user's profile on C:
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[1] / ".cache" / "huggingface"))

DEFAULT_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


class DepthEstimator:
    def __init__(self, model_id: str = DEFAULT_MODEL, device: str | None = None, half: bool = True):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if half and self.device.startswith("cuda") else torch.float32
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id, torch_dtype=self.dtype).to(self.device).eval()

    def __call__(self, image_bgr: np.ndarray) -> np.ndarray:
        """Return an HxW float32 map in 0..1, where 1 is nearest to the camera."""
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb, return_tensors="pt").to(self.device, self.dtype)
        with self.torch.no_grad():
            pred = self.model(**inputs).predicted_depth.float()  # (1, h', w')
        pred = self.torch.nn.functional.interpolate(pred[:, None], size=(h, w), mode="bicubic", align_corners=False)
        d = pred[0, 0].float().cpu().numpy()
        scope = scope_mask(image_bgr)
        lo, hi = np.percentile(d[scope], [1, 99]) if scope.any() else np.percentile(d, [1, 99])
        out = np.clip((d - lo) / (hi - lo + 1e-6), 0, 1).astype(np.float32)
        out[~scope] = 0  # the black area outside the round scope view has no depth
        return out


def scope_mask(image_bgr: np.ndarray, thresh: int = 20) -> np.ndarray:
    """The round field of view of the laparoscope (everything that is not the black surround)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    bright = (cv2.medianBlur(gray, 7) > thresh).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bright)
    if n <= 1:
        return np.ones(gray.shape, bool)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    # the hull of the outer contour is the hull of the whole region, from far fewer points
    contours, _ = cv2.findContours((labels == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(np.vstack(contours))
    mask = np.zeros_like(bright)
    cv2.fillConvexPoly(mask, hull, 1)
    return mask.astype(bool)


def colorize(depth01: np.ndarray) -> np.ndarray:
    """Near = bright yellow, far = dark purple."""
    return cv2.applyColorMap((depth01 * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
