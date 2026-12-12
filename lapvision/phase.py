"""Step 5: surgical phase, visible instruments and a short summary from a vision-language model.

A few frames from a short clip are sent to Gemini with a fixed list of the seven Cholec80 phases
and seven instruments. The model must answer as JSON matching PhaseResult. The raw text is
validated here with pydantic instead of being trusted, so an answer outside the allowed phases
or tools counts as invalid rather than being silently accepted.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field, ValidationError

PHASES = ["Preparation", "CalotTriangleDissection", "ClippingCutting", "GallbladderDissection",
          "GallbladderPackaging", "CleaningCoagulation", "GallbladderRetraction"]
TOOLS = ["Grasper", "Bipolar", "Hook", "Scissors", "Clipper", "Irrigator", "SpecimenBag"]

PhaseName = Literal[tuple(PHASES)]
ToolName = Literal[tuple(TOOLS)]


class PhaseResult(BaseModel):
    phase: PhaseName
    tools: list[ToolName] = Field(description="instruments visible in the frames")
    summary: str = Field(max_length=400, description="one or two sentences on what is happening")


SYSTEM = """You are assisting with research on laparoscopic cholecystectomy (gallbladder removal) videos.
You receive a few consecutive frames from one short clip. Answer only from what is visible.

Phases, in the order they usually happen:
Preparation: instruments are inserted and the gallbladder is exposed; dissection has not started.
CalotTriangleDissection: fat and tissue in Calot's triangle are dissected to expose the cystic duct and artery.
ClippingCutting: clips are placed on the cystic duct and artery, which are then cut.
GallbladderDissection: the gallbladder is separated from the liver bed, usually with the hook.
GallbladderPackaging: the gallbladder is put into a specimen bag.
CleaningCoagulation: the area is irrigated, suctioned and bleeding points are coagulated.
GallbladderRetraction: the bag with the gallbladder is pulled out.

Instruments: Grasper, Bipolar, Hook, Scissors, Clipper, Irrigator, SpecimenBag."""

PROMPT = "Which phase is shown, which instruments are visible, and what is happening? Reply as JSON."


def load_env(path: Path = Path(".env")) -> None:
    """Read KEY=VALUE lines from a .env file into the environment (existing values win)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def load_phase_annotations(path: Path) -> dict[int, str]:
    """Cholec80 phase file: a header line, then 'frame<TAB>phase' for every frame at 25 fps."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.split()
        if len(parts) == 2:
            out[int(parts[0])] = parts[1]
    return out


def jpeg_bytes(image_bgr: np.ndarray, max_side: int = 768) -> bytes:
    h, w = image_bgr.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        image_bgr = cv2.resize(image_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return buf.tobytes()


class GeminiPhaseClassifier:
    def __init__(self, model: str = "gemini-3.8-flash", api_key: str | None = None, client=None):
        from google import genai
        from google.genai import types

        self.types = types
        self.model = model
        if client is None:
            key = api_key or os.environ.get("GEMINI_API_KEY")
            if not key:
                raise SystemExit("GEMINI_API_KEY is not set. Put it in a .env file in the repo root.")
            client = genai.Client(api_key=key)
        self.client = client

    def classify(self, frames_bgr: list[np.ndarray]) -> dict:
        """Returns {'result': PhaseResult | None, 'raw': str, 'error': str | None, 'ms': float}."""
        t = self.types
        parts = [t.Part.from_bytes(data=jpeg_bytes(f), mime_type="image/jpeg") for f in frames_bgr]
        config = t.GenerateContentConfig(system_instruction=SYSTEM, temperature=0.0,
                                         response_mime_type="application/json", response_schema=PhaseResult)
        start = time.perf_counter()
        resp = self.client.models.generate_content(model=self.model, contents=parts + [PROMPT], config=config)
        ms = (time.perf_counter() - start) * 1000
        raw = resp.text or ""
        try:
            return {"result": PhaseResult.model_validate_json(raw), "raw": raw, "error": None, "ms": ms}
        except ValidationError as e:
            return {"result": None, "raw": raw, "error": str(e).splitlines()[0], "ms": ms}
