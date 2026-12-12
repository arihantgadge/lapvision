import json
from types import SimpleNamespace

import numpy as np

from lapvision.phase import GeminiPhaseClassifier, load_phase_annotations


class FakeClient:
    """Stands in for the Gemini client so the tests need no API key or network."""

    def __init__(self, text):
        self.models = SimpleNamespace(generate_content=lambda **kw: SimpleNamespace(text=text))


def frames():
    return [np.zeros((48, 64, 3), np.uint8)] * 3


def test_valid_answer_is_parsed():
    text = json.dumps({"phase": "GallbladderDissection", "tools": ["Grasper", "Hook"],
                       "summary": "The hook separates the gallbladder from the liver bed."})
    out = GeminiPhaseClassifier(client=FakeClient(text)).classify(frames())
    assert out["error"] is None
    assert out["result"].phase == "GallbladderDissection"
    assert out["result"].tools == ["Grasper", "Hook"]


def test_phase_outside_the_list_is_rejected():
    text = json.dumps({"phase": "Appendectomy", "tools": [], "summary": "x"})
    out = GeminiPhaseClassifier(client=FakeClient(text)).classify(frames())
    assert out["result"] is None and out["error"]


def test_unknown_tool_and_bad_json_are_rejected():
    bad_tool = json.dumps({"phase": "Preparation", "tools": ["Scalpel"], "summary": "x"})
    assert GeminiPhaseClassifier(client=FakeClient(bad_tool)).classify(frames())["result"] is None
    assert GeminiPhaseClassifier(client=FakeClient("not json")).classify(frames())["result"] is None


def test_phase_file_parsing(tmp_path):
    f = tmp_path / "video01-phase.txt"
    f.write_text("Frame\tPhase\n0\tPreparation\n1\tPreparation\n2\tCalotTriangleDissection\n")
    labels = load_phase_annotations(f)
    assert labels == {0: "Preparation", 1: "Preparation", 2: "CalotTriangleDissection"}
