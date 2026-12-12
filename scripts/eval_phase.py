"""Step 5: ask Gemini for phase, instruments and a summary on every CholecSeg8k clip, then score it.

    python scripts/eval_phase.py --seg-root data/raw/CholecSeg8k
    python scripts/eval_phase.py --seg-root data/raw/CholecSeg8k --phase-dir data/raw/cholec80/phase_annotations

Needs GEMINI_API_KEY in a .env file in the repo root (never commit it).

What is scored:
  json validity   - share of answers that parse and match the schema (allowed phases and tools only)
  instruments     - grasper and hook presence against the CholecSeg8k pixel masks of the same frames
  phase accuracy  - against the Cholec80 phase annotations, if --phase-dir is given

Every answer is cached in results/phase/responses.jsonl, so running again does not call the API
for clips already done.
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lapvision.cholecseg8k import read_class_mask  # noqa: E402
from lapvision.phase import PHASES, GeminiPhaseClassifier, load_env, load_phase_annotations  # noqa: E402


def clips(seg_root: Path):
    for clip in sorted(p for p in seg_root.glob("video*/video*_*") if p.is_dir()):
        frames = sorted(clip.glob("frame_*_endo.png"), key=lambda p: int(p.stem.split("_")[1]))
        if frames:
            yield clip.parent.name, clip.name, frames


def frame_number(p: Path) -> int:
    return int(p.stem.split("_")[1])


def score_presence(pairs):
    tp = sum(p and g for p, g in pairs); fp = sum(p and not g for p, g in pairs); fn = sum(g and not p for p, g in pairs)
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    return {"precision": prec, "recall": rec, "clips": len(pairs)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seg-root", required=True, type=Path)
    ap.add_argument("--phase-dir", type=Path, help="Cholec80 phase_annotations folder (videoNN-phase.txt)")
    ap.add_argument("--model", default="gemini-3.8-flash", help="any Gemini model your key can use")
    ap.add_argument("--frames-per-clip", type=int, default=3)
    ap.add_argument("--limit", type=int, help="only the first N clips (for a quick test)")
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between API calls")
    ap.add_argument("--out", type=Path, default=Path("results/phase"))
    a = ap.parse_args()

    load_env(ROOT / ".env")
    a.out.mkdir(parents=True, exist_ok=True)
    cache_path = a.out / "responses.jsonl"
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            cache[r["clip"]] = r

    all_clips = list(clips(a.seg_root))[: a.limit]
    todo = [c for c in all_clips if c[1] not in cache]
    if todo:
        clf = GeminiPhaseClassifier(a.model)
        with open(cache_path, "a", encoding="utf-8") as fh:
            for video, clip, frames in todo:
                pick = [frames[i] for i in np.linspace(0, len(frames) - 1, a.frames_per_clip, dtype=int)]
                images = [cv2.imread(str(p)) for p in pick]
                out = None
                for attempt in range(4):  # busy server (503) or rate limit (429): wait and try again
                    try:
                        out = clf.classify(images)
                        break
                    except Exception as e:
                        err = f"{type(e).__name__}: {str(e)[:120]}"
                        time.sleep(15 * 2 ** attempt)
                if out is None:  # not cached, so a later run retries this clip
                    print(f"{clip}: API error, will retry next run: {err}")
                    continue
                rec = {"video": video, "clip": clip, "frames": [frame_number(p) for p in pick],
                       "result": out["result"].model_dump() if out["result"] else None,
                       "error": out["error"], "ms": out["ms"], "model": a.model}
                fh.write(json.dumps(rec) + "\n"); fh.flush()
                cache[clip] = rec
                print(f"{clip}: {rec['result']['phase'] if rec['result'] else 'INVALID ' + str(rec['error'])[:80]}")
                time.sleep(a.delay)

    recs = [cache[c[1]] for c in all_clips if c[1] in cache]
    valid = [r for r in recs if r["result"]]

    # instruments against the pixel masks of the same frames
    tool_pairs = {"Grasper": [], "Hook": []}
    for r in valid:
        clip_dir = a.seg_root / r["video"] / r["clip"]
        present = {"Grasper": False, "Hook": False}
        for n in r["frames"]:
            m = read_class_mask(clip_dir / f"frame_{n}_endo_watershed_mask.png")
            present["Grasper"] |= int((m == 31).sum()) > 500
            present["Hook"] |= int((m == 32).sum()) > 500
        for t in tool_pairs:
            tool_pairs[t].append((t in r["result"]["tools"], present[t]))

    summary = {
        "model": a.model,
        "clips": len(recs),
        "json_valid": len(valid) / len(recs) if recs else None,
        "instrument_presence_vs_masks": {t: score_presence(p) for t, p in tool_pairs.items()},
        "median_ms_per_call": float(np.median([r["ms"] for r in recs if r["ms"]])) if recs else None,
        "predicted_phases": dict(Counter(r["result"]["phase"] for r in valid)),
    }

    if a.phase_dir:
        correct, scored, confusion = 0, 0, Counter()
        labels = {}
        for r in valid:
            v = r["video"]
            if v not in labels:
                f = a.phase_dir / f"{v}-phase.txt"
                labels[v] = load_phase_annotations(f) if f.exists() else {}
            truth = labels[v].get(r["frames"][len(r["frames"]) // 2])
            if truth:
                scored += 1
                correct += truth == r["result"]["phase"]
                confusion[(truth, r["result"]["phase"])] += 1
        summary["phase_accuracy"] = correct / scored if scored else None
        summary["phase_clips_scored"] = scored
        summary["confusion"] = {f"{t} -> {p}": n for (t, p), n in sorted(confusion.items())}

    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
