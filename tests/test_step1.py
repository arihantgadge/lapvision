import csv

import cv2
import numpy as np
import pytest

from lapvision.cholecseg8k import TOOL_NAMES, prepare, read_class_mask, tool_masks, yolo_label_lines
from lapvision.metrics import SegScores, counts, dice, iou
from tests.fake_cholecseg8k import make_fake_dataset


def test_iou_and_dice_known_values():
    pred = np.zeros((4, 4), bool); pred[:2, :2] = True   # 4 pixels
    gt = np.zeros((4, 4), bool); gt[:2, :3] = True       # 6 pixels, 4 shared
    tp, fp, fn = counts(pred, gt)
    assert (tp, fp, fn) == (4, 0, 2)
    assert iou(tp, fp, fn) == pytest.approx(4 / 6)
    assert dice(tp, fp, fn) == pytest.approx(8 / 10)


def test_empty_frames_do_not_count_as_perfect():
    s = SegScores(["a"])
    empty = np.zeros((1, 4, 4), bool)
    s.add(empty, empty)
    assert s.summary()["a"]["frames_scored"] == 0


def test_prepare_splits_by_video_and_labels_round_trip(tmp_path):
    src = make_fake_dataset(tmp_path / "raw")
    out = tmp_path / "yolo"
    info = prepare(src, out, val_videos=1, test_videos=1)

    videos = info["videos"]
    assert not set(videos["train"]) & set(videos["test"])
    assert not set(videos["train"]) & set(videos["val"])
    assert info["unknown_mask_values"] == {}
    assert (out / "data.yaml").exists()

    rows = list(csv.DictReader(open(out / "manifest.csv", encoding="utf-8")))
    assert len(rows) == 24
    for split in ("train", "val", "test"):
        assert {r["video"] for r in rows if r["split"] == split} == set(videos[split])

    # polygons drawn back as masks should match the original tool masks closely
    row = rows[0]
    cm = read_class_mask(row["mask"])
    h, w = cm.shape
    redrawn = np.zeros((len(TOOL_NAMES), h, w), np.uint8)
    for line in yolo_label_lines(cm):
        cls, *xy = line.split()
        pts = (np.array(xy, float).reshape(-1, 2) * [w, h]).round().astype(np.int32)
        cv2.fillPoly(redrawn[int(cls)], [pts], 1)
    gt = tool_masks(cm)
    for c in range(len(TOOL_NAMES)):
        if gt[c].any():
            assert iou(*counts(redrawn[c].astype(bool), gt[c])) > 0.95
