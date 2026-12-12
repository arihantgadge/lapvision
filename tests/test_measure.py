import cv2
import numpy as np
import pytest

from lapvision.measure import mm_per_pixel, tip_to_structure, tool_geometry


def bar(width, start=(853, 479), end=(400, 200), size=(480, 854)):
    m = np.zeros(size, np.uint8)
    cv2.line(m, start, end, 1, width)
    return m.astype(bool)


@pytest.mark.parametrize("width", [20, 40, 60])
def test_shaft_width_matches_drawn_width(width):
    g = tool_geometry(bar(width))
    assert g is not None
    assert g.width_px == pytest.approx(width, rel=0.12)
    assert mm_per_pixel(g, 5.0) == pytest.approx(5.0 / width, rel=0.12)


def test_tip_is_the_end_away_from_the_entry():
    g = tool_geometry(bar(30))
    assert np.hypot(g.tip[0] - 400, g.tip[1] - 200) < 25


def test_tool_along_the_image_edge_is_rejected():
    m = np.zeros((480, 854), bool)
    m[0:15, 100:600] = True  # a shaft lying along the top edge: only part of its width is visible
    assert tool_geometry(m) is None


def test_tip_to_structure_distance():
    s = np.zeros((100, 100), bool)
    s[50:60, 50:60] = True
    d, p = tip_to_structure((50, 40), s)
    assert d == pytest.approx(10.0)
    assert p == (50, 50)
