"""CarriagewayMask's opt-in median closing and arterial half-width floor (the KET signs' mask: vilniussigns.sign_mask)."""
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import carriagewaymask as cm  # noqa: E402


def _road(fid, cls, width, y, oneway=True, lanes=None):
    spec = SimpleNamespace(cls=cls, width=width, bridge=False, layer=0, oneway=oneway, lanes=lanes)
    return (fid, spec, np.array([[-50.0, y, 0.0], [50.0, y, 0.0]]))


def _dual(divider):
    """Two one-way 7 m carriageways with `divider` m of median between them (centre lines at +-(3.5 + divider / 2))."""
    c = 3.5 + divider / 2.0
    return [_road("a", "primary", 7.0, c), _road("b", "primary", 7.0, -c)]


def test_narrow_divider_is_carriageway_when_closed():
    roads = _dual(1.6)
    assert not cm.CarriagewayMask.from_roads(roads, margin_m=0.0).contains(0.0, 0.0, margin_m=0.0)
    m = cm.CarriagewayMask.from_roads(roads, margin_m=0.0, close_gaps_m=cm.MEDIAN_CLOSE_M)
    assert m.contains(0.0, 0.0, margin_m=0.0)
    assert m.clearance_m(0.0, 0.0, margin_m=0.0) < 0.0
    status, _, _ = m.relocate_to_curb(0.0, 0.0, margin_m=0.45, target_offset_m=0.55, max_shift_m=3.5)
    assert status == "dropped"                       # no kerb within reach that is not a lane


def test_wide_median_stays_placeable():
    m = cm.CarriagewayMask.from_roads(_dual(4.0), margin_m=0.0, close_gaps_m=cm.MEDIAN_CLOSE_M)
    assert not m.contains(0.0, 0.0, margin_m=0.45)


def test_gaps_off_by_default():
    m = cm.CarriagewayMask.from_roads(_dual(1.6), margin_m=0.0)
    assert m._gap_index()[2] is None


def test_floor_widens_absurd_arterial_only():
    assert cm.floored_half_width("primary", 2.0, lanes=4, oneway=False) == 3.0    # 2 lanes x 3 m at least
    assert cm.floored_half_width("primary", 1.0, lanes=1, oneway=True) == 1.5     # mapped one lane: one lane
    assert cm.floored_half_width("primary", 5.0, lanes=6, oneway=True) == 5.0     # never narrower than measured
    assert cm.floored_half_width("residential", 1.0) == 1.0
    assert cm.floored_half_width("primary_link", 1.0) == 1.0
    narrow = [_road("p", "primary", 4.0, 0.0, oneway=False, lanes=4)]
    assert not cm.CarriagewayMask.from_roads(narrow, margin_m=0.0).contains(0.0, 2.6, margin_m=0.0)
    assert cm.CarriagewayMask.from_roads(narrow, margin_m=0.0, floor_halves=True).contains(0.0, 2.6, margin_m=0.0)
