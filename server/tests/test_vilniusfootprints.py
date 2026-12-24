"""The static chunks' footprints: which OSM buildings the road server still draws inside the static area."""
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import geodesy  # noqa: E402
import pastataibld  # noqa: E402

LAT0, LON0 = 54.687157, 25.279652       # the chunks' origin (vilnius_classifier)


def item(x, y, w=20.0, d=12.0):
    ring = np.array([[x, y], [x + w, y], [x + w, y + d], [x, y + d]], dtype=np.float64)
    return types.SimpleNamespace(ring=ring), 0.0, 0.0


class Footprints(unittest.TestCase):
    def setUp(self):
        g = np.zeros((500, 500), dtype=np.uint8)
        g[100:140, 100:160] = 1                     # one chunk building: x 100..160, y 100..140
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = os.path.join(d.name, "f.npz")
        np.savez_compressed(self.path, **{"0_0": np.packbits(g)})
        env = mock.patch.dict(os.environ, {"BNE_VILNIUS_FOOTPRINTS": self.path, "BNE_VILNIUS_LOD2_STATIC": "1"})
        env.start()
        self.addCleanup(env.stop)
        self.frame = geodesy.EnuFrame(LAT0, LON0)

    def test_only_what_a_chunk_holds_is_left_out(self):
        inside, beside = item(110, 110), item(200, 110)
        self.assertEqual(pastataibld.exclude_static(self.frame, [inside, beside], 0.0, 0.0), [beside])

    def test_a_touching_neighbour_stays(self):
        self.assertLess(pastataibld.static_cover(item(159, 100)[0].ring), pastataibld.STATIC_COVER_FRAC)
        self.assertGreater(pastataibld.static_cover(item(105, 105)[0].ring), 0.95)

    def test_across_the_squares_of_the_file(self):
        self.assertEqual(pastataibld.static_cover(item(-10, 495)[0].ring), 0.0)

    def test_without_the_file_everything_in_the_area_goes(self):
        with mock.patch.dict(os.environ, {"BNE_VILNIUS_FOOTPRINTS": self.path + ".none"}):
            self.assertEqual(pastataibld.exclude_static(self.frame, [item(200, 110)], 0.0, 0.0), [])
            self.assertEqual(pastataibld.footprint_key(), "")
        self.assertTrue(pastataibld.footprint_key())


if __name__ == "__main__":
    unittest.main()


def test_a_part_goes_with_its_building_and_guesses_go(monkeypatch):
    """A part outside the model's outline is left out with its building; a small or heightless machine-detected
    footprint is neither drawn nor solid in the static area (2026-12-23, the Town Hall square)."""
    import types
    sq = lambda x, y, w: np.array([(x, y), (x + w, y), (x + w, y + w), (x, y + w)], float)
    monkeypatch.setattr(pastataibld, "static_on", lambda: True)
    monkeypatch.setattr(pastataibld, "in_static_area", lambda la, lo: np.ones(len(la), bool))
    monkeypatch.setattr(pastataibld, "_footprints", lambda: {})
    frame = types.SimpleNamespace(enu_to_geodetic=lambda x, y, z: (54.68 + np.asarray(y) / 111320.0, 25.28 + np.asarray(x) / 64400.0, z))
    # a static model covers x < 30 m only
    monkeypatch.setattr(pastataibld, "static_cover", lambda r: 1.0 if (r[:, 0].max() - r[:, 0].min()) > 25 else 0.0)
    spec = lambda ring, **k: types.SimpleNamespace(**{"ring": ring, "ml": False, "guess": False, "whole": None, **k})
    part = (spec(sq(40, 0, 5), whole=sq(0, 0, 45)), 0, 0)
    alone = (spec(sq(60, 0, 8)), 0, 0)
    shed = (spec(sq(80, 0, 5), ml=True), 0, 0)
    flat = (spec(sq(100, 0, 9), ml=True, guess=True), 0, 0)
    good = (spec(sq(120, 0, 9), ml=True), 0, 0)
    items = [part, alone, shed, flat, good]
    assert pastataibld.drop_guesses(frame, items, 0.0, 0.0) == [part, alone, good]
    assert pastataibld.exclude_static(frame, items, 0.0, 0.0) == [alone, good]
