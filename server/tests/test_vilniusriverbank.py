"""The Neris quay's ground paint and the paths no longer drawn twice (surface.paint_riverbank, nerisembankment.py)."""
import os
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import nerisembankment  # noqa: E402
import surface  # noqa: E402
import vilniuscity  # noqa: E402

LA0, LO0, KY = 54.6925, 25.2735, 111320.0
KX = KY * np.cos(np.radians(LA0))


def ring(*xy):
    return np.array([[LO0 + x / KX, LA0 + y / KY] for x, y in xy])


class TestRiverbank(unittest.TestCase):
    def setUp(self):
        self.old = vilniuscity._RIVERBANK
        vilniuscity._RIVERBANK = {"river": [ring((-500, -50), (500, -50), (500, 50), (-500, 50))],
                                  "paving": [ring((-100, 51), (100, 51), (100, 56), (-100, 56))],
                                  "grass_reach_m": 60.0, "steps": frozenset({7})}
        y, x = np.mgrid[-256:256, -256:256].astype(float)
        self.x, self.y, self.lat, self.lon = x, y, LA0 + y / KY, LO0 + x / KX

    def tearDown(self):
        vilniuscity._RIVERBANK = self.old

    def test_mud_beside_the_river_is_grass(self):
        idx = np.full(self.x.shape, surface.MUD, np.uint8)
        idx[self.x > 200] = surface.ASPHALT
        out = surface.paint_riverbank(idx, self.lat, self.lon)
        self.assertTrue((idx[self.x <= 200] == surface.MUD).all())                 # (the input is left alone)
        self.assertTrue((out[self.x > 200] == surface.ASPHALT).all())
        dry = self.x <= 200
        self.assertTrue((out[dry & (np.abs(self.y) < 48)] == surface.MUD).all())   # the bed
        self.assertTrue((out[dry & (self.y < -53) & (self.y > -105)] == surface.GRASS).all())
        self.assertTrue((out[dry & (self.y < -115)] == surface.MUD).all())         # out of reach
        self.assertTrue((out[(np.abs(self.x) < 98) & (self.y > 52.5) & (self.y < 54.5)] == surface.PAVERS).all())

    def test_far_away_nothing_changes(self):
        idx = np.full(self.x.shape, surface.MUD, np.uint8)
        self.assertIs(surface.paint_riverbank(idx, self.lat + 1.0, self.lon), idx)

    def test_modelled_stairs_are_skipped_painted_paths_drawn(self):
        class Layer(types.SimpleNamespace):
            def __len__(self):
                return 4
        rl = Layer(attrs={"class": np.array(["footway", "steps", "steps", "path"]),
                          "src_record": np.array(["w1@1", "w7@2", "w8@1", "w9@1"])})
        old = vilniuscity.walk_paint
        vilniuscity.walk_paint = lambda feats: {0: ("pavers", 2.0)}
        try:
            got = nerisembankment._drawn_elsewhere(rl, rl.attrs["class"])
        finally:
            vilniuscity.walk_paint = old
        self.assertEqual(got.tolist(), [False, True, False, False])


if __name__ == "__main__":
    unittest.main()
