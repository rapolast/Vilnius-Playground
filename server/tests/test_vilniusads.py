"""Vilnius's advertising register on the road tiles (vilniusads.py via worldprops.tile_props)."""
import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import geodesy  # noqa: E402
import mapgeom as mg  # noqa: E402
import vilniusads  # noqa: E402
import worldprops as wp  # noqa: E402
import test_worldprops  # noqa: E402
from test_worldprops import FakeMD, elev, feats  # noqa: E402

FRAME = geodesy.EnuFrame(54.6872, 25.2797)


def _ll(x, y):
    la, lo, _ = FRAME.enu_to_geodetic(np.array([x]), np.array([y]), np.zeros(1))
    return float(la[0]), float(lo[0])


def front(yaw):
    """The models' front (local -Y) as a world direction."""
    t = math.radians(yaw)
    return np.array([math.sin(t), -math.cos(t)])


class VilniusAdsTest(unittest.TestCase):
    def setUp(self):
        self._frame, test_worldprops.FRAME = test_worldprops.FRAME, FRAME     # (feats() in this city)
        self.tmp = tempfile.TemporaryDirectory()
        ads = []
        for i, (x, y, t, h, faces, area) in enumerate([
                (20.0, 55.0, 1100, 14.8, 2, 53.4),       # large board north of the road
                (60.0, 32.0, 1420, 2.6, 2, 1.98),        # a city-light south of it
                (90.0, 50.0, 2500, 1.9, 2, 1.98),        # on a stop shelter: left out
                (120.0, 52.0, 1600, 4.0, None, None),    # an info board
                (120.5, 52.3, 1600, 4.0, None, None),    # its duplicate (0.6 m away): left out
                (150.0, 60.0, 1520, 0.89, None, None),   # a small pylon (height clamped up)
                (180.0, 46.0, 1300, 5.9, 2, 36.0),        # a medium board
                (400.0, 50.0, 1100, 15.0, 1, 50.0)]):    # off the tile
            la, lo = _ll(x, y)
            ads.append({"id": f"RM-{i}", "lat": la, "lon": lo, "type": t, "h": h, "faces": faces, "area": area})
        self.path = os.path.join(self.tmp.name, "vilnius_ads.json")
        with open(self.path, "w", encoding="utf-8") as fh:
            json.dump({"ads": ads}, fh)
        os.environ[vilniusads.ENV] = self.path

    def tearDown(self):
        test_worldprops.FRAME = self._frame
        os.environ.pop(vilniusads.ENV, None)
        vilniusads._STATE = None
        self.tmp.cleanup()

    def md(self):
        roads = feats("roads", [
            ("rd", [(-50.0, 40.0), (300.0, 40.0)], {"class": "secondary"}),
            ("walk", [(23.0, 48.0), (23.0, 70.0)], {"class": "footway"}),        # nearer to the large board
        ], mg.LINE)
        return FakeMD({"roads": roads})

    def ads(self):
        rows, _ = wp.tile_props(FRAME, 0, 0, self.md(), elev)
        return sorted((r for r in rows if str(r[0]).startswith("lt_")), key=lambda r: r[1])

    def test_groups_and_heights(self):
        got = self.ads()
        self.assertEqual([r[0] for r in got], ["lt_ad_large", "lt_ad_city", "lt_info", "lt_pylon_s", "lt_ad_medium"])
        self.assertAlmostEqual(got[0][6], 14.8, places=2)
        self.assertAlmostEqual(got[3][6], 1.0, places=2, msg="0.89 m: clamped to half the 2 m model")
        self.assertAlmostEqual(got[0][3], 5.0, places=2, msg="on the ground")

    def test_boards_face_the_drivable_road(self):
        got = {r[0]: r for r in self.ads()}
        f = front(got["lt_ad_large"][4])
        self.assertAlmostEqual(f[1], -1.0, places=3, msg="faces the street south of it, not the footway")
        self.assertAlmostEqual(front(got["lt_info"][4])[1], -1.0, places=3)
        # a two-faced city-light stands across the road: its faces look along it
        self.assertAlmostEqual(abs(front(got["lt_ad_city"][4])[0]), 1.0, places=3)

    def test_off_without_the_file(self):
        os.environ[vilniusads.ENV] = "off"
        vilniusads._STATE = None
        self.assertEqual(self.ads(), [])
        self.assertEqual(vilniusads.key(), "")

    def test_key_follows_the_file(self):
        k = vilniusads.key()
        self.assertEqual(len(k), 16)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(" ")
        self.assertNotEqual(vilniusads.key(), k)


if __name__ == "__main__":
    unittest.main()
