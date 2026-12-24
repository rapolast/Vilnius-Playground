"""Vilnius: pedestrian streets built as roads, unmasked finished roads, the OSM surfaces (2026-12-23)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import droprails  # noqa: E402
import geodesy  # noqa: E402
import grading  # noqa: E402
import mapgeom  # noqa: E402
import navgraph  # noqa: E402
import roads  # noqa: E402
import vilniuscity as V  # noqa: E402
import vilniustrolley  # noqa: E402

PILIES = (25.2885, 54.6822)
NEM = (25.3838, 54.7800)


def feats(rows):
    """rows: [(class, name, way id, lonlat, extra attrs)]"""
    keys = sorted({k for r in rows for k in r[4]})
    attrs = {"class": np.array([r[0] for r in rows], object), "name": np.array([r[1] for r in rows], object),
             "src_record": np.array([f"w{r[2]}@1" for r in rows], object),
             "subtype": np.array(["road"] * len(rows), object)}
    for k in keys:
        attrs[k] = np.array([r[4].get(k, "") for r in rows], object)
    n = len(rows)
    off = np.r_[0, np.cumsum([len(r[3]) for r in rows])]
    return mapgeom.Features("roads", ids=np.array([f"f{i}" for i in range(n)], object), kind=np.full(n, 2, np.uint8),
                            part_off=np.arange(n + 1), ring_off=np.arange(n + 1), coord_off=off,
                            lonlat=np.vstack([r[3] for r in rows]), attrs=attrs)


def line(at, metres=60.0):
    return np.array([at, (at[0] + metres / 64400.0, at[1])])


@unittest.skipUnless(V.ON and V.PED_ON, "off")
class PedestrianStreets(unittest.TestCase):
    def promoted(self, name, at=PILIES):
        f = feats([("pedestrian", name, 1, line(at), {"surface": "sett"})])
        V._promote_pedestrian(f)
        return f.attrs["class"][0] == V.PED_STREET

    def test_named_streets_only(self):
        for name in ("Pilies g.", "Arklių g.", "Mėsinių g.", "Šv. Dvasios g."):
            self.assertTrue(self.promoted(name), name)
        for name in ("Nepriklausomybės a.", "Rotušės aikštė", "K. Vasiliausko skv.", "Čikagos al.", ""):
            self.assertFalse(self.promoted(name), name)
        self.assertFalse(self.promoted("Bažnyčios g.", (25.0477, 54.6433)))

    def test_no_traffic_lines_rails_or_poles(self):
        self.assertIn(V.PED_STREET, roads.STYLE)
        self.assertIn(V.PED_STREET, roads.CAR_FREE)
        self.assertNotIn(V.PED_STREET, navgraph.DRIVE)
        self.assertNotIn(V.PED_STREET, vilniustrolley.ROAD_CLASSES)
        self.assertNotIn(V.PED_STREET, droprails.CLASSES)


@unittest.skipUnless(V.ON, "off")
class LevelledCarriageways(unittest.TestCase):
    def plans(self, name, gap=10.0, dz=2.0):
        fr = geodesy.EnuFrame(NEM[1], NEM[0])
        s = np.arange(0.0, 200.0, 5.0)
        a = np.c_[np.zeros(len(s)), s]
        b = np.c_[np.full(len(s), gap), s[::-1]]
        f = feats([("primary", name, 1, line(NEM), {}), ("primary", name, 2, line(NEM), {})])
        ps = [("f0", grading.Plan(a, np.full(len(s), 100.0), 5.0, (False, False), None, 5.0)),
              ("f1", grading.Plan(b, np.full(len(s), 100.0 + dz), 5.0, (False, False), None, 5.0))]
        return V.level_carriageways(ps, f, fr)

    def test_touching_carriageways_meet(self):
        got = dict(self.plans(V.LEVEL_STREET))
        self.assertEqual(sorted(got), [0, 1])
        for z in got.values():
            np.testing.assert_allclose(z, 101.0, atol=1e-6)

    def test_others_stay(self):
        self.assertEqual(self.plans("Kita g."), [])
        self.assertEqual(self.plans(V.LEVEL_STREET, gap=25.0), [])
        self.assertEqual(self.plans(V.LEVEL_STREET, dz=0.0), [])


if __name__ == "__main__":
    unittest.main()
