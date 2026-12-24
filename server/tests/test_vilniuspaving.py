"""The Vilnius Old Town's sidewalks (vilniuspaving.py) and the modelled house fronts (vilniuswalls.py)."""
import json
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import europewalks  # noqa: E402
import sidewalks  # noqa: E402
import streetfront  # noqa: E402
import vilniuspaving  # noqa: E402
import vilniuswalls  # noqa: E402

MATS = os.path.join(os.path.dirname(HERE), "mod", "beamng_earth", "levels", "beamng_earth", "art", "shapes", "beamngEarth",
                    "eu_surfaces", "main.materials.json")


class PavingTest(unittest.TestCase):
    def test_streets_as_photographed(self):
        got = lambda la, lo: europewalks.street_surface("LT", "x", "residential", lo, la, "")
        self.assertEqual(got(54.6822, 25.2894), "old_clay")        # Pilies g.
        self.assertEqual(got(54.6782, 25.2869), "old_slabs")       # Rotuses a.

    def test_only_the_old_town(self):
        self.assertNotIn("old_", europewalks.street_surface("LT", "x", "residential", 25.2420, 54.7160, ""))
        self.assertNotIn("old_", europewalks.street_surface("PL", "x", "residential", 25.2894, 54.6822, ""))

    def test_a_street_keeps_one_paving(self):
        a = {vilniuspaving.walk(54.6800 + d, 25.2790, "Pylimo g.") for d in (0, .0005, .001)}
        self.assertEqual(len(a), 1)

    def test_materials_and_repeats(self):
        with open(MATS, encoding="utf-8") as fh:
            mats = json.load(fh)
        for s in (vilniuspaving.CLAY, vilniuspaving.SLABS, vilniuspaving.SETTS):
            name = sidewalks.MATERIALS[sidewalks.EU_SLAB[s]]
            self.assertEqual(name, "bne_eu_walk_" + s)
            self.assertTrue(mats[name]["Stages"][0]["baseColorMap"].startswith("/assets/materials/"))
            self.assertEqual(streetfront._paving(np.zeros((4, 2)), s)["u_m"], sidewalks.EU_REPEAT_M[s])

    def test_wall_margin_keeps_the_old_paving(self):
        import collections
        Spec = collections.namedtuple("Spec", "street walk")
        w = europewalks.Walk(1.2, 0., .055, "old_clay")
        got = europewalks.clamp_to_walls(Spec(europewalks.Street(w, w, 0., False), 1.2), .5)
        self.assertEqual(got.street.left.surface, "old_clay")


class WallsTest(unittest.TestCase):
    def setUp(self):                    # a wall along x at y = 0; its street side, the right of the line, is y < 0
        self.w = vilniuswalls.Walls(np.array([[0., 0.]]), np.array([[10., 0.]]))

    def test_front_and_behind(self):
        self.assertAlmostEqual(self.w.front(5, -1, 0, -1), 1.)
        self.assertAlmostEqual(self.w.front(5, .4, 0, -1), -.4)

    def test_other_side_or_too_far(self):
        self.assertIsNone(self.w.front(5, -1, 0, 1))
        self.assertIsNone(self.w.front(5, -4, 0, -1))
        self.assertIsNone(self.w.front(12, -1, 0, -1))


if __name__ == "__main__":
    unittest.main()
