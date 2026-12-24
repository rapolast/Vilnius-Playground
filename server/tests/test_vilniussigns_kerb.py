"""Vilnius signs: no post between two carriageways, no arm for a crossing sign (vilniussigns.py, 2026-12-23)."""
import collections
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np              # noqa: E402
import vilniusprops             # noqa: E402
import vilniussigns as vs       # noqa: E402

Spec = collections.namedtuple("Spec", "cls width kind bridge layer")


def road(y, x0=-100, x1=100, w=7.0, cls="primary"):
    return ("r%g" % y, Spec(cls, w, "paved", False, 0), np.array([(x, y, 0.0) for x in range(x0, x1 + 1, 10)], float), 25.0)


def run(cands, roads):
    st = vs.Stats()
    signs = {k: {"role": "main"} for k in ("k533a", "k534a", "k507", "k508")}
    rows = vs.place(cands, vilniusprops.Roads(roads), [], lambda x, y: "central", signs, {}, st,
                    mask=vs.sign_mask(roads), wide=vs.sign_mask(roads, vs.ISLAND_CLOSE_M))
    return rows, st


class Kerb(unittest.TestCase):
    two = [road(0.0), road(12.0)]                       # carriageways -3.5..3.5 and 8.5..15.5: a 5 m gap between

    def test_between_goes_right(self):
        # faces traffic driving east (+x), which is the southern carriageway: its right-hand kerb is y < -3.5
        rows, st = run([(0.0, 6.0, "k533a", 180.0, 1)], self.two)
        posts = [r for r in rows if "post_" in r[0]]
        self.assertTrue(posts, st)
        self.assertTrue(all(r[2] < -3.5 for r in posts), (posts, st))

    def test_wide_median_stays(self):
        rows, st = run([(0.0, 4.6, "k533a", 180.0, 1)], [road(0.0), road(26.0)])
        self.assertTrue(rows)
        self.assertTrue(all(3.5 < r[2] < 22.5 for r in rows), rows)

    def test_no_arm_for_crossing(self):
        rows, _ = run([(0.0, -7.0, "k533a", 180.0, 1)], [road(0.0, w=12.0)])
        self.assertTrue(rows)
        self.assertFalse([r for r in rows if "cantilever" in r[0] or "gantry" in r[0]])

    def test_one_arm_per_approach(self):
        rows, _ = run([(0.0, -7.0, "k507", 180.0, 1), (30.0, -7.0, "k508", 180.0, 2)], [road(0.0, w=12.0)])
        self.assertEqual(len([r for r in rows if "cantilever" in r[0]]), 1)


if __name__ == "__main__":
    unittest.main()
