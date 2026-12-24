"""A stone-paved street stops at the edge of the bigger street it meets (roads.stone_segments, Vilnius)."""
import os
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import roads  # noqa: E402


def road(cls, kind, width, *pts):
    return ("f", types.SimpleNamespace(cls=cls, kind=kind, width=width), np.array([(*p, 0.0) for p in pts]), None)


def drawn(rs):
    return [r[0] for r in roads.strip_runs(rs[0][2], roads.stone_segments(0, rs))]


class StoneRoads(unittest.TestCase):
    lane = road("service", "cobble", 4.0, (0, 0), (0, 40))

    def test_it_stops_at_the_edge_of_the_street(self):
        got = drawn([self.lane, road("tertiary", "paved", 10.0, (-50, 0), (50, 0))])
        self.assertEqual(len(got), 1)
        self.assertGreater(got[0][0, 1], 5.0)
        self.assertLess(got[0][0, 1], 6.5)
        self.assertEqual(got[0][-1, 1], 40.0)

    def test_the_street_may_be_split_at_the_junction(self):
        got = drawn([self.lane, road("tertiary", "paved", 10.0, (-50, 0), (0, 0)), road("tertiary", "paved", 10.0, (0, 0), (50, 0))])
        self.assertGreater(got[0][0, 1], 5.0)

    def test_it_goes_on_whole_where_the_asphalt_ends(self):
        got = drawn([self.lane, road("tertiary", "paved", 10.0, (0, -50), (0, 0))])
        self.assertEqual(got[0][0, 1], 0.0)

    def test_a_smaller_or_equal_road_does_not_cut_it(self):
        self.assertIsNone(roads.stone_segments(0, [self.lane, road("service", "paved", 4.0, (-50, 0), (50, 0))]))


if __name__ == "__main__":
    unittest.main()
