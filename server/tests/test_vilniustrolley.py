"""vilniustrolley.py: where the trolleybus poles stand and which lanes get contact wires."""
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import vilniustrolley as vt  # noqa: E402


def grid_along(x0, x1, y, heading=(1.0, 0.0)):
    xs = np.arange(x0, x1, 10.0)
    return vt._Grid(xs, np.full(len(xs), y), np.full(len(xs), heading[0]), np.full(len(xs), heading[1]))


class TrolleyTest(unittest.TestCase):
    def test_stations_only_where_the_route_runs(self):
        line = np.array([[0.0, 0.0], [400.0, 0.0]])
        runs = vt.stations(line, (), grid_along(100.0, 300.0, 2.0), 5.0)
        self.assertEqual(len(runs), 1)
        poles = [p for p, _t, pole in runs[0] if pole]
        self.assertTrue(all(70.0 <= p[0] <= 330.0 for p in poles))
        self.assertTrue(all(abs(p[0] / vt.SPAN_M - round(p[0] / vt.SPAN_M)) < 1e-9 for p in poles))

    def test_crossing_route_does_not_wire_the_road(self):
        line = np.array([[0.0, 0.0], [400.0, 0.0]])
        xs = np.full(40, 200.0)
        ys = np.arange(-200.0, 200.0, 10.0)
        g = vt._Grid(xs, ys, np.zeros(40), np.ones(40))         # (heading north, across the road)
        self.assertEqual(vt.stations(line, (), g, 5.0), [])

    def test_no_wires_on_a_bridge(self):
        line = np.array([[0.0, 0.0], [400.0, 0.0]])
        runs = vt.stations(line, [(0.0, 1.0, "bridge")], grid_along(0.0, 400.0, 0.0), 5.0)
        self.assertEqual(runs, [])

    def test_lane_offsets(self):
        two = vt.lane_offsets(SimpleNamespace(oneway=False, dir=0), 7.0)
        self.assertEqual(sorted(two), [-(7.0 - vt.LANE_W / 2), 7.0 - vt.LANE_W / 2])
        self.assertEqual(vt.lane_offsets(SimpleNamespace(oneway=True, dir=1), 4.0), [2.35])
        self.assertEqual(vt.lane_offsets(SimpleNamespace(oneway=True, dir=-1), 4.0), [-2.35])

    def test_pole_never_on_a_carriageway(self):
        # two 10 m carriageways, 0.8 m median between them (axes at y = +5.4 and -5.4: too narrow for a pole)
        sp = SimpleNamespace(width=10.0)
        near = [("a", sp, np.array([[0.0, 5.5, 0.0], [200.0, 5.5, 0.0]]), 0.0),
                ("b", sp, np.array([[0.0, -5.3, 0.0], [200.0, -5.3, 0.0]]), 0.0)]
        segs = vt._segments(near)
        p, n = np.array([100.0, 5.5]), np.array([0.0, -1.0])        # (road a heading east: right = south)
        right = vt.pole_spot(p, n, 5.0, segs, 1.0)                     # (toward the median: past road b)
        left = vt.pole_spot(p, n, 5.0, segs, -1.0)                     # (the outer kerb)
        self.assertGreaterEqual(vt._clearance(*right, segs), vt.POLE_CLEAR_M)
        self.assertLess(right[1], -10.3)
        self.assertAlmostEqual(left[1], 5.5 + 5.0 + vt.POLE_OUT_M)
        # a 4 m median: the pole stands in it
        near[1] = ("b", sp, np.array([[0.0, -8.5, 0.0], [200.0, -8.5, 0.0]]), 0.0)
        mid = vt.pole_spot(p, n, 5.0, vt._segments(near), 1.0)
        self.assertTrue(-3.5 < mid[1] < 0.5)

    def test_sag(self):
        p = vt._sagged((0.0, 0.0, 10.0), (36.0, 0.0, 10.0), 0.5)     # (6 segments: one point at mid-span)
        self.assertAlmostEqual(float(p[:, 2].min()), 9.5, places=6)
        self.assertEqual(float(p[0, 2]), 10.0)

    # round 47: divided roads hang from their outer kerbs, lamps merge into the trolleybus poles, 20 m between poles
    def _pair(self, width, med):
        a = SimpleNamespace(width=width, oneway=True, dir=1, median=med, cls="primary", urban=True)     # (eastbound)
        b = SimpleNamespace(width=width, oneway=True, dir=-1, median=med, cls="primary", urban=True)    # (westbound)
        near = [("a", a, np.array([[0.0, 0.0, 0.0], [300.0, 0.0, 0.0]]), 0.0),
                ("b", b, np.array([[0.0, med, 0.0], [300.0, med, 0.0]]), 0.0)]
        return a, b, vt._segments(near)

    def test_divided_road_one_span_from_the_outer_kerbs(self):
        a, b, segs = self._pair(7.0, 12.0)
        t = np.array([1.0, 0.0])
        poles, spans = vt.station_plan(np.array([100.0, 0.0]), t, True, a, 3.5, segs)
        ys = sorted(round(p[0][1], 2) for p in poles)
        self.assertEqual(ys, [-4.0, 16.0])                  # (both outer kerbs, nothing in the 5 m median)
        self.assertEqual(len(spans), 1)
        self.assertEqual(len(spans[0][2]), 2)               # (both carriageways' contact wires hang from it)
        # the partner (westbound) places nothing at its stations
        self.assertEqual(vt.station_plan(np.array([100.0, 12.0]), t, True, b, 3.5, segs), ([], []))

    def test_wide_divided_road_shares_one_median_pole(self):
        a, _b, segs = self._pair(10.5, 24.0)               # (13.5 m median: a 35.5 m span is too long)
        poles, spans = vt.station_plan(np.array([100.0, 0.0]), np.array([1.0, 0.0]), True, a, 5.25, segs)
        self.assertEqual(len(poles), 3)
        self.assertTrue(poles[0][2])                        # (the median pole: double arm)
        self.assertAlmostEqual(poles[0][0][1], 12.0)
        self.assertEqual(len(spans), 2)

    def test_two_way_road_both_kerbs(self):
        sp = SimpleNamespace(width=12.0, oneway=False, dir=0, median=None, cls="secondary", urban=True)
        segs = vt._segments([("c", sp, np.array([[0.0, 0.0, 0.0], [300.0, 0.0, 0.0]]), 0.0)])
        poles, spans = vt.station_plan(np.array([100.0, 0.0]), np.array([1.0, 0.0]), True, sp, 6.0, segs)
        self.assertEqual(sorted(round(p[0][1], 2) for p in poles), [-6.5, 6.5])
        self.assertEqual(spans[0][:2], (0, 1))

    def test_lit_streets_get_the_arm(self):
        self.assertEqual(vt.pole_group(True), vt.LT_POLE_LAMP if vt.LT_POLES else vt.POLE_GROUP)
        self.assertEqual(vt.pole_group(True, True), vt.LT_POLE_LAMP2 if vt.LT_POLES else vt.POLE_GROUP)
        self.assertFalse(vt._lit(SimpleNamespace(cls="residential", urban=True)))

    def test_merge_and_thin(self):
        try:
            import furniture  # noqa: F401
            import racedig  # noqa: F401
            furniture.assembly_drop(np.zeros(1, bool), [["streetlight", 0.0, 0.0, 0.0, 0.0, 1.0, 9.0, 0.0]])
        except Exception as ex:     # (the assembly kernel is native: earthfast)
            self.skipTest(f"no earthfast assembly kernel: {ex}")
        props = [["streetlight", 105.0, -4.0, 0.0, 90.0, 1.0, 9.0, 0.0],      # (beside a trolleybus pole: goes)
                 ["streetlight", 160.0, -4.0, 0.0, 90.0, 1.0, 9.0, 0.0],      # (far from it: stays)
                 ["lt_trolley_pole_lamp", 100.0, -4.0, 0.0, 90.0, 1.0, 10.4, 0.0],
                 ["deciduous", 103.0, -4.0, 0.0, 0.0, 1.0, 9.0, 0.0]]
        vt.merge_lamps(props, [], [(100.0, -4.0)])
        self.assertEqual([r[1] for r in props], [160.0, 100.0, 103.0])
        props = [["pole", 0.0, 0.0, 0.0, 0.0, 1.0, 8.5, 0.0], ["streetlight", 12.0, 0.0, 0.0, 0.0, 1.0, 9.0, 0.0],
                 ["streetlight", 40.0, 0.0, 0.0, 0.0, 1.0, 9.0, 0.0], ["eu_lamp_concrete", 55.0, 3.0, 0.0, 0.0, 1.0, 9.0, 0.0]]
        vt.thin_poles(props, [])
        self.assertEqual([r[1] for r in props], [12.0, 40.0])  # (the utility pole goes before the lamp post)

    def test_merge_culls_the_wires_of_a_dropped_pole(self):
        # regression (2026-12-11 server log): a culled utility pole with wires broke the cull ("operands could not be
        # broadcast together"); its span goes, the trolleybus span stays
        try:
            import furniture
            furniture.assembly_drop(np.zeros(1, bool), [["streetlight", 0.0, 0.0, 0.0, 0.0, 1.0, 9.0, 0.0]])
        except Exception as ex:
            self.skipTest(f"no earthfast assembly kernel: {ex}")
        pole_a = ["pole", 104.0, -4.0, 0.0, 0.0, 1.0, 8.5, 0.0]
        pole_b = ["pole", 144.0, -4.0, 0.0, 0.0, 1.0, 8.5, 0.0]
        trolley = ["lt_trolley_pole_lamp", 100.0, -4.0, 0.0, 90.0, 1.0, 10.4, 0.0]
        props = [pole_a, pole_b, trolley, ["deciduous", 120.0, 9.0, 0.0, 0.0, 1.0, 9.0, 0.0]]
        utility = furniture.with_ends([np.array([[104.2, -4.0, 7.9], [144.2, -4.0, 7.9]])], pole_a, pole_b)
        span = furniture.with_ends([np.array([[100.0, -4.0, 7.0], [100.0, 16.0, 7.0]])], trolley, None)
        wires = utility + span
        vt.merge_lamps(props, wires, [(100.0, -4.0)], span)
        self.assertEqual([r[1] for r in props], [144.0, 100.0, 120.0])
        self.assertEqual(len(wires), 1)
        self.assertIs(wires[0], span[0])
        vt.thin_poles(props, wires)          # (one pole left: nothing to thin, no error)


if __name__ == "__main__":
    unittest.main()
