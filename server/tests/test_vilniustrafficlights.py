"""vilniustrafficlights (round_lt_traffic_lights): live switchable heads in Vilnius, a variant per approach, the static
booms out of the road tiles, the KET signs strapped above the head."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import geodesy  # noqa: E402
import navgraph  # noqa: E402
import roads  # noqa: E402
import vilniussigns  # noqa: E402
import vilniustrafficlights as vtl  # noqa: E402

KALVARIJU = geodesy.EnuFrame(54.6960, 25.2788, 0.0)       # Kalvariju g. / Konstitucijos pr. (outside the Old Town)
OLD_TOWN = geodesy.EnuFrame(54.6800, 25.2880, 0.0)        # Pilies g. area (Senamiestis)


def sp(cls, lanes=2, width=7.0, oneway=False):
    return roads.Spec(width, "paved", True, cls, oneway, lanes=lanes)


class VariantTest(unittest.TestCase):
    def test_classes(self):
        inc, none = (0.0, 1.0), []
        self.assertEqual(vtl.variant(sp("primary"), None, -1, inc, none, False, "a"), vtl.BACKPLATE)
        self.assertEqual(vtl.variant(sp("trunk", 4, 14.0), None, -1, inc, none, False, "a"), vtl.BACKPLATE)
        self.assertEqual(vtl.variant(sp("secondary", 6, 19.5), None, -1, inc, none, False, "a"), vtl.CANTILEVER)
        self.assertEqual(vtl.variant(sp("secondary"), None, -1, inc, none, False, "a"), vtl.PLAIN)
        self.assertEqual(vtl.variant(sp("primary"), None, -1, inc, none, True, "a"), vtl.PLAIN, "Old Town: straight")

    def test_arrow_from_turn_lanes(self):
        inc = (0.0, 1.0)
        tags = {"turn:lanes:forward": "left|through|through;right"}
        self.assertEqual(vtl.variant(sp("tertiary"), tags, -1, inc, [], False, "a"), vtl.ARROW)
        self.assertEqual(vtl.variant(sp("tertiary"), {"turn:lanes:forward": "left|through"}, -1, inc, [], False, "a"),
                         vtl.PLAIN)
        # the other direction reads the backward tags
        self.assertEqual(vtl.variant(sp("tertiary"), tags, 0, inc, [], False, "a"), vtl.PLAIN)

    def test_untagged_right_turn_capped(self):
        inc = (0.0, 1.0)                    # northbound: the right is east (+x)
        east, west = (1.0, 0.0), (-1.0, 0.0)
        got = [vtl.variant(sp("tertiary"), None, -1, inc, [east], False, f"k{i}") for i in range(300)]
        share = got.count(vtl.ARROW) / len(got)
        self.assertTrue(0.2 < share < 0.45, share)
        self.assertNotIn(vtl.ARROW, [vtl.variant(sp("tertiary"), None, -1, inc, [west], False, f"k{i}")
                                     for i in range(60)], "no right turn: no arrow plate")


class ArmTest(unittest.TestCase):
    def test_arm_reaches_the_inner_lane(self):
        # two lanes each way, 14 m: mast 8 m from the centreline, inner lane's middle at 1.75 m
        s = sp("primary", 4, 14.0)
        self.assertAlmostEqual(vtl.arm_length(s, 8.0), 8.0 - 1.75 + vtl.ARM_HEAD_IN_M)
        self.assertEqual(vtl.with_arm(vtl.BACKPLATE, s, 8.0), vtl.BACKPLATE + 10 * vtl.ARMS_M.index(7.0))
        self.assertGreater(vtl.arm_length(sp("primary", 3, 10.5, True), 6.5), vtl.arm_length(sp("primary", 1, 4.0, True), 3.2))
        self.assertEqual(vtl.with_arm(vtl.PLAIN, s, 8.0), vtl.PLAIN, "a straight pole has no arm")

    def test_every_code_has_its_shape(self):
        root = Path(__file__).resolve().parents[2]
        lua = (root / "mod/beamng_earth/lua/ge/extensions/beamngEarth/navgraph.lua").read_text(encoding="utf-8")
        cms = ", ".join(str(round(m * 100)) for m in vtl.ARMS_M[1:])
        self.assertIn("M.LT_ARMS = { %s }" % cms, lua)


class CrosswalkTest(unittest.TestCase):
    def test_crosswalk_node_before_the_junction_keeps_the_head(self):
        g = GraphTest()
        s = sp("tertiary")
        specs = {"n": s, "s": s, "w": s, "e": s}
        self.assertEqual(len(g._signals(OLD_TOWN, specs, near=9.0, signals=np.array([[0.0, 0.0]]))), 4)


class GraphTest(unittest.TestCase):
    def _signals(self, frame, specs, tags=None, near=40.0, signals=None):
        import furniture
        nodes = {"cJ": [0.0, 0.0, 0.0, 4], "cN": [0.0, near, 0.0, 2], "cS": [0.0, -near, 0.0, 2],
                 "cW": [-near, 0.0, 0.0, 2], "cE": [near, 0.0, 0.0, 2]}
        arms = {"cJ": [("n", specs["n"], np.array([0.0, 1.0]), 0.0, 0), ("s", specs["s"], np.array([0.0, -1.0]), 0.0, -1),
                       ("w", specs["w"], np.array([-1.0, 0.0]), 0.0, -1), ("e", specs["e"], np.array([1.0, 0.0]), 0.0, 0)]}
        approaches = {("cJ", "n", 0): ("cN", True), ("cJ", "s", -1): ("cS", True), ("cJ", "w", -1): ("cW", True),
                      ("cJ", "e", 0): ("cE", True)}
        orig = furniture.junction_controls
        furniture.junction_controls = lambda a, k, link_ok=None, ring=None, signals=None, **_kw: [
            (x, furniture.G_SIGNAL) for x in a]
        try:
            ctx = navgraph._lt_context(frame, tags or {}, "LT")
            out = navgraph._signals(arms, approaches, nodes, country="LT", lt_ctx=ctx, signals=signals)
        finally:
            furniture.junction_controls = orig
        return {ap[0]: ap for ap in out[0]["app"]}

    def test_lt_heads_live_with_variant(self):
        specs = {"n": sp("primary", 4, 14.0), "s": sp("primary", 4, 14.0), "w": sp("tertiary"), "e": sp("tertiary")}
        app = self._signals(KALVARIJU, specs, {"w": {"turn:lanes:forward": "left|right"}})
        self.assertEqual(set(app), {"cN", "cS", "cW", "cE"})
        for nb, ap in app.items():
            self.assertIsNotNone(ap[7], f"{nb}: a live head transform (navgraph.py no longer drops LT heads)")
            self.assertEqual(len(ap), 13)
            self.assertEqual(ap[11], 0, "not the reflected left-kerb boom")
        self.assertEqual(app["cN"][12] % 10, vtl.BACKPLATE)
        self.assertGreater(app["cN"][12], 10, "an arm length for the road's width")
        self.assertEqual(app["cS"][12] % 10, vtl.BACKPLATE)
        self.assertEqual(app["cW"][12], vtl.ARROW, "turn:lanes with right on the kerb lane")

    def test_old_town_straight(self):
        specs = {k: sp("primary", 4, 14.0) for k in "nswe"}
        app = self._signals(OLD_TOWN, specs)
        self.assertTrue(all(ap[12] in (vtl.PLAIN, vtl.ARROW) for ap in app.values()))

    def test_switch_off_stock_layout(self):
        import os
        os.environ["BNE_VILNIUS_TRAFFIC_LIGHTS"] = "off"
        try:
            self.assertIsNone(navgraph._lt_context(KALVARIJU, {}, "LT"))
        finally:
            del os.environ["BNE_VILNIUS_TRAFFIC_LIGHTS"]
        self.assertIsNone(navgraph._lt_context(KALVARIJU, {}, "DE"))


class TileTest(unittest.TestCase):
    def test_static_booms_become_strap_poles(self):
        props = [["signal", 10.0, 5.0, 0.0, 90.0, 1.0, 9.4, 0.0], ["bench", 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0],
                 ["signal_left", -3.0, 2.0, 0.0, 0.0, 1.0, 9.4, 0.0]]
        poles = vtl.tile(KALVARIJU, 0, 0, props, None, [], "LT")
        self.assertEqual(poles, [(10.0, 5.0, vtl.TL_POLE), (-3.0, 2.0, vtl.TL_POLE)])
        self.assertEqual([r[0] for r in props], ["bench"], "no static Forest booms left in the tile")
        self.assertEqual(vtl.tile(KALVARIJU, 0, 0, [["signal", 0, 0, 0, 0]], None, [], "LV"), [])


class SignStrapTest(unittest.TestCase):
    def test_plates_above_the_head(self):
        signs = {"k201": {"h_m": 0.7}, "k301": {"h_m": 0.7}}
        heights = {"k201": 0.7, "k301": 0.7, "clamp_s": 0.1}
        zs, top, bottom = vilniussigns._layout(["k201", "k301"], signs, heights, vilniussigns.TOP_Z,
                                               vilniussigns._floor(vilniussigns.TL_POLE))
        self.assertGreaterEqual(bottom, vtl.SIGN_FLOOR_Z - 1e-6)
        self.assertGreaterEqual(bottom - vtl.HEAD_TOP_Z, 0.35 - 1e-6)
        self.assertLessEqual(top, vtl.SIGN_CEIL_Z + 1e-6)
        self.assertEqual(vilniussigns._floor("lt_trolley_pole"), vilniussigns.MIN_CLEAR_M)
        self.assertEqual(vilniussigns.TL_SIGN_FLOOR_Z, vtl.SIGN_FLOOR_Z)
        self.assertEqual(vilniussigns.TL_SIGN_CEIL_Z, vtl.SIGN_CEIL_Z)
        self.assertEqual(vilniussigns.TL_POLE, vtl.TL_POLE)


if __name__ == "__main__":
    unittest.main()
