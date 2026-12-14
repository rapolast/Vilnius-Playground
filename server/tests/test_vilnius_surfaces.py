"""Regression tests for P1-B Vilnius District PBR Surfaces, Curbs, Transitions & KET Markings."""
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "server"))

import markings  # noqa: E402
import vilniussurfaces as vs  # noqa: E402


class TestVilniusSurfacesAndKET(unittest.TestCase):
    def test_district_classification_and_surface_matrix(self):
        self.assertEqual(vs.classify_district(54.6800, 25.2880), "old_town")
        self.assertEqual(vs.classify_district(54.6960, 25.2765), "cbd_modern")
        self.assertEqual(vs.classify_district(54.7209, 25.2252), "soviet_micro")
        self.assertEqual(vs.classify_district(54.6500, 25.2500, landuse="industrial"), "industrial")
        self.assertEqual(vs.classify_district(54.7000, 25.2400, landuse="forest"), "suburban_park")

        # Old Town cobbles, Soviet 50x50 slabs, terracotta bike lane, forest dirt
        self.assertEqual(vs.surface_material("old_town", "residential")["material"], "vilnius_cobble_granite")
        self.assertEqual(vs.surface_material("old_town", "residential")["groundmodel"], "COBBLESTONE")
        self.assertEqual(vs.surface_material("soviet_micro", "footway")["material"], "vilnius_walk_soviet_50")
        self.assertEqual(vs.surface_material("soviet_micro", "footway")["uv_repeat_m"], 0.5)
        self.assertEqual(vs.surface_material("urban_core", "cycleway")["material"], "vilnius_bike_terracotta")
        self.assertEqual(vs.surface_material("suburban_park", "path")["groundmodel"], "DIRT")

    def test_transition_strips_non_colliding(self):
        seam = np.array([[0.0, 0.0], [10.0, 0.0]])
        t1 = vs.transition_strip("vilnius_asphalt_sma", "vilnius_asphalt_soviet_kiemas", seam, 100.0)
        self.assertEqual(t1["material"], "vilnius_trans_bitumen_joint")
        self.assertFalse(t1["colmesh"])
        self.assertEqual(t1["zBias"], 2)

        t2 = vs.transition_strip("vilnius_asphalt_sma", "vilnius_cobble_granite", seam, 100.0)
        self.assertEqual(t2["material"], "vilnius_trans_granite_header")

        t3 = vs.transition_strip("vilnius_asphalt_sma", "vilnius_asphalt_sma", seam, 100.0, is_bridge=True)
        self.assertEqual(t3["material"], "vilnius_trans_bridge_joint")

        t4 = vs.transition_strip("vilnius_asphalt_weathered", "vilnius_gravel_skalda", seam, 100.0)
        self.assertEqual(t4["material"], "vilnius_trans_grit_skirt")

    def test_courtyard_details_curbs_and_calming(self):
        xy = np.array([[0.0, 0.0], [30.0, 0.0]])
        z = np.array([100.0, 100.0])
        cd = vs.courtyard_details("living_street", xy, z, {"traffic_calming": "hump"})
        self.assertAlmostEqual(cd["curb_height_m"], 0.12)
        self.assertAlmostEqual(cd["apron_drop_m"], 0.025)
        self.assertEqual(cd["curb_uv_repeat_m"], 1.0)
        self.assertTrue(cd["bay_grid"])
        self.assertEqual(len(cd["speed_bumps"]), 1)
        self.assertTrue(cd["speed_bumps"][0]["colmesh"])

    def test_intersection_ket_markings(self):
        apps = [
            {"dir_xy": (1.0, 0.0), "lanes": 3, "width": 10.5, "cls": "primary", "turn_lanes": "left|through|right", "bus_lane": True, "cycleway": True, "signalized": True},
            {"dir_xy": (0.0, 1.0), "lanes": 2, "width": 7.0, "cls": "secondary", "signalized": False},
        ]
        out = markings.vilnius_intersection_markings((0.0, 0.0), apps, z=100.0)
        kets = {m["ket"] for m in out}
        for req in ("1.12", "1.13", "1.14.1", "1.14.3", "1.7", "text_A", "arrow_left", "arrow_through", "arrow_right"):
            self.assertIn(req, kets)
        self.assertTrue(all(m["colmesh"] is False and m["zBias"] == 3 for m in out))


if __name__ == "__main__":
    unittest.main()
