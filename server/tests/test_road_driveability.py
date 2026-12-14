"""Unit tests for P3-B road driveability, bridge transitions, clearance, and CarriagewayMask."""
import sys
import unittest
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "server"))

import carriagewaymask as cm  # noqa: E402
import roaddriveability as rd  # noqa: E402
import roads as roads_mod  # noqa: E402


class TestRoadDriveability(unittest.TestCase):
    def test_smooth_eliminates_spike_and_preserves_traffic_calming(self):
        s = np.linspace(0.0, 100.0, 51)
        xy = np.column_stack([s, np.zeros_like(s)])
        z = np.full_like(s, 100.0)
        z[25] = 100.45  # 45 cm LiDAR spike
        xy_s, z_s, _ = rd.smooth_road_profile(xy, z, cls="primary", pin_ends=True)
        m = rd.compute_driveability_metrics(xy_s, z_s, cls="primary")
        self.assertLessEqual(m["max_az"], rd.MAX_AZ_MS2)
        self.assertLessEqual(m["max_dslope"], rd.MAX_SLOPE_KINK)

        # With traffic_calming at s=50 m, the intentional bump is preserved and excluded from penalty
        _, z_tc, s_tc = rd.smooth_road_profile(xy, z, cls="residential", traffic_calming_s=[50.0])
        self.assertGreater(float(np.interp(50.0, s_tc, z_tc)), 100.20)
        m_tc = rd.compute_driveability_metrics(
            np.column_stack([s_tc, np.zeros_like(s_tc)]), z_tc, cls="residential", traffic_calming_s=[50.0]
        )
        self.assertLessEqual(m_tc["max_az"], rd.MAX_AZ_MS2)

    def test_tile_halo_seam_invariance(self):
        # Full 200 m road split at x=100 m with a >= 30 m tile halo on each side
        s = np.linspace(0.0, 200.0, 101)
        xy = np.column_stack([s, np.zeros_like(s)])
        z = 100.0 + 0.8 * np.sin(s / 14.0) + 0.25 * np.exp(-((s - 100.0) / 3.0) ** 2)

        # Tile A covers [0, 100] + 40 m halo -> [0, 140]; Tile B covers [100, 200] + 40 m halo -> [60, 200]
        _, z_a, s_a = rd.smooth_road_profile(xy[:71], z[:71], cls="secondary", pin_ends=True)
        _, z_b, s_b = rd.smooth_road_profile(xy[30:], z[30:], cls="secondary", pin_ends=True)
        # Shift s_b back to world station
        s_b_world = s_b + 60.0
        za_seam = float(np.interp(100.0, s_a, z_a))
        zb_seam = float(np.interp(100.0, s_b_world, z_b))
        self.assertLessEqual(abs(za_seam - zb_seam), rd.MAX_STEP_M)

        ma_seam = (float(np.interp(102.0, s_a, z_a)) - float(np.interp(98.0, s_a, z_a))) / 4.0
        mb_seam = (float(np.interp(102.0, s_b_world, z_b)) - float(np.interp(98.0, s_b_world, z_b))) / 4.0
        self.assertLessEqual(abs(ma_seam - mb_seam), rd.MAX_SLOPE_KINK)

    def test_junction_continuity_closes_step(self):
        plans = [
            {"xy": np.column_stack([np.linspace(0, 40, 21), np.zeros(21)]), "z": np.full(21, 100.0), "cls": "residential", "fid": "a"},
            {"xy": np.column_stack([np.linspace(40, 80, 21), np.zeros(21)]), "z": np.full(21, 100.8), "cls": "residential", "fid": "b"},
        ]
        fixed = rd.enforce_junction_continuity(plans, radius_m=0.75, blend_m=18.0)
        self.assertLessEqual(abs(float(fixed[0]["z"][-1]) - float(fixed[1]["z"][0])), rd.MAX_STEP_M)

    def test_bridge_hermite_and_visual_only_tucked_apron(self):
        s = np.linspace(0.0, 140.0, 71)
        z_raw = np.where((s >= 48.0) & (s <= 92.0), 93.0, 100.0)  # 7 m riverbed drop
        z_blend = rd.blend_bridge_approaches(s, z_raw, 50.0, 90.0, 100.0, 100.0)
        xy = np.column_stack([s, np.zeros_like(s)])
        m = rd.compute_driveability_metrics(xy, z_blend, cls="primary")
        self.assertLessEqual(m["max_az"], rd.MAX_AZ_MS2)
        self.assertLessEqual(m["max_dslope"], rd.MAX_SLOPE_KINK)

        apron = rd.build_tucked_deck_apron(np.array([50.0, 0.0]), np.array([-1.0, 0.0]), 100.0, 4.5)
        self.assertTrue(apron["visual_only"])
        self.assertFalse(apron["colmesh"])
        self.assertLessEqual(apron["tuck_m"], -0.06)
        self.assertGreaterEqual(apron["overlap_m"], 0.50)

    def test_tunnel_clearance_and_portal_ramp(self):
        self.assertGreaterEqual(roads_mod.TUNNEL_LOW_H, 4.5)
        self.assertGreaterEqual(roads_mod.TUNNEL_OPEN_COVER, 4.5)
        s = np.linspace(0.0, 200.0, 101)
        z_floor = np.full_like(s, 100.0)
        z_fix, info = rd.enforce_vertical_clearance(s, z_floor, 80.0, 120.0, 103.8, min_clearance_m=4.5, cls="primary")
        self.assertGreaterEqual(info["min_clearance_m"], 4.5 - 1e-6)
        m = rd.compute_driveability_metrics(np.column_stack([s, np.zeros_like(s)]), z_fix, cls="primary")
        self.assertLessEqual(m["max_az"], rd.MAX_AZ_MS2)

    def test_apply_to_cell_plans_updates_in_place_and_skips_tunnels(self):
        class _Plan:
            def __init__(self, xy, z):
                self.xy = np.asarray(xy, dtype=np.float64)
                self.z = np.asarray(z, dtype=np.float64)

        class _Spec:
            def __init__(self, cls):
                self.cls = cls

        s = np.linspace(0.0, 40.0, 21)
        z1 = np.full(21, 100.0)
        z1[10] = 100.40  # spike
        z2 = np.full(21, 100.50)  # 50 cm junction step at x=40
        zt = np.full(21, 95.0)
        zt[10] = 95.50

        plans = [
            ("road_a", _Plan(np.column_stack([s, np.zeros(21)]), z1)),
            ("road_b", _Plan(np.column_stack([s + 40.0, np.zeros(21)]), z2)),
            ("road_c:tun", _Plan(np.column_stack([s, np.full(21, 20.0)]), zt)),
        ]
        specs = [_Spec("trunk"), _Spec("trunk"), _Spec("trunk")]
        count = rd.apply_to_cell_plans(plans, specs)
        self.assertEqual(count, 2)
        # Junction step closed to <= 0.005 m
        self.assertLessEqual(abs(float(plans[0][1].z[-1]) - float(plans[1][1].z[0])), rd.MAX_STEP_M)
        # Tunnel plan left untouched
        self.assertAlmostEqual(float(plans[2][1].z[10]), 95.50, places=6)


class TestCarriagewayMask(unittest.TestCase):
    def test_split_margins_and_zero_curb_gap(self):
        cl_road = np.array([[0.0, 0.0], [40.0, 0.0]])
        cl_walk = np.array([[0.0, 3.0], [40.0, 3.0]])  # overlaps road [y=-4..4] by 1 m
        mask = roads_mod.carriageway_mask([
            {"cls": "secondary", "xy": cl_road, "z": np.array([100.0, 100.0]), "half_width": 4.0},
            {"cls": "sidewalk", "xy": cl_walk, "z": np.array([100.0, 100.0]), "half_width": 2.0},
        ], margin_m=0.40)
        road_f, walk_f = mask.features[0], mask.features[1]
        clipped = mask.clip_lower_priority(walk_f)
        self.assertEqual(len(clipped), 1)
        # Sidewalk starts right at y=4.0 (0.0 m clip margin = zero curb gap)
        self.assertAlmostEqual(clipped[0].bounds[1], 4.0, places=3)
        self.assertAlmostEqual(road_f.poly.intersection(clipped[0]).area, 0.0, places=4)
        # Prop exclusion uses 0.40 m margin: y=4.25 excluded, y=4.45 allowed
        self.assertTrue(mask.contains(20.0, 4.25, z=100.0))
        self.assertFalse(mask.contains(20.0, 4.45, z=100.0))
        self.assertLess(mask.clearance_m(20.0, 4.25, z=100.0), 0.0)
        self.assertGreater(mask.clearance_m(20.0, 4.45, z=100.0), 0.0)

    def test_local_z_check_on_sloped_ramp_vs_overpass(self):
        # Lower road along y=0 at Z=100.0; elevated bridge crossing along x=20 at Z=106.0
        lower = {"cls": "residential", "xy": np.array([[0.0, 0.0], [40.0, 0.0]]), "z": np.array([100.0, 100.0]), "half_width": 3.5}
        bridge = {"cls": "primary", "is_bridge": True, "xy": np.array([[20.0, -20.0], [20.0, 20.0]]), "z": np.array([106.0, 106.0]), "half_width": 5.0, "layer": 1}
        mask = cm.CarriagewayMask.from_roads([lower, bridge])
        lower_f = mask.features[0]
        # Must NOT clip the lower road because local |Z_a - Z_b| = 6.0 m >= 0.35 m
        clipped = mask.clip_lower_priority(lower_f)
        self.assertEqual(len(clipped), 1)
        self.assertAlmostEqual(clipped[0].area, lower_f.poly.area, places=3)

    def test_sliver_removal_and_spline_uvs(self):
        tiny = Polygon([(0, 0), (0.1, 0), (0.1, 0.1), (0, 0.1)])  # 0.01 m^2 < 0.05 m^2
        self.assertEqual(cm._extract_clean_polygons(tiny), [])
        uvs = cm.project_spline_uvs(np.array([[6.0, 2.5], [12.0, -2.5]]), np.array([[0.0, 0.0], [20.0, 0.0]]), tile_len=6.0, tile_width=2.5)
        self.assertAlmostEqual(uvs[0, 0], 1.0, places=4)
        self.assertAlmostEqual(uvs[0, 1], 1.0, places=4)
        self.assertAlmostEqual(uvs[1, 0], 2.0, places=4)
        self.assertAlmostEqual(uvs[1, 1], -1.0, places=4)


if __name__ == "__main__":
    unittest.main()
