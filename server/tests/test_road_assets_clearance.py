"""Unit tests for P1-A roadside asset clearance, CarriagewayMask relocation, 3D islands, and KET 1.32."""
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

SERVER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SERVER_DIR not in sys.path:
    sys.path.insert(0, SERVER_DIR)

import carriagewaymask as cm
import islands as islands_mod
import markings as markings_mod
import roadmesh as roadmesh_mod


def _road(fid, pts, width=7.0, cls="primary", bridge=False, layer=0):
    spec = SimpleNamespace(cls=cls, width=width, bridge=bridge, layer=layer)
    return (fid, spec, np.asarray(pts, dtype=np.float64))


class TestRoadAssetsClearance(unittest.TestCase):
    def test_relocate_outward_to_curb(self):
        roads = [_road("r1", [[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]], width=7.0)]
        mask = cm.CarriagewayMask.from_roads(roads, margin_m=0.40)
        # Point 1.0 m off centerline (inside 3.5 m half-width): must relocate outward to >= 3.5 + 0.55 = 4.05 m
        status, nx, ny = mask.relocate_to_curb(25.0, 1.0, margin_m=0.40, target_offset_m=0.55, max_shift_m=3.5)
        self.assertEqual(status, "relocated")
        self.assertAlmostEqual(nx, 25.0, places=2)
        self.assertGreaterEqual(ny, 4.04)
        self.assertFalse(mask.contains(nx, ny, margin_m=0.40))

    def test_junction_conflict_box_and_slip_lane_drop(self):
        # Crossroad + slip lane leaving no valid curb spot within 3.5 m of center
        roads = [
            _road("r_ew", [[-30.0, 0.0, 0.0], [30.0, 0.0, 0.0]], width=10.0),
            _road("r_ns", [[0.0, -30.0, 0.0], [0.0, 30.0, 0.0]], width=10.0),
        ]
        mask = cm.CarriagewayMask.from_roads(roads, margin_m=0.40)
        self.assertTrue(mask.is_in_junction(0.0, 0.0, margin_m=0.40))
        status, nx, ny = mask.relocate_to_curb(0.0, 0.0, margin_m=0.40, target_offset_m=0.55, max_shift_m=3.5)
        self.assertEqual(status, "dropped")
        self.assertIsNone(nx)

    def test_bridge_deck_rejection(self):
        roads = [_road("br1", [[0.0, 0.0, 5.0], [40.0, 0.0, 5.0]], width=8.0, bridge=True, layer=1)]
        mask = cm.CarriagewayMask.from_roads(roads, margin_m=0.40)
        self.assertTrue(mask.on_bridge_deck(20.0, 2.0, margin_m=0.40))
        status, nx, ny = mask.relocate_to_curb(20.0, 2.0, margin_m=0.40, allow_bridge_fascia=False)
        self.assertEqual(status, "dropped")

    def test_z_resample_prevents_floating(self):
        roads = [_road("r1", [[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]], width=7.0)]
        mask = cm.CarriagewayMask.from_roads(roads, margin_m=0.40)

        class _Frame:
            def enu_to_geodetic(self, x, y, z):
                return y, x, z

            def geodetic_to_enu(self, la, lo, h):
                return lo, la, h

        # Steep 10% cross-slope: relocating +3.0 m laterally changes ground Z by +0.30 m
        def elev_fn(la, lo):
            return 100.0 + 0.10 * np.asarray(la, dtype=np.float64)

        rows = [["eu_lamp_steel", 25.0, 1.0, float(elev_fn(1.0, 25.0)), 0.0, 1.0, 9.0, 0.0]]
        out = mask.enforce_props_clearance(rows, elev_fn=elev_fn, frame=_Frame())
        self.assertEqual(len(out), 1)
        nx, ny, nz = out[0][1], out[0][2], out[0][3]
        expected_z = float(elev_fn(ny, nx))
        self.assertLessEqual(abs(nz - expected_z), 0.05)

    def test_compact_tree_mask_margin_080(self):
        roads = [_road("r1", [[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]], width=6.0)]
        mask = cm.CarriagewayMask.from_roads(roads, margin_m=0.40)
        segs = mask.export_compact_mask((-10.0, -10.0, 60.0, 10.0), margin_m=0.80)
        self.assertEqual(len(segs), 1)
        self.assertAlmostEqual(segs[0][4], 3.90, places=2)  # half_width 3.0 + 0.80 m + 0.10 m quantization pad

    def test_beveled_island_and_ket_132(self):
        # Two parallel opposing carriageways 3.0 m apart (edge-to-edge)
        roads = [
            _road("r_a", [[0.0, -5.0, 0.0], [40.0, -5.0, 0.0]], width=7.0),
            _road("r_b", [[40.0, 5.0, 0.0], [0.0, 5.0, 0.0]], width=7.0),
        ]
        mask = cm.CarriagewayMask.from_roads(roads, margin_m=0.0)
        crossings = [[[20.0, -8.0], [20.0, 8.0]]]
        isls = islands_mod.extract_traffic_islands(roads, mask, crossings=crossings)
        self.assertGreaterEqual(len(isls), 1)
        P, T, UV, mats, M = roadmesh_mod.build_island_mesh(
            isls[0]["poly"], z_base=0.0, height_m=0.13, bevel_run_m=0.08, cut_throughs=isls[0]["cut_throughs"]
        )
        # 0 intruding vertices, 0 vertical 90-deg walls
        for vx, vy, _ in P:
            self.assertFalse(mask.contains(float(vx), float(vy), margin_m=0.0))
        for tri, mid in zip(T, M):
            if int(mid) == 0:
                nrm = np.cross(P[tri[1]] - P[tri[0]], P[tri[2]] - P[tri[0]])
                nlen = float(np.linalg.norm(nrm))
                if nlen > 1e-9:
                    self.assertGreaterEqual(abs(float(nrm[2]) / nlen), 0.20)
        # KET 1.32 yellow box at 4x4 arterial junction
        approaches = [
            {"dir": (1.0, 0.0), "lanes": 4, "half_width": 7.0},
            {"dir": (-1.0, 0.0), "lanes": 4, "half_width": 7.0},
            {"dir": (0.0, 1.0), "lanes": 4, "half_width": 6.5},
            {"dir": (0.0, -1.0), "lanes": 4, "half_width": 6.5},
        ]
        box = markings_mod.ket_132_yellow_box((0.0, 0.0), approaches, z=0.0)
        self.assertIsNotNone(box)
        self.assertEqual(box["ket"], "1.32")


if __name__ == "__main__":
    unittest.main()
