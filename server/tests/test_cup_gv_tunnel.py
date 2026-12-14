"""Regression tests for P1-A: CUP Parking Lot/Garage/Underpass & Geležinio Vilko Tunnel."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "server"))

import clip_gv_tunnel_portals as gv_clip  # noqa: E402
import qc_cup_gv_tunnel as qc  # noqa: E402
import vilnius_landmark_cup as cup  # noqa: E402


class TestCUPAndGVTunnel(unittest.TestCase):
    def test_cup_garage_zero_zfighting_and_clear_entry_lanes(self):
        cup.register()
        g_vis, g_col, g_info = cup.build_cup_garage()
        g_vis_tris, g_vis_mats = qc._mesh_tris(g_vis)
        g_col_tris, _ = qc._mesh_tris(g_col)

        # 0 coplanar Z-fighting pairs on curved perforated screen
        self.assertEqual(qc._check_coplanar_zfight(g_vis_tris, g_vis_mats, {"cup_mesh"}), 0)

        # Flush Upes g. seam (|dZ| <= 0.005 m)
        F, gz = cup._setup(None)
        ramp_z0 = float(g_info["entry_ramp"]["z0"])
        self.assertLessEqual(abs(ramp_z0 - float(gz(-24.0, 14.7))), 0.005)

        # 2.2 m x 2.5 m swept-box clears both in & out lanes with 0 hits
        ra0, ra1 = g_info["entry_ramp"]["a"]
        xs = np.linspace(ra0, ra1 - 2.0, 20)
        in_pts = np.array([F.p(x, 12.2, float(cup._prof(x, ra0, ra1, ramp_z0, cup.LEVELS["L2"]))) for x in xs])
        out_pts = np.array([F.p(x, 17.2, float(cup._prof(x, ra0, ra1, ramp_z0, cup.LEVELS["L2"]))) for x in xs])
        self.assertEqual(qc._swept_box_hits(g_col_tris, in_pts, 1.1, 2.5), 0)
        self.assertEqual(qc._swept_box_hits(g_vis_tris, in_pts, 1.1, 2.5), 0)
        self.assertEqual(qc._swept_box_hits(g_col_tris, out_pts, 1.1, 2.5), 0)

    def test_cup_materials_dds_and_groundmodels(self):
        mat_path = qc.LANDMARKS_DIR / "vilnius_landmark_models.materials.json"
        mats = json.loads(mat_path.read_text(encoding="utf-8"))
        for k, v in mats.items():
            if not isinstance(v, dict):
                continue
            st = (v.get("Stages") or [{}])[0]
            cmap = st.get("baseColorMap") or st.get("colorMap") or ""
            self.assertFalse(cmap.lower().endswith(".png"), f"{k} references PNG: {cmap}")
        self.assertEqual(mats["cup_asphalt"].get("groundmodelName"), "ASPHALT")
        self.assertEqual(mats["cup_concrete"].get("groundmodelName"), "CONCRETE")
        self.assertGreaterEqual(mats["cup_line_white"].get("zBias", 0), 1)

    def test_gv_tunnel_envelope_and_metric_uvs(self):
        # Intruding triangle inside GV corridor below ceiling (Z=95..98 m) -> clipped
        mid = 0.5 * (gv_clip.P_SOUTH + gv_clip.P_NORTH)
        intruder = np.array([[mid[0], mid[1], 95.0], [mid[0] + 1.0, mid[1], 95.0], [mid[0], mid[1] + 1.0, 98.0]])
        self.assertTrue(gv_clip.in_gv_tunnel_envelope(intruder))

        # Roof triangle above ceiling (Z=105..108 m) -> kept
        above = intruder.copy()
        above[:, 2] += 10.0
        self.assertFalse(gv_clip.in_gv_tunnel_envelope(above))

        # Outside corridor (> 16 m lateral) -> kept
        outside = intruder.copy()
        outside[:, 0] += 40.0
        self.assertFalse(gv_clip.in_gv_tunnel_envelope(outside))

        # roadmesh.py uses 2.0 m metric concrete tunnel wall UVs
        rm_txt = (REPO_ROOT / "server" / "roadmesh.py").read_text(encoding="utf-8")
        self.assertIn("np.concatenate((along, along)) / 2.0", rm_txt)


if __name__ == "__main__":
    unittest.main()
