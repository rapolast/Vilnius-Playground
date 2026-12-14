"""Regression tests for P2-A landmark/high-rise mesh orientation, baker culling, and QC gates."""
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import vilnius_orient as vo  # noqa: E402


class TestVilniusOrient(unittest.TestCase):
    def test_closed_cube_inverted_flips_outward(self):
        # Unit cube [0, 2]^3 with inward-facing winding
        v = np.array([
            [0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0],
            [0, 0, 2], [2, 0, 2], [2, 2, 2], [0, 2, 2],
        ], dtype=np.float64)
        # Outward tris, then reversed to inward
        outward = [
            (0, 2, 1), (0, 3, 2),  # bottom (-Z)
            (4, 5, 6), (4, 6, 7),  # top (+Z)
            (0, 1, 5), (0, 5, 4),  # front (-Y)
            (2, 3, 7), (2, 7, 6),  # back (+Y)
            (1, 2, 6), (1, 6, 5),  # right (+X)
            (3, 0, 4), (3, 4, 7),  # left (-X)
        ]
        inward = [(a, c, b) for a, b, c in outward]
        fixed = vo.orient(v, inward)
        P = v[np.asarray(fixed)]
        centre = v.mean(axis=0)
        vol = np.einsum("ij,ij->i", P[:, 0] - centre, np.cross(P[:, 1] - centre, P[:, 2] - centre)).sum()
        self.assertGreater(vol, 0.0)

    def test_open_shell_uses_raycast_and_keeps_outward_faces(self):
        # Open box (missing bottom & one side -> openEdges > 0) with outward winding
        v = np.array([
            [0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0],
            [0, 0, 4], [4, 0, 4], [4, 4, 4], [0, 4, 4],
        ], dtype=np.float64)
        # Open-sided box (missing one side -> openEdges > 0, has floor so top+side rays hit interior)
        open_outward = [
            (0, 2, 1), (0, 3, 2),  # bottom (-Z)
            (4, 5, 6), (4, 6, 7),  # top (+Z)
            (0, 1, 5), (0, 5, 4),  # front (-Y)
            (2, 3, 7), (2, 7, 6),  # back (+Y)
            (1, 2, 6), (1, 6, 5),  # right (+X)
        ]
        res = vo.orient(v, open_outward)
        # Top face normal must remain +Z
        P = v[np.asarray(res[2:4])]
        nz = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])[:, 2]
        self.assertTrue((nz > 0).all(), nz)

        # If given inverted open shell, raycast flips it outward
        open_inward = [(a, c, b) for a, b, c in open_outward]
        res2 = vo.orient(v, open_inward)
        P2 = v[np.asarray(res2[2:4])]
        nz2 = np.cross(P2[:, 1] - P2[:, 0], P2[:, 2] - P2[:, 0])[:, 2]
        self.assertTrue((nz2 > 0).all(), nz2)


class TestBakerBottomFacesRule(unittest.TestCase):
    def test_bake_script_uses_per_building_min_z_and_strict_normal_threshold(self):
        txt = (REPO_ROOT / "scripts" / "bake_vilnius_lod2_textures.py").read_text(encoding="utf-8")
        self.assertIn("bld_min_z", txt)
        self.assertIn("f.normal.z < -0.95", txt)
        self.assertIn("bld_min_z.get(f[bld_layer]", txt)


if __name__ == "__main__":
    unittest.main()
