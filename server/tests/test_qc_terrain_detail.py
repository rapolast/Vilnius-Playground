"""Unit tests for scripts/qc_terrain_detail.py."""
import copy
import json
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import qc_terrain_detail as qc  # noqa: E402


class TestQCTerrainDetail(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_data = json.loads(qc.DEFAULT_MATERIALS_JSON.read_text(encoding="utf-8"))

    def test_live_materials_schema_passes(self):
        self.assertEqual(qc.check_materials_schema(self.base_data), [])

    def test_non_divisor_detail_size_fails(self):
        bad = copy.deepcopy(self.base_data)
        bad["bngEarthGroundGrass"]["baseColorDetailTexSize"] = 3
        errs = qc.check_materials_schema(bad)
        self.assertTrue(any("does not evenly divide 128" in e for e in errs), errs)

    def test_dds_in_terrain_material_fails(self):
        bad = copy.deepcopy(self.base_data)
        bad["bngEarthGroundGrass"]["normalDetailTex"] = "/levels/beamng_earth/art/terrains/foo.dds"
        errs = qc.check_materials_schema(bad)
        self.assertTrue(any("GBitmap requires PNG" in e for e in errs), errs)

    def test_neutral_mean_gate(self):
        ok_img = np.full((64, 64, 3), 128, dtype=np.uint8)
        self.assertEqual(qc.check_neutral_mean(ok_img, "ok"), [])
        shifted = np.full((64, 64, 3), 150, dtype=np.uint8)
        errs = qc.check_neutral_mean(shifted, "shifted")
        self.assertEqual(len(errs), 3)

    def test_seamless_edges_gate(self):
        smooth = np.full((64, 64, 3), 128, dtype=np.uint8)
        errs, tb, lr = qc.check_seamless_edges(smooth, "smooth")
        self.assertEqual(errs, [])
        self.assertEqual(tb, 0.0)
        self.assertEqual(lr, 0.0)

        seamed = np.zeros((64, 64, 3), dtype=np.uint8)
        seamed[-1, :, :] = 255
        errs, tb, _ = qc.check_seamless_edges(seamed, "seamed")
        self.assertTrue(any("top/bottom seam diff" in e for e in errs), errs)
        self.assertGreater(tb, qc.SEAM_DIFF_MAX)


if __name__ == "__main__":
    unittest.main()
