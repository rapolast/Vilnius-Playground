"""P3-A (2026-12-12): scripts/qc_vilnius_3d_data.py on small synthetic chunks (no game files needed)."""
import json
import os
import shutil
import sys
import tempfile
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "scripts"))
import qc_vilnius_3d_data as qc  # noqa: E402

MAT = "vilnius_baked250__0_0"


class FlatGround:
    """A stand-in for qc.Ground: flat ground at z (NaN-free)."""

    def __init__(self, z=100.0):
        self.z = z

    def at_grid(self, x, y):
        return np.full(np.atleast_1d(x).shape, self.z, np.float64)


def box(x0, y0, z0, w=10.0, d=10.0, h=10.0):
    """A closed box: 8 corners, 12 triangles; every face gets a 0.1 x 0.1 UV square (so w = 10 m -> 0.1 UV)."""
    P = np.array([[x0, y0, z0], [x0 + w, y0, z0], [x0 + w, y0 + d, z0], [x0, y0 + d, z0],
                  [x0, y0, z0 + h], [x0 + w, y0, z0 + h], [x0 + w, y0 + d, z0 + h], [x0, y0 + d, z0 + h]])
    quads = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7), (0, 3, 2, 1)]
    T, UVt, UV = [], [], []
    for k, (a, b, c, e) in enumerate(quads):
        u0, v0 = 0.1 * (k % 5) + 0.05, 0.1 * (k // 5) + 0.05
        base = len(UV)
        UV += [(u0, v0), (u0 + 0.1, v0), (u0 + 0.1, v0 + 0.1), (u0, v0 + 0.1)]
        T += [(a, b, c), (a, c, e)]
        UVt += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    return P, np.array(T), np.array(UV), np.array(UVt)


def write_dae(path, P, T, UV, UVt, mat=MAT + "-material"):
    p = np.stack([T, UVt], -1).reshape(-1)
    txt = f"""<?xml version="1.0"?><COLLADA><library_geometries><geometry id="g"><mesh>
<source id="g-positions"><float_array id="g-positions-array" count="{P.size}">{' '.join(map(str, P.ravel()))}</float_array></source>
<source id="g-map-0"><float_array id="g-map-0-array" count="{UV.size}">{' '.join(map(str, UV.ravel()))}</float_array></source>
<vertices id="g-vertices"><input semantic="POSITION" source="#g-positions"/></vertices>
<triangles material="{mat}" count="{len(T)}"><input semantic="VERTEX" source="#g-vertices" offset="0"/>
<input semantic="TEXCOORD" source="#g-map-0" offset="1" set="0"/><p>{' '.join(map(str, p))}</p></triangles>
</mesh></geometry></library_geometries></COLLADA>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.lod2 = os.path.join(self.tmp, "lod2")
        os.makedirs(os.path.join(self.lod2, "textures", "baked"))
        self.pt = {"root": self.tmp, "lod2": self.lod2, "lt": os.path.join(self.tmp, "lt")}
        self.chunk = {"id": "250_0_0", "file": "vilnius_chunk250__0_0.dae", "zone": "old_town", "origin": [0, 0],
                      "size": 250}

    def atlas(self, size):
        from PIL import Image
        Image.new("RGB", (size, size), (120, 110, 100)).save(
            os.path.join(self.lod2, "textures", "baked", MAT + ".color.png"))

    def run_chunk(self, z0=100.0, atlas=1024, ground=100.0):
        P, T, UV, UVt = box(20.0, 30.0, z0)
        write_dae(os.path.join(self.lod2, self.chunk["file"]), P, T, UV, UVt)
        self.atlas(atlas)
        out = qc.Out()
        qc.check_chunk(self.pt, self.chunk, FlatGround(ground), out, types.SimpleNamespace())
        return {r["check"]: r for r in out.rows}, out


class Geometry(unittest.TestCase):
    def test_grid_round_trip(self):
        x, y = qc.grid_xy(54.68135, 25.27729)
        la, lo = qc.grid_latlon(x, y)
        self.assertAlmostEqual(float(la), 54.68135, places=9)
        self.assertAlmostEqual(float(lo), 25.27729, places=9)
        self.assertAlmostEqual(float(x), -152.6, delta=1.0)     # (the Pylimo repro point, grid -152, -646)
        self.assertAlmostEqual(float(y), -645.6, delta=1.0)

    def test_weld_and_components(self):
        P, T, _, _ = box(0, 0, 0)
        P2, T2, _, _ = box(50, 0, 0)
        PP = np.vstack([P, P2, P[:1] + 0.005])              # (a duplicate within 2 cm welds to corner 0)
        TT = np.vstack([T, T2 + 8])
        wid = qc.weld(PP)
        self.assertEqual(wid[16], wid[0])
        roots = qc.components(wid[TT], int(wid.max()) + 1)
        self.assertEqual(len(set(roots[np.unique(wid[TT])])), 2)

    def test_read_dae(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        P, T, UV, UVt = box(0, 0, 0)
        write_dae(os.path.join(d, "c.dae"), P, T, UV, UVt)
        P_, UV_, tris = qc.read_dae(os.path.join(d, "c.dae"))
        np.testing.assert_allclose(P_, P)
        np.testing.assert_allclose(UV_, UV)
        self.assertEqual(tris[0][0], MAT + "-material")
        np.testing.assert_array_equal(tris[0][1], T)
        np.testing.assert_array_equal(tris[0][2], UVt)


class Chunk(Base):
    def test_atlas_size_png(self):
        self.atlas(512)
        self.assertEqual(qc.atlas_size(self.lod2, MAT), (512, 512))

    def test_texel_pass_and_fail(self):
        rows, _ = self.run_chunk(atlas=1024)            # 0.1 UV over 10 m at 1024 px -> 10.2 px/m
        self.assertEqual(rows["texel"]["status"], "PASS")
        self.assertAlmostEqual(rows["texel"]["px_m"], 10.24, delta=0.1)
        self.assertEqual(rows["texel"]["stretch"], 0.0)
        rows, out = self.run_chunk(atlas=512)           # 5.1 px/m < 8 in the Old Town
        self.assertEqual(rows["texel"]["status"], "FAIL")
        self.assertTrue(out.failed)

    def test_texel_outside_old_town_warns(self):
        self.chunk["zone"] = "snipiskes"
        rows, _ = self.run_chunk(atlas=256)             # 2.6 px/m < 4
        self.assertEqual(rows["texel"]["status"], "WARN")

    def test_bases(self):
        rows, _ = self.run_chunk(z0=100.0)
        self.assertEqual(rows["bases"]["status"], "PASS")
        rows, _ = self.run_chunk(z0=100.5)              # floats 0.5 m > 0.30
        self.assertEqual(rows["bases"]["status"], "FAIL")
        self.assertEqual(rows["bases"]["examples"][0]["kind"], "float")
        rows, _ = self.run_chunk(z0=98.5)               # buried 1.5 m > 1.0: hidden foundation, WARN only
        self.assertEqual(rows["bases"]["status"], "WARN")

    def test_gen_leftovers(self):
        os.makedirs(os.path.join(self.lod2, "look_gen"))
        ring = [[float(v) for v in qc.grid_latlon(x, y)] for x, y in ((19, 29), (31, 29), (31, 41), (19, 41))]
        gp = os.path.join(self.lod2, "look_gen", "vilnius_chunk250__0_0.json")
        with open(gp, "w", encoding="utf-8") as f:
            json.dump({"buildings": [{"bid": "bld_1", "ring": ring, "ground_z": 100.0}]}, f)
        rows, _ = self.run_chunk()
        self.assertEqual(rows["gen_leftovers"]["status"], "WARN")
        far = [[float(v) for v in qc.grid_latlon(x, y)] for x, y in ((119, 29), (131, 29), (131, 41), (119, 41))]
        with open(gp, "w", encoding="utf-8") as f:
            json.dump({"buildings": [{"bid": "bld_1", "ring": far, "ground_z": 100.0}]}, f)
        rows, _ = self.run_chunk()
        self.assertEqual(rows["gen_leftovers"]["status"], "PASS")


class PhotobldOff(Base):
    def bat(self, *lines):
        with open(os.path.join(self.tmp, "run_vilnius.bat"), "w", encoding="utf-8", newline="\r\n") as f:
            f.write("@echo off\n" + "\n".join(lines) + "\n")
        out = qc.Out()
        qc.check_photobld(self.pt, out)
        return out.rows[0]["status"]

    def test_static_passes(self):
        self.assertEqual(self.bat('set "BNE_VILNIUS_LOD2_STATIC=1"', 'set "BNE_FACADE_I3S_DIR=x"'), "PASS")

    def test_raw_photomesh_buildings_fail(self):
        self.assertEqual(self.bat('set "BNE_FACADE_I3S_DIR=x"'), "FAIL")

    def test_missing_bat_warns(self):
        out = qc.Out()
        qc.check_photobld(self.pt, out)
        self.assertEqual(out.rows[0]["status"], "WARN")


if __name__ == "__main__":
    unittest.main()
