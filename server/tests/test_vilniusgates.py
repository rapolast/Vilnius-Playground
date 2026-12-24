"""The Vilnius gates and the tunnel stay open in a road tile's building collision (vilniusgates.py)."""
import json
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.dirname(HERE), os.path.join(os.path.dirname(os.path.dirname(HERE)), "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import geotiles                 # noqa: E402
import vilnius_classifier as vc  # noqa: E402
import vilniusgates as vg       # noqa: E402


def box(x0, y0, x1, y1, z0, z1):
    P = np.array([(x, y, z) for z in (z0, z1) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))], np.float64)
    T = np.array([(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7),
                  (2, 7, 6), (3, 0, 4), (3, 4, 7)])
    return P, T


def ray(P, T, o, d, L):
    v = P[T]
    e1, e2 = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]
    p = np.cross(d, e2)
    det = (e1 * p).sum(1)
    ok = abs(det) > 1e-9
    inv = 1 / np.where(ok, det, 1)
    q0 = o - v[:, 0]
    u = (q0 * p).sum(1) * inv
    q = np.cross(q0, e1)
    w, t = (q @ d) * inv, (e2 * q).sum(1) * inv
    return bool((ok & (u >= 0) & (w >= 0) & (u + w <= 1) & (t >= 0) & (t <= L)).any())


class Gates(unittest.TestCase):
    def setUp(self):
        n = 2 ** 17
        import math
        self.frame = geotiles.geobox(int((vc.ORIGIN_LON + 180) / 360 * n), int(
            (1 - math.asinh(math.tan(math.radians(vc.ORIGIN_LAT))) / math.pi) / 2 * n)).frame
        e, nn, _u = self.frame.geodetic_to_enu(np.array([vc.ORIGIN_LAT]), np.array([vc.ORIGIN_LON]), np.zeros(1))
        self.o = np.array([float(e[0]), float(nn[0])])          # local (0, 0) in the tile's frame
        self.dir = tempfile.TemporaryDirectory()
        self.file = os.path.join(self.dir.name, "g.json")
        os.environ["BNE_VILNIUS_GATES_FILE"] = self.file

    def tearDown(self):
        os.environ.pop("BNE_VILNIUS_GATES_FILE")
        self.dir.cleanup()

    def mesh(self):
        P, T = box(-10, -6, 10, 6, 99, 112)
        P[:, :2] += self.o
        return (P.astype(np.float32), np.zeros((8, 2), np.float32), T.astype(np.int32), np.zeros(12, np.int32), ["m"],
                np.full((8, 4), 128, np.uint8))

    def write(self, **k):
        with open(self.file, "w") as f:
            json.dump({"version": 1, "gates": [], "lifts": [], **k}, f)

    def open_at(self, m, z=101.5):
        return not ray(np.asarray(m[0], float), np.asarray(m[2]), np.array([self.o[0], self.o[1] - 9, z]),
                       np.array([0., 1., 0.]), 18)

    def test_gate(self):
        m = self.mesh()
        self.assertFalse(self.open_at(m))
        self.write(gates=[{"id": "a", "g": 100.0, "half": 1.75, "h": 3.6, "test_xy": [[0, -7], [0, 7]],
                           "boxes": [[0, -8, 0, 8, 1.75, 3.6, 0, 0]]}])
        c = vg.cut_collider(self.frame, m, 0.0, 0.0)
        self.assertTrue(self.open_at(c))
        self.assertFalse(self.open_at(c, 105.0))                # (the house over the gate stays)
        self.assertEqual([np.asarray(a).dtype for a in (c[0], c[1], c[2], c[3], c[5])],
                         [np.asarray(a).dtype for a in (m[0], m[1], m[2], m[3], m[5])])
        self.assertEqual(len(c[2]), len(c[3]))
        self.assertEqual(len(c[0]), len(c[5]))

    def test_lift(self):
        m = self.mesh()
        self.write(lifts=[{"id": "t", "z": 105.0, "poly": [[-3, -20], [3, -20], [3, 20], [-3, 20]]}])
        c = vg.cut_collider(self.frame, m, 0.0, 0.0)
        self.assertTrue(self.open_at(c, 104.5))
        self.assertFalse(self.open_at(c, 105.5))

    def test_untouched(self):
        m = self.mesh()
        self.assertIs(vg.cut_collider(self.frame, m, 0.0, 0.0), m)          # no file
        self.write(gates=[{"id": "a", "g": 100.0, "half": 1.75, "h": 3.6, "test_xy": [[50, -7], [50, 7]],
                           "boxes": [[50, -8, 50, 8, 1.75, 3.6, 0, 0]]}])
        self.assertIs(vg.cut_collider(self.frame, m, 0.0, 0.0), m)          # a gate elsewhere


if __name__ == "__main__":
    unittest.main()
