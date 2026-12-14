#!/usr/bin/env python3
"""Offline Pass 1 Server Pipeline Verification Gates (round73_pass1_server).
Asserts all 5 Pass 1 gates + clean earthd import + new revisit.code_key().
"""
from __future__ import annotations

import math
import os
import py_compile
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRV_DIR = REPO_ROOT / "server"
sys.path.insert(0, str(SRV_DIR))

# 1. py_compile on all 7 edited server/*.py files
for fn in ("buildings.py", "nerisembankment.py", "roads.py", "roadmesh.py", "grading.py", "dem.py", "vilniussigns.py"):
    py_compile.compile(str(SRV_DIR / fn), doraise=True)
print("[PASS] PY_COMPILE             | all 7 edited server/*.py files compile cleanly")

# 2. Clean earthd import
import buildings, dem, earthd, grading, nerisembankment, revisit, roadmesh, roads, vilniussigns  # noqa: E402
print("[PASS] EARTHD_IMPORT          | earthd and all 7 modified server modules imported cleanly")

# 3. Gate 1: Gediminas hilltop exclusion
assert buildings._is_gediminas_hilltop(54.68695, 25.29097) is True
assert buildings._is_gediminas_hilltop(54.68580, 25.28770) is False  # Cathedral Bell Tower
print("[PASS] GEDIMINAS_EXCLUSION    | hilltop=(54.68695,25.29097) excluded, outside preserved")

# 4. Gate 2: Neris rigid 0.0-deg-roll flat deck + vertical concrete quay wall
test_chunk = {
    "m": "vilnius_walk_trinkeles", "w": 4.0, "tl": 2.5, "p": 20, "layer": "base",
    "embankment_deck": True, "is_promenade": True, "water_z": 86.5, "river_side": 1,
    "n": [[0.0, 0.0, 87.5], [10.0, 2.0, 87.5], [20.0, 5.0, 87.5]],
}
em = nerisembankment.build_deck_meshes([test_chunk], origin=(0.0, 0.0, 0.0))
assert em is not None
P, T, UV, mats, M = em
# Top deck triangles (first 2*(k-1)=4 tris): check cross-slope roll == 0.0 deg
top_tris = T[:4]
p0, p1, p2 = P[top_tris[:, 0]], P[top_tris[:, 1]], P[top_tris[:, 2]]
nn = np.cross(p1 - p0, p2 - p0)
nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
max_roll_deg = float(np.degrees(np.arccos(np.clip(np.abs(nn[:, 2]).min(), 0.0, 1.0))))
min_z = float(P[:, 2].min())
assert max_roll_deg <= 0.1, f"roll={max_roll_deg}"
assert min_z <= 86.5 - 1.49, f"quay min_z={min_z} > water_z-1.5"
print(f"[PASS] NERIS_RIGID_DECK       | max_roll={max_roll_deg:.3f} deg (<=0.1), quay_min_z={min_z:.2f}m (water_z-1.5=85.00m)")

# 5. Gate 3: GV Tunnel twin-bore + center strip + adjoining ramp full-carve
u = np.full((60, 60), 101.0, dtype=np.float64)  # roof parking lot at 101 m
spec_trunk = roads.Spec(9.0, "paved", True, "trunk", True, False, 1, 80, 0.0, False, 2, "asphalt", False, 0, False, False, False)
spec_ramp = roads.Spec(4.0, "paved", True, "service", False, False, 0, 30, 0.0, False, 1, "asphalt", False, 0, False, False, False)
# Twin trunk bores 13.0 m apart (x=-6.5 and x=+6.5) + adjoining ramp at x=+16.0, floor z=93.3 m
xy_a = np.array([[-6.5, -20.0], [-6.5, 0.0], [-6.5, 20.0]])
xy_b = np.array([[+6.5, -20.0], [+6.5, 0.0], [+6.5, 20.0]])
xy_r = np.array([[+16.0, -10.0], [+16.0, 0.0], [+16.0, 10.0]])
z_fl = np.array([93.3, 93.3, 93.3])
parts = [
    ("tun_a", spec_trunk, xy_a, z_fl, False),
    ("tun_b", spec_trunk, xy_b, z_fl, False),
    ("tun_r", spec_ramp, xy_r, z_fl, False),
]
heights = {"tun_a": 5.0, "tun_b": 5.0, "tun_r": 5.0}
mask = roads.tunnel_hole_mask(parts, u, 0.0, 0.0, 1.0, heights=heights)
# Check center stalactite strip (x=0, y=0 -> ix=30, iy=30), both bores (ix=23,36), and ramp (ix=46)
assert mask[30, 30], "center 1.82m stalactite strip NOT carved!"
assert mask[30, 23] and mask[30, 36], "twin bores NOT carved!"
assert mask[30, 46], "adjoining ramp NOT carved!"
print(f"[PASS] GV_TUNNEL_CARVE        | twin bores + 1.82m center strip + adjoining ramp carved ({int(mask.sum())} hole cells)")

# 6. Gate 4: CUP footprint terrain depressions
# Convert CUP (a,b) test points back to (lat, lon)
ang = math.radians(45.5)
ux, uy = math.cos(ang), math.sin(ang)
nx, ny = -uy, ux
ox, oy = 357.6 * ux + 591.9 * nx, 357.6 * uy + 591.9 * ny
def ab_to_ll(a, b):
    gx, gy = ox + a * ux + b * nx, oy + a * uy + b * ny
    la = 54.687157 + math.degrees(gy / 6378137.0)
    lo = 25.279652 + math.degrees(gx / (6378137.0 * math.cos(math.radians(54.687157))))
    return la, lo

pts_ll = [ab_to_ll(30.0, 30.0), ab_to_ll(-20.0, 60.0), ab_to_ll(120.5, 25.0), ab_to_ll(-10.0, 125.0), (54.6800, 25.2800)]
lats = np.array([p[0] for p in pts_ll])
lons = np.array([p[1] for p in pts_ll])
base_z = np.array([106.0, 102.0, 106.0, 103.0, 106.0])
dep_z = grading.apply_vilnius_site_depressions(lats, lons, base_z)
assert dep_z[0] <= 96.70 + 1e-6, f"garage={dep_z[0]}"
assert dep_z[1] <= 96.95 + 1e-6, f"lot={dep_z[1]}"
assert abs(dep_z[2] - 100.80) < 0.05, f"trench={dep_z[2]}"
assert dep_z[3] <= 96.85 + 1e-6, f"sw_corner={dep_z[3]}"
assert dep_z[4] == 106.0, f"outside changed: {dep_z[4]}"
print(f"[PASS] CUP_TERRAIN_DEPRESS    | garage={dep_z[0]:.2f}m, lot={dep_z[1]:.2f}m, trench={dep_z[2]:.2f}m, sw={dep_z[3]:.2f}m, outside={dep_z[4]:.2f}m")

# 7. Gate 5: Lazdynu tiltas C1 deck_heights continuity (max |dZ| == 0.00 m)
ln1 = np.array([[0.0, 0.0], [20.0, 0.0], [50.0, 0.0], [80.0, 0.0], [100.0, 0.0]])
zz = roads.deck_heights([ln1], lambda xy: np.array([104.1 if xy[i, 0] < 50 else 108.5 for i in range(len(xy))]))[0]
dz0, dz1 = abs(float(zz[0]) - 104.1), abs(float(zz[-1]) - 108.5)
assert dz0 < 1e-6 and dz1 < 1e-6, f"end steps: {dz0}, {dz1}"
print(f"[PASS] LAZDYNAI_C1_ENDS       | bridge-to-approach max |dZ| = {max(dz0, dz1):.4f} m (== 0.00 m)")

print(f"\nNEW_REVISIT_CODE_KEY: {revisit.code_key()}")
