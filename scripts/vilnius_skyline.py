"""The far skyline of Vilnius: light shapes of the buildings that show from far away, for the 2-6 km the full
building chunks do not reach (vilniuslod2.lua shows them where no full chunk is loaded).

Picked from the Pastatai_3D buildings (data\\lithuania\\pastatai_3d):
  - tall ones: TALL_M (25 m) and up (towers, churches, the TV tower), and
  - ones on high ground: roof HILL_ABOVE_M (30 m) or more above the low ground round them (the 20th percentile of the
    ground under the buildings within ~1 km), at least HILL_MIN_H (12 m) tall.
Each keeps its Pastatai_3D mesh, seated on the LiDAR ground as the chunk bake does, with the chunk bake's plain
materials (vilnius_classifier: the same look as an un-photographed building in the chunks). One shape per 500 m cell
(the chunks' grid): <LOD2_OUT>\\skyline\\vilnius_skyline_<cx>_<cy>.dae + skyline_manifest.json.

No Blender: a few minutes of Python. Run again after new Pastatai_3D data:
    python scripts\\vilnius_skyline.py [--stats]
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import vilnius_paths as vp  # noqa: E402
import vilnius_classifier as vc  # noqa: E402

TALL_M = 25.0
HILL_ABOVE_M = 30.0
HILL_MIN_H = 12.0
REF_RADIUS_M = 1000.0
REF_PCT = 20.0
CELL_M = 500.0
SKIRT_M = 1.5            # walls run this far under the ground (a slope's low side)
FLOOR_HEIGHT_M = 2.9     # (process_vilnius_lod2: the trim sheets' UV scale)
UV_HORIZ_SCALE_M = 6.0
VERSION = 1


def log(*a):
    print(*a, flush=True)


class DTM:
    """The LiDAR ground (data\\lithuania\\terrarium Terrarium tiles), as the chunk bake samples it."""

    def __init__(self, root):
        self.root = root
        self.cache = {}

    def _tile(self, z, tx, ty):
        k = (z, tx, ty)
        if k not in self.cache:
            arr = None
            for ext in ("webp", "png"):
                p = os.path.join(self.root, str(z), str(tx), f"{ty}.{ext}")
                if os.path.isfile(p):
                    try:
                        from PIL import Image
                        a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float64)
                        arr = a[:, :, 0] * 256.0 + a[:, :, 1] + a[:, :, 2] / 256.0 - 32768.0
                    except Exception:
                        arr = None
                    break
            if len(self.cache) > 600:
                self.cache.clear()
            self.cache[k] = arr
        return self.cache[k]

    def sample(self, lat, lon, fallback=100.0):
        for z in (16, 15, 14, 13):
            n = 1 << z
            xf = (lon + 180.0) / 360.0 * n
            yf = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
            tx, ty = int(math.floor(xf)), int(math.floor(yf))
            t = self._tile(z, tx, ty)
            if t is None:
                continue
            h, w = t.shape
            ix = min(w - 1, max(0, int((xf - tx) * w)))
            iy = min(h - 1, max(0, int((yf - ty) * h)))
            return float(t[iy, ix])
        return fallback


def pick(meta, dtm):
    """{bid: (ground_z, info)} of the skyline buildings; and the counts by reason."""
    ids = list(meta)
    lat = np.array([float(meta[b]["lat"]) for b in ids])
    lon = np.array([float(meta[b]["lon"]) for b in ids])
    h = np.array([float(meta[b].get("height_m") or 0.0) for b in ids])
    t0 = time.time()
    ground = np.array([dtm.sample(la, lo) for la, lo in zip(lat, lon)])
    log(f"[skyline] ground under {len(ids)} buildings sampled in {time.time() - t0:.0f} s")
    x = np.radians(lon - vc.ORIGIN_LON) * 6378137.0 * math.cos(math.radians(vc.ORIGIN_LAT))
    y = np.radians(lat - vc.ORIGIN_LAT) * 6378137.0
    cell = CELL_M
    cx, cy = np.floor(x / cell).astype(int), np.floor(y / cell).astype(int)
    by_cell = {}
    for i, k in enumerate(zip(cx, cy)):
        by_cell.setdefault(k, []).append(i)
    r = int(math.ceil(REF_RADIUS_M / cell))
    ref_of = {}
    for k in by_cell:
        idx = [i for dx in range(-r, r + 1) for dy in range(-r, r + 1) for i in by_cell.get((k[0] + dx, k[1] + dy), ())]
        ref_of[k] = float(np.percentile(ground[idx], REF_PCT))
    ref = np.array([ref_of[k] for k in zip(cx, cy)])
    tall = h >= TALL_M
    hill = (~tall) & (h >= HILL_MIN_H) & (ground + h >= ref + HILL_ABOVE_M)
    out = {ids[i]: float(ground[i]) for i in np.where(tall | hill)[0]}
    return out, int(tall.sum()), int(hill.sum())


def load_meshes(meshes_dir, want):
    """{bid: (verts (n, 3), tris (m, 3))} for the wanted buildings (node_*.obj, .npz sidecars when there)."""
    want = set(want)
    out = {}
    for fn in sorted(os.listdir(meshes_dir)):
        if not fn.endswith(".obj"):
            continue
        fp = os.path.join(meshes_dir, fn)
        npz = fp + ".npz"
        if os.path.isfile(npz):
            try:
                z = np.load(npz, allow_pickle=False)
                bids = [str(b) for b in z["bids"]]
                if not want.intersection(bids):
                    continue
                v_all, t_all, f_off = z["verts"], z["tris"], z["f_off"]
                for bi, bid in enumerate(bids):
                    if bid in want:
                        f = t_all[int(f_off[bi]):int(f_off[bi + 1])]
                        if len(f):
                            used, inv = np.unique(f.ravel(), return_inverse=True)
                            out[bid] = (v_all[used].astype(np.float64), inv.reshape(-1, 3))
                continue
            except Exception:
                pass
        verts, cur, faces = [], None, {}
        with open(fp, encoding="utf-8") as f:
            for line in f:
                c = line[:2]
                if c == "v ":
                    p = line.split()
                    verts.append((float(p[1]), float(p[2]), float(p[3])))
                elif c == "o ":
                    b = line[2:].strip()
                    cur = faces.setdefault(b, []) if b in want else None
                elif c == "f " and cur is not None:
                    idx = [int(s.split("/")[0]) - 1 for s in line.split()[1:]]
                    for k in range(1, len(idx) - 1):
                        cur.append((idx[0], idx[k], idx[k + 1]))
        if not faces:
            continue
        va = np.asarray(verts, dtype=np.float64)
        for bid, fl in faces.items():
            if fl:
                f = np.asarray(fl, dtype=np.int64)
                used, inv = np.unique(f.ravel(), return_inverse=True)
                out[bid] = (va[used], inv.reshape(-1, 3))
    return out


def _fmt(a):
    return " ".join(f"{v:.3f}" for v in a.ravel())


def write_dae(path, name, parts):
    """parts: {material: (positions (n, 3), normals (n, 3), uvs (n, 2), colours (n, 4))}, each 3 rows a triangle."""
    mats = sorted(parts)
    geo = []
    for k, m in enumerate(mats):
        P, N, U, C = parts[m]
        gid = f"{name}-{k}"
        n = len(P)
        geo.append(f'''  <geometry id="{gid}" name="{gid}"><mesh>
   <source id="{gid}-p"><float_array id="{gid}-pa" count="{n * 3}">{_fmt(P)}</float_array><technique_common><accessor source="#{gid}-pa" count="{n}" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>
   <source id="{gid}-n"><float_array id="{gid}-na" count="{n * 3}">{_fmt(N)}</float_array><technique_common><accessor source="#{gid}-na" count="{n}" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>
   <source id="{gid}-t"><float_array id="{gid}-ta" count="{n * 2}">{_fmt(U)}</float_array><technique_common><accessor source="#{gid}-ta" count="{n}" stride="2"><param name="S" type="float"/><param name="T" type="float"/></accessor></technique_common></source>
   <source id="{gid}-c"><float_array id="{gid}-ca" count="{n * 4}">{_fmt(C)}</float_array><technique_common><accessor source="#{gid}-ca" count="{n}" stride="4"><param name="R" type="float"/><param name="G" type="float"/><param name="B" type="float"/><param name="A" type="float"/></accessor></technique_common></source>
   <vertices id="{gid}-v"><input semantic="POSITION" source="#{gid}-p"/></vertices>
   <triangles material="{m}-material" count="{n // 3}"><input semantic="VERTEX" source="#{gid}-v" offset="0"/><input semantic="NORMAL" source="#{gid}-n" offset="0"/><input semantic="TEXCOORD" source="#{gid}-t" offset="0" set="0"/><input semantic="COLOR" source="#{gid}-c" offset="0" set="0"/><p>{" ".join(map(str, range(n)))}</p></triangles>
  </mesh></geometry>''')
    effects = "\n".join(f'  <effect id="{m}-effect"><profile_COMMON><technique sid="common"><lambert><diffuse><color sid="diffuse">0.8 0.8 0.8 1</color></diffuse></lambert></technique></profile_COMMON></effect>' for m in mats)
    materials = "\n".join(f'  <material id="{m}-material" name="{m}"><instance_effect url="#{m}-effect"/></material>' for m in mats)
    nodes = "\n".join(f'   <node id="{name}-{k}-node" name="{name}_{k}" type="NODE"><matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix><instance_geometry url="#{name}-{k}" name="{name}_{k}"><bind_material><technique_common><instance_material symbol="{m}-material" target="#{m}-material"><bind_vertex_input semantic="UVMap" input_semantic="TEXCOORD" input_set="0"/></instance_material></technique_common></bind_material></instance_geometry></node>' for k, m in enumerate(mats))
    doc = f'''<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
 <asset><contributor><authoring_tool>vilnius_skyline.py</authoring_tool></contributor><unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset>
 <library_effects>
{effects}
 </library_effects>
 <library_materials>
{materials}
 </library_materials>
 <library_geometries>
{chr(10).join(geo)}
 </library_geometries>
 <library_visual_scenes><visual_scene id="Scene" name="Scene">
{nodes}
 </visual_scene></library_visual_scenes>
 <scene><instance_visual_scene url="#Scene"/></scene>
</COLLADA>
'''
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(doc)
    os.replace(tmp, path)


def building_parts(bid, info, ground, verts, tris, parts):
    """Adds the building's triangles (seated on the ground, flat-shaded, trim-sheet UVs, tint) to parts."""
    cls = vc.classify_building(bid, float(info["lat"]), float(info["lon"]), float(info.get("height_m") or 0.0),
                               year=info.get("statybos_metai"), building_type=info.get("paskirtis", ""))
    v = verts.copy()
    zmin = float(v[:, 2].min())
    v[:, 2] += ground - zmin
    low = v[:, 2] <= ground + 0.35
    v[low, 2] -= SKIRT_M
    P = v[tris]                                           # (m, 3, 3)
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 1e-6
    P, n = P[ok], n[ok] / ln[ok, None]
    roof = n[:, 2] > 0.3
    tint = list(cls["tint"]) + [1.0]
    for is_roof, mname in ((True, cls["roof_mat"]), (False, cls["wall_mat"])):
        sel = roof == is_roof
        if not sel.any():
            continue
        Q = P[sel].reshape(-1, 3)
        N = np.repeat(n[sel], 3, axis=0)
        if is_roof:
            U = Q[:, :2] / UV_HORIZ_SCALE_M
        else:
            horiz = np.where(np.abs(N[:, 1]) >= np.abs(N[:, 0]), Q[:, 0], Q[:, 1])
            U = np.stack([horiz / UV_HORIZ_SCALE_M, Q[:, 2] / FLOOR_HEIGHT_M], axis=1)
        C = np.tile(tint, (len(Q), 1))
        parts.setdefault(mname, []).append((Q, N, U, C))


def main():
    """(the thresholds: module constants, --tall / --hill-above / --hill-min-h override them)"""
    ap = argparse.ArgumentParser(description="The far skyline shapes of Vilnius (tall buildings, buildings on hills)")
    ap.add_argument("--stats", action="store_true", help="only count what would be picked")
    ap.add_argument("--out", default=os.path.join(vp.LOD2_OUT, "skyline"))
    ap.add_argument("--tall", type=float, default=globals()["TALL_M"])
    ap.add_argument("--hill-above", type=float, default=globals()["HILL_ABOVE_M"])
    ap.add_argument("--hill-min-h", type=float, default=globals()["HILL_MIN_H"])
    args = ap.parse_args()
    globals().update(TALL_M=args.tall, HILL_ABOVE_M=args.hill_above, HILL_MIN_H=args.hill_min_h)
    meta_p = os.path.join(vp.PASTATAI_DIR, "metadata.json")
    with open(meta_p, encoding="utf-8") as f:
        meta = json.load(f)
    dtm = DTM(os.path.join(vp.DATA_LT, "terrarium"))
    picked, n_tall, n_hill = pick(meta, dtm)
    log(f"[skyline] {len(picked)} of {len(meta)} buildings: {n_tall} at {TALL_M:g} m or taller, "
        f"{n_hill} on high ground (roof {HILL_ABOVE_M:g} m+ above the low ground round them)")
    t0 = time.time()
    meshes = load_meshes(os.path.join(vp.PASTATAI_DIR, "meshes"), picked)
    n_tri = sum(len(t) for _, t in meshes.values())
    log(f"[skyline] {len(meshes)} meshes read ({n_tri} triangles) in {time.time() - t0:.0f} s")
    cells = {}
    for bid, (verts, tris) in meshes.items():
        c = verts[:, :2].mean(axis=0)
        k = (int(math.floor(c[0] / CELL_M)), int(math.floor(c[1] / CELL_M)))
        cells.setdefault(k, []).append(bid)
    log(f"[skyline] {len(cells)} cells of {CELL_M:g} m, {n_tri / max(1, len(cells)):.0f} triangles each on average")
    if args.stats:
        return 0
    os.makedirs(args.out, exist_ok=True)
    man = {"version": VERSION, "cell_size_m": CELL_M, "tall_m": TALL_M, "hill_above_m": HILL_ABOVE_M, "cells": []}
    for (cx, cy), bids in sorted(cells.items()):
        parts = {}
        for bid in bids:
            verts, tris = meshes[bid]
            building_parts(bid, meta[bid], picked[bid], verts, tris, parts)
        merged = {m: tuple(np.concatenate([p[i] for p in pl]) for i in range(4)) for m, pl in parts.items()}
        name = f"vilnius_skyline_{cx}_{cy}"
        write_dae(os.path.join(args.out, name + ".dae"), name, merged)
        man["cells"].append({"cell": [cx, cy], "file": f"skyline/{name}.dae", "origin_m": [cx * CELL_M, cy * CELL_M],
                             "size_m": CELL_M, "buildings": len(bids),
                             "triangles": int(sum(len(p[0]) for p in merged.values()) // 3)})
    mp = os.path.join(args.out, "skyline_manifest.json")
    with open(mp + ".tmp", "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1)
    os.replace(mp + ".tmp", mp)
    log(f"[skyline] wrote {len(man['cells'])} shapes + {mp}")
    try:  # hand-made landmark looks (the TV tower) on the fresh skyline shapes
        import vilnius_landmarks as vl
        outs = {os.path.normcase(os.path.abspath(os.path.join(args.out, c["file"].split("/")[-1]))) for c in man["cells"]}
        vl.apply_all(os.path.dirname(os.path.abspath(args.out)), only=outs, log=log)
    except Exception as e:
        log(f"[skyline] landmarks patch skipped: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
