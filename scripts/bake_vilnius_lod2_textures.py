"""Phase 2/3 Cycles Raycast Bake: Project 3d.vilnius.lt Miesto realybes modelis (2022 m.)
photomesh onto clean Esamos situacijos pastatai LoD2 geometry for a spatial chunk.

Run via:
    blender --background --python scripts/bake_vilnius_lod2_textures.py -- --chunk-size 250 --chunk-x 3 --chunk-y -2
"""
import argparse
import collections
import json
import math
import os
import struct
import subprocess
import sys
import time

import bmesh
import bpy

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import vilnius_classifier as vc
import process_vilnius_lod2 as pvl
import vilnius_orient as vo_orient
import vilnius_look_rules as vlr

import vilnius_paths as vp  # noqa: E402

ROOT_DIR = vp.ROOT
DEFAULT_PASTATAI = os.path.join(ROOT_DIR, "data", "lithuania", "pastatai_3d")
DEFAULT_I3S = os.path.join(ROOT_DIR, "data", "lithuania", "i3s_vilnius")
DEFAULT_DTM = os.path.join(ROOT_DIR, "data", "lithuania", "terrarium")
DEFAULT_OUT = vp.LOD2_OUT
DEFAULT_TEXCONV = os.path.join(ROOT_DIR, "tools", "texconv.exe")
DEFAULT_VENV_PY = os.path.join(ROOT_DIR, "venv", "Scripts", "python.exe")
DETAIL_NORMAL_VFS = "/assets/materials/tileable/plaster/m_stucco_white/t_stucco_white_nm.normal.png"
# 2026-12-08: a tangent-space normal map baked from the 2022 photomesh's own shape (balconies, recesses, cornices
# lit as relief on the flat LoD2 walls). BNE_VILNIUS_BAKE_NORMALS=0: colour only, as before.
BAKE_NORMALS = os.environ.get("BNE_VILNIUS_BAKE_NORMALS", "1").strip() != "0"
NORMAL_BAKE_STRENGTH = float(os.environ.get("BNE_VILNIUS_NORMAL_STRENGTH", "0.7") or 0.7)
NORMAL_FLIP_G = os.environ.get("BNE_VILNIUS_NORMAL_FLIP_G", "1").strip() != "0"   # DirectX-style, as pastataibld
# A building whose walls / roofs the photomesh rays missed on more than this share falls back to plain materials.
# 2026-12-08: 0.25 -> 0.5. Measured on Old Town chunk 250_4_-2: the 2022 mesh misses ~30% of low walls even where it
# is all there (courtyards, trees, blob-like L-1 walls), so 0.25 sent most buildings to grey; postprocess inpaints the
# missed texels from the hit ones around them. BNE_VILNIUS_MISS_MAX overrides.
MISS_FALLBACK_THRESH = float(os.environ.get("BNE_VILNIUS_MISS_MAX", "0.5") or 0.5)
# A first, wider pass (cage / ray x2) paints what the exact passes then miss: a little blurrier, never grey.
WIDE_FILL = os.environ.get("BNE_VILNIUS_WIDE_FILL", "1").strip() != "0"
# 2026-12-10: per-building look rules (scripts/vilnius_look_rules.py). On: plain buildings (small simple houses, plain
# slabs, poorly covered ones) leave the chunk and go to look_gen/<chunk>.json, which the server's static tiles draw
# with the generator (windows, doors, roof) in the photo's own wall and roof colour. Off (default): as before.
LOOK_RULES = os.environ.get("BNE_VILNIUS_LOOK_RULES", "0").strip() == "1"
GEN_RECORDS = []
# 2026-12-11: every bake writes bake_stats/<chunk>.json (per building: exact photo hit rate, wall / roof median colour,
# fallback, look rule) so vilnius_look_apply.py can re-run the look rules later without Blender. With the rules on, the
# full photo chunk (generator buildings still in) is kept as photo_full/<chunk>.dae before they are cut out.
BAKE_STATS = []
GEN_BLDS = set()
# 2026-12-16: night windows. Each baked chunk also gets <mat>_e.dds, an emissive map of lit windows in the atlas's own
# UV layout (scripts/vilnius_night_mask.py: office strips, flats and stairwells, shopfronts by building class), wired
# into its material dark by day (emissiveFactor 0); the game's vilniuslod2.lua ramps it up from dusk to dawn.
# BNE_VILNIUS_NIGHT=0: no map. BNE_VILNIUS_NIGHT_DIV: the map's size is the atlas's divided by this (2: a quarter of
# the texels; window light needs no photo detail, and BC1 at 1024 px is ~0.7 MB a chunk).
NIGHT_MAPS = os.environ.get("BNE_VILNIUS_NIGHT", "1").strip() != "0"
NIGHT_DIV = max(1, int(os.environ.get("BNE_VILNIUS_NIGHT_DIV", "2") or 2))
NIGHT_CLASS = {"business_curtain": 0}          # (vilnius_night_mask: 0 office, 1 residential, 2 low-rise, 3 mixed)


def epsg3857_to_latlon(mx, my):
    r_earth = 6378137.0
    lon = math.degrees(mx / r_earth)
    lat = math.degrees(2.0 * math.atan(math.exp(my / r_earth)) - math.pi * 0.5)
    return lat, lon


def decode_i3s_buffer0(raw_bytes, obb_center):
    vc_cnt, fc_cnt = struct.unpack_from("<II", raw_bytes, 0)
    expected = 8 + vc_cnt * 32 + fc_cnt * 16
    if len(raw_bytes) != expected:
        raise ValueError(f"Unexpected Buffer 0 length {len(raw_bytes)} != {expected}")
    pos = []
    uv = []
    cx, cy, cz = float(obb_center[0]), float(obb_center[1]), float(obb_center[2])
    pos_off = 8
    uv_off = 8 + vc_cnt * 24
    for i in range(vc_cnt):
        x, y, z = struct.unpack_from("<fff", raw_bytes, pos_off + i * 12)
        u, v = struct.unpack_from("<ff", raw_bytes, uv_off + i * 8)
        pos.append((x + cx, y + cy, z + cz))
        uv.append((u, 1.0 - v))
    return pos, uv


def chunk_names(cx, cy, chunk_size_m):
    tag = "250_" if abs(chunk_size_m - 250.0) < 1.0 else ""
    return f"vilnius_chunk{tag}_{cx}_{cy}", f"vilnius_baked{tag}_{cx}_{cy}"


def assign_all_fallback(dst_obj, bld_meta):
    """Route every building in dst_obj to vanilla BeamNG PBR fallback materials (outside photomesh)."""
    bm = bmesh.new()
    bm.from_mesh(dst_obj.data)
    uv_layer = bm.loops.layers.uv.verify()
    col_layer = bm.loops.layers.color.verify()
    bld_layer = bm.faces.layers.int.get("bld_idx")
    mat_slots = {m.name: i for i, m in enumerate(dst_obj.data.materials)}

    for face in bm.faces:
        b_idx = face[bld_layer] if bld_layer is not None else -1
        info = bld_meta.get(b_idx)
        if info:
            cls = vc.classify_building(
                info["bid"], info["lat"], info["lon"], info["height_m"],
                year=info["year"], building_type=info["btype"],
            )
        else:
            cls = {"wall_mat": "vilnius_wall_urban_plaster", "roof_mat": "vilnius_roof_flat_dark", "tint": (0.85, 0.85, 0.85)}
        wn = face.normal
        is_roof = wn.z > 0.3
        mname = cls["roof_mat"] if is_roof else cls["wall_mat"]
        if mname not in mat_slots:
            mobj = pvl.get_or_create_material(mname)
            mat_slots[mname] = len(dst_obj.data.materials)
            dst_obj.data.materials.append(mobj)
        face.material_index = mat_slots[mname]
        t = cls["tint"]
        rgba = (float(t[0]), float(t[1]), float(t[2]), 1.0)
        for loop in face.loops:
            co = loop.vert.co
            if is_roof:
                u, v = co.x / pvl.UV_HORIZ_SCALE_M, co.y / pvl.UV_HORIZ_SCALE_M
            else:
                horiz = co.x if abs(wn.y) >= abs(wn.x) else co.y
                u, v = horiz / pvl.UV_HORIZ_SCALE_M, co.z / pvl.FLOOR_HEIGHT_M
            loop[uv_layer].uv = (u, v)
            loop[col_layer] = rgba

    bm.to_mesh(dst_obj.data)
    bm.free()
    dst_obj.data.update()


def _chunk_passages(cx, cy, chunk_size_m):
    """The road passages (vilnius_passages.py) near chunk (cx, cy) as local-metre boxes; [] without a passages file."""
    try:
        import vilnius_passages as vp
    except Exception as ex:
        print(f"[bake] passages unavailable: {ex}", flush=True)
        return []
    x0, y0 = cx * chunk_size_m, cy * chunk_size_m
    # (a building is in the chunk by its centre: its footprint reaches past the chunk's edge)
    return vp.boxes_local(vc.latlon_to_local_m, bbox=(x0, y0, x0 + chunk_size_m, y0 + chunk_size_m), margin=150.0)


def _cut_passages(verts, tris, boxes, z_min):
    """(verts, tris, lined): a building with the passages under it cut through; lined None when none touched it."""
    import numpy as np
    import vilnius_passages as vp
    v = np.asarray(verts, np.float64)
    x0, y0, x1, y1 = v[:, 0].min(), v[:, 1].min(), v[:, 0].max(), v[:, 1].max()
    near = [b for b in boxes
            if max(b[0], b[2]) + b[4] + b[6] + b[7] >= x0 and min(b[0], b[2]) - b[4] - b[6] - b[7] <= x1
            and max(b[1], b[3]) + b[4] + b[6] + b[7] >= y0 and min(b[1], b[3]) - b[4] - b[6] - b[7] <= y1]
    if not near:
        return verts, tris, None
    v2, t2, n_cut, lined = vp.cut(v, np.asarray(tris, np.int64), near, float(z_min), with_mask=True)
    if not n_cut:
        return verts, tris, None
    return [tuple(map(float, p)) for p in v2[:, :3]], [tuple(map(int, t)) for t in t2], lined.tolist()


SKIRT_MAX_M = 12.0   # m: a slope deeper than this under one footprint is a DTM fault, not ground


def build_lod2_target_chunk(pastatai_dir, dtm, cx, cy, chunk_size_m, skirt_m, chunk_name, mat_name, atlas_img):
    """Load and DTM-seat all Pastatai_3D LoD2 buildings in chunk (cx, cy) into one target object."""
    meta_path = os.path.join(pastatai_dir, "metadata.json")
    meshes_dir = os.path.join(pastatai_dir, "meshes")
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    bm = bmesh.new()
    bld_layer = bm.faces.layers.int.new("bld_idx")
    pas_layer = bm.faces.layers.int.new("passage")
    bld_meta = {}
    bld_min_z = {}
    n_blds = 0
    passages = _chunk_passages(cx, cy, chunk_size_m)
    n_passage_blds = 0
    for fname in sorted(f for f in os.listdir(meshes_dir) if f.lower().endswith(".obj")):
        for bid, verts, tris in pvl._parse_obj_buildings(os.path.join(meshes_dir, fname)):
            if not verts or not tris:
                continue
            bx = sum(v[0] for v in verts) / len(verts)
            by = sum(v[1] for v in verts) / len(verts)
            if int(math.floor(bx / chunk_size_m)) != cx or int(math.floor(by / chunk_size_m)) != cy:
                continue
            info = meta.get(bid, {})
            lat = float(info.get("lat", vc.ORIGIN_LAT))
            lon = float(info.get("lon", vc.ORIGIN_LON))
            zs = [v[2] for v in verts]
            height_m = float(info.get("height_m", max(zs) - min(zs)))
            z_min = min(zs)
            # 2026-12-08: where the LiDAR tiles have holes (6.3k buildings, mostly the south/east ring) the old 100 m /
            # -32768 m ground sank the buildings out of the photomesh (every ray missed) and out of sight in game.
            # Pastatai_3D heights are absolute and sit within ~0.4 m of the DTM elsewhere: keep them as they are.
            ground_z = dtm.sample(lat, lon, fallback_z=None)
            # 2026-12-23: the LiDAR ground is false under some buildings (Halės turgus stood 7 m too high): the model's own
            # height wins where the two differ by more than vilnius_chunk_heights.LEAST_M
            if ground_z is None or abs(ground_z - z_min) > 1.5:
                ground_z = z_min
            dz = ground_z - z_min
            base_thresh = ground_z + 0.35
            # 2026-12-09: wind this building's faces outward on its own (vilnius_orient) instead of a chunk-wide
            # recalc_face_normals, which turned walls of 617 buildings inside out (they looked hollow in game)
            try:
                tris = vo_orient.orient(verts, tris)
            except Exception as ex:     # keep the source winding (outward for 38,932 of 38,939 buildings)
                print(f"[bake] winding check failed for {bid}: {ex}", flush=True)
            lined = None
            if passages:        # a road tunnel's mouth / a covered road under it: an arch cut through (vilnius_passages)
                verts, tris, lined = _cut_passages(verts, tris, passages, z_min)
                if lined is not None:
                    n_passage_blds += 1

            bld_idx = n_blds
            bld_meta[bld_idx] = {
                "bid": bid,
                "lat": lat,
                "lon": lon,
                "height_m": height_m,
                "year": info.get("statybos_metai", info.get("year")),
                "btype": info.get("building_type", info.get("paskirtis", "")),
                "gz": ground_z,                 # (night windows: the facade's height above its own ground)
                "tz": max(zs) + dz,
            }
            if LOOK_RULES:
                try:
                    mt = vlr.metrics(verts, tris)
                    ring = vlr.base_ring(verts, tris)
                    if ring is None or len(ring) < 3:
                        ring = vlr.rect_ring([(v[0], v[1]) for v in verts])
                    # 2026-12-11 landmark gate (look_overrides.json, OSM landmarks, monumental shapes): photo for good
                    mt["gate"] = vlr.gate(bid, verts, tris, mt, ring)
                    zs_all = [v[2] + dz for v in verts]
                    roof_z = [verts[i][2] + dz for t in tris for i in t
                              if min(verts[k][2] for k in t) > z_min + 1.5]
                    top_z = max(zs_all)
                    eave_z = min(roof_z) if (mt["pitched"] and roof_z) else top_z
                    rla, rlo = vc.local_m_to_latlon(ring[:, 0], ring[:, 1])
                    bld_meta[bld_idx].update(
                        metrics=mt, ground_z=float(ground_z), eave_z=float(eave_z), top_z=float(top_z),
                        ring=[[round(float(a), 7), round(float(b), 7)] for a, b in zip(rla, rlo)])
                except Exception as ex:     # (no rule for this one: it keeps the photo)
                    print(f"[bake] look metrics failed for {bid}: {ex}", flush=True)

            # 2026-12-10: on a slope the centroid's ground left the downhill walls floating: the base goes down to
            # the lowest DTM ground under any of the footprint's base corners (0.3 m under it), at least skirt_m
            low_ground = None
            for vx, vy, vz in verts:
                if vz + dz <= base_thresh:
                    vla, vlo = vc.local_m_to_latlon(vx, vy)
                    g = dtm.sample(float(vla), float(vlo), fallback_z=None)
                    if g is not None and -1000.0 < g < 3000.0 and (low_ground is None or g < low_ground):
                        low_ground = g
            base_floor = min(ground_z - skirt_m, low_ground - 0.3) if low_ground is not None else ground_z - skirt_m
            base_floor = max(base_floor, ground_z - SKIRT_MAX_M)
            bm_verts = []
            for vx, vy, vz in verts:
                nz = vz + dz
                if nz <= base_thresh:
                    nz = min(nz - skirt_m, base_floor)
                bm_verts.append(bm.verts.new((vx, vy, nz)))
            if bm_verts:
                bld_min_z[bld_idx] = min(v.co.z for v in bm_verts)
            for t_i, (a, b, c) in enumerate(tris):
                try:
                    face = bm.faces.new((bm_verts[a], bm_verts[b], bm_verts[c]))
                    face[bld_layer] = bld_idx
                    if lined is not None and lined[t_i]:
                        face[pas_layer] = 1
                except ValueError:
                    pass
            n_blds += 1

    if n_blds == 0 or not bm.faces:
        bm.free()
        return None, {}

    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.01)
    # no recalc_face_normals here (2026-12-09): the faces keep the per-building winding set above; a chunk-wide recalc
    # guessed wrong where buildings touch (inverted walls, roofs deleted below as "bottom" faces)
    bm.normal_update()
    if n_passage_blds:
        print(f"[bake] road passages cut through {n_passage_blds} building(s)", flush=True)
    # P2-A: only cull true ground-floor bottom caps per building (normal.z < -0.95 and z <= bld_min_z + 0.5 m)
    # so upper-story cornices, ledges, and overhanging soffits are never stripped.
    bottom_faces = [
        f for f in bm.faces
        if f.normal.z < -0.95
        and not f[pas_layer]
        and f.calc_center_median().z <= bld_min_z.get(f[bld_layer], -1e9) + 0.5
    ]
    if bottom_faces:
        bmesh.ops.delete(bm, geom=bottom_faces, context="FACES")

    mesh = bpy.data.meshes.new(chunk_name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    mat = bpy.data.materials.new(name=mat_name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = atlas_img
    nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
    nt.nodes.active = tex_node
    mesh.materials.append(mat)

    obj = bpy.data.objects.new(chunk_name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj, bld_meta


def split_wall_and_roof_targets(dst_obj):
    """Create temporary wall-only and roof-only copies sharing dst_obj's exact UV layout."""
    def make_subset(name, keep_roof):
        copy_obj = dst_obj.copy()
        copy_obj.data = dst_obj.data.copy()
        copy_obj.name = name
        bpy.context.collection.objects.link(copy_obj)
        bm = bmesh.new()
        bm.from_mesh(copy_obj.data)
        to_del = [f for f in bm.faces if (f.normal.z > 0.3) != keep_roof]
        if to_del:
            bmesh.ops.delete(bm, geom=to_del, context="FACES")
        bm.to_mesh(copy_obj.data)
        bm.free()
        copy_obj.data.update()
        return copy_obj

    return make_subset("_tmp_walls", False), make_subset("_tmp_roofs", True)


MISS_STATS = {}


def apply_miss_fallback_and_collect_uv_tris(dst_obj, atlas_img, bld_meta):
    """Detect buildings with >25% missed rays (alpha==0), route them to vanilla BeamNG PBR
    fallback materials with world-space 2.9m/floor UVs, and return UV tris of baked faces.
    """
    w, h = atlas_img.size[0], atlas_img.size[1]
    px = atlas_img.pixels[:]

    def sample_alpha(u, v):
        ix = min(w - 1, max(0, int(u * w)))
        iy = min(h - 1, max(0, int(v * h)))
        return px[(iy * w + ix) * 4 + 3]

    bm = bmesh.new()
    bm.from_mesh(dst_obj.data)
    uv_layer = bm.loops.layers.uv.verify()
    col_layer = bm.loops.layers.color.verify()
    bld_layer = bm.faces.layers.int.get("bld_idx")

    # Accumulate (missed_weight, total_weight) per bld_idx
    stats = collections.defaultdict(lambda: [0.0, 0.0])
    cols = collections.defaultdict(lambda: ([], []))     # (wall, roof) sRGB samples per building (LOOK_RULES)
    if bld_layer is not None:
        for face in bm.faces:
            b_idx = face[bld_layer]
            uvs = [loop[uv_layer].uv for loop in face.loops]
            if len(uvs) < 3:
                continue
            area = max(1e-8, face.calc_area())
            u0, v0 = uvs[0][0], uvs[0][1]
            u1, v1 = uvs[1][0], uvs[1][1]
            u2, v2 = uvs[2][0], uvs[2][1]
            pts = (
                (u0, v0), (u1, v1), (u2, v2),
                ((u0 + u1 + u2) / 3.0, (v0 + v1 + v2) / 3.0),
                (0.5 * (u0 + u1), 0.5 * (v0 + v1)),
                (0.5 * (u1 + u2), 0.5 * (v1 + v2)),
                (0.5 * (u2 + u0), 0.5 * (v2 + v0)),
            )
            misses = sum(1 for su, sv in pts if sample_alpha(su, sv) < 0.5)
            if len(cols[b_idx][face.normal.z > 0.3]) < 600:
                for su, sv in pts[3:]:
                    ix = min(w - 1, max(0, int(su * w)))
                    iy = min(h - 1, max(0, int(sv * h)))
                    o = (iy * w + ix) * 4
                    if px[o + 3] >= 0.5:
                        cols[b_idx][face.normal.z > 0.3].append((px[o], px[o + 1], px[o + 2]))
            stats[b_idx][0] += area * (misses / 7.0)
            stats[b_idx][1] += area

    fracs = sorted(mw / tw for mw, tw in stats.values() if tw > 0.0)
    if fracs:
        q = lambda p: fracs[min(len(fracs) - 1, int(p * len(fracs)))]  # noqa: E731
        print(f"[bake] ray misses per building: median {q(0.5):.0%}, p75 {q(0.75):.0%}, p90 {q(0.9):.0%} "
              f"(fallback above {MISS_FALLBACK_THRESH:.0%})", flush=True)
        MISS_STATS.update(median=round(q(0.5), 3), p90=round(q(0.9), 3))
    fallback_blds = set()
    for b_idx, (mw, tw) in stats.items():
        if tw > 0.0 and (mw / tw) > MISS_FALLBACK_THRESH:
            fallback_blds.add(b_idx)

    gen_blds = set()
    if LOOK_RULES:
        n_rule = collections.Counter()
        for b_idx, info in bld_meta.items():
            mt = info.get("metrics")
            if not mt:
                continue
            mw, tw = stats.get(b_idx, (0.0, 0.0))
            hit = 1.0 - (mw / tw) if tw > 0 else 0.0
            look, rule = vlr.choose(mt, vc.classify_district(info["lat"], info["lon"]), hit=hit)
            n_rule[(look, rule)] += 1
            if look != "gen":
                continue
            wall_hex = vlr.median_colour(cols[b_idx][0])
            if wall_hex is None and hit > 0.3:
                continue            # (no colour to keep: the photo stays)
            gen_blds.add(b_idx)
            GEN_RECORDS.append({
                "bid": info["bid"], "lat": info["lat"], "lon": info["lon"], "rule": rule, "hit": round(hit, 3),
                "ring": info["ring"], "ground_z": info["ground_z"], "eave_z": info["eave_z"], "top_z": info["top_z"],
                "pitched": bool(mt["pitched"]),
                "roof_shape": "gabled" if mt["R"] >= 0.85 else "hipped",
                "wall_hex": wall_hex, "roof_hex": vlr.median_colour(cols[b_idx][1]),
                "metrics": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in mt.items()},
            })
        print("[bake] look rules: " + ", ".join(f"rule {r} {l} {n}" for (l, r), n in sorted(n_rule.items(),
              key=lambda x: x[0][1])) + f"; {len(gen_blds)} building(s) to the generator", flush=True)
    fallback_blds -= gen_blds
    GEN_BLDS.update(gen_blds)
    rec_of = {r["bid"]: r for r in GEN_RECORDS}
    for b_idx, info in bld_meta.items():
        mw, tw = stats.get(b_idx, (0.0, 0.0))
        BAKE_STATS.append({
            "bid": info["bid"], "hit": round(1.0 - (mw / tw), 4) if tw > 0 else None,
            "wall_hex": vlr.median_colour(cols[b_idx][0]), "roof_hex": vlr.median_colour(cols[b_idx][1]),
            "n_wall_samples": len(cols[b_idx][0]), "fallback": b_idx in fallback_blds, "gen": b_idx in gen_blds,
            "rule": rec_of.get(info["bid"], {}).get("rule")})

    mat_slots = {m.name: i for i, m in enumerate(dst_obj.data.materials)}
    baked_uv_tris = []

    for face in bm.faces:
        b_idx = face[bld_layer] if bld_layer is not None else -1
        if b_idx in fallback_blds and b_idx in bld_meta:
            info = bld_meta[b_idx]
            cls = vc.classify_building(
                info["bid"], info["lat"], info["lon"], info["height_m"],
                year=info["year"], building_type=info["btype"],
            )
            wn = face.normal
            is_roof = wn.z > 0.3
            mname = cls["roof_mat"] if is_roof else cls["wall_mat"]
            if mname not in mat_slots:
                mobj = pvl.get_or_create_material(mname)
                mat_slots[mname] = len(dst_obj.data.materials)
                dst_obj.data.materials.append(mobj)
            face.material_index = mat_slots[mname]
            t = cls["tint"]
            rgba = (float(t[0]), float(t[1]), float(t[2]), 1.0)
            for loop in face.loops:
                co = loop.vert.co
                if is_roof:
                    u, v = co.x / pvl.UV_HORIZ_SCALE_M, co.y / pvl.UV_HORIZ_SCALE_M
                else:
                    horiz = co.x if abs(wn.y) >= abs(wn.x) else co.y
                    u, v = horiz / pvl.UV_HORIZ_SCALE_M, co.z / pvl.FLOOR_HEIGHT_M
                loop[uv_layer].uv = (u, v)
                loop[col_layer] = rgba
        else:
            for loop in face.loops:
                loop[col_layer] = (1.0, 1.0, 1.0, 1.0)
            if len(face.loops) >= 3:
                uv0 = face.loops[0][uv_layer].uv
                for k in range(1, len(face.loops) - 1):
                    uv1 = face.loops[k][uv_layer].uv
                    uv2 = face.loops[k + 1][uv_layer].uv
                    baked_uv_tris.append([[uv0[0], uv0[1]], [uv1[0], uv1[1]], [uv2[0], uv2[1]]])

    bm.to_mesh(dst_obj.data)
    bm.free()
    dst_obj.data.update()
    return len(fallback_blds), len(bld_meta), baked_uv_tris


def night_class(info):
    """vilnius_night_mask class of a building: office, residential panel block, mixed city block (anything else >= 12 m
    outside the Old Town) or low-rise / Old Town. Pastatai_3D carries no use type, so the classifier's archetype and height decide."""
    cls = vc.classify_building(info["bid"], info["lat"], info["lon"], info["height_m"],
                               year=info["year"], building_type=info["btype"])
    arch = cls["archetype"]
    if arch in NIGHT_CLASS:
        return NIGHT_CLASS[arch]
    bt = (info.get("btype") or "").lower()
    if "office" in bt or "commercial" in bt:
        return 0
    if arch.startswith("soviet_panel"):
        return 1
    if arch != "oldtown_historic" and float(info["height_m"] or 0.0) >= 12.0:
        return 3        # (city blocks, Gedimino pr.: shops on the street, flats above)
    return 2


def collect_night_tris(dst_obj, bld_meta):
    """The baked wall triangles for the night mask: [bld, uv x3, (s, h) x3, facade id] and per building its class,
    seed and height. s is metres along the wall (the face's horizontal tangent), h metres above the building's ground;
    the facade id keeps windows of a building's different walls apart."""
    bm = bmesh.new()
    bm.from_mesh(dst_obj.data)
    uv_layer = bm.loops.layers.uv.verify()
    bld_layer = bm.faces.layers.int.get("bld_idx")
    tris, blds = [], {}
    if bld_layer is None:
        bm.free()
        return tris, blds
    for face in bm.faces:
        if face.material_index != 0 or abs(face.normal.z) >= 0.3 or len(face.loops) < 3:
            continue        # (roofs, fallback buildings' faces: no windows)
        b_idx = face[bld_layer]
        info = bld_meta.get(b_idx)
        if info is None:
            continue
        if b_idx not in blds:
            blds[b_idx] = {"c": night_class(info), "seed": vc._hash_u32(info["bid"], "night") & 0x7FFFFFFF,
                           "top": round(float(info.get("tz", 0.0)) - float(info.get("gz", 0.0)), 2)}
        nx, ny = face.normal.x, face.normal.y
        ln = math.hypot(nx, ny) or 1.0
        nx, ny = nx / ln, ny / ln
        tx, ty = -ny, nx
        # facade: the wall's direction (5 deg steps) and its offset from the origin (0.5 m steps)
        ang = int(round(math.degrees(math.atan2(ny, nx)) / 5.0)) % 72
        off = int(round((face.verts[0].co.x * nx + face.verts[0].co.y * ny) / 0.5))
        fac = (ang * 100003 + off) & 0x7FFFFFFF
        gz = float(info.get("gz", 0.0))
        loops = face.loops
        def corner(lp):
            co = lp.vert.co
            uv = lp[uv_layer].uv
            return (round(uv[0], 6), round(uv[1], 6)), (round(co.x * tx + co.y * ty, 3), round(co.z - gz, 3))
        c0 = corner(loops[0])
        for k in range(1, len(loops) - 1):
            c1, c2 = corner(loops[k]), corner(loops[k + 1])
            tris.append([b_idx, *c0[0], *c1[0], *c2[0], *c0[1], *c1[1], *c2[1], fac])
    bm.free()
    return tris, blds


def write_night_map(dst_obj, bld_meta, mat_name, tex_dir, atlas_size, args):
    """<mat>_e.dds beside the colour atlas; its VFS path, or None (no baked walls / switched off / failed)."""
    if not NIGHT_MAPS:
        return None
    try:
        tris, blds = collect_night_tris(dst_obj, bld_meta)
        if not tris:
            return None
        size = max(256, atlas_size // NIGHT_DIV)
        tri_json = os.path.join(tex_dir, f"{mat_name}_e.tris.json")
        png = os.path.join(tex_dir, f"{mat_name}_e.png")
        with open(tri_json, "w", encoding="utf-8") as f:
            json.dump({"tris": tris, "blds": {str(k): v for k, v in blds.items()}}, f)
        n_cls = collections.Counter(v["c"] for v in blds.values())
        print(f"[bake] night windows: {len(tris)} wall tris, {n_cls.get(0, 0)} office / {n_cls.get(1, 0)} "
              f"residential / {n_cls.get(3, 0)} mixed / {n_cls.get(2, 0)} low-rise buildings, {size} px", flush=True)
        subprocess.run([args.venv_python, os.path.join(SCRIPT_DIR, "vilnius_night_mask.py"), tri_json, png,
                        str(size)], check=True)
        subprocess.run([args.texconv, "-f", "BC1_UNORM_SRGB", "-srgb", "-m", "0", "-y", "-o", tex_dir, png],
                       check=True)
        if os.environ.get("BNE_VILNIUS_NIGHT_KEEP", "").strip() != "1":      # (=1: keep both, to look at)
            os.remove(tri_json)
            os.remove(png)
        return f"/levels/beamng_earth/art/shapes/vilnius_lod2/textures/baked/{mat_name}_e.dds"
    except Exception as ex:  # noqa: BLE001
        print(f"[bake] night window map not written ({ex!r}); no night lights for this chunk", flush=True)
        return None


def strip_gen_buildings(dst_obj):
    """Cut the generator's buildings (GEN_BLDS) out of the chunk (after the full chunk went to photo_full/)."""
    if not GEN_BLDS:
        return
    bm = bmesh.new()
    bm.from_mesh(dst_obj.data)
    bld_layer = bm.faces.layers.int.get("bld_idx")
    if bld_layer is not None:
        gone = [f for f in bm.faces if f[bld_layer] in GEN_BLDS]
        if len(gone) < len(bm.faces):
            bmesh.ops.delete(bm, geom=gone, context="FACES")
        else:                                   # (never an empty chunk: they all stay photo)
            GEN_RECORDS.clear()
            GEN_BLDS.clear()
            for r in BAKE_STATS:
                r["gen"], r["rule"] = False, None
    bm.to_mesh(dst_obj.data)
    bm.free()
    dst_obj.data.update()


def build_photomesh_source(i3s_dir, cx, cy, chunk_size_m):
    """Load Vilnius_mesh_2022 nodes intersecting chunk (cx, cy) into one source object.
    2026-12-08: only the nodes the pipeline chose for the chunk (vilnius_i3s_select: those near a building; the
    list in <i3s>/chunk_nodes/, none = every node), and the mesh built with numpy + foreach_set instead of a Python
    call per vertex (a 500 m chunk held ~8M photomesh vertices). Any error there: the per-vertex path."""
    only = None
    try:
        import vilnius_i3s_select as sel
        only = sel.read_chunk_list(i3s_dir, cx, cy, chunk_size_m)
    except Exception as ex:  # noqa: BLE001
        print(f"[bake] chunk node list unreadable ({ex}); using every node", flush=True)
    if only is not None:
        print(f"[bake] {len(only)} photomesh nodes near buildings (chunk list)", flush=True)
    try:
        return _build_photomesh_source_fast(i3s_dir, cx, cy, chunk_size_m, only)
    except Exception as ex:  # noqa: BLE001
        print(f"[bake] fast photomesh load failed ({ex!r}); per-vertex path", flush=True)
        for o in [o for o in bpy.data.objects if o.name.startswith("photomesh_source")]:
            bpy.data.objects.remove(o, do_unlink=True)
        return _build_photomesh_source_bmesh(i3s_dir, cx, cy, chunk_size_m, only)


def _decode_i3s_np(raw_bytes, obb_center):
    """decode_i3s_buffer0 with numpy: (pos (n,3) EPSG:3857 + z, uv (n,2) with v flipped)."""
    import numpy as np
    vc_cnt, fc_cnt = struct.unpack_from("<II", raw_bytes, 0)
    expected = 8 + vc_cnt * 32 + fc_cnt * 16
    if len(raw_bytes) != expected:
        raise ValueError(f"Unexpected Buffer 0 length {len(raw_bytes)} != {expected}")
    pos = np.frombuffer(raw_bytes, dtype="<f4", count=vc_cnt * 3, offset=8).reshape(-1, 3).astype(np.float64)
    pos += np.asarray([float(obb_center[0]), float(obb_center[1]), float(obb_center[2])])
    uv = np.frombuffer(raw_bytes, dtype="<f4", count=vc_cnt * 2, offset=8 + vc_cnt * 24).reshape(-1, 2).astype(np.float64)
    uv[:, 1] = 1.0 - uv[:, 1]
    return pos, uv


def _local_m_np(mx, my):
    """epsg3857_to_latlon + vc.latlon_to_local_m on arrays."""
    import numpy as np
    r_earth = 6378137.0
    lon = np.degrees(mx / r_earth)
    lat = np.degrees(2.0 * np.arctan(np.exp(my / r_earth)) - math.pi * 0.5)
    ex, ey = vc.latlon_to_local_m(float(lat[0]), float(lon[0]))
    x = np.radians(lon - vc.ORIGIN_LON) * r_earth * math.cos(math.radians(vc.ORIGIN_LAT))
    y = np.radians(lat - vc.ORIGIN_LAT) * r_earth
    if abs(x[0] - ex) > 0.05 or abs(y[0] - ey) > 0.05:
        raise ValueError("vectorised local-metre conversion disagrees with vilnius_classifier")
    return x, y


def _build_photomesh_source_fast(i3s_dir, cx, cy, chunk_size_m, only):
    import numpy as np
    with open(os.path.join(i3s_dir, "spatial_index.json"), encoding="utf-8") as f:
        sidx = json.load(f)
    with open(os.path.join(i3s_dir, "calibration.json"), encoding="utf-8") as f:
        dz_offset = float(json.load(f)["dz_offset_m"])

    x0_c, y0_c = cx * chunk_size_m - 12.0, cy * chunk_size_m - 12.0
    x1_c, y1_c = (cx + 1) * chunk_size_m + 12.0, (cy + 1) * chunk_size_m + 12.0

    mats, cos, uvs, mids = [], [], [], []
    seen = set()
    for nd in sidx["nodes"]:
        g = int(nd["geom_resource"])
        if g in seen or (only is not None and g not in only):
            continue
        ab = nd["aabb_3857"]
        la0, lo0 = epsg3857_to_latlon(ab[0], ab[1])
        la1, lo1 = epsg3857_to_latlon(ab[3], ab[4])
        nx0, ny0 = vc.latlon_to_local_m(la0, lo0)
        nx1, ny1 = vc.latlon_to_local_m(la1, lo1)
        if nx1 < x0_c or nx0 > x1_c or ny1 < y0_c or ny0 > y1_c:
            continue
        gp = os.path.join(i3s_dir, "geom", f"{nd['geom_resource']}.bin")
        tp = os.path.join(i3s_dir, "tex", f"{nd['tex_resource']}.jpg")
        if not (os.path.isfile(gp) and os.path.isfile(tp)):
            continue
        with open(gp, "rb") as f:
            pos, uv = _decode_i3s_np(f.read(), nd["obb_center"])
        ntri = len(pos) // 3
        if ntri == 0:
            continue
        pos, uv = pos[:ntri * 3], uv[:ntri * 3]
        seen.add(g)

        mat_idx = len(mats)
        mat = bpy.data.materials.new(name=f"src_{nd['tex_resource']}")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out_n = nt.nodes.new("ShaderNodeOutputMaterial")
        diff_n = nt.nodes.new("ShaderNodeBsdfDiffuse")
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        img = bpy.data.images.load(tp, check_existing=True)
        img.colorspace_settings.name = "sRGB"
        tex_n.image = img
        nt.links.new(tex_n.outputs["Color"], diff_n.inputs["Color"])
        nt.links.new(diff_n.outputs["BSDF"], out_n.inputs["Surface"])
        mats.append(mat)

        lx, ly = _local_m_np(pos[:, 0], pos[:, 1])
        cos.append(np.column_stack((lx, ly, pos[:, 2] - dz_offset)))
        uvs.append(uv)
        mids.append(np.full(ntri, mat_idx, np.int32))

    mesh = bpy.data.meshes.new("photomesh_source")
    for m in mats:
        mesh.materials.append(m)
    if cos:
        co = np.concatenate(cos).astype(np.float32)
        uv = np.concatenate(uvs).astype(np.float32)
        mid = np.concatenate(mids)
        nv = len(co)
        nf = nv // 3
        mesh.vertices.add(nv)
        mesh.vertices.foreach_set("co", co.ravel())
        mesh.loops.add(nv)
        mesh.loops.foreach_set("vertex_index", np.arange(nv, dtype=np.int32))
        mesh.polygons.add(nf)
        mesh.polygons.foreach_set("loop_start", np.arange(0, nv, 3, dtype=np.int32))
        mesh.polygons.foreach_set("loop_total", np.full(nf, 3, np.int32))
        mesh.polygons.foreach_set("material_index", mid)
        uv_layer = mesh.uv_layers.new(name="UVMap")
        uv_layer.data.foreach_set("uv", uv.ravel())
        mesh.update(calc_edges=True)
        if mesh.validate(verbose=False):
            print("[bake] photomesh source: Blender fixed invalid geometry", flush=True)
    obj = bpy.data.objects.new("photomesh_source", mesh)
    bpy.context.collection.objects.link(obj)
    return obj, len(mats)


def _build_photomesh_source_bmesh(i3s_dir, cx, cy, chunk_size_m, only=None):
    """Load Vilnius_mesh_2022 nodes intersecting chunk (cx, cy) into one source object (per-vertex bmesh: the
    fallback of build_photomesh_source)."""
    with open(os.path.join(i3s_dir, "spatial_index.json"), encoding="utf-8") as f:
        sidx = json.load(f)
    with open(os.path.join(i3s_dir, "calibration.json"), encoding="utf-8") as f:
        dz_offset = float(json.load(f)["dz_offset_m"])

    x0_c, y0_c = cx * chunk_size_m - 12.0, cy * chunk_size_m - 12.0
    x1_c, y1_c = (cx + 1) * chunk_size_m + 12.0, (cy + 1) * chunk_size_m + 12.0

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()
    mats = []
    n_nodes = 0

    for nd in sidx["nodes"]:
        ab = nd["aabb_3857"]
        la0, lo0 = epsg3857_to_latlon(ab[0], ab[1])
        la1, lo1 = epsg3857_to_latlon(ab[3], ab[4])
        nx0, ny0 = vc.latlon_to_local_m(la0, lo0)
        nx1, ny1 = vc.latlon_to_local_m(la1, lo1)
        if nx1 < x0_c or nx0 > x1_c or ny1 < y0_c or ny0 > y1_c:
            continue
        if only is not None and int(nd["geom_resource"]) not in only:
            continue

        gp = os.path.join(i3s_dir, "geom", f"{nd['geom_resource']}.bin")
        tp = os.path.join(i3s_dir, "tex", f"{nd['tex_resource']}.jpg")
        if not (os.path.isfile(gp) and os.path.isfile(tp)):
            continue

        with open(gp, "rb") as f:
            pos_3857, uv_list = decode_i3s_buffer0(f.read(), nd["obb_center"])

        mat_idx = len(mats)
        mat = bpy.data.materials.new(name=f"src_{nd['tex_resource']}")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out_n = nt.nodes.new("ShaderNodeOutputMaterial")
        diff_n = nt.nodes.new("ShaderNodeBsdfDiffuse")
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        img = bpy.data.images.load(tp, check_existing=True)
        img.colorspace_settings.name = "sRGB"
        tex_n.image = img
        nt.links.new(tex_n.outputs["Color"], diff_n.inputs["Color"])
        nt.links.new(diff_n.outputs["BSDF"], out_n.inputs["Surface"])
        mats.append(mat)

        bm_verts = []
        for mx, my, mz in pos_3857:
            la, lo = epsg3857_to_latlon(mx, my)
            lx, ly = vc.latlon_to_local_m(la, lo)
            bm_verts.append(bm.verts.new((lx, ly, mz - dz_offset)))

        ntri = len(bm_verts) // 3
        for t in range(ntri):
            i0, i1, i2 = t * 3, t * 3 + 1, t * 3 + 2
            try:
                face = bm.faces.new((bm_verts[i0], bm_verts[i1], bm_verts[i2]))
                face.material_index = mat_idx
                face.loops[0][uv_layer].uv = uv_list[i0]
                face.loops[1][uv_layer].uv = uv_list[i1]
                face.loops[2][uv_layer].uv = uv_list[i2]
            except ValueError:
                pass
        n_nodes += 1

    mesh = bpy.data.meshes.new("photomesh_source")
    for m in mats:
        mesh.materials.append(m)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    obj = bpy.data.objects.new("photomesh_source", mesh)
    bpy.context.collection.objects.link(obj)
    return obj, n_nodes


def configure_device(scene):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for dev_type in ("OPTIX", "CUDA", "CPU"):
        if dev_type == "CPU":
            scene.cycles.device = "CPU"
            return "CPU"
        prefs.compute_device_type = dev_type
        prefs.refresh_devices()
        if any(d.type == dev_type for d in prefs.devices):
            for d in prefs.devices:
                d.use = (d.type == dev_type)
            scene.cycles.device = "GPU"
            return dev_type
    scene.cycles.device = "CPU"
    return "CPU"


def bake_pass(src_obj, target_obj, cage_extrusion, max_ray_dist, margin, use_clear, bake_type="DIFFUSE"):
    if len(target_obj.data.polygons) == 0:
        return
    scene = bpy.context.scene
    if bake_type == "NORMAL":
        scene.render.bake.normal_space = "TANGENT"
        scene.render.bake.normal_r, scene.render.bake.normal_g, scene.render.bake.normal_b = "POS_X", "POS_Y", "POS_Z"
    scene.render.bake.use_pass_direct = False
    scene.render.bake.use_pass_indirect = False
    scene.render.bake.use_pass_color = True
    scene.render.bake.use_selected_to_active = True
    scene.render.bake.cage_extrusion = cage_extrusion
    scene.render.bake.max_ray_distance = max_ray_dist
    scene.render.bake.margin = margin
    scene.render.bake.use_clear = use_clear

    bpy.ops.object.select_all(action="DESELECT")
    src_obj.select_set(True)
    target_obj.select_set(True)
    bpy.context.view_layer.objects.active = target_obj
    bpy.ops.object.bake(type=bake_type)


def _lock_file(path, timeout=120.0):
    t0 = time.time()
    while True:
        try:
            return os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY), path
        except FileExistsError:
            try:
                if time.time() - os.path.getmtime(path) > 300:   # a crashed holder's leftover
                    os.remove(path)
                    continue
            except OSError:
                pass
            if time.time() - t0 > timeout:
                return None, path
            time.sleep(0.2)


def _unlock_file(lock):
    fd, path = lock
    if fd is not None:
        os.close(fd)
        try:
            os.remove(path)
        except OSError:
            pass


def _set_bake_image(mat, img):
    """Point the target material's active image node (the one Cycles bakes into) at img."""
    nt = mat.node_tree
    node = next((n for n in nt.nodes if n.type == "TEX_IMAGE" and n.image == img), None)
    if node is None:
        node = nt.nodes.new("ShaderNodeTexImage")
        node.image = img
    nt.nodes.active = node


def bake_normals(src_obj, dst_walls, dst_roofs, mat, atlas_img, size, args):
    """Tangent-space normal map of the photomesh's shape into a new image. Misses stay flat. Returns the image."""
    nimg = bpy.data.images.new(name=f"{atlas_img.name}_normal", width=size, height=size, alpha=False)
    nimg.colorspace_settings.name = "Non-Color"
    nimg.generated_color = (0.5, 0.5, 1.0, 1.0)
    try:
        import numpy as np
        flat = np.empty((size * size, 4), np.float32)
        flat[:] = (0.5, 0.5, 1.0, 1.0)
        nimg.pixels.foreach_set(flat.ravel())
    except Exception:  # noqa: BLE001
        nimg.pixels = [0.5, 0.5, 1.0, 1.0] * (size * size)
    _set_bake_image(mat, nimg)
    try:
        print("[bake] Pass N (relief normal map, walls + roofs)...", flush=True)
        bake_pass(src_obj, dst_walls, args.wall_extrusion, args.max_ray_distance, args.margin, False, "NORMAL")
        bake_pass(src_obj, dst_roofs, args.roof_extrusion, args.max_ray_distance, args.margin, False, "NORMAL")
    finally:
        _set_bake_image(mat, atlas_img)
    return nimg


def finish_normal_png(nimg, out_png):
    """Soften the baked normals (NORMAL_BAKE_STRENGTH toward flat: the photomesh is noisy), flip green for the
    game (DirectX-style) and save as a non-colour PNG."""
    import numpy as np
    w, h = nimg.size
    px = np.empty(w * h * 4, np.float32)
    nimg.pixels.foreach_get(px)
    px = px.reshape(-1, 4)
    n = px[:, :3] * 2.0 - 1.0
    n[:, :2] *= NORMAL_BAKE_STRENGTH
    n[:, 2] = np.maximum(n[:, 2], 0.05)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
    if NORMAL_FLIP_G:
        n[:, 1] = -n[:, 1]
    px[:, :3] = n * 0.5 + 0.5
    px[:, 3] = 1.0
    nimg.pixels.foreach_set(px.ravel())
    nimg.filepath_raw = out_png
    nimg.file_format = "PNG"
    nimg.save()


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Cycles raycast bake Vilnius_mesh_2022 -> Pastatai_3D LoD2")
    p.add_argument("--chunk-x", type=int, default=3)
    p.add_argument("--chunk-y", type=int, default=-2)
    p.add_argument("--chunk-size", type=float, default=250.0)
    p.add_argument("--skirt-m", type=float, default=1.5)
    p.add_argument("--atlas-size", type=int, default=2048)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--wall-extrusion", type=float, default=1.5)
    p.add_argument("--roof-extrusion", type=float, default=3.0)
    p.add_argument("--max-ray-distance", type=float, default=8.0)
    p.add_argument("--margin", type=int, default=8)
    p.add_argument("--pastatai-dir", default=DEFAULT_PASTATAI)
    p.add_argument("--i3s-dir", default=DEFAULT_I3S)
    p.add_argument("--dtm-dir", default=DEFAULT_DTM)
    p.add_argument("--output-dir", default=DEFAULT_OUT)
    p.add_argument("--texconv", default=DEFAULT_TEXCONV)
    p.add_argument("--venv-python", default=DEFAULT_VENV_PY)
    p.add_argument("--dds-format", default="", help="BC1_UNORM_SRGB (default lightweight) or BC7_UNORM_SRGB")
    p.add_argument("--zone", default="default", help="Zone name for logging/manifest")
    return p.parse_args(argv)


def main():
    args = parse_args()
    pvl.clear_scene()
    scene = bpy.context.scene
    scene.view_settings.view_transform = "Standard"
    scene.render.engine = "CYCLES"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = False

    dtm = pvl.TerrariumDTMSampler(args.dtm_dir)
    cx, cy = args.chunk_x, args.chunk_y
    chunk_name, mat_name = chunk_names(cx, cy, args.chunk_size)
    dds_format = args.dds_format.strip() or "BC1_UNORM_SRGB"

    atlas_img = bpy.data.images.new(name=mat_name, width=args.atlas_size, height=args.atlas_size, alpha=True)
    atlas_img.colorspace_settings.name = "sRGB"
    atlas_img.pixels.foreach_set([0.0] * (args.atlas_size * args.atlas_size * 4))

    t_align0 = time.time()
    print(f"[bake] Building LoD2 target {chunk_name} ({args.chunk_size:.0f}m, zone={args.zone})...", flush=True)
    dst_obj, bld_meta = build_lod2_target_chunk(
        args.pastatai_dir, dtm, cx, cy, args.chunk_size, args.skirt_m, chunk_name, mat_name, atlas_img
    )
    if dst_obj is None:
        print(f"[bake] {chunk_name}: 0 buildings, skipping.")
        print("[BAKE_METRICS] " + json.dumps({"status": "skipped", "total_blds": 0, "zone": args.zone}))
        return
    print(f"[bake] Target: {len(bld_meta)} LoD2 buildings, {len(dst_obj.data.polygons)} tris", flush=True)

    bpy.ops.object.select_all(action="DESELECT")
    dst_obj.select_set(True)
    bpy.context.view_layer.objects.active = dst_obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.002)
    bpy.ops.object.mode_set(mode="OBJECT")

    print(f"[bake] Loading Vilnius_mesh_2022 source nodes for {chunk_name}...", flush=True)
    src_obj, n_nodes = build_photomesh_source(args.i3s_dir, cx, cy, args.chunk_size)
    dt_load_align = time.time() - t_align0
    print(f"[bake] Source: {n_nodes} I3S nodes, {len(src_obj.data.polygons)} tris", flush=True)

    dt_bake = 0.0
    dev_used = "-"
    dt_inpaint = 0.0
    dt_texconv = 0.0
    dds_path = None
    os.makedirs(args.output_dir, exist_ok=True)

    if n_nodes == 0 or len(src_obj.data.polygons) == 0:
        assign_all_fallback(dst_obj, bld_meta)
        n_fb, n_tot = len(bld_meta), len(bld_meta)
        print(f"[bake] No photomesh coverage for {chunk_name}; routed all {n_tot} buildings to vanilla PBR fallback")
    else:
        dev_used = configure_device(scene)
        dst_walls, dst_roofs = split_wall_and_roof_targets(dst_obj)
        t0 = time.time()
        exact_clear = True
        if WIDE_FILL:
            print("[bake] Pass 0 (wide fill: cage / ray x2, under the exact passes)...", flush=True)
            bake_pass(src_obj, dst_walls, args.wall_extrusion * 2.0, args.max_ray_distance * 2.0, args.margin, use_clear=True)
            bake_pass(src_obj, dst_roofs, args.roof_extrusion * 2.0, args.max_ray_distance * 2.0, args.margin, use_clear=False)
            exact_clear = False
        print(f"[bake] Pass 1/2 (walls: {len(dst_walls.data.polygons)} tris, cage={args.wall_extrusion}m, ray={args.max_ray_distance}m)...", flush=True)
        bake_pass(src_obj, dst_walls, args.wall_extrusion, args.max_ray_distance, args.margin, use_clear=exact_clear)
        print(f"[bake] Pass 2/2 (roofs: {len(dst_roofs.data.polygons)} tris, cage={args.roof_extrusion}m, ray={args.max_ray_distance}m)...", flush=True)
        bake_pass(src_obj, dst_roofs, args.roof_extrusion, args.max_ray_distance, args.margin, use_clear=False)
        normal_img = None
        if BAKE_NORMALS:
            try:
                normal_img = bake_normals(src_obj, dst_walls, dst_roofs, dst_obj.data.materials[0], atlas_img,
                                          args.atlas_size, args)
            except Exception as ex:  # noqa: BLE001
                normal_img = None
                print(f"[bake] relief normal map failed ({ex!r}); colour only", flush=True)
        dt_bake = time.time() - t0
        print(f"[bake] Bake finished on {dev_used} in {dt_bake:.2f}s", flush=True)

        bpy.data.objects.remove(dst_walls, do_unlink=True)
        bpy.data.objects.remove(dst_roofs, do_unlink=True)

        n_fb, n_tot, baked_uv_tris = apply_miss_fallback_and_collect_uv_tris(dst_obj, atlas_img, bld_meta)
        print(f"[bake] Per-building miss check (>25%): {n_fb}/{n_tot} routed to vanilla PBR fallback", flush=True)

        tex_dir = os.path.join(args.output_dir, "textures", "baked")
        os.makedirs(tex_dir, exist_ok=True)
        raw_png = os.path.join(tex_dir, f"{mat_name}.raw.png")
        uv_json = os.path.join(tex_dir, f"{mat_name}.uvtris.json")
        color_png = os.path.join(tex_dir, f"{mat_name}.color.png")

        t_inp0 = time.time()
        atlas_img.filepath_raw = raw_png
        atlas_img.file_format = "PNG"
        atlas_img.save()
        with open(uv_json, "w", encoding="utf-8") as f:
            json.dump(baked_uv_tris, f)

        post_script = os.path.join(SCRIPT_DIR, "postprocess_baked_atlas.py")
        subprocess.run([args.venv_python, post_script, raw_png, uv_json, color_png], check=True)
        os.remove(raw_png)
        os.remove(uv_json)
        dt_inpaint = time.time() - t_inp0

        t_tc0 = time.time()
        subprocess.run([args.texconv, "-f", dds_format, "-srgb", "-m", "0", "-y", "-o", tex_dir, color_png], check=True)
        dt_texconv = time.time() - t_tc0
        dds_path = os.path.join(tex_dir, f"{mat_name}.color.dds")
        normal_vfs = None
        if normal_img is not None:
            try:
                normal_png = os.path.join(tex_dir, f"{mat_name}.normal.png")
                finish_normal_png(normal_img, normal_png)
                subprocess.run([args.texconv, "-f", "BC1_UNORM", "-m", "0", "-y", "-o", tex_dir, normal_png], check=True)
                normal_vfs = f"/levels/beamng_earth/art/shapes/vilnius_lod2/textures/baked/{mat_name}.normal.dds"
            except Exception as ex:  # noqa: BLE001
                print(f"[bake] relief normal map not written ({ex!r}); colour only", flush=True)

        night_vfs = write_night_map(dst_obj, bld_meta, mat_name, tex_dir, args.atlas_size, args)

        mat_json_path = os.path.join(args.output_dir, "main.materials.json")
        lock = _lock_file(mat_json_path + ".lock")   # two Blenders side by side: no lost entries
        mats_json = {}
        if os.path.isfile(mat_json_path):
            with open(mat_json_path, encoding="utf-8") as f:
                mats_json = json.load(f)
        mats_json[mat_name] = {
            "name": mat_name,
            "mapTo": mat_name,
            "class": "Material",
            "persistentId": f"vilnius-{mat_name}",
            "version": 1.5,
            "Stages": [
                {
                    "baseColorMap": f"/levels/beamng_earth/art/shapes/vilnius_lod2/textures/baked/{mat_name}.color.dds",
                    "baseColorFactor": [0.85, 0.85, 0.85, 1.0],
                    "roughnessFactor": 0.92,
                    "metallicFactor": 0.0,
                    "detailNormalMap": DETAIL_NORMAL_VFS,
                    "detailNormalMapStrength": 0.45,
                    "detailScale": [96, 96],
                    "useAnisotropic": True,
                }
            ],
        }
        if normal_vfs:
            st0 = mats_json[mat_name]["Stages"][0]
            st0["normalMap"] = normal_vfs
            st0["normalMapStrength"] = 1.0
            st0["detailNormalMapStrength"] = 0.25    # the real relief carries the wall now; plaster grain stays faint
        if night_vfs:
            # (dark by day: vilniuslod2.lua sets emissiveFactor / emissiveIntensityNits from dusk to dawn. No legacy
            # "emissive": true, which draws the whole material unlit.)
            st0 = mats_json[mat_name]["Stages"][0]
            st0["emissiveMap"] = night_vfs
            st0["emissiveFactor"] = [0, 0, 0]
        tmp = f"{mat_json_path}.tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(mats_json, f, indent=2)
        os.replace(tmp, mat_json_path)
        _unlock_file(lock)

    t_dae0 = time.time()
    dae_path = os.path.join(args.output_dir, f"{chunk_name}.dae")
    full_path = os.path.join(args.output_dir, "photo_full", f"{chunk_name}.dae")
    bpy.ops.object.select_all(action="DESELECT")
    dst_obj.select_set(True)
    bpy.context.view_layer.objects.active = dst_obj
    if LOOK_RULES and BAKE_STATS:       # (the full photo chunk first: the look rules can be re-run / undone from it)
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        bpy.ops.wm.collada_export(filepath=full_path, selected=True, apply_modifiers=True, triangulate=True)
        strip_gen_buildings(dst_obj)
    elif os.path.isfile(full_path):     # (a bake without the rules: the chunk is full again, the old copy is stale)
        os.remove(full_path)
    bpy.ops.wm.collada_export(filepath=dae_path, selected=True, apply_modifiers=True, triangulate=True)
    dt_dae = time.time() - t_dae0
    if BAKE_STATS:
        st_dir = os.path.join(args.output_dir, "bake_stats")
        os.makedirs(st_dir, exist_ok=True)
        st_path = os.path.join(st_dir, f"{chunk_name}.json")
        with open(st_path + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"chunk": chunk_name, "rules": LOOK_RULES, "miss_fallback": MISS_FALLBACK_THRESH,
                       "full_dae": os.path.basename(full_path) if (LOOK_RULES and os.path.isfile(full_path)) else None,
                       "buildings": BAKE_STATS}, f)
        os.replace(st_path + ".tmp", st_path)
    # the generated-look buildings of this chunk (pastataibld.gen_items); an empty list when the rules are off, so a
    # rebake without them takes its buildings back
    gen_dir = os.path.join(args.output_dir, "look_gen")
    os.makedirs(gen_dir, exist_ok=True)
    gen_path = os.path.join(gen_dir, f"{chunk_name}.json")
    if GEN_RECORDS or os.path.isfile(gen_path):
        tmp = f"{gen_path}.tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"chunk": chunk_name, "rules": LOOK_RULES, "buildings": GEN_RECORDS}, f)
        os.replace(tmp, gen_path)

    print(f"[bake] Exported {dae_path} ({os.path.getsize(dae_path)//1024} KB)" + (f" + {dds_path} ({os.path.getsize(dds_path)//1024} KB)" if dds_path else ""))
    metrics = {
        "status": "ok",
        "zone": args.zone,
        "chunk_name": chunk_name,
        "mat_name": mat_name,
        "dds_format": dds_format if dds_path else None,
        "total_blds": n_tot,
        "baked_blds": n_tot - n_fb,
        "fallback_blds": n_fb,
        "load_align_s": round(dt_load_align, 2),
        "cycles_bake_s": round(dt_bake, 2),
        "inpaint_color_s": round(dt_inpaint, 2),
        "texconv_dds_s": round(dt_texconv, 2),
        "dae_export_s": round(dt_dae, 2),
        "device": dev_used,
        "miss_median": MISS_STATS.get("median"),
        "miss_p90": MISS_STATS.get("p90"),
        "photomesh_nodes": n_nodes,
        "dae_path": dae_path,
        "dds_path": dds_path,
    }
    print("[BAKE_METRICS] " + json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
