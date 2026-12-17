"""Road surface wear (the user, 2026-11-10: "lets use as many assets as needed to give this world detail and
variety"): the stock maps' wear decals on our paved roads, as pieces of the tile's road mesh (no objects of their own).

Real roads first (Mapillary 2026-11-10, docs/research/streetview/wear_*): Iowa's concrete US-30 shows its transverse
slab joints every ~5 m, a joint between the lanes and darker slabs; Baltimore's streets new black asphalt with grey
utility patches, a manhole cover in a lane; Munich's streets darker wheel paths and patched rectangles. The stock maps
(game_assets/level_usage) draw this with 252 DecalRoad materials; a DecalRoad is an object each (a frame cost), so the
pieces here go into the tile's one road mesh instead, a handful of materials reused everywhere:

  bne_wear_tread    tyre polish along the lanes (tread_marks_worn), tertiary roads and up
  bne_wear_sealed   a tar-sealed crack network (AsphaltRoad_joint_01's), maintained roads of middling age
  bne_wear_cracks   alligator cracking in a wheel path (m_asphalt_cracks_02's), poor surfaces
  bne_crack_line    one crack / joint line (road_crack's): a concrete road's slab joints across and its lane joints,
                    the paving joint along an old two-way road, transverse cracks out of town
  bne_spot_patch    repair patches (the asphalt_patches atlas: 8 shapes)
  bne_spot_pothole  potholes (the m_asphalt_pothole_decal atlas: 4), the worst surfaces only
  bne_spot_manhole  manhole covers and small lids (Italy's ground parts atlas), town streets
  bne_spot_oil      oil spots (oilstains) in a parking lot's stalls and down service roads

Our materials (roadwear.materials.json) point at the stock textures under /assets. The strips fade in and out at
their ends through the fade uv the dirt strips use (roadmesh FADE_PREFIX, the opacity detail map on the second uv).

The layout is native (earthfast.wear_plan, roadwear.rs): deterministic per road (its id's seed, distances along its
whole centre line), cut at the other carriageways. The condition of a surface comes from OpenStreetMap's smoothness
where mapped, else a seeded value by class, varied per 250 m stretch.

A curbless rural road's asphalt edge is the stock grassy one (roads.GRASS_EDGE_DECAL, m_road_edge_dirt_grass) instead
of gravel and dirt where the land cover beside it is grass, crops or woods (verges; the Iowa and Maryland photos:
grass to the asphalt on the minor roads, gravel shoulders on the highways).

In the autumn (season.amounts_for: the server's --season, "auto" = today's date at the place, either hemisphere)
fallen leaves (bne_spot_leaves, m_fallen_leaves_decal) lie along the edges where trees stand beside the road (WorldCover
tree cover at the verge), as many as the season's fall amount (quantized to quarters: the revisit keys, wear_key).

Tiers (the settings' road detail, BNE_ROAD_WEAR overrides): 0 none, 1 tyre polish, concrete joints and grassy edges
(three materials at most: low-end machines), 2 everything. The road tiles' wear argument is {"tier", "season"}
(earthd.Server.wear_arg) or a tier alone.
"""
import hashlib
import math
import os

import numpy as np

TIERS = {"off": 0, "basic": 1, "full": 2}
ENV_TIER = TIERS.get(os.environ.get("BNE_ROAD_WEAR", "").strip().lower())   # (None: the setting's)
DEFAULT_TIER = 2
CUT_MARGIN = 0.5            # m past another carriageway's edge a piece stops (roads.CUT_MARGIN)
NA = 15                     # roadwear.rs attrs columns

K_TREAD, K_SEALED, K_CRACKS, K_LINE, K_ACROSS, K_PATCH, K_POTHOLE, K_MANHOLE, K_OIL, K_LEAVES = range(10)
# kind -> look (layer: roadmesh.LIFT; "p": the DecalRoad priority, unused in a mesh); strips with "fade" carry
# s0 / s1 / slen / fends (roadmesh._fade_uv); "feather": 0 leaves out the strip's side rows (its texture is soft)
LOOKS = {
    K_TREAD: {"m": "bne_wear_tread", "p": 9, "layer": "wear", "fade": True, "feather": 0},
    K_SEALED: {"m": "bne_wear_sealed", "p": 9, "layer": "wear2", "fade": True},
    K_CRACKS: {"m": "bne_wear_cracks", "p": 9, "layer": "wear2", "fade": True},
    K_LINE: {"m": "bne_crack_line", "p": 8, "layer": "wline"},
    K_ACROSS: {"m": "bne_crack_line", "p": 8, "layer": "wline"},
    K_PATCH: {"m": "bne_spot_patch", "p": 8, "layer": "spot"},
    K_POTHOLE: {"m": "bne_spot_pothole", "p": 8, "layer": "spot"},
    K_MANHOLE: {"m": "bne_spot_manhole", "p": 8, "layer": "spot"},
    K_OIL: {"m": "bne_spot_oil", "p": 8, "layer": "spot"},
    K_LEAVES: {"m": "bne_spot_leaves", "p": 8, "layer": "spot"},
}
# The road revamp v2's surface overlays (P1c, BNE_SURFACE_V2: roadmesh.SURFACE_V2; the user, studying the stock maps:
# "they use that 2nd layer alot to both add more texture to the roads and to hide seems between the road and diffrent
# terrain"): earthfast.surface_plan's pieces (roadwear.rs) over 70-90 % of the asphalt as in the stock maps. The surface
# variation (the stock AsphaltRoad_variation textures: faint mottling and streaks, 5-24 % opaque) in 5-9 m strips about
# 50 m long, 10 m end fades, texture length about 100 m, running on through the junction mouths; tyre wear (the stock
# tread_marks_worn at its stock tint and opacity: ours at full brightness and opacity were the "very bright" bands of
# 2026-11-11) up to 4-5 m wide on the lane centres, capped at one lane on urban surface streets in 40-60 m runs with 5-20 m fades, in place of K_TREAD; repair patch strips
# (the stock road_patches1 strip) about 8 a km, 15-40 m long, half of them with a joint line across each end. Their
# materials (roadwear.materials.json) write no depth: roadmesh.v2_rank orders them.
SURFACE_V2 = os.environ.get("BNE_SURFACE_V2", "off").strip().lower() in ("on", "1", "yes", "true")
K_VAR1, K_VAR2, K_TREAD2, K_PATCH2 = 10, 11, 12, 13
LOOKS_V2 = {
    K_VAR1: {"m": "bne_wear_var_01", "p": 5, "layer": "var", "fade": True, "feather": 0},
    K_VAR2: {"m": "bne_wear_var_02", "p": 5, "layer": "var", "fade": True, "feather": 0},
    K_TREAD2: {"m": "bne_wear_tread2", "p": 9, "layer": "wear", "fade": True, "feather": 0},
    K_PATCH2: {"m": "bne_wear_patchstrip", "p": 7, "layer": "patch", "fade": True, "feather": 0},
}
MATERIALS = tuple(sorted({v["m"] for v in LOOKS.values()}
                         | ({v["m"] for v in LOOKS_V2.values()} if SURFACE_V2 else set())))     # (prewarm.py)
# The full-lane strips (tyre polish, sealed and alligator crack networks) are left out for now (the user, in game at
# Fells Point 2026-11-11: "the extra road decals look out of place and very bright"): in the road mesh their stock
# opacity maps did not shape them (whole bright bands across each lane; darkened, uniform brown bands like rails).
# BNE_WEAR_STRIPS=on draws them (for reworking the materials); the spots and crack lines stay.
STRIPS_ON = os.environ.get("BNE_WEAR_STRIPS", "off").strip().lower() == "on"
STRIP_KINDS = (K_TREAD, K_SEALED, K_CRACKS, K_MANHOLE)   # (the manhole covers too: bright white discs in game)
# With the v2 surface overlays (SURFACE_V2) the full-lane strips are left out even with BNE_WEAR_STRIPS=on: the v2
# lane-centre wear replaces the polish, its variation and repair patch strips the sealed and crack networks. Drawn
# too, the sealed / crack strips lay over the v2 pieces on the same lanes 0.2 mm apart (Revamped roads + Wear strips,
# 2026-11-19: +1,030 m2 of overlays within 1 mm of another's at Fells Point, 380 m2 at the Queensboro Bridge, 20 more
# samples under the ground at the Stelvio, markprobe): two wear layers on one lane. The manhole covers stay.
V2_REPLACES = (K_TREAD, K_SEALED, K_CRACKS)


def _grid(cols, rows):
    """Atlas cells (u0, v0, u1, v1), row 0 at the top (the shape's v runs up from the sheet's bottom:
    markings.arrow_quad)."""
    out = []
    for r in range(rows):
        for c in range(cols):
            v1 = 1.0 - r / rows
            out.append((c / cols, v1 - 1.0 / rows, (c + 1) / cols, v1))
    return tuple(out)


# the manhole sheet: square cover, round cover, plate (three quarters), and the bottom right quarter's four lids
_SMALL = tuple((0.5 + u0 / 2, v0 / 2, 0.5 + u1 / 2, v1 / 2) for u0, v0, u1, v1 in _grid(2, 2))
CELLS = {
    K_PATCH: _grid(4, 2),
    K_POTHOLE: _grid(2, 2),
    K_MANHOLE: ((0.0, 0.5, 0.5, 1.0), (0.5, 0.5, 1.0, 1.0), (0.0, 0.0, 0.5, 0.5)) + _SMALL,
    K_OIL: ((0.0, 0.0, 1.0, 1.0),),
    K_LEAVES: ((0.0, 0.0, 1.0, 1.0),),
}
CLASS_CODE = {"motorway": 0, "trunk": 1, "primary": 2, "secondary": 3, "tertiary": 4, "residential": 5,
              "unclassified": 5, "living_street": 5, "service": 6}
# OpenStreetMap smoothness -> condition (0 ruined .. 1 new)
SMOOTHNESS = {"excellent": 0.95, "good": 0.75, "intermediate": 0.45, "bad": 0.2, "very_bad": 0.1, "horrible": 0.04,
              "very_horrible": 0.02, "impassable": 0.0}


def tier_of(setting):
    """The tier for a setting value ('off' / 'basic' / 'full', a number, a wear argument {"tier", "season"}, None:
    DEFAULT_TIER); BNE_ROAD_WEAR wins."""
    if ENV_TIER is not None:
        return ENV_TIER
    if isinstance(setting, dict):
        setting = setting.get("tier")
    if setting is None:
        return DEFAULT_TIER
    if isinstance(setting, str):
        return TIERS.get(setting.strip().lower(), DEFAULT_TIER)
    try:
        return int(np.clip(int(setting), 0, 2))
    except (TypeError, ValueError):
        return DEFAULT_TIER


FALL_STEP = 0.25            # the fall amount's quantum (the revisit keys change at most four times a season)
WINTER_LEAVES = 0.5         # the fallen leaves in a bare winter, of a full fall's


def fall_of(wear, lat):
    """The season's fall amount (0..1, FALL_STEP steps) for a wear argument at latitude lat: its "season" mode
    (season.amounts_for; "off" without one)."""
    mode = wear.get("season", "off") if isinstance(wear, dict) else "off"
    if mode in (None, "off", "summer"):
        return 0.0
    import season
    a = season.amounts_for(mode, float(lat))
    # (the fallen leaves lie on into the bare winter, fewer: the canopy turned bare by late November at 40 N)
    f = max(float(a["fall"]), WINTER_LEAVES * float(a["winter"]))
    return round(f / FALL_STEP) * FALL_STEP


def wear_key(wear, lat):
    """The wear's part of a road tile's revisit key: (tier, fall amount at lat)."""
    t = tier_of(wear)
    return (t, fall_of(wear, lat) if t >= 2 else 0.0)


def _seed(fid):
    return int.from_bytes(hashlib.blake2s(str(fid).encode(), digest_size=4).digest(), "little")


def _condition(feats, i):
    col = feats.attrs.get("osm_smoothness") if feats is not None else None
    if col is None:
        return -1.0
    return SMOOTHNESS.get(str(col[i]).strip().lower(), -1.0)


# A curbless rural road's asphalt edge (roads.EDGE_DECAL, gravel and dirt) is the grassy one (roads.GRASS_EDGE_DECAL)
# where grass grows to it: the WorldCover class GRASS_SIDE_M beside the asphalt, every GRASS_STEP_M along it, is
# vegetation (trees, grassland, cropland, wetland, mangroves, moss) at GRASS_SHARE of the points at least. Shrubland
# (the dry West's scrub, bare between the bushes) and bare, built-up, snowy or watery land keep the dirt edge; so do
# the classes with gravel shoulders (motorways, trunk and primary roads).
GRASS_CLASSES = (10, 30, 40, 90, 95, 100)
GRASS_ROADS = {"secondary", "tertiary", "residential", "unclassified", "living_street", "service", "unknown"}
GRASS_SIDE_M = 2.0
GRASS_STEP_M = 12.0
GRASS_SHARE = 0.6


TREE_CLASS = 10


def verges(frame, roads, cover_fn, has_sidewalks, fall=0.0):
    """({(fid, side)} of build_tile's roads whose asphalt edge on that side (+1 left / -1 right of the geometry, as
    roads.extras' edge decals) is grass, {(fid, side): fallen leaves 0..1} (fall x the share of tree cover beside it)).
    cover_fn(lat, lon) -> (WorldCover classes, complete): one call for all."""
    import roads as roadsmod
    xs, ys, owner = [], [], []
    for fid, spec, pts, _lon in roads:
        if spec.kind != "paved" or len(pts) < 2:
            continue
        grassy = not spec.urban and spec.cls in GRASS_ROADS and not has_sidewalks(spec)
        if not grassy and fall <= 0.0:
            continue
        line = roadsmod.densify(np.asarray(pts, np.float64)[:, :3], GRASS_STEP_M)
        for side in (1, -1):
            q = roadsmod.offset_polyline(line, side * (float(spec.width) / 2 + GRASS_SIDE_M))
            xs.append(q[:, 0])
            ys.append(q[:, 1])
            owner.extend([(fid, side, grassy)] * len(q))
    if not owner:
        return set(), {}
    lat, lon, _ = frame.enu_to_geodetic(np.concatenate(xs), np.concatenate(ys), 0.0)
    try:
        cls = np.asarray(cover_fn(lat, lon)[0])
    except Exception:           # (no land cover: the dirt edge, no leaves)
        return set(), {}
    veg = np.isin(cls, GRASS_CLASSES).tolist()
    tree = (cls == TREE_CLASS).tolist()
    got, trees, n, can = {}, {}, {}, {}
    for (fid, side, grassy), v, t in zip(owner, veg, tree):
        key = (fid, side)
        got[key] = got.get(key, 0) + v
        trees[key] = trees.get(key, 0) + t
        n[key] = n.get(key, 0) + 1
        can[key] = grassy
    grass = {k for k in got if can[k] and got[k] >= GRASS_SHARE * n[k]}
    leaves = {k: fall * trees[k] / n[k] for k in trees if fall > 0.0 and trees[k]}
    return grass, leaves


def tile_chunks(roads, seen, box, tier, exclude=None, aisles=(), skip=(), leaves=None):
    """The wear chunks of a tile's roads (build_tile's roads: (fid, spec, centreline (k, 3), lon)); seen: fid ->
    (feats, i, spec) (OpenStreetMap's smoothness); box: x0 y0 x1 y1 the pieces are laid in (the mesh is cut at the
    tile); exclude(fid, other fid): the other road does not cut this one's pieces (a straight continuation, a ramp's
    merge); aisles: a parking lot's aisles (their stalls' oil); skip: roads without wear of their own (a piece inside a
    junction); leaves: {(fid, side): fallen leaves 0..1} (verges). Chunks carry "wear": 1 (no DecalRoad fallback
    draws them)."""
    if tier <= 0 or not roads:
        return []
    import fast
    import roads as roadsmod
    fast.require(202, "wear_plan")
    pts, off, rows = [], [0], []
    for fid, spec, p, _lon in roads:
        p = np.asarray(p, np.float64)
        pts.append(p[:, :3])
        off.append(off[-1] + len(p))
        hw = float(spec.width) / 2
        wear = spec.kind == "paved" and fid not in skip and len(p) >= 2
        drive, lanes, doff = 2 * hw, 1, 0.0
        if wear:
            drive, lanes = roadsmod.lane_layout(spec)
            doff = roadsmod.driving_offset(spec)
        feats, i = (seen[fid][0], seen[fid][1]) if fid in seen else (None, 0)
        rows.append((hw, float(drive), float(doff), float(lanes), float(bool(spec.oneway)),
                     float(CLASS_CODE.get(spec.cls, 7)), float(spec.surf == "concrete"), float(bool(spec.urban)),
                     _condition(feats, i), float(_seed(fid)), float(wear), float(fid in aisles), hw + CUT_MARGIN,
                     float((leaves or {}).get((fid, 1), 0.0)), float((leaves or {}).get((fid, -1), 0.0))))
    if not any(r[10] for r in rows):
        return []
    excl = []
    if exclude is not None:
        bxs = [(q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()) for q in pts]
        ids = [r[0] for r in roads]
        for a, ba in enumerate(bxs):
            if not rows[a][10]:
                continue
            for b, bb in enumerate(bxs):
                if a != b and ba[0] <= bb[2] + 20 and bb[0] <= ba[2] + 20 and ba[1] <= bb[3] + 20 \
                        and bb[1] <= ba[3] + 20 and exclude(ids[a], ids[b]):
                    excl.append((a, b))
    P, O, A = fast._ef.wear_plan(np.ascontiguousarray(np.concatenate(pts)), np.asarray(off, np.int64),
                                 np.ascontiguousarray(np.asarray(rows, np.float64).reshape(-1, NA)),
                                 np.asarray(excl, np.int64).reshape(-1, 2),
                                 np.asarray(box, np.float64)[:4], int(tier))
    out, spots = [], {}
    for k in range(len(A)):
        kind, width, tl, slen, cell = A[k]
        kind = int(kind)
        if kind in STRIP_KINDS and not STRIPS_ON or SURFACE_V2 and kind in V2_REPLACES:
            continue
        look = LOOKS[kind]
        q = P[O[k]:O[k + 1]]
        if kind in CELLS:                   # (the spots: one chunk of quads a material, roadmesh's "quads": a polygon
            u0, v0, u1, v1 = CELLS[kind][max(0, int(cell)) % len(CELLS[kind])]     # each cost a loop step there)
            corners, uvs = spots.setdefault(kind, ([], []))
            corners.extend(np.round(q[:, :3], 3).tolist())
            uvs.extend([[u0, v1], [u1, v1], [u1, v0], [u0, v0]])
            continue
        ch = {"m": look["m"], "p": look["p"], "layer": look["layer"], "wear": 1,
              "w": round(float(width), 2), "tl": round(float(tl), 2), "n": np.round(q[:, :3], 3).tolist()}
        if look.get("fade") and slen > 0:
            ch.update(s0=round(float(q[0, 3]), 3), s1=round(float(q[-1, 3]), 3), slen=round(float(slen), 3),
                      fends=[1, 1])
            if "feather" in look:
                ch["feather"] = look["feather"]
        out.append(ch)
    if SURFACE_V2:
        out.extend(surface_chunks(pts, off, rows, excl, box, tier))
    for kind in sorted(spots):
        look = LOOKS[kind]
        out.append({"m": look["m"], "p": look["p"], "layer": look["layer"], "wear": 1, "w": 0.0, "tl": 1.0, "n": [],
                    "poly": spots[kind][0], "uvq": spots[kind][1], "quads": 1})
    return out


# Mapped manholes and storm grates (Vilnius, 2026-12-16: vilniusmly.spots, Mapillary's object--manhole and
# object--catch-basin): quads of the manhole sheet in the "spot" layer of the road mesh, like the native ones (flat, a few
# mm over the asphalt by roadmesh.LIFT, no object and no collision: no lip for a low car to catch). A manhole stays where
# it was seen when that is inside a carriageway; a catch basin becomes a grate GRATE_IN_M inside the nearer kerb edge,
# along the road. The native (seeded) manholes within MAPPED_CLEAR_M of a mapped one give way.
MAPPED_MANHOLE_IN_M = 0.55
MAPPED_GRATE_IN_M = 0.35
MAPPED_GRATE_REACH = (2.0, 2.5)         # m inside / outside the edge a catch basin belongs to that kerb
MAPPED_CLEAR_M = 25.0
MANHOLE_LOOKS = ((0.70, 1, 0.95), (0.90, 0, 0.90), (1.01, 2, 1.0))    # (cumulative share, atlas cell, size m)
GRATE_LOOKS = ((0.75, 3, 0.55), (1.01, 5, 0.50))                       # the grid grate, the slotted one


def _quad(c, t, size):
    """corners front left, front right, back right, back left (emit_quad's order) of a size x size quad along t."""
    (x, y, z), (tx, ty), a = c, t, size / 2.0
    vx, vy = -ty, tx
    return [[round(x + tx * fa + vx * fb, 3), round(y + ty * fa + vy * fb, 3), round(z, 3)]
            for fa, fb in ((a, a), (a, -a), (-a, -a), (-a, a))]


def _hash01(*vals):
    h = hashlib.blake2b(repr(vals).encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") / 2.0 ** 64


def _pick(looks, u):
    for acc, cell, size in looks:
        if u < acc:
            return cell, size
    return looks[-1][1], looks[-1][2]


def mapped_spots(chunks, roads, box, spots, tier, skip=()):
    """chunks (tile_chunks's) with the mapped manholes / storm grates added to the bne_spot_manhole chunk (made when
    there is none) and the native manholes near them taken out. roads: build_tile's (fid, spec, centreline (k, 3), lon);
    box: x0 y0 x1 y1 (a spot's centre owned: one tile draws it); spots: vilniusmly.spots() {'manhole': [(x, y, id)],
    'catch_basin': [...]}; skip: roads without wear (a piece inside a junction). Returns (chunks, {stat: n})."""
    st = {"manhole": 0, "grate": 0, "manhole_off_road": 0, "grate_no_kerb": 0, "overpass": 0, "native_dropped": 0}
    if tier < 2 or not spots or not roads:
        return chunks, st
    A, B, H, U, F, E0, E1 = [], [], [], [], [], [], []
    for fid, spec, p, _lon in roads:
        p = np.asarray(p, np.float64)
        if spec.kind != "paved" or fid in skip or len(p) < 2 or getattr(spec, "tunnel", False):
            continue
        A.append(p[:-1, :3])
        B.append(p[1:, :3])
        H.append(np.full(len(p) - 1, float(spec.width) / 2))
        U.append(np.full(len(p) - 1, bool(spec.urban)))
        F.extend([fid] * (len(p) - 1))
        first, last = np.zeros(len(p) - 1, bool), np.zeros(len(p) - 1, bool)
        first[0], last[-1] = True, True
        E0.append(first)
        E1.append(last)
    if not A:
        return chunks, st
    A, B, H, U = np.vstack(A), np.vstack(B), np.concatenate(H), np.concatenate(U)
    E0, E1 = np.concatenate(E0), np.concatenate(E1)
    F = np.array(F, dtype=object)
    AB = B[:, :2] - A[:, :2]
    L2 = np.maximum((AB ** 2).sum(1), 1e-9)

    def at(x, y):
        """(edge distance, (cx, cy, cz), (tx, ty), half, side unit (nx, ny), urban) of the nearest carriageway edge;
        None when two roads overlap there at different heights (a bridge over a street: which deck is unknown)."""
        t0 = ((np.array([x, y]) - A[:, :2]) * AB).sum(1) / L2
        t = np.clip(t0, 0.0, 1.0)
        c = A + t[:, None] * (B - A)
        d = np.hypot(c[:, 0] - x, c[:, 1] - y)
        # past a road's first / last node is off it (its mesh and the CarriagewayMask end square there, not round)
        e = np.where((E0 & (t0 < 0.0)) | (E1 & (t0 > 1.0)), np.inf, d - H)
        if not np.isfinite(e).any():
            return None
        k = int(np.argmin(e))
        inside = np.flatnonzero(e < 0.5)
        if len(inside) and np.ptp(c[inside, 2]) > 2.0:
            return None
        span = math.sqrt(float(L2[k]))
        tx, ty = float(AB[k, 0]) / span, float(AB[k, 1]) / span
        side = 1.0 if ((x - c[k, 0]) * -ty + (y - c[k, 1]) * tx) >= 0 else -1.0
        return float(e[k]), (float(c[k, 0]), float(c[k, 1]), float(c[k, 2])), (tx, ty), float(H[k]), \
            (-ty * side, tx * side), bool(U[k])

    def owns(x, y):
        return box[0] <= x < box[2] and box[1] <= y < box[3]

    corners, uvs, mapped = [], [], []
    cells = CELLS[K_MANHOLE]
    for x, y, fid in spots.get("manhole", ()):
        if not owns(x, y):
            continue
        n = at(x, y)
        if n is None:
            st["overpass"] += 1
            continue
        e, c, t, half, _, _ = n
        if e > -MAPPED_MANHOLE_IN_M:
            st["manhole_off_road"] += 1          # (a sidewalk's or a yard's lid: not in the road mesh)
            continue
        cell, size = _pick(MANHOLE_LOOKS, _hash01(fid, "mh"))
        z = c[2]
        corners.extend(_quad((x, y, z), t, size))
        u0, v0, u1, v1 = cells[cell]
        uvs.extend([[u0, v1], [u1, v1], [u1, v0], [u0, v0]])
        mapped.append((x, y))
        st["manhole"] += 1
    for x, y, fid in spots.get("catch_basin", ()):
        if not owns(x, y):
            continue
        n = at(x, y)
        if n is None:
            st["overpass"] += 1
            continue
        e, c, t, half, (nx, ny), urban = n
        if not urban or not (-MAPPED_GRATE_REACH[0] <= e <= MAPPED_GRATE_REACH[1]) or half < 1.5:
            st["grate_no_kerb"] += 1
            continue
        off = half - MAPPED_GRATE_IN_M
        gx, gy = c[0] + nx * off, c[1] + ny * off
        cell, size = _pick(GRATE_LOOKS, _hash01(fid, "gr"))
        corners.extend(_quad((gx, gy, c[2]), t, size))
        u0, v0, u1, v1 = cells[cell]
        uvs.extend([[u0, v1], [u1, v1], [u1, v0], [u0, v0]])
        mapped.append((gx, gy))
        st["grate"] += 1
    if not mapped:
        return chunks, st
    look = LOOKS[K_MANHOLE]
    mp = np.asarray(mapped, np.float64)
    target = None
    for ch in chunks:
        if ch.get("m") == look["m"] and ch.get("quads"):
            target = ch
            q = np.asarray(ch["poly"], np.float64).reshape(-1, 4, 3)
            ctr = q[:, :, :2].mean(1)
            d2 = ((ctr[:, None, :] - mp[None, :, :]) ** 2).sum(-1).min(1)
            keep = d2 >= MAPPED_CLEAR_M ** 2
            st["native_dropped"] += int((~keep).sum())
            uvq = np.asarray(ch["uvq"], np.float64).reshape(-1, 4, 2)
            ch["poly"] = q[keep].reshape(-1, 3).tolist()
            ch["uvq"] = uvq[keep].reshape(-1, 2).tolist()
            break
    if target is None:
        target = {"m": look["m"], "p": look["p"], "layer": look["layer"], "wear": 1, "w": 0.0, "tl": 1.0, "n": [],
                  "poly": [], "uvq": [], "quads": 1}
        chunks.append(target)
    target["poly"].extend(corners)
    target["uvq"].extend(uvs)
    return chunks, st


# Puddles (the 2026-11-26 playtest: "theres no puddles either. remember this game has physicly based textures"): where
# rain water stands on a paved road, laid by the native earthfast.puddle_plan (roadwear.rs: the sags of the centre
# line's profile, a kerb's gutter, the wheel paths' ruts; from each road's seed and distance along it, as the wear),
# quads of the puddle atlas (PUDDLE_CELLS: 4 shapes a row, the rows ever shallower). The chunks carry "puddle": 1:
# roadmesh.build leaves them out of the road mesh, and a geotile's skin draws them as a mesh of their own (blockworker
# _geo_skin_build: the "puddle" part), which the mod shows only while the ground is wet (wetlook.lua: the material's
# alpha threshold falls as the rain fills them, rises as they dry: a smooth water film, roughness 0.06, its colour the
# overcast sky a puddle mirrors: broker r9, our static meshes got no sky reflection at Normal, a dark film vanished on
# the wet asphalt; an APPROXIMATION for the missing reflections until a real reflection source, a later job: see
# wetlook.lua). BNE_PUDDLES=off: none (keyed by the build switches).
PUDDLES = os.environ.get("BNE_PUDDLES", "on").strip().lower() not in ("off", "0", "no", "false")
PUDDLE_MATERIAL = "bne_puddle"
PUDDLE_CELLS = _grid(4, 4)
PUDDLE_KINDS = (20, 21, 22)      # roadwear.rs K_PUDDLE_SAG / GUTTER / RUT


def puddle_chunks(roads, seen, box, has_sidewalks, exclude=None, skip=()):
    """The puddle chunks of a tile's roads (tile_chunks's arguments; has_sidewalks(spec): kerbs along its edges, the
    gutters). One chunk of quads ("quads": 1, "puddle": 1, "wear": 1: no DecalRoad fallback draws it), or none."""
    if not PUDDLES or not roads:
        return []
    import fast
    import roads as roadsmod
    fast.require(639, "puddle_plan")
    pts, off, rows, gut = [], [0], [], []
    for fid, spec, p, _lon in roads:
        p = np.asarray(p, np.float64)
        pts.append(p[:, :3])
        off.append(off[-1] + len(p))
        hw = float(spec.width) / 2
        paved = spec.kind in roadsmod.BUILT and fid not in skip and len(p) >= 2     # (asphalt and setts: Fells Point's brick streets)
        drive, lanes, doff = 2 * hw, 1, 0.0
        if paved:
            drive, lanes = roadsmod.lane_layout(spec)
            doff = roadsmod.driving_offset(spec)
        feats, i = (seen[fid][0], seen[fid][1]) if fid in seen else (None, 0)
        rows.append((hw, float(drive), float(doff), float(lanes), float(bool(spec.oneway)),
                     float(CLASS_CODE.get(spec.cls, 7)), float(spec.surf == "concrete"), float(bool(spec.urban)),
                     _condition(feats, i), float(_seed(fid)), float(paved), 0.0, hw + CUT_MARGIN, 0.0, 0.0))
        gut.append(1 if paved and has_sidewalks(spec) else 0)
    if not any(r[10] for r in rows):
        return []
    excl = []
    if exclude is not None:
        bxs = [(q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()) for q in pts]
        ids = [r[0] for r in roads]
        for a, ba in enumerate(bxs):
            if not rows[a][10]:
                continue
            for b, bb in enumerate(bxs):
                if a != b and ba[0] <= bb[2] + 20 and bb[0] <= ba[2] + 20 and ba[1] <= bb[3] + 20 \
                        and bb[1] <= ba[3] + 20 and exclude(ids[a], ids[b]):
                    excl.append((a, b))
    P, O, A = fast._ef.puddle_plan(np.ascontiguousarray(np.concatenate(pts)), np.asarray(off, np.int64),
                                   np.ascontiguousarray(np.asarray(rows, np.float64).reshape(-1, NA)),
                                   np.asarray(excl, np.int64).reshape(-1, 2), np.asarray(box, np.float64)[:4],
                                   np.asarray(gut, np.uint8))
    corners, uvs = [], []
    for k in range(len(A)):
        u0, v0, u1, v1 = PUDDLE_CELLS[int(A[k][4]) % len(PUDDLE_CELLS)]
        corners.extend(np.round(P[O[k]:O[k + 1], :3], 3).tolist())
        uvs.extend([[u0, v1], [u1, v1], [u1, v0], [u0, v0]])
    if not corners:
        return []
    return [{"m": PUDDLE_MATERIAL, "p": 8, "layer": "puddle", "wear": 1, "puddle": 1, "w": 0.0, "tl": 1.0, "n": [],
             "poly": corners, "uvq": uvs, "quads": 1}]


def puddle_spots(chunks, mesh, origin):
    """A skin's puddles as spots for the mod's aquaplaning (the native earthfast.puddle_spots: per quad of the chunks
    marked "puddle" its centre, along axis, half sizes and atlas cell, its height the mean of the puddle mesh's
    vertices inside it; quads the tile's clip left without any are not there): one flat list, 8 numbers a spot
    (x, y, z relative to origin, ux, uy, a, b, cell), for the skin's "puddle" part (blockworker _geo_skin_build)."""
    import fast
    polys = [c for c in chunks if c.get("puddle") and c.get("quads") and c.get("poly") and c.get("uvq")]
    if not polys or mesh is None or not len(mesh[0]):
        return []
    fast.require(641, "puddle_spots")
    poly = np.ascontiguousarray(np.concatenate([np.asarray(c["poly"], np.float64)[:, :2] for c in polys]))
    uvq = np.ascontiguousarray(np.concatenate([np.asarray(c["uvq"], np.float64)[:, :2] for c in polys]))
    S = fast._ef.puddle_spots(poly, uvq, np.ascontiguousarray(np.asarray(mesh[0], np.float64)[:, :3]),
                              np.asarray(origin, np.float64)[:3])
    return [int(x) if k % 8 == 7 else float(x) for k, x in enumerate(np.asarray(S, np.float64).ravel().tolist())]


def surface_chunks(pts, off, rows, excl, box, tier):
    """The v2 surface pieces (SURFACE_V2: earthfast.surface_plan) as road mesh chunks; tile_chunks's arrays (the roads'
    centre lines, offsets, attrs rows, excluded pairs), box and tier. Each strip carries its end fade ("fend_m")."""
    import fast
    fast.require(570, "surface_plan")
    P, O, A = fast._ef.surface_plan(np.ascontiguousarray(np.concatenate(pts)), np.asarray(off, np.int64),
                                    np.ascontiguousarray(np.asarray(rows, np.float64).reshape(-1, NA)),
                                    np.asarray(excl, np.int64).reshape(-1, 2),
                                    np.asarray(box, np.float64)[:4], int(tier), fit_to_road=True)
    out = []
    for k in range(len(A)):
        kind, width, tl, slen, _cell, fend = A[k]
        kind = int(kind)
        look = LOOKS_V2.get(kind) or LOOKS[kind]
        q = P[O[k]:O[k + 1]]
        ch = {"m": look["m"], "p": look["p"], "layer": look["layer"], "wear": 1,
              "w": round(float(width), 2), "tl": round(float(tl), 2), "n": np.round(q[:, :3], 3).tolist()}
        if look.get("fade") and slen > 0:
            ch.update(s0=round(float(q[0, 3]), 3), s1=round(float(q[-1, 3]), 3), slen=round(float(slen), 3),
                      fends=[1, 1], fend_m=round(float(fend), 2))
            if "feather" in look:
                ch["feather"] = look["feather"]
        out.append(ch)
    return out
