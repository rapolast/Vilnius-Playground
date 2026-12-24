"""Riverbank embankment paths, street/bridge stair connectors, under-bridge Z grading,
and water-polygon prop exclusion (round72_neris_embankment).

Strictly scoped to river corridors (within CORRIDOR_M = 65 m of Overture water class == 'river')
so non-riverside city tiles incur zero extra geometry or RAM overhead.
"""
from __future__ import annotations

import math

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box as sbox
from shapely.ops import unary_union

CORRIDOR_M = 65.0
WATER_MARGIN_M = 0.35
TERRACE_MIN_ABOVE_WATER_M = 0.35
RESAMPLE_DS_M = 2.0
MAX_PATH_GRADE = 0.22
MIN_PIECE_M = 1.5

RIVER_CLASSES = frozenset({"river"})
WATER_EXCLUSION_CLASSES = frozenset({"river", "stream", "canal"})
EMBANKMENT_CLASSES = frozenset({"footway", "cycleway", "path", "pedestrian", "steps"})

PATH_STYLE = {
    "footway":    {"m": "vilnius_walk_trinkeles", "w": 2.5, "tl": 2.5, "p": 20, "layer": "base"},
    "pedestrian": {"m": "vilnius_walk_trinkeles", "w": 2.5, "tl": 2.5, "p": 20, "layer": "base"},
    "cycleway":   {"m": "vilnius_bike_red",       "w": 2.5, "tl": 4.0, "p": 20, "layer": "base"},
    "path":       {"m": "vilnius_walk_gravel",    "w": 2.0, "tl": 4.0, "p": 20, "layer": "base"},
    "steps":      {"m": "bne_eu_walk_concrete",   "w": 2.2, "tl": 2.0, "p": 19, "layer": "base"},
}


def _iter_part_coords(parts):
    for part in parts:
        if isinstance(part, np.ndarray):
            if part.ndim == 2 and part.shape[1] >= 2:
                yield part[:, :2]
            elif part.ndim == 3 and part.shape[2] >= 2:
                for ring in part:
                    yield ring[:, :2]
        elif isinstance(part, (list, tuple)):
            for ring in part:
                arr = np.asarray(ring, dtype=np.float64)
                if arr.ndim == 2 and arr.shape[1] >= 2:
                    yield arr[:, :2]


def _ll_to_enu(frame, ll: np.ndarray) -> np.ndarray:
    e, n, _ = frame.geodetic_to_enu(ll[:, 1], ll[:, 0], np.zeros(len(ll), dtype=np.float64))
    return np.column_stack([np.asarray(e, dtype=np.float64), np.asarray(n, dtype=np.float64)])


def river_union_for_box(frame, cells, tile_box, margin_m: float = CORRIDOR_M,
                        water_classes=RIVER_CLASSES):
    """Return Shapely union of matching water polygons intersecting tile_box grown by margin_m, or None."""
    if not cells:
        return None
    x0, y0, x1, y1 = tile_box
    clip_box = sbox(x0 - margin_m, y0 - margin_m, x1 + margin_m, y1 + margin_m)
    polys = []
    for cell in cells:
        if cell is None:
            continue
        wl = cell.layers.get("water") if hasattr(cell, "layers") else None
        if wl is None or not len(wl):
            continue
        w_cls = wl.attrs.get("class", ())
        for i in range(len(wl)):
            c = str(w_cls[i] or "") if i < len(w_cls) else ""
            if c not in water_classes:
                continue
            for ll in _iter_part_coords(wl.parts(i)):
                if len(ll) < 2:
                    continue
                xy = _ll_to_enu(frame, ll)
                if len(xy) >= 4 and np.allclose(xy[0], xy[-1], atol=1e-2):
                    g = Polygon(xy).buffer(0)
                else:
                    g = LineString(xy).buffer(2.5 if c == "stream" else 12.0)
                if not g.is_empty and g.intersects(clip_box):
                    gc = g.intersection(clip_box)
                    if not gc.is_empty:
                        polys.append(gc)
    if not polys:
        return None
    u = unary_union(polys)
    return None if u.is_empty else u


def grade_path_z(line: LineString, sample_xy, water_z: float, bridge_polys=(),
                 is_steps: bool = False, ds: float = RESAMPLE_DS_M):
    """Resample line at <= ds, interpolate Z cleanly across bridge footprints,
    clamp lower terrace >= water_z + 0.35 m, and smooth non-steps slopes to <= MAX_PATH_GRADE.
    Returns (pts_xyz (N, 3), dists (N,)).
    """
    length = float(line.length)
    n_samp = max(2, int(math.ceil(length / max(0.5, ds))) + 1)
    dists = np.linspace(0.0, length, n_samp)
    xs = np.empty(n_samp, dtype=np.float64)
    ys = np.empty(n_samp, dtype=np.float64)
    zs = np.empty(n_samp, dtype=np.float64)
    under_br = np.zeros(n_samp, dtype=bool)

    for k, d in enumerate(dists):
        p = line.interpolate(float(d))
        xs[k], ys[k] = float(p.x), float(p.y)
        zs[k] = float(sample_xy(xs[k], ys[k]))
        if bridge_polys:
            pt = Point(xs[k], ys[k])
            for bp in bridge_polys:
                if bp.contains(pt):
                    under_br[k] = True
                    break

    # 1. Under-bridge Z linear interpolation (eliminates LiDAR bridge-deck spikes)
    finite = np.isfinite(zs)
    good = finite & (~under_br)
    if np.any(under_br):
        if np.any(good):
            zs = np.interp(dists, dists[good], zs[good])
        else:
            # Entire short segment lies under a bridge: clamp to safe lower terrace height
            fallback = water_z + 1.5
            zs = np.where(finite, np.minimum(zs, water_z + 1.8), fallback)
    elif not np.all(finite):
        if np.any(finite):
            zs = np.interp(dists, dists[finite], zs[finite])
        else:
            zs = np.full(n_samp, water_z + 1.0, dtype=np.float64)

    # 2. Enforce waterline clearance floor (does not flatten elevated stairs/ramps)
    zs = np.maximum(zs, water_z + TERRACE_MIN_ABOVE_WATER_M)

    # 3. Longitudinal smoothing on non-steps paths to kill LiDAR curb/wall noise (> MAX_PATH_GRADE)
    if not is_steps and n_samp >= 3:
        # Gentle 3-pass moving average preserving endpoints + iterative slope clamp
        for _ in range(3):
            z_new = zs.copy()
            z_new[1:-1] = 0.25 * zs[:-2] + 0.50 * zs[1:-1] + 0.25 * zs[2:]
            zs = np.maximum(z_new, water_z + TERRACE_MIN_ABOVE_WATER_M)
        # Forward/backward slope clamp so |dZ/ds| <= MAX_PATH_GRADE
        step_ds = np.diff(dists)
        for _ in range(16):
            changed = False
            for k in range(1, n_samp):
                lim = MAX_PATH_GRADE * max(step_ds[k - 1], 0.5)
                if zs[k] - zs[k - 1] > lim:
                    zs[k] = zs[k - 1] + lim
                    changed = True
                elif zs[k - 1] - zs[k] > lim:
                    zs[k - 1] = zs[k] + lim
                    changed = True
            if not changed:
                break
        zs = np.maximum(zs, water_z + TERRACE_MIN_ABOVE_WATER_M)

    pts_xyz = np.column_stack([xs, ys, zs])
    return pts_xyz, dists


def _is_bridge_road(rl, idx: int) -> bool:
    try:
        ol = rl.attrs.get("osm_layer")
        if ol is not None and idx < len(ol) and ol[idx] is not None and float(ol[idx]) > 0:
            return True
    except (ValueError, TypeError):
        pass
    try:
        fl = rl.rules.get("flags") if rl.rules else None
        if fl is not None and hasattr(fl, "feature"):
            m = (fl.feature == idx)
            if np.any(m):
                for v in fl.value[m]:
                    if "bridge" in str(v).lower():
                        return True
    except Exception:
        pass
    return False


def _drawn_elsewhere(rl, cls_arr) -> np.ndarray:
    """Which of the layer's paths are not drawn here: the flights the modelled quay has (vilniuscity.riverbank). The
    paths painted in the ground were left out too (2026-12-22): paint under the aerial photo is hard to see, and the
    riverside paths seemed gone (Rapolas, 2026-12-23). They are drawn again, except on the quay (_quay_union)."""
    skip = np.zeros(len(rl), dtype=bool)
    try:
        import vilniuscity
        bank = vilniuscity.riverbank()
        if bank is not None and bank["steps"]:
            skip |= (np.asarray(cls_arr).astype(str) == "steps") & np.isin(vilniuscity._way_ids(rl), list(bank["steps"]))
    except Exception:       # (no city data: every path as before)
        return np.zeros(len(rl), dtype=bool)
    return skip


def _quay_union(frame, clip_box):
    """The modelled quay's paving near clip_box (its own mesh is the path there), or None."""
    try:
        import vilniuscity
        bank = vilniuscity.riverbank()
        polys = []
        for ring in (bank or {}).get("paving", ()):
            p = Polygon(_ll_to_enu(frame, np.asarray(ring, np.float64)[:, :2])).buffer(0.3)
            if p.intersects(clip_box):
                polys.append(p)
        return unary_union(polys) if polys else None
    except Exception:
        return None


def tile_chunks(frame, tx, ty, cells, tile_box, elev, near_roads) -> list[dict]:
    """Emit ground-hugging embankment footway/cycleway/path/steps chunks for tiles near a river."""
    river = river_union_for_box(frame, cells, tile_box, margin_m=CORRIDOR_M, water_classes=RIVER_CLASSES)
    if river is None:
        return []

    x0, y0, x1, y1 = tile_box
    clip_box = sbox(x0 - 4.0, y0 - 4.0, x1 + 4.0, y1 + 4.0)

    def sample_xy(x: float, y: float) -> float:
        la, lo, _ = frame.enu_to_geodetic(np.array([x]), np.array([y]), 0.0)
        return float(elev(la, lo)[0])

    # Estimate water_z inside river polygon
    w_zs = []
    rx0, ry0, rx1, ry1 = river.bounds
    for gx in np.linspace(rx0, rx1, 9):
        for gy in np.linspace(ry0, ry1, 9):
            if river.contains(Point(float(gx), float(gy))):
                zv = sample_xy(float(gx), float(gy))
                if math.isfinite(zv):
                    w_zs.append(zv)
    water_z = float(np.percentile(w_zs, 25)) if w_zs else 86.5

    # Build carriageway exclusion polygon (margin=0.0 so paths butt cleanly to curbs)
    cw_union = None
    bridge_polys = []
    if near_roads:
        cw_polys = []
        for r in near_roads:
            pts = r.get("pts") if isinstance(r, dict) else None
            if pts is None or len(pts) < 2:
                continue
            hw = float(r.get("half_w", r.get("width", 6.0) * 0.5))
            ln = LineString(pts)
            is_br = bool(r.get("bridge")) or (float(r.get("layer", 0) or 0) > 0) or (ln.intersection(river).length > 15.0)
            if is_br:
                bridge_polys.append(ln.buffer(hw + 9.0))
            else:
                cw_polys.append(ln.buffer(hw))
        if cw_polys:
            cw_union = unary_union(cw_polys)

    quay = _quay_union(frame, clip_box)
    out_chunks = []
    seen_keys = set()
    for cell in cells:
        if cell is None:
            continue
        rl = cell.layers.get("roads") if hasattr(cell, "layers") else None
        if rl is None or not len(rl):
            continue
        cls_arr = rl.attrs.get("class", ())
        elsewhere = _drawn_elsewhere(rl, cls_arr)
        for i in range(len(rl)):
            c = str(cls_arr[i] or "") if i < len(cls_arr) else ""
            if c not in EMBANKMENT_CLASSES or elsewhere[i]:
                continue
            is_br = _is_bridge_road(rl, i)
            for ll in _iter_part_coords(rl.parts(i)):
                if len(ll) < 2:
                    continue
                xy = _ll_to_enu(frame, ll)
                ln = LineString(xy)
                if not ln.intersects(clip_box):
                    continue
                clipped = ln.intersection(clip_box)
                if clipped.is_empty:
                    continue
                if is_br or clipped.intersection(river).length > 15.0:
                    continue
                if clipped.distance(river) > CORRIDOR_M:
                    continue
                # Clip against driveable carriageways so paths never overwrite lanes
                geom = clipped.difference(cw_union) if cw_union is not None else clipped
                if quay is not None and not geom.is_empty:
                    geom = geom.difference(quay)
                if geom.is_empty:
                    continue
                pieces = [geom] if isinstance(geom, LineString) else [
                    g for g in getattr(geom, "geoms", ()) if isinstance(g, LineString)
                ]
                style = PATH_STYLE[c]
                for pc in pieces:
                    if pc.length < MIN_PIECE_M:
                        continue
                    key = (c, round(pc.coords[0][0], 1), round(pc.coords[0][1], 1), round(pc.length, 1))
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    pts_xyz, _ = grade_path_z(pc, sample_xy, water_z, bridge_polys=bridge_polys, is_steps=(c == "steps"))
                    out_chunks.append({
                        "m": style["m"],
                        "w": style["w"],
                        "tl": style["tl"],
                        "p": style["p"],
                        "layer": style["layer"],
                        "n": [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in pts_xyz],
                    })
    return out_chunks


def filter_water_props(props, frame, cells, tile_box, water_margin_m: float = WATER_MARGIN_M):
    """Remove any prop sitting inside a river/stream/canal water polygon (+ water_margin_m)."""
    if not props:
        return props
    water = river_union_for_box(frame, cells, tile_box, margin_m=10.0, water_classes=WATER_EXCLUSION_CLASSES)
    if water is None:
        return props
    water_buf = water.buffer(water_margin_m)
    kept = []
    for row in props:
        if isinstance(row, dict):
            x, y = float(row.get("x", 0.0)), float(row.get("y", 0.0))
        elif isinstance(row, (list, tuple)) and len(row) >= 3:
            x, y = float(row[1]), float(row[2])
        else:
            kept.append(row)
            continue
        if water_buf.contains(Point(x, y)):
            continue
        kept.append(row)
    return kept
