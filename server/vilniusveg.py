"""Vilnius plants kept off the city's walks and the hand-built footbridge (round_qa_dec23, Rapolas 2026-12-23).

vegetation.py masks the drivable roads and the mapped bridges. Two things it cannot see:

  * pedestrian streets, footways and park paths (vilniuscity.walk_paint: no road spec, so no mask): bushes stood in the
    middle of Pilies g.;
  * Baltasis tiltas, whose map way vilniuslandmarks takes out of the roads (the bridge is a model): 13 plants stood
    within 5 m of its axis.

keep() is asked per served tile (vegetation.tile_items / geo_tile_items), after the cells, so the pre-built tree cells
stay valid. BNE_VILNIUS_VEG_CLEAR=off: every plant as before.
"""
import logging
import os

import numpy as np

import dmath
import fast

log = logging.getLogger("earthd.vilniusveg")
ON = os.environ.get("BNE_VILNIUS_VEG_CLEAR", "on").strip().lower() != "off"
WALK_CLEAR_M = 0.4              # m a bush or rock keeps from a painted walk's edge
# hand-built bridges: ((lat, lon) of both ends, half width with the crowns' room, m); scripts/vilnius_landmark_models.py
BRIDGES = (((54.6924070, 25.2719720), (54.6940286, 25.2746267), 5.5),)
M_LAT = 111320.0


def _near(lat, lon, a, b, half):
    """Which points (lat, lon) lie within half (m, per segment) of the segments a -> b ((m, 2) lon, lat)."""
    if not len(a) or not len(lat):
        return np.zeros(len(lat), bool)
    o = np.array([float(np.mean(lon)), float(np.mean(lat))])
    k = np.array([M_LAT * dmath.cos(np.radians(o[1])), M_LAT])
    fast.require(0, "points_near_segments")
    return np.asarray(fast._ef.points_near_segments(
        np.ascontiguousarray((np.column_stack([lon, lat]) - o) * k, np.float64),
        np.ascontiguousarray((a - o) * k, np.float64), np.ascontiguousarray((b - o) * k, np.float64),
        np.asarray(half, np.float64))).astype(bool)


def _walk_segments(feats):
    """(starts, ends, half widths) of the layer's painted walks (lon, lat; m), kept on the layer."""
    got = feats.__dict__.get("_vilnius_walk_segments")
    if got is None:
        import roads
        import vilniuscity
        A, B, H = [], [], []
        for i, (_kind, w) in vilniuscity.walk_paint(feats).items():
            for ring in roads.ground_parts(feats, i):
                p = np.asarray(ring, np.float64)[:, :2]
                if len(p) >= 2:
                    A.append(p[:-1])
                    B.append(p[1:])
                    H.append(np.full(len(p) - 1, w / 2 + WALK_CLEAR_M))
        got = (np.vstack(A), np.vstack(B), np.concatenate(H)) if A else (np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0))
        feats.__dict__["_vilnius_walk_segments"] = got
    return got


def _on_bare_hill(lat, lon):
    """Which points stand on Gediminas Hill's open slopes and yard (vilniuscity.hill): nothing grows there but grass."""
    import vilniuscity
    out = np.zeros(len(lat), bool)
    for ring in (vilniuscity.hill() or {}).get("bare", ()):
        near = np.flatnonzero((lon >= ring[:, 0].min()) & (lon <= ring[:, 0].max())
                              & (lat >= ring[:, 1].min()) & (lat <= ring[:, 1].max()))
        if not len(near):
            continue
        x, y = lon[near, None], lat[near, None]
        ax, ay = ring[:, 0], ring[:, 1]
        bx, by = np.roll(ax, -1), np.roll(ay, -1)
        cross = (ay > y) != (by > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            left = x < (bx - ax) * (y - ay) / (by - ay) + ax
        out[near] |= (cross & left).sum(axis=1) % 2 == 1
    return out


def keep(lat, lon, group, small, md, keys):
    """The plants to keep: a bool mask, or None for all of them. small: the groups of bushes and rocks (a real tree
    beside a walk stays); md, keys: the map data and the cells of the tile. Never raises."""
    if not ON or not len(lat):
        return None
    try:
        import vilniuscity
        lo0, la0, lo1, la1 = vilniuscity.CITY_BOX
        lat, lon = np.asarray(lat, np.float64), np.asarray(lon, np.float64)
        if not vilniuscity.ON or not (la0 <= float(lat[0]) <= la1 and lo0 <= float(lon[0]) <= lo1):
            return None
        out = np.zeros(len(lat), bool)
        for (a, b, half) in BRIDGES:
            out |= _near(lat, lon, np.array([[a[1], a[0]]]), np.array([[b[1], b[0]]]), [half])
        out |= _on_bare_hill(lat, lon)
        sel = np.flatnonzero(np.isin(group, small) & ~out)
        if len(sel) and vilniuscity.WALKS_ON and md is not None:
            for k in keys:
                f = md.cell(k, layers=("roads",)).layers.get("roads")
                if f is None or not len(f):
                    continue
                a, b, h = _walk_segments(f)
                out[sel] |= _near(lat[sel], lon[sel], a, b, h)
        return ~out if out.any() else None
    except Exception as e:          # (the plants as they are)
        log.debug("vilnius plants: %s: %s", type(e).__name__, e)
        return None
