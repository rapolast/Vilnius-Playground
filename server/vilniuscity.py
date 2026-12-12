"""Vilnius municipality street data on the roads layer (Rapolas, 2026-12-08: open.vilnius.lt, "data that could help
generate more accurate road lanes").

tools_vilnius_citystreets.py downloads, from gis.vplanas.lt, the city's non-asphalt street pieces (Gatvių danga:
stone setts, pavers, concrete, gravel) and its bus lanes (A juostos) into data/lithuania/city/vilnius_city_roads.json
(BNE_VILNIUS_CITY_ROADS overrides the path). join(feats) lays them on a decoded roads layer, in place:
- osm_surface: the city's surface where OpenStreetMap maps none, and stone setts where the city says so over most of
  the road (setts are not painted: roads.extras draws no lines on cobble);
- vilnius_bus: "forward" / "backward" / "both" (the way's direction(s) with a bus lane on its right edge, by the
  side of the way the city's line lies on) where the map has no bus:lanes / psv:lanes of its own; roads.lane_tags passes it on as "vilnius:bus" and markings.lane_plan
  makes that direction's rightmost lane a bus lane (its line solid, KET 1.2 in Lithuania).
- osm_width: Geoportal GRPK's surveyed width (vilnius_grpk_widths.json beside it) where OpenStreetMap and the width
  rule give none, and GRPK's line lies on the road's own line (a divided road's single GRPK line in its median does
  not: its width is both carriageways'). roads.width_rejected still takes out a right-of-way width.
Nothing happens without the files, or outside them. Pure numpy, a grid lookup done for all of a cell's roads at once: tens of ms a cell.
"""
import hashlib
import json
import logging
import math
import os
import statistics
import threading

import numpy as np

log = logging.getLogger("earthd.vilniuscity")

ENV = "BNE_VILNIUS_CITY_ROADS"
ON = os.environ.get("BNE_VILNIUS_CITY", "on").strip().lower() != "off"
_REL = ("data", "lithuania", "city", "vilnius_city_roads.json")
LAT0, LON0 = 54.687, 25.28                  # (the local metric frame: equirectangular, fine over the city)
KY = 111320.0
KX = KY * math.cos(math.radians(LAT0))
GRID_M = 40.0
STEP_M = 5.0                                # m between a road's samples
MAX_SAMPLES = 80
SURF_REACH_M, SURF_DOT = 4.0, 0.8           # a city street line this near and parallel: the same street
BUS_REACH_M, BUS_DOT = 10.0, 0.85           # a bus lane's line (drawn on its lane) this near and parallel ...
BUS_SIDE_M = 1.5                            # ... and at least this far to one side of the way's line
SURF_SHARE, SETT_OVERRIDE_SHARE, BUS_SHARE = 0.6, 0.8, 0.5
WIDTH_REACH_M, WIDTH_DOT, WIDTH_SHARE = 2.5, 0.9, 0.7      # a GRPK line on the road's own line, most of its length
WIDTH_M = (3.0, 40.0)
SURFACES = {3: "concrete", 4: "paving_stones", 6: "compacted", 7: "sett", 8: "ground"}
OSM_BUS_COLUMNS = ("osm_bus_lanes", "osm_bus_lanes_forward", "osm_bus_lanes_backward", "osm_psv_lanes")

_LOCK = threading.Lock()
_STATE = None


def path():
    p = os.environ.get(ENV, "").strip()
    if p:
        return p
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))        # BeamNG.Earth/
    for base in (os.path.dirname(here), here):
        cand = os.path.join(base, *_REL)
        if os.path.isfile(cand):
            return cand
    return os.path.join(os.path.dirname(here), *_REL)


def widths_path():
    return os.path.join(os.path.dirname(path()), "vilnius_grpk_widths.json")


def key():
    """A hash of the data files (revisit.code_key: road tiles built again when they change), '' without any."""
    if not ON:
        return ""
    h, got = hashlib.sha1(), False
    for p in (path(), widths_path()):
        try:
            with open(p, "rb") as fh:
                h.update(fh.read())
            got = True
        except OSError:
            h.update(b"-")
    return h.hexdigest()[:16] if got else ""


def _xy(lon, lat):
    return (np.asarray(lon, np.float64) - LON0) * KX, (np.asarray(lat, np.float64) - LAT0) * KY


class _Segs:
    """Line segments in the local frame, with a value each, and a grid of the cells they pass (CSR arrays: the cells'
    codes sorted, each one's segments in index order). Built and asked with numpy: a city of GRPK lines (334k
    segments) loads in about a second and a cell's roads are matched in one pass (near_many), not one point at a time
    (2026-12-08: the per-point lookups cost a provisional block 45 s in central Vilnius)."""

    def __init__(self, lines):
        a, b, val = [], [], []
        for v, paths in lines:
            for p in paths:
                p = np.asarray(p, np.float64)
                if p.ndim != 2 or len(p) < 2:
                    continue
                x, y = _xy(p[:, 0], p[:, 1])
                xy = np.column_stack((x, y))
                a.append(xy[:-1])
                b.append(xy[1:])
                val += [v] * (len(xy) - 1)
        if not a:
            self.n = 0
            return
        self.a, b = np.concatenate(a), np.concatenate(b)
        d = b - self.a
        self.len = np.hypot(d[:, 0], d[:, 1])
        keep = self.len > 0.05
        self.a, self.len, d = self.a[keep], self.len[keep], d[keep]
        self.unit = d / self.len[:, None]
        self.val = [v for v, k in zip(val, keep) if k]
        self.n = len(self.a)
        p0, p1 = self.a, self.a + self.unit * self.len[:, None]
        gx = np.floor_divide(np.stack((p0[:, 0], p1[:, 0])), GRID_M).astype(np.int64)
        gy = np.floor_divide(np.stack((p0[:, 1], p1[:, 1])), GRID_M).astype(np.int64)
        gx0, gx1 = gx.min(0) - 1, gx.max(0) + 1
        gy0, gy1 = gy.min(0) - 1, gy.max(0) + 1
        nx, ny = gx1 - gx0 + 1, gy1 - gy0 + 1
        cnt = nx * ny
        seg = np.repeat(np.arange(self.n, dtype=np.int64), cnt)
        o = np.arange(int(cnt.sum()), dtype=np.int64) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        cx = gx0[seg] + o // ny[seg]
        cy = gy0[seg] + o % ny[seg]
        code = _code(cx, cy)
        order = np.argsort(code, kind="stable")             # (a cell's segments in index order, as appended before)
        code, self.flat = code[order], seg[order]
        self.keys, self.starts, self.counts = np.unique(code, return_index=True, return_counts=True)

    _FIELDS = ("a", "len", "unit", "flat", "keys", "starts", "counts")

    def pack(self, name, val_dtype, out):
        """This table's arrays into out as "<name>_<field>" (mmcache.load's files); nothing for an empty one."""
        if self.n:
            for f in self._FIELDS:
                out[f"{name}_{f}"] = getattr(self, f)
            out[f"{name}_val"] = np.asarray(self.val, val_dtype)
        return out

    @classmethod
    def of(cls, arrays, name):
        """The table pack() wrote, over mmcache's shared arrays (nothing copied into this process)."""
        s = cls([])
        if f"{name}_a" in arrays:
            for f in cls._FIELDS:
                setattr(s, f, arrays[f"{name}_{f}"])
            s.val = _Vals(arrays[f"{name}_val"])
            s.n = len(s.a)
        return s

    def near_many(self, P, T, reach, min_dot, chunk=3000000):
        """near() of many points P (k, 2) with unit tangents T (k, 2): (segment index (k,), -1 for none; signed lateral
        offset (k,), left of t positive). The same nearest segment as one point at a time (ties: the lower index)."""
        k = len(P)
        idx = np.full(k, -1, np.int64)
        lat = np.zeros(k)
        if not self.n or not k:
            return idx, lat
        P = np.asarray(P, np.float64)
        T = np.asarray(T, np.float64)
        code = _code(np.floor_divide(P[:, 0], GRID_M).astype(np.int64), np.floor_divide(P[:, 1], GRID_M).astype(np.int64))
        pos = np.minimum(np.searchsorted(self.keys, code), len(self.keys) - 1)
        hit = self.keys[pos] == code
        cnt = np.where(hit, self.counts[pos], 0)
        csum = np.cumsum(cnt)
        lo = 0
        while lo < k:
            base = int(csum[lo - 1]) if lo else 0
            hi = int(np.searchsorted(csum, base + chunk, side="right"))
            hi = min(max(hi, lo + 1), k)
            c = cnt[lo:hi]
            tot = int(c.sum())
            if tot:
                pi = np.repeat(np.arange(lo, hi, dtype=np.int64), c)
                o = np.arange(tot, dtype=np.int64) - np.repeat(np.cumsum(c) - c, c)
                seg = self.flat[np.repeat(self.starts[pos[lo:hi]], c) + o]
                u = self.unit[seg]
                t = T[pi]
                dot = u[:, 0] * t[:, 0] + u[:, 1] * t[:, 1]
                ok = np.abs(dot) >= min_dot
                pi, seg, u, t = pi[ok], seg[ok], u[ok], t[ok]
                p = P[pi]
                aa = self.a[seg]
                v = p - aa
                s = np.clip(v[:, 0] * u[:, 0] + v[:, 1] * u[:, 1], 0.0, self.len[seg])
                q = aa + s[:, None] * u
                dv = q - p
                dist = np.hypot(dv[:, 0], dv[:, 1])
                w = dist <= reach
                if w.any():
                    pi, seg, dist, dv, t = pi[w], seg[w], dist[w], dv[w], t[w]
                    order = np.lexsort((seg, dist, pi))
                    first = np.ones(len(order), bool)
                    first[1:] = pi[order][1:] != pi[order][:-1]
                    j = order[first]
                    idx[pi[j]] = seg[j]
                    lat[pi[j]] = t[j, 0] * dv[j, 1] - t[j, 1] * dv[j, 0]
            lo = hi
        return idx, lat

    def near(self, p, t, reach, min_dot, sign=0):
        """The nearest segment to point p, parallel to unit t (|dot| >= min_dot) within reach: (index, signed lateral
        offset of the segment from p, left of t positive; dot) or None."""
        if not self.n:
            return None
        cx, cy = int(p[0] // GRID_M), int(p[1] // GRID_M)
        code = int(_code(np.int64(cx), np.int64(cy)))
        pos = int(np.searchsorted(self.keys, code))
        if pos >= len(self.keys) or int(self.keys[pos]) != code:
            return None
        c = self.flat[self.starts[pos]:self.starts[pos] + self.counts[pos]]
        u = self.unit[c]
        dot = u @ t
        ok = (dot * sign >= min_dot) if sign else (np.abs(dot) >= min_dot)     # (sign: that direction only)
        if not ok.any():
            return None
        c, u, dot = c[ok], u[ok], dot[ok]
        v = p - self.a[c]
        s = np.clip(np.sum(v * u, axis=1), 0.0, self.len[c])
        q = self.a[c] + s[:, None] * u
        dv = q - p
        dist = np.hypot(dv[:, 0], dv[:, 1])
        j = int(np.argmin(dist))
        if dist[j] > reach:
            return None
        lat = float(t[0] * dv[j, 1] - t[1] * dv[j, 0])
        return int(c[j]), lat, float(dot[j])


def _code(cx, cy):
    """One int64 per grid cell (cells within +-2^30 of the frame's origin)."""
    return (np.asarray(cx, np.int64) + (1 << 30)) * (1 << 31) + (np.asarray(cy, np.int64) + (1 << 30))


class _Vals:
    """A table's values read like the list they were (Python numbers), over a shared array."""

    def __init__(self, arr):
        self.arr = arr

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, i):
        return self.arr[i].item()


def _box(pts):
    arr = np.asarray(pts, np.float64)
    if not len(arr):
        return None
    return [float(arr[:, 0].min()), float(arr[:, 1].min()), float(arr[:, 0].max()), float(arr[:, 1].max())]


def _build_widths(wp):
    with open(wp, encoding="utf-8") as fh:
        rows = json.load(fh).get("width") or []
    segs = _Segs([(float(w["w"]), w.get("paths") or []) for w in rows
                  if WIDTH_M[0] <= float(w.get("w") or 0) <= WIDTH_M[1]])
    box = _box([q for w in rows for p_ in w.get("paths") or [] for q in p_])
    return segs.pack("width", np.float64, {}), {"box": box}


def _build_roads(p):
    with open(p, encoding="utf-8") as fh:
        doc = json.load(fh)
    surf = _Segs([(int(s.get("danga") or 0), s.get("paths") or []) for s in doc.get("surface") or []
                  if int(s.get("danga") or 0) in SURFACES])
    bus = _Segs([(i, b.get("paths") or []) for i, b in enumerate(doc.get("bus") or [])])
    box = _box([q for s in (doc.get("surface") or []) + (doc.get("bus") or []) for path_ in s.get("paths") or []
                for q in path_])
    return bus.pack("bus", np.int64, surf.pack("surf", np.int64, {})), {"box": box}


def _load():
    global _STATE
    with _LOCK:
        if _STATE is not None:
            return _STATE
        # (the tables built once into files beside the data and mapped by every process, mmcache.py: each process
        # parsed the 9.8 MB of JSON itself, 139 MB held and ~450 MB while loading, 2026-12-09)
        import mmcache
        st = {"surf": _Segs([]), "bus": _Segs([]), "width": _Segs([]), "box": None}
        boxes = []
        wp = widths_path()
        if ON and os.path.isfile(wp):
            try:
                arrs, meta = mmcache.load([wp], "grpk_widths", 1, lambda: _build_widths(wp))
                st["width"] = _Segs.of(arrs, "width")
                if meta.get("box"):
                    boxes.append(tuple(meta["box"]))
                log.info("Vilnius GRPK widths: %d segments from %s", st["width"].n, wp)
            except Exception as ex:
                log.warning("Vilnius GRPK widths: %s unreadable: %s: %s", wp, type(ex).__name__, ex)
        p = path()
        if ON and os.path.isfile(p):
            try:
                arrs, meta = mmcache.load([p], "city_roads", 1, lambda: _build_roads(p))
                st["surf"], st["bus"] = _Segs.of(arrs, "surf"), _Segs.of(arrs, "bus")
                if meta.get("box"):
                    boxes.append(tuple(meta["box"]))
                log.info("Vilnius city streets: %d surface and %d bus-lane segments from %s",
                         st["surf"].n, st["bus"].n, p)
            except Exception as ex:
                log.warning("Vilnius city streets: %s unreadable: %s: %s", p, type(ex).__name__, ex)
        if boxes:
            b = np.asarray(boxes, np.float64)
            st["box"] = (float(b[:, 0].min()) - 0.001, float(b[:, 1].min()) - 0.001,
                         float(b[:, 2].max()) + 0.001, float(b[:, 3].max()) + 0.001)
        _STATE = st
        return st


def _samples(lonlat):
    """Points every STEP_M along a line (local frame) and their unit tangents."""
    x, y = _xy(lonlat[:, 0], lonlat[:, 1])
    xy = np.column_stack((x, y))
    d = np.diff(xy, axis=0)
    seg = np.hypot(d[:, 0], d[:, 1])
    s = np.r_[0.0, np.cumsum(seg)]
    if s[-1] < 1.0:
        return None, None
    n = int(min(MAX_SAMPLES, max(2, s[-1] // STEP_M)))
    at = (np.arange(n) + 0.5) * s[-1] / n
    k = np.clip(np.searchsorted(s, at, side="right") - 1, 0, len(seg) - 1)
    f = (at - s[k]) / np.maximum(seg[k], 1e-9)
    pts = xy[k] + f[:, None] * d[k]
    tan = d[k] / np.maximum(seg[k], 1e-9)[:, None]
    return pts, tan


def _samples_many(first, rest, box):
    """_samples of many roads at once: first [(road, lonlat)], each road's first part in the box. A road whose part is
    under 1 m long takes its next part in the box (rest[road]: its parts after it), one at a time, as before.
    (roads, [pts], [tangents]) in road order."""
    if not first:
        return [], [], []
    lo0, la0, lo1, la1 = box
    npt = np.asarray([len(ll) for _, ll in first], np.int64)
    ll = np.concatenate([ll for _, ll in first])
    x, y = _xy(ll[:, 0], ll[:, 1])
    xy = np.column_stack((x, y))
    d = xy[1:] - xy[:-1]
    seg = np.hypot(d[:, 0], d[:, 1])
    p0 = np.r_[0, np.cumsum(npt)][:-1]          # (each road's first point; its segments p0 .. p0 + npt - 2)
    nseg = npt - 1
    seg[(p0 + npt - 1)[:-1]] = 0.0              # (the joins between roads: no length, never chosen)
    cum = np.r_[0.0, np.cumsum(seg)]
    total = cum[p0 + nseg] - cum[p0]
    good = total >= 1.0
    n = np.minimum(MAX_SAMPLES, np.maximum(2, total // STEP_M)).astype(np.int64)
    n[~good] = 0
    r = np.repeat(np.arange(len(first)), n)
    o = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
    at = (o + 0.5) * total[r] / n[r]
    k = np.searchsorted(cum, at + cum[p0][r], side="right") - 1
    k = np.clip(k, p0[r], p0[r] + nseg[r] - 1)
    f = (at + cum[p0][r] - cum[k]) / np.maximum(seg[k], 1e-9)
    pts = xy[k] + f[:, None] * d[k]
    tan = d[k] / np.maximum(seg[k], 1e-9)[:, None]
    s0 = np.r_[0, np.cumsum(n)]
    roads, P, T = [], [], []
    for q, (i, _) in enumerate(first):
        if good[q]:
            roads.append(i)
            P.append(pts[s0[q]:s0[q + 1]])
            T.append(tan[s0[q]:s0[q + 1]])
            continue
        for part in rest.get(i, ()):            # (a part under 1 m: the next one, as before)
            if not part:
                continue
            l2 = np.asarray(part[0], np.float64)
            if len(l2) < 2 or l2[:, 0].max() < lo0 or l2[:, 0].min() > lo1 or l2[:, 1].max() < la0 \
                    or l2[:, 1].min() > la1:
                continue
            a, b = _samples(l2)
            if a is None:
                continue
            roads.append(i)
            P.append(a)
            T.append(b)
            break
    return roads, P, T


def _empty_num(v):
    if v is None:
        return True
    try:
        return not math.isfinite(float(v))
    except (TypeError, ValueError):
        return True


def _empty(v):
    return v is None or v == "" or (isinstance(v, float) and v != v) or str(v).lower() in ("nan", "none")


_MEMO_COLS = ("subtype", "osm_surface", "vilnius_bus", "osm_width")


def join(feats):
    """The city's surfaces and bus lanes on the roads layer feats (module docstring). True when anything changed.
    All the roads' samples are matched at once (_Segs.near_many); a layer joined already (the same columns as it left
    them: a copy of it, mapdata._joined) is not matched again."""
    if not ON or feats is None or not len(feats):
        return False
    memo = feats.__dict__.get("_vilniuscity_done")
    if memo is not None and all(feats.attrs.get(c) is m for c, m in zip(_MEMO_COLS, memo)):
        return False
    st = _load()
    if st["box"] is None:
        return False
    sub = feats.attrs.get("subtype")
    if sub is None:
        return False
    sub = np.asarray(sub).astype(str)
    lo0, la0, lo1, la1 = st["box"]
    n = len(feats)
    osm_surf = feats.attrs.get("osm_surface")
    surf = np.full(n, None, object) if osm_surf is None else np.asarray(osm_surf, object).copy()
    bus = np.full(n, None, object)
    ow = feats.attrs.get("osm_width")
    width = np.full(n, np.nan) if ow is None else np.asarray(ow).copy()
    if width.dtype.kind not in "fO":
        width = width.astype(np.float64)
    wt = feats.rules.get("width") if getattr(feats, "rules", None) is not None else None
    ruled = set(np.asarray(wt.feature).tolist()) if wt is not None and len(wt.feature) else set()
    have_bus = [feats.attrs.get(c) for c in OSM_BUS_COLUMNS]
    first, rest = [], {}
    for i in np.flatnonzero(sub == "road").tolist():
        parts = feats.parts(i)
        for j, part in enumerate(parts):
            if not part:
                continue
            ll = np.asarray(part[0], np.float64)
            if len(ll) < 2 or ll[:, 0].max() < lo0 or ll[:, 0].min() > lo1 or ll[:, 1].max() < la0 \
                    or ll[:, 1].min() > la1:
                continue
            first.append((i, ll))
            if len(parts) > j + 1:
                rest[i] = parts[j + 1:]
            break
    roads, P, T = _samples_many(first, rest, (lo0, la0, lo1, la1))
    changed = 0
    if roads:
        m = np.asarray([len(p) for p in P], np.int64)
        s0 = np.r_[0, np.cumsum(m)]
        P, T = np.concatenate(P), np.concatenate(T)
        need_bus = np.asarray([not any(c is not None and not _empty(c[i]) for c in have_bus) for i in roads], bool)
        need_w = np.asarray([i not in ruled and _empty_num(width[i]) for i in roads], bool)
        g_s = st["surf"].near_many(P, T, SURF_REACH_M, SURF_DOT)[0] if st["surf"].n else None
        g_l = g_r = l_l = l_r = g_w = None
        if st["bus"].n and need_bus.any():
            sel = np.repeat(need_bus, m)
            nrm = np.column_stack((-T[:, 1], T[:, 0]))
            g_l, l_l = np.full(len(P), -1, np.int64), np.zeros(len(P))
            g_r, l_r = np.full(len(P), -1, np.int64), np.zeros(len(P))
            # (the city draws a bus lane on its lane, in no set direction: its side of the way tells which direction it
            # serves, right-hand traffic: right forward, left backward; one each side is both)
            g_l[sel], l_l[sel] = st["bus"].near_many((P + BUS_SIDE_M * nrm)[sel], T[sel], BUS_REACH_M, BUS_DOT)
            g_r[sel], l_r[sel] = st["bus"].near_many((P - BUS_SIDE_M * nrm)[sel], T[sel], BUS_REACH_M, BUS_DOT)
        if st["width"].n and need_w.any():
            sel = np.repeat(need_w, m)
            g_w = np.full(len(P), -1, np.int64)
            g_w[sel] = st["width"].near_many(P[sel], T[sel], WIDTH_REACH_M, WIDTH_DOT)[0]
        sval = st["surf"].val
        wval = st["width"].val if st["width"].n else []
        for r, i in enumerate(roads):
            a, b = int(s0[r]), int(s0[r + 1])
            k = b - a
            # surface
            if g_s is not None:
                vals = [sval[g] for g in g_s[a:b].tolist() if g >= 0]
                if len(vals) >= SURF_SHARE * k:
                    d = max(set(vals), key=vals.count)
                    cur = surf[i]
                    if _empty(cur) or (d == 7 and vals.count(7) >= SETT_OVERRIDE_SHARE * k
                                       and str(cur).lower() in ("asphalt", "paved", "concrete")):
                        if cur != SURFACES[d]:
                            surf[i] = SURFACES[d]
                            changed += 1
            # bus lanes
            if g_l is not None and need_bus[r]:
                fwd = int(np.count_nonzero((g_r[a:b] >= 0) & (l_r[a:b] - BUS_SIDE_M < -BUS_SIDE_M)))
                bwd = int(np.count_nonzero((g_l[a:b] >= 0) & (l_l[a:b] + BUS_SIDE_M > BUS_SIDE_M)))
                want = BUS_SHARE * k
                side = ("both" if fwd >= want and bwd >= want else "forward" if fwd >= want else
                        "backward" if bwd >= want else None)
                if side is not None:
                    bus[i] = side
                    changed += 1
            # surveyed width
            if g_w is not None and need_w[r]:
                vals = [wval[g] for g in g_w[a:b].tolist() if g >= 0]
                if len(vals) >= WIDTH_SHARE * k:
                    width[i] = float(statistics.median(vals))
                    changed += 1
    if changed:
        feats.attrs["osm_surface"] = surf
        feats.attrs["vilnius_bus"] = bus
        feats.attrs["osm_width"] = width
        for memo in ("_map_surface_values", "_road_specs", "_osm_surface_col", "_width_rejected", "_width_table"):
            feats.__dict__.pop(memo, None)
    feats.__dict__["_vilniuscity_done"] = tuple(feats.attrs.get(c) for c in _MEMO_COLS)
    return bool(changed)
