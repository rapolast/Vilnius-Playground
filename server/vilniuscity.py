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

# Footways, paths and cycleways painted on the ground (Rapolas, 2026-12-16, thread "Explore adding footways and
# cycleways"). roads.STYLE leaves these classes out (no road spec: no mesh, no draw calls) and europewalks paints only
# mapped sidewalks, and only under BNE_EU_ROAD_DETAILS (off for Vilnius). scripts/vilnius_walkways.py writes
# vilnius_osm_walks.json beside the city roads file: the OSM tags Overture and the weekly osmtags shards do not carry
# (bicycle, foot, footway; cycleway:* of car roads), by way id. join() puts them on the roads layer (vilnius_bicycle,
# vilnius_foot, osm_footway) and walk_paint() decides each walk line's ground material and width for surface.py's
# terrain paint. A bike path is cycleway or bicycle=designated (most of Vilnius's: highway=path + bicycle=designated).
# BNE_VILNIUS_WALKS=off: no tags joined, nothing painted.
WALKS_ON = os.environ.get("BNE_VILNIUS_WALKS", "on").strip().lower() != "off"
WALKS_FILE = "vilnius_osm_walks.json"
RIVERBANK_FILE = "vilnius_riverbank.json"     # (scripts/vilnius_riverbank.py: the modelled Neris quay's ground zones)
HILL_FILE = "vilnius_hill.json"                # (Gediminas Hill: its ground by the photos, and where nothing grows)
WALK_CLASSES = ("footway", "path", "cycleway", "pedestrian", "bridleway")      # (steps: never painted)
WALK_SKIP_FLAGS = ("is_indoor", "is_under_construction", "is_abandoned", "is_covered")
WALK_WIDTH_M = (0.6, 6.0)
PEDESTRIAN_WIDTH_M = 16.0       # the widest a pedestrian street's own mapped width may be
# (an Old Town pedestrian street is paved from house to house: 4 m left bare ground on both sides of Pilies g., 6-11 m
# wide. The paint is on the ground, under the houses it reaches; round_qa_dec23)
PEDESTRIAN_OLD_TOWN_M = 10.0
WALK_DEFAULT_M = {"bike": 2.5, "footway": 1.8, "sidewalk": 2.0, "pedestrian": 4.0, "path": 1.5, "bridleway": 1.5}
# Named pedestrian streets of the Old Town, Uzupis and Naujamiestis drawn as real streets (Rapolas, 2026-12-23,
# QA_MISSING_STREETS.md fix 1; Pilies and Arkliu g. have a cobbled carriageway between low kerbs and sidewalks):
# _promote_pedestrian gives them roads.STYLE's class PED_STREET, which no traffic, marking, guard rail, pole or sign rule
# knows. Only lines named as a street: a square (a., aikste, skv.), a closed ring or a way without a name stays painted
# ground. BNE_VILNIUS_PED_STREETS=off: as before.
PED_ON = os.environ.get("BNE_VILNIUS_PED_STREETS", "on").strip().lower() != "off"
PED_STREET = "pedestrian_street"
PED_NAME_ENDS = (" g.", " gatv\u0117", " skg.", " skersgatvis")
PED_DISTRICTS = ("senamiestis", "uzupis", "naujamiestis")
PED_CENTRE_BOX = (54.6800, 25.2660, 54.6905, 25.2910)   # ... and Naujamiestis north of vilniusprops' polygon (Gedimino pr.)
PED_MIN_WIDTH_M = 4.0           # a mapped width under this is not the carriageway's (Vilniaus g. w514446741: 3)
PED_RING_M = 2.0                # a line whose ends are this near each other is a square's outline
# Ways Overture's 2026-11 release still flags is_under_construction that OpenStreetMap has open: every one lies on the
# same-named primary / tertiary line of the 2026-12-11 extract (vilnius_streets.json; all sampled points within 2 m,
# QA_MISSING_STREETS.md fix 4). roads.unbuilt_mask keeps every other flagged way out.
BUILT_WAYS = frozenset((
    330287181, 1424888042, 386745259, 1283708829, 1283708825, 1283708824, 1283708821, 1417577098, 1417577097,
    1358198411,                 # Nemencines pl.
    1509968598))                # Dziaugsmo g.
# (cell_tags) lat0, lon0, lat1, lon1 of the places whose roads differ from the map data's by the two rules above
CHANGED_BOXES = ((54.6690, 25.2560, 54.6905, 25.3080), (54.7738, 25.3833, 54.8018, 25.4042),
                 (54.6772, 25.3868, 54.6781, 25.3978),
                 (54.7585, 25.3120, 54.8115, 25.4440))      # (the city's 2025 ground model came in here: new heights)
CHANGED_TAG = "vcity2"
# level_carriageways: the street, where (its unmasked stretch: on the global model where the city's ground tiles are
# missing), over how much of its south end the
# levelling comes in, and the gaps between the two asphalts' edges it holds wholly at and ends at (m)
LEVEL_STREET = "Nemen\u010din\u0117s pl."
LEVEL_BOX = CHANGED_BOXES[1]
LEVEL_EASE_M = 110.0
LEVEL_GAP_M = (4.0, 10.0)
DIRT_TRAIL_M = (0.9, 1.2)       # a dirt trail's default and widest painted width (narrow, subtle)
BIKE_PAVED = ("", "paved", "asphalt", "chipseal", "unknown")
PAVER_SURFACES = ("paving_stones", "sett", "cobblestone", "unhewn_cobblestone", "concrete", "concrete:plates",
                  "concrete:lanes", "interlocking_pavers", "interlocking_stones", "bricks", "stone", "pavers")
GRAVEL_SURFACES = ("gravel", "fine_gravel", "compacted", "pebblestone")
DIRT_SURFACES = ("dirt", "ground", "unpaved", "grass", "sand", "woodchips", "earth", "mud")
ASPHALT_SURFACES = ("asphalt", "paved", "chipseal")
_WALKS = None

# Soviet microdistrict courtyards (Rapolas, 2026-12-16, round_courtyard_ground): a service way outside the Old Town and
# the centre (vilniusprops.district() "soviet", i.e. the microdistricts) with no width mapped takes COURT_WIDTH_M by
# subclass (STYLE's 4.0 m was the same everywhere), and one with no smoothness mapped "intermediate": roadwear's sealed
# cracks and patches, while roads.GOOD_SMOOTHNESS still keeps it paved (no regional gravel, no aerial verdict). Lines
# and the AI graph need nothing: service ways carry no centre / edge lines and navgraph.SKIP_SUBCLASSES leaves driveways
# and parking aisles out. BNE_VILNIUS_COURTYARDS=off: as before.
COURT_ON = os.environ.get("BNE_VILNIUS_COURTYARDS", "on").strip().lower() != "off"
CITY_BOX = (25.02, 54.56, 25.48, 54.84)        # lon0, lat0, lon1, lat1 (tools_vilnius_citystreets.CITY_BOX)
COURT_WIDTH_M = {"driveway": 3.5, "alley": 3.5, "parking_aisle": 4.0}
COURT_SMOOTHNESS = "intermediate"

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


def walks_path():
    return os.path.join(os.path.dirname(path()), WALKS_FILE)


def riverbank_path():
    return os.path.join(os.path.dirname(path()), RIVERBANK_FILE)


_RIVERBANK = None


def riverbank():
    """The modelled Neris quay (scripts/vilnius_riverbank.py): {"paving": [lon / lat rings], "river": [rings],
    "grass_reach_m": m, "steps": frozenset of OSM way ids}, or None without the file. Read once a process."""
    global _RIVERBANK
    if not ON:
        return None
    with _LOCK:
        if _RIVERBANK is None:
            try:
                with open(riverbank_path(), encoding="utf-8") as fh:
                    d = json.load(fh)
                _RIVERBANK = {"paving": [np.asarray(r, np.float64) for r in d["paving"]],
                              "river": [np.asarray(r, np.float64) for r in d["river"]],
                              "grass_reach_m": float(d["grass_reach_m"]),
                              "steps": frozenset(int(str(s).lstrip("w")) for s in d["steps"])}
            except FileNotFoundError:
                _RIVERBANK = False
            except (OSError, ValueError, KeyError, TypeError) as e:
                log.warning("vilniuscity: %s: %s: %s", riverbank_path(), type(e).__name__, e)
                _RIVERBANK = False
        return _RIVERBANK or None


def hill_path():
    return os.path.join(os.path.dirname(path()), HILL_FILE)


_HILL = None


def hill():
    """Gediminas Hill as the photos show it: {"bare": rings no plant stands in, "grass", "loose", "pavers", "cobble",
    "lawn": rings of ground} (lon / lat), or None without the file. Read once a process."""
    global _HILL
    if not ON:
        return None
    with _LOCK:
        if _HILL is None:
            try:
                with open(hill_path(), encoding="utf-8") as fh:
                    d = json.load(fh)
                _HILL = {k: [np.asarray(r, np.float64).reshape(-1, 2) for r in d[k]]
                         for k in ("bare", "grass", "loose", "pavers", "cobble", "lawn")}
            except FileNotFoundError:
                _HILL = False
            except (OSError, ValueError, KeyError, TypeError) as e:
                log.warning("vilniuscity: %s: %s: %s", hill_path(), type(e).__name__, e)
                _HILL = False
        return _HILL or None


def key():
    """A hash of the data files (revisit.code_key: road tiles built again when they change), '' without any."""
    if not ON:
        return ""
    h, got = hashlib.sha1(), False
    for p in (path(), widths_path()) + ((walks_path(),) if WALKS_ON else ()) + (riverbank_path(), hill_path()):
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


def _load_walks():
    """The walk tag table of vilnius_osm_walks.json: {"ids": sorted int64 way ids, "<column>": str array}, or None."""
    global _WALKS
    with _LOCK:
        if _WALKS is not None:
            return _WALKS or None
        got = {}
        p = walks_path()
        if ON and WALKS_ON and os.path.isfile(p):
            try:
                with open(p, "r", encoding="utf-8") as fh:
                    doc = json.load(fh)
                cols = list(doc.get("columns") or ())
                ways = doc.get("ways") or {}
                ids = np.fromiter((int(k) for k in ways), np.int64, len(ways))
                order = np.argsort(ids, kind="stable")
                rows = list(ways.values())
                got["ids"] = ids[order]
                for j, c in enumerate(cols):
                    got[c] = np.asarray(["" if rows[k][j] is None else str(rows[k][j]).strip().lower()
                                         for k in order.tolist()], dtype=str)
                log.info("Vilnius walk tags: %d ways from %s", len(ids), p)
            except Exception as ex:
                log.warning("Vilnius walk tags: %s unreadable: %s: %s", p, type(ex).__name__, ex)
                got = {}
        _WALKS = got
        return got or None


def _way_ids(feats):
    """int64 OSM way id per feature from Overture's src_record ("w<id>@<v>"), -1 where none."""
    rec = feats.attrs.get("src_record")
    n = len(feats)
    out = np.full(n, -1, np.int64)
    if rec is None:
        return out
    for i, r in enumerate(np.asarray(rec).tolist()):
        s = str(r or "")
        if s[:1] == "w":
            k = s.find("@")
            d = s[1:k] if k > 0 else s[1:]
            if d.isdigit():
                out[i] = int(d)
    return out


def _join_walks(feats):
    """OSM bicycle / foot / footway tags of the layer's walk lines (vilnius_osm_walks.json): attrs vilnius_bicycle,
    vilnius_foot and osm_footway (where the layer has none), in place. True when anything was set."""
    if not WALKS_ON or feats.__dict__.get("_vilniuswalks_done") is feats.attrs.get("class"):
        return False
    tab = _load_walks()
    cls = feats.attrs.get("class")
    if tab is None or cls is None:
        return False
    cls = np.asarray(cls).astype(str)
    walk = np.isin(cls, WALK_CLASSES + ("steps",))
    feats.__dict__["_vilniuswalks_done"] = feats.attrs.get("class")
    if not walk.any():
        return False
    wid = _way_ids(feats)
    ids = tab["ids"]
    pos = np.minimum(np.searchsorted(ids, wid), max(len(ids) - 1, 0))
    hit = walk & (wid >= 0) & (len(ids) > 0) & (ids[pos] == wid) if len(ids) else np.zeros(len(feats), bool)
    if not hit.any():
        return False
    n = len(feats)
    for col, attr in (("bicycle", "vilnius_bicycle"), ("foot", "vilnius_foot"), ("footway", "osm_footway")):
        if col not in tab:
            continue
        cur = feats.attrs.get(attr)
        vals = np.full(n, "", dtype=object) if cur is None else np.asarray(cur, dtype=object).copy()
        src = tab[col][pos]
        take = hit & (src != "") & np.asarray([_empty(v) for v in vals.tolist()], bool)
        vals[take] = src[take]
        feats.attrs[attr] = np.asarray(["" if _empty(v) else str(v) for v in vals.tolist()], dtype=str)
    if "surface" in tab:        # (the OSM surface where the streamed map says "unknown" or nothing: Mesiniu g.'s cobbles)
        import roads
        cur = feats.attrs.get("osm_surface")
        vals = np.full(n, None, object) if cur is None else np.asarray(cur, object).copy()
        src = tab["surface"][pos]
        drawn = PAVER_SURFACES + GRAVEL_SURFACES + DIRT_SURFACES + ASPHALT_SURFACES     # (walk_paint's)
        lost = []
        for i in np.flatnonzero(hit & (src != "") & (src != "unknown")).tolist():
            have = str(roads._surface_value(feats, i) or "").strip().lower()
            # (nothing mapped: walk_paint's pavers stand where the tag is one it leaves out, a wooden bridge's)
            if have == "unknown" or (have in ("", "nan", "none") and str(src[i]) in drawn):
                lost.append(i)
        if lost:
            vals[lost] = src[lost].astype(object)
            feats.attrs["osm_surface"] = vals
            for memo in ("_map_surface_values", "_road_specs", "_osm_surface_col", "_spec_inputs"):
                feats.__dict__.pop(memo, None)
    feats.__dict__.pop("_vilnius_walk_paint", None)
    feats.__dict__["_vilniuswalks_done"] = feats.attrs.get("class")
    return True


def built_mask(feats):
    """(n,) bool: the ways BUILT_WAYS says are open, whatever the streamed map's construction flag says."""
    n = len(feats)
    rec = feats.attrs.get("src_record") if ON else None
    if rec is None:
        return np.zeros(n, bool)
    return np.isin(_way_ids(feats), np.fromiter(BUILT_WAYS, np.int64, len(BUILT_WAYS)))


def cell_tags(key):
    """() or (tag,): cell key ("z/x/y" or (z, x, y)) or one of the eight round it holds a road of CHANGED_BOXES: its
    facts and plans (keyed by the map data, not the code) are made anew, every other cell's stay."""
    if not ON:
        return ()
    try:
        import mapcells
        z, x, y = (int(v) for v in (key.split("/") if isinstance(key, str) else key))
        lo0, la0, _, _ = mapcells.CellKey(z, x - 1, y + 1).bounds()
        _, _, lo1, la1 = mapcells.CellKey(z, x + 1, y - 1).bounds()
    except (TypeError, ValueError):
        return ()
    hit = any(la0 <= b[2] and la1 >= b[0] and lo0 <= b[3] and lo1 >= b[1] for b in CHANGED_BOXES)
    return (CHANGED_TAG + ("" if PED_ON else "-noped"),) if hit else ()


def level_carriageways(plans, feats, frame):
    """[(index, new z)]: the two carriageways of LEVEL_STREET (LEVEL_BOX) at one height where they run side by side. The
    ground there was only the ~30 m global model (now the city's, data/lithuania/terrarium): each carriageway took its
    own heights off it, and the two stood up to 2 m apart where their asphalt meets. Both go to the mean of
    the two, wholly where LEVEL_GAP_M[0] or less lies between their edges, not at all past LEVEL_GAP_M[1]. plans:
    grading's [(feature id, Plan)] in frame (ENU m), not changed here."""
    names = feats.attrs.get("name") if ON and feats is not None and len(feats) else None
    if names is None:
        return []
    own = {str(feats.ids[i]) for i in np.flatnonzero(np.asarray(names) == LEVEL_STREET)}
    la0, lo0, la1, lo1 = LEVEL_BOX
    lines = []
    for j, (fid, p) in enumerate(plans):
        if fid not in own or len(p.xy) < 2:
            continue
        xy = np.asarray(p.xy, np.float64)[:, :2]
        lat, lon, _ = frame.enu_to_geodetic(xy[:, 0], xy[:, 1], 0.0)
        lat, lon = np.asarray(lat), np.asarray(lon)
        # (eased in from the box's south end, where the road goes on over the lidar ground as it was)
        w = np.clip((lat - la0) * 111320.0 / LEVEL_EASE_M, 0.0, 1.0) * ((lat <= la1) & (lon >= lo0) & (lon <= lo1))
        lines.append((j, xy, np.asarray(p.z, np.float64), float(p.road_half), w * w * (3.0 - 2.0 * w)))
    out = []
    for j, P, z, rh, ease in lines:
        if not ease.any():
            continue
        g = np.gradient(P, axis=0)
        g /= np.maximum(np.hypot(g[:, 0], g[:, 1]), 1e-9)[:, None]
        best, zq = np.full(len(P), np.inf), z.copy()
        for k, Q, qz, qh, _w in lines:
            if k == j:
                continue
            a, d = Q[:-1], np.diff(Q, axis=0)
            ll = np.maximum((d * d).sum(1), 1e-12)
            t = np.clip(((P[:, None] - a[None]) * d[None]).sum(2) / ll[None], 0.0, 1.0)
            dist = np.hypot(*np.moveaxis(a[None] + t[..., None] * d[None] - P[:, None], 2, 0))
            # (only a line drawn the other way: the other carriageway, never this one's next piece)
            dist[(g @ d.T) / np.sqrt(ll)[None] > -0.8] = np.inf
            s, r = dist.argmin(1), np.arange(len(P))
            gap = dist[r, s] - rh - qh
            take = gap < best
            best[take] = gap[take]
            zq[take] = (qz[s] + (qz[s + 1] - qz[s]) * t[r, s])[take]
        u = np.clip((best - LEVEL_GAP_M[0]) / (LEVEL_GAP_M[1] - LEVEL_GAP_M[0]), 0.0, 1.0)
        dz = 0.5 * (zq - z) * (1.0 - u * u * (3.0 - 2.0 * u)) * ease
        if np.abs(dz).max() > 0.01:
            out.append((j, z + dz))
    return out


def _promote_pedestrian(feats):
    """The named pedestrian streets (PED_*) of the layer as roads.STYLE's PED_STREET, with a sidewalk each side, in
    place. True when there was one."""
    cls = feats.attrs.get("class")
    names = feats.attrs.get("name")
    if not (ON and PED_ON) or cls is None or names is None:
        return False
    import mapgeom
    import roads
    import vilniusprops
    c = np.asarray(cls).astype(str)
    cand = np.flatnonzero(c == "pedestrian")
    sub = feats.attrs.get("subtype")
    if sub is not None and len(cand):
        cand = cand[np.asarray(sub).astype(str)[cand] == "road"]
    if not len(cand):
        return False
    rules = getattr(feats, "rules", None) or {}
    skip = _rows_by_feature(rules.get("flags"), WALK_SKIP_FLAGS) | _nonzero_level(rules.get("level"))
    picked = []
    for i in cand.tolist():
        name = str(names[i] or "").strip().lower()
        if i in skip or not name.endswith(PED_NAME_ENDS) or int(feats.kind[i]) != mapgeom.LINE:
            continue
        a = feats.coord_off[feats.ring_off[feats.part_off[i]]]
        b = feats.coord_off[feats.ring_off[feats.part_off[i + 1]]]
        if b - a < 2:
            continue
        ll = np.asarray(feats.lonlat[a:b], np.float64)
        (x0, x1), (y0, y1) = _xy(ll[[0, -1], 0], ll[[0, -1], 1])
        if len(ll) > 3 and math.hypot(x1 - x0, y1 - y0) < PED_RING_M:
            continue
        lon, lat = ll[len(ll) // 2]
        b = PED_CENTRE_BOX
        if (b[0] <= lat <= b[2] and b[1] <= lon <= b[3]) or any(
                vilniusprops._in_poly(float(lat), float(lon), vilniusprops._POLY[d]) for d in PED_DISTRICTS):
            picked.append(i)
    if not picked:
        return False
    c = c.astype(object)
    c[picked] = PED_STREET
    feats.attrs["class"] = c.astype(str)
    sw = feats.attrs.get("osm_sidewalk")
    sw = np.full(len(feats), "", object) if sw is None else np.asarray(sw, object).copy()
    for i in picked:
        if str(sw[i]).strip().lower() not in ("left", "right"):
            sw[i] = "both"
    feats.attrs["osm_sidewalk"] = np.asarray(["" if _empty(v) else str(v) for v in sw.tolist()], dtype=str)
    t = rules.get("width")
    if t is not None and len(t.feature):        # (a mapped width too narrow for the street: the class's own instead)
        try:
            thin = np.isin(np.asarray(t.feature), picked) & (np.asarray(t.value, np.float64) < PED_MIN_WIDTH_M)
        except (TypeError, ValueError):
            thin = np.zeros(len(t.feature), bool)
        if thin.any():
            feats.rules["width"] = type(t)(*(np.asarray(v)[~thin] for v in (t.feature, t.value, t.start, t.end)))
    for memo in ("_road_specs", "_width_rejected", "_width_table", "_unbuilt", "_osm_surface_col",
                 "_map_surface_values", "_spec_inputs", "_vilnius_walk_paint", "_vilnius_walk_segments"):
        feats.__dict__.pop(memo, None)
    if "_vilniuswalks_done" in feats.__dict__:
        feats.__dict__["_vilniuswalks_done"] = feats.attrs["class"]
    return True


def _rows_by_feature(table, values):
    """Set of features with a rule row whose value is in values (any range of it)."""
    if table is None or not len(table.feature):
        return set()
    v = np.asarray(table.value)
    sel = np.isin(v.astype(str), values) if v.dtype.kind in "UO" else np.zeros(len(v), bool)
    return set(np.asarray(table.feature)[sel].tolist())


def _nonzero_level(table):
    if table is None or not len(table.feature):
        return set()
    try:
        v = np.asarray(table.value, np.float64)
    except (TypeError, ValueError):
        return set()
    return set(np.asarray(table.feature)[np.isfinite(v) & (v != 0)].tolist())


def _old_town_way(feats, i):
    """Does the way's middle point lie in the Old Town or Uzupis?"""
    try:
        import vilniusprops
        ring = np.concatenate([np.asarray(r, np.float64)[:, :2] for part in feats.parts(i) for r in part])
        lo, la = ring[len(ring) // 2]
        return vilniusprops.district(float(la), float(lo)) == "heritage"
    except Exception:
        return False


def walk_paint(feats):
    """{feature index: (kind, width m)} of the layer's walk lines to paint on the ground (kind "bike", "pavers",
    "asphalt", "gravel" or "dirt"; surface.WALK_MATERIAL), kept on the layer. Lines only, no steps, nothing off level 0
    (a mapped level other than 0 anywhere on it: skywalks, underpasses) and nothing indoor / covered / unbuilt;
    bridges and tunnels are cut out by the caller (roads.ground_parts). Pure but for the memo."""
    got = feats.__dict__.get("_vilnius_walk_paint")
    if got is not None:
        return got
    got = {}
    if not (ON and WALKS_ON) or feats is None or not len(feats):
        return got
    import mapgeom
    import roads
    cls = feats.attrs.get("class")
    sub = feats.attrs.get("subtype")
    if cls is None:
        feats.__dict__["_vilnius_walk_paint"] = got
        return got
    cls = np.asarray(cls).astype(str)
    cand = np.flatnonzero(np.isin(cls, WALK_CLASSES))
    if sub is not None:
        cand = cand[np.asarray(sub).astype(str)[cand] == "road"]
    if not len(cand):
        feats.__dict__["_vilnius_walk_paint"] = got
        return got
    rules = getattr(feats, "rules", None) or {}
    skip = _rows_by_feature(rules.get("flags"), WALK_SKIP_FLAGS) | _nonzero_level(rules.get("level"))
    layer = roads._osm  # (OSM layer tag: osm_layer, osmtags.py)
    unb = roads.unbuilt_mask(feats)
    bic = feats.attrs.get("vilnius_bicycle")
    foot = feats.attrs.get("vilnius_foot")
    fw = feats.attrs.get("osm_footway")
    subcl = feats.attrs.get("subclass")
    sub_rule = rules.get("subclass")
    for i in cand.tolist():
        if i in skip or unb[i] or int(feats.kind[i]) != mapgeom.LINE:
            continue
        lay = layer(feats, "layer", i)
        if lay is not None and lay != 0:
            continue
        c = cls[i]
        wmax = PEDESTRIAN_WIDTH_M if c == "pedestrian" else WALK_WIDTH_M[1]
        bike = c == "cycleway" or (bic is not None and str(bic[i]) == "designated")
        sidewalk = (fw is not None and str(fw[i]) == "sidewalk") or (
            subcl is not None and str(subcl[i]) == "sidewalk") or roads._rule_value(sub_rule, i) == "sidewalk"
        raw = str(roads._surface_value(feats, i) or "").strip().lower()
        s = str(roads.surface_token(raw) or "") if raw else ""
        if bike and s in BIKE_PAVED:
            kind = "bike"
        elif s in PAVER_SURFACES or raw in PAVER_SURFACES:
            kind = "pavers"
        elif s in GRAVEL_SURFACES:
            kind = "gravel"
        elif s in DIRT_SURFACES:
            # a dirt trail: kept narrow and only where it is a way people are meant to use (a forest's informal
            # desire paths, highway=path with no designation, are left to the forest floor)
            if c == "path" and not bike and not (foot is not None and str(foot[i]) == "designated"):
                continue
            kind = "dirt"
        elif s in ASPHALT_SURFACES:
            kind = "asphalt"
        elif s == "":
            if c in ("footway", "pedestrian"):
                kind = "pavers"     # (an urban footway with no surface mapped: Vilnius's grey trinkelės)
            else:
                continue            # (a path with no surface: most likely an informal one)
        else:
            continue                # (wood, metal, steps-like or unknown values: boardwalks and the like)
        w = roads._osm(feats, "width", i, WALK_WIDTH_M[0], wmax)
        if w is None:
            rv = roads._rule_value(rules.get("width"), i)
            try:
                w = float(rv) if rv is not None else None
            except (TypeError, ValueError):
                w = None
            if w is not None and not (WALK_WIDTH_M[0] <= w <= wmax):
                w = None
        if kind == "dirt":
            w = min(w if w is not None else DIRT_TRAIL_M[0], DIRT_TRAIL_M[1])
        elif w is None:
            w = WALK_DEFAULT_M["bike" if bike else "sidewalk" if sidewalk else c]
        if c == "pedestrian" and kind == "pavers" and not sidewalk and w < PEDESTRIAN_OLD_TOWN_M and _old_town_way(feats, i):
            w = PEDESTRIAN_OLD_TOWN_M       # (a mapped width is the carriageway's between the kerbs: Pilies g. 6 m)
        got[i] = (kind, float(w))
    feats.__dict__["_vilnius_walk_paint"] = got
    return got


def join(feats):
    """The city's surfaces and bus lanes on the roads layer feats (module docstring), and the walk lines' OSM tags
    (_join_walks). True when anything changed."""
    if not ON or feats is None or not len(feats):
        return False
    walks = court = False
    try:
        walks = _join_walks(feats)
    except Exception as ex:          # (the roads as they are)
        log.debug("vilnius walk tags: %s: %s", type(ex).__name__, ex)
    try:
        walks = _promote_pedestrian(feats) or walks
    except Exception as ex:          # (the roads as they are)
        log.warning("vilnius pedestrian streets: %s: %s", type(ex).__name__, ex)
    city = _join_city(feats)
    try:
        court = _join_courtyards(feats)
    except Exception as ex:          # (the roads as they are)
        log.debug("vilnius courtyards: %s: %s", type(ex).__name__, ex)
    return city or walks or court


def _join_courtyards(feats):
    """Courtyard service ways (COURT_*): osm_width and osm_smoothness where the layer has none, in place. After
    _join_city (a GRPK width it gave stays). True when anything was set."""
    if not (ON and COURT_ON) or feats.__dict__.get("_vilniuscourt_done") is feats.attrs.get("class"):
        return False
    cls = feats.attrs.get("class")
    if cls is None:
        return False
    feats.__dict__["_vilniuscourt_done"] = cls
    cls = np.asarray(cls).astype(str)
    cand = np.flatnonzero(cls == "service")
    sub_attr = feats.attrs.get("subtype")
    if sub_attr is not None and len(cand):
        cand = cand[np.asarray(sub_attr).astype(str)[cand] == "road"]
    if not len(cand):
        return False
    import roads
    import vilniusprops
    lo0, la0, lo1, la1 = CITY_BOX
    n = len(feats)
    ow = feats.attrs.get("osm_width")
    width = np.full(n, np.nan) if ow is None else np.asarray(ow).copy()
    if width.dtype.kind not in "fO":
        width = width.astype(np.float64)
    osm_sm = feats.attrs.get("osm_smoothness")
    smooth = np.full(n, "", dtype=object) if osm_sm is None else np.asarray(osm_sm, dtype=object).copy()
    rules = getattr(feats, "rules", None) or {}
    wt = rules.get("width")
    ruled = set(np.asarray(wt.feature).tolist()) if wt is not None and len(wt.feature) else set()
    subcl = feats.attrs.get("subclass")
    sub_rule = rules.get("subclass")
    changed = 0
    for i in cand.tolist():
        a = feats.coord_off[feats.ring_off[feats.part_off[i]]]
        b = feats.coord_off[feats.ring_off[feats.part_off[i + 1]]]
        if b <= a:
            continue
        lon, lat = (float(v) for v in feats.lonlat[(a + b - 1) // 2])
        if not (lo0 <= lon <= lo1 and la0 <= lat <= la1) or vilniusprops.district(lat, lon) != "soviet":
            continue
        sc = roads._rule_value(sub_rule, i) or (str(subcl[i]) if subcl is not None else "")
        w = COURT_WIDTH_M.get(str(sc))
        if w is not None and i not in ruled and _empty_num(width[i]):
            width[i] = w
            changed += 1
        if _empty(smooth[i]):
            smooth[i] = COURT_SMOOTHNESS
            changed += 1
    if not changed:
        return False
    feats.attrs["osm_width"] = width
    feats.attrs["osm_smoothness"] = np.asarray(["" if _empty(v) else str(v) for v in smooth.tolist()], dtype=str)
    for memo in ("_road_specs", "_width_rejected", "_width_table", "_unbuilt"):
        feats.__dict__.pop(memo, None)
    if feats.__dict__.get("_vilniuscity_done") is not None:     # (the city join's memo: these are its own columns)
        feats.__dict__["_vilniuscity_done"] = tuple(feats.attrs.get(c) for c in _MEMO_COLS)
    return True


def _join_city(feats):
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
