"""Shared, reusable 2D Carriageway Exclusion Mask & Surface-Priority Clipping API.

Implements P3-B design rules:
  1. Strict 2D surface priority:
       bridge deck (70) > motorway/trunk/primary/secondary/tertiary (60)
       > residential/living_street/service/unclassified (50) > cycleway (40)
       > footway/pedestrian/sidewalk (30) > parking/path (20)
  2. Split margins:
       - margin_m = 0.0 (exact carriageway edge) for clip_lower_priority(), so no
         40 cm gap is carved between curbs and sidewalks.
       - margin_m = 0.40 strictly for contains() / clearance_m() used by props,
         signs, lamps, trolley poles, and trees.
  3. Local Z-check on sloped ramps:
       Evaluates local |Z_a(x, y) - Z_b(x, y)| < 0.35 m at the actual overlap
       centroid/samples (never polygon-wide z_range or strict OSM layer equality),
       so bridge abutments clip cleanly at grade while elevated ramps never delete
       lower-level roads passing underneath.
  4. Sliver & UV safety:
       Filters degenerate slivers (area < 0.05 m^2 or thin razor slivers with
       4*pi*area/perim^2 < 0.015 when area < 0.25 m^2) and provides clean
       spline-projected (u, v) UVs for clipped polygons.
  5. Performance:
       Queries individual polygons via shapely.STRtree (never upfront unary_union).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import numpy as np
import dmath
import dnp
from shapely import STRtree
from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Point, Polygon

PROP_MARGIN_M = 0.40
TREE_MARGIN_M = 0.80
CURB_TARGET_OFFSET_M = 0.55
MAX_RELOCATE_SHIFT_M = 3.5
CLIP_MARGIN_M = 0.0
LOCAL_Z_TOL_M = 0.35
MIN_POLY_AREA_M2 = 0.05
SLIVER_AREA_CUTOFF_M2 = 0.25
SLIVER_COMPACTNESS_MIN = 0.015
# Opt-in for callers that place furniture on the kerb (vilniussigns: from_roads(close_gaps_m=..., floor_halves=True)):
# - MEDIAN_CLOSE_M: a morphological closing (mitre buffer +r then -r) of the ground carriageways' union; what it adds
#   (a divider narrower than 2 r between two parallel one-way carriageways, the notch of a junction corner) counts as
#   carriageway for contains() / clearance_m(), so no sign stands on a sliver of "kerb" between the lanes. Off by
#   default: the trolleybus masts of Vilnius do stand in narrow central reservations (vilniustrolley's own mask).
# - URBAN_LANE_MIN_M: the narrowest lane of a trunk / primary / secondary; its carriageway is at least
#   URBAN_DEFAULT_LANES x this wide (fewer where its lanes say fewer), so a road whose width came out too narrow (a
#   two-way primary of 4 lanes measured 4.0 m: the 2026-12-16 audit) still covers its outer lanes and bus bays. The
#   mapped lanes only lower it: a one-way half of a divided road often carries the whole road's count (Pilaitės pr.:
#   lanes 6 on a 10 m one-way carriageway), which would push the floor past the kerb.
MEDIAN_CLOSE_M = 1.0
MIN_GAP_AREA_M2 = 0.5
URBAN_LANE_MIN_M = 3.0
URBAN_FLOOR_CLASSES = frozenset({"trunk", "primary", "secondary"})
# (two-way, one-way): a safety net under a width that came out absurd, not a second guess of the measured ones (a
# two-way trunk access road of 6.25 m, lanes unmapped, is real: 4 lanes there pushed its signs 3 m into the verge)
URBAN_DEFAULT_LANES = {"trunk": (2, 2), "primary": (2, 2), "secondary": (2, 1)}

OVERHEAD_EXEMPT_GROUPS = frozenset({
    "lamplens", "lampglow", "high_mast_light", "fr_lantern_light",
    "wallsign_logistics", "wallsign_rentabox", "wallsign_lemon", "wallsign_turboburger",
    "rooftank", "door",
})

SURFACE_PRIORITY = {
    "bridge_deck": 70,
    "motorway": 60,
    "motorway_link": 60,
    "trunk": 60,
    "trunk_link": 60,
    "primary": 60,
    "primary_link": 60,
    "secondary": 60,
    "secondary_link": 60,
    "tertiary": 60,
    "tertiary_link": 60,
    "busway": 60,
    "residential": 50,
    "living_street": 50,
    "pedestrian_street": 50,        # (Vilnius, roads.CAR_FREE: driven by the player, kept clear of posts)
    "service": 50,
    "unclassified": 50,
    "unknown": 50,
    "track": 50,
    "cycleway": 40,
    "footway": 30,
    "pedestrian": 30,
    "sidewalk": 30,
    "plaza": 30,
    "crossing": 30,
    "parking": 20,
    "path": 20,
    "steps": 20,
}

DRIVEABLE_MIN_PRIORITY = 50

# Bridge decks (from_roads(decks=...): roads' bridge parts, their own widths and heights). A deck is a slab DECK_DEPTH_M
# thick whose top reaches DECK_EDGE_M past its lanes, the parapet on that strip (roadmesh.DECK_DEPTH, PARAPET_W). No
# post, pole or plate between DECK_UNDER_M below its underside and its surface, nor on its lanes (2026-12-23: 41 posts
# and poles stood through Vilnius's overpasses, the pass knew the ground roads only and the items' feet only).
DECK_DEPTH_M = 1.2
DECK_EDGE_M = 0.45
DECK_UNDER_M = 0.5
DECK_LANE_STAND_M = 0.6         # an item's foot this near over a deck's surface stands on it
DECK_PAD_M = 0.2                # m: a post's own half width
SIGN_ROOM_M = 3.0               # m under a deck from which a road passes there: its own sign, moved along that road ...
SIGN_ROAD_M = 3.0               # ... when it stands this near that road's edge; else it was seen on the bridge
SLIDE_MAX_M, SLIDE_STEP_M = 25.0, 1.0   # a lower road's pole moves along its road at most this far to clear a deck
SLIDE_ROAD_M = 9.0              # ... the road whose edge is within this
SLIDE_APART_M = 3.0             # ... and not onto another post
# The painted strip between two carriageways of one direction, or a ramp and its road (from_roads(painted_gaps=True)): up
# to 2 x GAP_CLOSE_M wide, running together within about 30 degrees: road for every post and piece of furniture, unless
# a kerbed median is drawn there (roads.build_tile's bands, _draws_median).
GAP_CLOSE_M = 4.0               # (vilniussigns.ISLAND_CLOSE_M, the signs' own)
GAP_COS_MIN = 0.85
GAP_LEVEL_M = 1.0
# what stands between carriageways by right: barriers and their markers, signals on their islands
GAP_FREE_PREFIXES = ("ltp_delineator", "eu_marker", "lt_tl", "signal", "guardrail", "fence", "chainlink", "noisewall",
                     "sub_", "barrier")
# on walls or roofs, along lines, or of another scale: never judged against a deck
DECK_FREE_PREFIXES = ("door", "wallsign", "roof", "ltp_shop_sign", "fence", "chainlink", "noisewall", "guardrail",
                      "barrier", "sub_", "pylon", "towercrane", "ltp_lamp_banner")
# The pieces that hang on a post or pole and go where it goes: a sign's plates and clamps, a pole's arm and banner, a
# lamp's lens and glow.
PLATE_PREFIXES = ("lts_k", "lts_clamp")
LENS_GROUPS = frozenset({"lamplens", "lampglow", "lamplens_white", "lamplens_yellow", "high_mast_light",
                         "fr_lantern_light"})
SIGN_POST_PREFIXES = ("lts_post", "lts_cantilever", "lts_gantry")
POLE_PREFIXES = ("lt_trolley_pole", "catpost", "catmast", "streetlight", "eu_lamp", "fr_lantern", "eu_pole_", "pole",
                 "eu_wood_pole", "fr_wood_pole", "trolley_pole")
POLE_NOT = LENS_GROUPS | {"polelamp"}
MOUNT_REACH_M = 0.8             # a plate, clamp, arm or banner this near a post's axis hangs on it


def floored_half_width(cls: str, half_width: float, lanes=None, oneway: bool = False) -> float:
    """half_width, at least half of n x URBAN_LANE_MIN_M for a trunk / primary / secondary carriageway (not their
    links: a slip road's one lane is its width); n: URBAN_DEFAULT_LANES, or lanes where that is fewer."""
    c = str(cls or "").lower()
    if c not in URBAN_FLOOR_CLASSES:
        return float(half_width)
    try:
        n = int(lanes or 0)
    except (TypeError, ValueError):
        n = 0
    d = URBAN_DEFAULT_LANES[c][1 if oneway else 0]
    n = d if n <= 0 else min(n, d)
    return max(float(half_width), 0.5 * n * URBAN_LANE_MIN_M)


def surface_priority(cls: str, is_bridge: bool = False) -> int:
    if is_bridge:
        return SURFACE_PRIORITY["bridge_deck"]
    return SURFACE_PRIORITY.get(str(cls or "").lower(), 20)


@dataclass(frozen=True)
class SurfaceFeature:
    poly: Polygon
    priority: int
    cls: str
    centerline_xy: np.ndarray
    centerline_z: np.ndarray
    layer: int = 0
    is_bridge: bool = False
    half_width: float = 0.0
    fid: str = ""
    spec: object = None
    slab: bool = False                  # a road bridge's drawn slab (deck_features): sidewalks and tapers with it
    halves: np.ndarray | None = None    # its half width at each point where it tapers

    def half_at(self, x: float, y: float) -> float:
        """The half width at the spot of the centreline nearest (x, y)."""
        if self.halves is None:
            return self.half_width
        line = LineString(self.centerline_xy)
        at = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(self.centerline_xy, axis=0).T))]
        return float(dnp.interp(line.project(Point(x, y)), at, self.halves))

    def local_z(self, x: float, y: float) -> float:
        """Interpolate local Z at (x, y) by projecting onto the 3D centerline."""
        xy = self.centerline_xy
        z = self.centerline_z
        if len(xy) == 0:
            return 0.0
        if len(xy) == 1:
            return float(z[0])
        a = xy[:-1]
        b = xy[1:]
        d = b - a
        l2 = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
        px = x - a[:, 0]
        py = y - a[:, 1]
        t = np.where(l2 > 1e-12, (px * d[:, 0] + py * d[:, 1]) / np.maximum(l2, 1e-12), 0.0)
        t = np.clip(t, 0.0, 1.0)
        cx = a[:, 0] + t * d[:, 0]
        cy = a[:, 1] + t * d[:, 1]
        dist2 = (x - cx) ** 2 + (y - cy) ** 2
        idx = int(np.argmin(dist2))
        return float(z[idx] + t[idx] * (z[idx + 1] - z[idx]))


def ribbon_polygon(centerline_xy: np.ndarray, half_width: float) -> Polygon | None:
    """Build an exact 2D ribbon polygon (margin_m = 0.0) from a centerline and half-width."""
    xy = np.asarray(centerline_xy, dtype=np.float64)[:, :2]
    if len(xy) < 2 or half_width <= 0.0:
        return None
    ls = LineString(xy)
    if ls.length <= 1e-6:
        return None
    poly = ls.buffer(float(half_width), cap_style="flat", join_style="mitre", mitre_limit=2.0)
    if poly.is_empty:
        return None
    if not poly.is_valid:
        poly = poly.buffer(0.0)
    if isinstance(poly, Polygon):
        return poly
    if isinstance(poly, MultiPolygon) and len(poly.geoms) > 0:
        return max(poly.geoms, key=lambda g: g.area)
    return None


def _extract_clean_polygons(geom, min_area_m2: float = MIN_POLY_AREA_M2) -> list[Polygon]:
    """Decompose geometry into valid Polygons and filter degenerate/thin slivers."""
    if geom is None or geom.is_empty:
        return []
    raw: list[Polygon] = []
    if isinstance(geom, Polygon):
        raw.append(geom)
    elif isinstance(geom, (MultiPolygon, GeometryCollection)):
        for g in geom.geoms:
            raw.extend(_extract_clean_polygons(g, min_area_m2=min_area_m2))
        return raw

    out: list[Polygon] = []
    for p in raw:
        if not p.is_valid:
            p = p.buffer(0.0)
        if not isinstance(p, Polygon) or p.is_empty:
            continue
        area = float(p.area)
        if area < min_area_m2:
            continue
        perim = float(p.length)
        if area < SLIVER_AREA_CUTOFF_M2 and perim > 1e-6:
            compactness = (4.0 * math.pi * area) / (perim * perim)
            if compactness < SLIVER_COMPACTNESS_MIN:
                continue
        out.append(p)
    return out


def project_spline_uvs(
    xy_pts: np.ndarray,
    centerline_xy: np.ndarray,
    tile_len: float = 6.0,
    tile_width: float = 2.5,
) -> np.ndarray:
    """Compute clean spline-projected (u, v) UVs for clipped polygon vertices.

    u = longitudinal station / tile_len, v = signed lateral offset / tile_width.
    Preserves distortion-free UVs on sidewalks/cobbles after 2D boolean clipping.
    """
    pts = np.asarray(xy_pts, dtype=np.float64)[:, :2]
    cl = np.asarray(centerline_xy, dtype=np.float64)[:, :2]
    if len(pts) == 0:
        return np.empty((0, 2), dtype=np.float64)
    if len(cl) < 2:
        return np.column_stack([pts[:, 0] / max(tile_len, 1e-6), pts[:, 1] / max(tile_width, 1e-6)])

    segs = cl[1:] - cl[:-1]
    seg_len = np.hypot(segs[:, 0], segs[:, 1])
    cum_s = np.r_[0.0, np.cumsum(seg_len)]
    l2 = seg_len * seg_len

    uvs = np.empty((len(pts), 2), dtype=np.float64)
    for i, (px, py) in enumerate(pts):
        dx = px - cl[:-1, 0]
        dy = py - cl[:-1, 1]
        t = np.where(l2 > 1e-12, (dx * segs[:, 0] + dy * segs[:, 1]) / np.maximum(l2, 1e-12), 0.0)
        t = np.clip(t, 0.0, 1.0)
        cx = cl[:-1, 0] + t * segs[:, 0]
        cy = cl[:-1, 1] + t * segs[:, 1]
        dist2 = (px - cx) ** 2 + (py - cy) ** 2
        idx = int(np.argmin(dist2))
        s = cum_s[idx] + t[idx] * seg_len[idx]
        # signed lateral offset via 2D cross product with unit tangent
        L = max(float(seg_len[idx]), 1e-9)
        tx, ty = segs[idx, 0] / L, segs[idx, 1] / L
        lat = -(px - cx[idx]) * ty + (py - cy[idx]) * tx
        uvs[i, 0] = s / max(tile_len, 1e-6)
        uvs[i, 1] = lat / max(tile_width, 1e-6)
    return uvs


def deck_features(parts: Iterable) -> list[SurfaceFeature]:
    """The bridge decks as surfaces with real widths and heights, is_bridge. parts: a road bridge's part (fid, spec, xy
    (k, 2), z (k,), ...), its lanes (roads.BridgeProfiles.parts); a dict {"n": xy+z line, "w": width}: a railway's deck
    (railways.tile_mesh); one with "deck" True: the slab a road's deck is drawn with (roads.build_tile's deck_context:
    its sidewalks, shift and tapers "ws"), on whose edges a post may stand."""
    out = []
    for item in parts or ():
        halves = None
        if isinstance(item, dict):
            n = np.asarray(item.get("n", ()), dtype=np.float64)
            if n.ndim != 2 or len(n) < 2 or n.shape[1] < 3 or item.get("tunnel") or item.get("noslab"):
                continue
            fid, spec, xy, z, w = item.get("fid", ""), None, n[:, :2], n[:, 2], float(item.get("w", 0.0) or 0.0)
            slab, cls = bool(item.get("deck")), str(item.get("cls", "") or "")
            if item.get("ws") is not None and len(item["ws"]) == len(n):
                halves = 0.5 * np.asarray(item["ws"], dtype=np.float64)
        else:
            fid, spec, xy, z = item[:4]
            xy, z = np.asarray(xy, dtype=np.float64)[:, :2], np.asarray(z, dtype=np.float64)
            w, slab, cls = float(getattr(spec, "width", 0.0) or 0.0), False, str(getattr(spec, "cls", "") or "")
        if len(xy) < 2 or w <= 0.0:
            continue
        if halves is None:
            poly = ribbon_polygon(xy, 0.5 * w)
        else:
            from shapely.ops import unary_union
            poly = unary_union([p for p in (ribbon_polygon(xy[k:k + 2], 0.5 * float(halves[k] + halves[k + 1]))
                                            for k in range(len(xy) - 1)) if p is not None])
        if poly is None or poly.is_empty:
            continue
        out.append(SurfaceFeature(poly=poly, priority=surface_priority(cls, is_bridge=True), cls=cls, centerline_xy=xy,
                                  centerline_z=z, layer=int(getattr(spec, "layer", 1) or 1), is_bridge=True,
                                  half_width=0.5 * w, fid=str(fid), spec=spec, slab=slab, halves=halves))
    return out


def _draws_median(spec) -> bool:
    """Does roads.build_tile draw this carriageway a kerbed median band (roads._offsets' two cases)?"""
    import roads
    try:
        if roads.median_side(spec) is None or spec.kind not in roads.BUILT:
            return False
        return bool(getattr(spec, "street", None) is not None or roads.has_sidewalks(spec)
                    or (roads.MEDIAN_LAWN_ON and roads._median_band_bare_ok(spec, spec.cls)))
    except (AttributeError, TypeError):
        return False


def _median_strip(f: SurfaceFeature):
    """The ground of the kerbed median beside carriageway f, from its edge to the middle and a little over; None: none."""
    if not _draws_median(f.spec):
        return None
    import roads
    side, w = roads.median_side(f.spec), roads.median_width(f.spec)
    try:
        g = LineString(f.centerline_xy).buffer(side * (f.half_width + 0.5 * w + 0.1), single_sided=True,
                                               cap_style="flat", join_style="mitre", mitre_limit=2.0)
        g = g.difference(f.poly)
    except Exception:
        return None
    return None if g.is_empty else g


def _span(row) -> tuple[float, float]:
    """(foot, top) of a prop row: a plate is centred on its z (its catalog height half of it), a lens hangs at it."""
    g, z = str(row[0]), float(row[3])
    h = float(row[6]) if len(row) > 6 and row[6] else 1.0
    if g in LENS_GROUPS:
        return z - 0.1, z + 0.3
    return (z - h, z + h) if g.startswith("lts_k") else (z, z + h)


def _is_pole(group: str) -> bool:
    return group.startswith(POLE_PREFIXES) and group not in POLE_NOT


def _moved(members: list, x: float, y: float, dz: float, turn: float) -> list:
    """An assembly's rows with its post at (x, y), dz m higher, all turned by turn degrees about it."""
    x0, y0 = float(members[0][1]), float(members[0][2])
    a = math.radians(turn)
    c, s = dmath.cos(a), dmath.sin(a)
    out = []
    for r in members:
        q = list(r)
        dx, dy = float(r[1]) - x0, float(r[2]) - y0
        q[1], q[2] = round(x + c * dx - s * dy, 2), round(y + s * dx + c * dy, 2)
        q[3] = round(float(r[3]) + dz, 3)
        if turn and len(q) > 4:
            q[4] = round((float(r[4]) + turn) % 360.0, 1)
        out.append(q)
    return out


def _probes(members: list) -> list:
    """(x, y, foot, top) of each piece of an assembly."""
    return [(float(r[1]), float(r[2]), *_span(r)) for r in members]


def assemblies(rows: list) -> list[list[int]]:
    """The rows' indices by assembly, its post or pole first: with it its plates, clamps, arm, banner, lenses and glows
    (furniture.lamp_lenses' spots; the plates of an overhead arm along the arm). A row that hangs on nothing here is its
    own."""
    import furniture
    names = [str(r[0]) if r and len(r) >= 4 else "" for r in rows]
    posts = [i for i, g in enumerate(names) if g.startswith(SIGN_POST_PREFIXES) or _is_pole(g)]
    own = {i: [i] for i in range(len(rows))}
    if not posts:
        return list(own.values())
    P = np.array([[float(rows[i][1]), float(rows[i][2]), float(rows[i][3])] for i in posts], np.float64)
    arms = [k for k, i in enumerate(posts) if names[i].startswith(("lts_cantilever", "lts_gantry"))]

    def post_of(r, reach=MOUNT_REACH_M):
        x, y, z = float(r[1]), float(r[2]), float(r[3])
        d = dnp.hypot(P[:, 0] - x, P[:, 1] - y)
        for k in np.argsort(d, kind="stable")[:4].tolist():
            if d[k] > reach:
                break
            i = posts[k]
            if -1.0 <= z - P[k, 2] <= float(rows[i][6] if len(rows[i]) > 6 else 9.0) + 1.0:
                return i
        return None
    parent = {}
    for n, g in enumerate(names):
        if g == "polelamp" or g.startswith(PLATE_PREFIXES) or g.startswith("ltp_lamp_banner"):
            i = post_of(rows[n])
            if i is None and g.startswith("lts_k"):
                for k in arms:
                    a = math.radians(float(rows[posts[k]][4]))
                    dx, dy = float(rows[n][1]) - P[k, 0], float(rows[n][2]) - P[k, 1]
                    lx, ly = dx * dmath.cos(a) + dy * dmath.sin(a), dy * dmath.cos(a) - dx * dmath.sin(a)
                    if -0.5 <= lx <= 10.0 and abs(ly) <= 0.7 and float(rows[n][3]) - P[k, 2] > 4.0:
                        i = posts[k]
                        break
            if i is not None:
                parent[n] = i
    heads = {}
    for n, g in enumerate(names):
        if g == "polelamp" or _is_pole(g):
            for q in furniture.lamp_lenses([rows[n]]):
                heads[(round(q[1], 2), round(q[2], 2), round(q[3], 1))] = parent.get(n, n)
    for n, g in enumerate(names):
        if g in LENS_GROUPS:
            i = heads.get((round(float(rows[n][1]), 2), round(float(rows[n][2]), 2), round(float(rows[n][3]), 1)))
            if i is not None:
                parent[n] = i
    for n, i in parent.items():
        own[i].append(n)
        del own[n]
    return list(own.values())


class CarriagewayMask:
    """Layer- and local-Z-aware 2D spatial index over individual surface polygons.

    Uses shapely.STRtree over individual polygons (no upfront unary_union).
    """

    def __init__(self, features: Sequence[SurfaceFeature], default_prop_margin_m: float = PROP_MARGIN_M,
                 close_gaps_m: float = 0.0, decks: Sequence[SurfaceFeature] = (), painted_gaps: bool = False):
        self.features: list[SurfaceFeature] = list(features)
        self.default_prop_margin_m = float(default_prop_margin_m)
        self._polys = [f.poly for f in self.features]
        self._tree = STRtree(self._polys) if self._polys else None
        self.close_gaps_m = float(close_gaps_m or 0.0)
        self._gaps = None           # (polygons, their z, STRtree): made on the first query (_gap_index)
        self.painted_gaps = bool(painted_gaps)
        self.decks: list[SurfaceFeature] = list(decks)
        self._deck_tree = STRtree([f.poly for f in self.decks]) if self.decks else None

    def _gap_index(self):
        """The closed gaps (MEDIAN_CLOSE_M's): what a closing of the ground carriageways' union adds to it, with the
        local z of the carriageway beside each; ([], [], None) when close_gaps_m is 0."""
        if self._gaps is not None:
            return self._gaps
        self._gaps = ([], [], None)
        if self.painted_gaps:
            polys, zs = self._painted_strips()
            self._gaps = (polys, zs, STRtree(polys)) if polys else ([], [], None)
            return self._gaps
        r = self.close_gaps_m
        ground = [f for f in self.features if f.priority >= DRIVEABLE_MIN_PRIORITY and not f.is_bridge]
        if r <= 0.0 or len(ground) < 2:
            return self._gaps
        from shapely.ops import unary_union
        try:
            u = unary_union([f.poly for f in ground])
            closed = u.buffer(r, join_style="mitre", mitre_limit=2.0).buffer(-r, join_style="mitre", mitre_limit=2.0)
            polys = _extract_clean_polygons(closed.difference(u), min_area_m2=MIN_GAP_AREA_M2)
        except Exception:
            return self._gaps
        if not polys:
            return self._gaps
        gtree = STRtree([f.poly for f in ground])
        zs = []
        for p in polys:
            c = p.representative_point()
            near = [ground[int(i)] for i in gtree.query(c.buffer(r + 0.5))]
            f = min(near, key=lambda f: f.poly.distance(c)) if near else None
            zs.append(f.local_z(float(c.x), float(c.y)) if f is not None else None)
        self._gaps = (polys, zs, STRtree(polys))
        return self._gaps

    def _painted_strips(self):
        """(polygons, local z of each) of the painted strips between carriageways (GAP_CLOSE_M): what a closing of each
        pair that runs together adds, less the drawn kerbed medians and every carriageway."""
        from shapely.ops import unary_union
        ground = [f for f in self.features if f.priority >= DRIVEABLE_MIN_PRIORITY and not f.is_bridge
                  and f.spec is not None]
        if len(ground) < 2:
            return [], []
        tree = STRtree([f.poly for f in ground])
        medians = [m for m in (_median_strip(f) for f in ground) if m is not None]
        mtree = STRtree(medians) if medians else None
        out, zs = [], []
        r = GAP_CLOSE_M
        for i, a in enumerate(ground):
            for j in tree.query(a.poly.buffer(2.0 * r)):
                j = int(j)
                b = ground[j]
                if j <= i or not (a.spec.oneway and b.spec.oneway):
                    continue
                try:
                    u = a.poly.union(b.poly)
                    c = u.buffer(r, join_style="mitre", mitre_limit=2.0).buffer(-r, join_style="mitre", mitre_limit=2.0)
                    parts = _extract_clean_polygons(c.difference(u), min_area_m2=MIN_GAP_AREA_M2)
                except Exception:
                    continue
                for p in parts:
                    q = p.representative_point()
                    x, y = float(q.x), float(q.y)
                    _, _, _, ax, ay, sa = self._project_to_feature(a, x, y)
                    _, _, _, bx, by, sb = self._project_to_feature(b, x, y)
                    da, db = (-1.0 if (getattr(f.spec, "dir", 1) or 1) < 0 else 1.0 for f in (a, b))
                    if (ax * bx + ay * by) * da * db < GAP_COS_MIN:         # (crossing, or the other direction's)
                        continue
                    if (sa * sb) * (1.0 if ax * bx + ay * by > 0 else -1.0) > 0:    # (not between the two)
                        continue
                    za, zb = a.local_z(x, y), b.local_z(x, y)
                    if abs(za - zb) > GAP_LEVEL_M:
                        continue
                    cut = [ground[int(k)].poly for k in tree.query(p)]
                    if mtree is not None:
                        cut += [medians[int(k)] for k in mtree.query(p)]
                    try:
                        rest = _extract_clean_polygons(p.difference(unary_union(cut)) if cut else p,
                                                       min_area_m2=MIN_GAP_AREA_M2)
                    except Exception:
                        continue
                    out += rest
                    zs += [0.5 * (za + zb)] * len(rest)
        return out, zs

    def _gaps_near(self, geom, z: float | None, layer: int | None, z_tol: float) -> list:
        polys, zs, tree = self._gap_index() if self.close_gaps_m > 0.0 or self.painted_gaps else ([], [], None)
        if tree is None or (z is None and layer not in (None, 0)):
            return []
        out = []
        for i in tree.query(geom):
            i = int(i)
            if z is not None and zs[i] is not None and abs(zs[i] - z) >= z_tol:
                continue
            out.append(polys[i])
        return out

    @classmethod
    def from_roads(
        cls,
        roads_out: Iterable,
        margin_m: float = PROP_MARGIN_M,
        close_gaps_m: float = 0.0,
        floor_halves: bool = False,
        decks: Iterable = (),
        painted_gaps: bool = False,
    ) -> "CarriagewayMask":
        """Build a CarriagewayMask from BeamNG.Earth road tuples/dicts. close_gaps_m: MEDIAN_CLOSE_M's closing (0: off);
        floor_halves: trunk / primary / secondary half-widths floored (floored_half_width), where neither an explicit
        polygon nor width says otherwise. decks: the bridges near (deck_features), kept apart from the ground's carriageways and always bridges, whatever their spec says.
        painted_gaps: the painted strips between carriageways count as road (_painted_strips).

        Accepts either:
          - SurfaceFeature instances
          - dicts with keys: cls, xy (or pts), z (optional if pts is Nx3), half_width (or width), layer, is_bridge, fid
          - (fid, spec, pts, ...) tuples from roads.build_tile
        """
        feats: list[SurfaceFeature] = []
        for item in roads_out:
            if isinstance(item, SurfaceFeature):
                feats.append(item)
                continue
            if isinstance(item, dict):
                rcls = str(item.get("cls", "residential"))
                is_br = bool(item.get("is_bridge", False))
                hw = float(item.get("half_width", 0.0) or (float(item.get("width", 0.0) or 0.0) * 0.5))
                if floor_halves and not item.get("poly") and "width" not in item and "half_width" not in item \
                        and not item.get("lanes"):
                    hw = floored_half_width(rcls, hw, None, bool(item.get("oneway", False)))
                pts = np.asarray(item.get("xy", item.get("pts", ())), dtype=np.float64)
                if pts.ndim != 2 or len(pts) < 2 or hw <= 0.0:
                    continue
                xy = pts[:, :2]
                z = np.asarray(item["z"], dtype=np.float64) if "z" in item else (
                    pts[:, 2] if pts.shape[1] >= 3 else np.zeros(len(xy), dtype=np.float64)
                )
                poly = item.get("poly") or ribbon_polygon(xy, hw)
                if poly is None:
                    continue
                feats.append(
                    SurfaceFeature(
                        poly=poly,
                        priority=surface_priority(rcls, is_bridge=is_br),
                        cls=rcls,
                        centerline_xy=xy,
                        centerline_z=z,
                        layer=int(item.get("layer", 0) or 0),
                        is_bridge=is_br,
                        half_width=hw,
                        fid=str(item.get("fid", "")),
                    )
                )
            elif isinstance(item, (tuple, list)) and len(item) >= 3:
                fid, spec, pts = item[0], item[1], np.asarray(item[2], dtype=np.float64)
                if pts.ndim != 2 or len(pts) < 2:
                    continue
                rcls = str(getattr(spec, "cls", getattr(spec, "kind", "residential")) or "residential")
                hw = float(getattr(spec, "width", 0.0) or 0.0) * 0.5
                if floor_halves and hw > 0.0:
                    hw = floored_half_width(rcls, hw, getattr(spec, "lanes", None), bool(getattr(spec, "oneway", False)))
                is_br = bool(getattr(spec, "bridge", False))
                layer = int(getattr(spec, "layer", 0) or 0)
                if hw <= 0.0:
                    continue
                xy = pts[:, :2]
                z = pts[:, 2] if pts.shape[1] >= 3 else np.zeros(len(xy), dtype=np.float64)
                poly = ribbon_polygon(xy, hw)
                if poly is None:
                    continue
                feats.append(
                    SurfaceFeature(
                        poly=poly,
                        priority=surface_priority(rcls, is_bridge=is_br),
                        cls=rcls,
                        centerline_xy=xy,
                        centerline_z=z,
                        layer=layer,
                        is_bridge=is_br,
                        half_width=hw,
                        fid=str(fid),
                        spec=spec if hasattr(spec, "oneway") else None,
                    )
                )
        return cls(feats, default_prop_margin_m=margin_m, close_gaps_m=close_gaps_m, decks=deck_features(decks),
                   painted_gaps=painted_gaps)

    def deck_conflict(self, x: float, y: float, z0: float, z1: float, pad: float = DECK_PAD_M):
        """(deck, its surface's height there) of the deck an upright item at (x, y) from z0 (its foot) up to z1 (its top)
        goes through, touches from below (DECK_UNDER_M) or stands on the lanes of; None: clear of every deck."""
        if self._deck_tree is None:
            return None
        pt = Point(float(x), float(y))
        best = None
        for i in self._deck_tree.query(pt.buffer(DECK_EDGE_M + pad)):
            f = self.decks[int(i)]
            d = float(f.poly.distance(pt))
            if d > DECK_EDGE_M + pad:
                continue
            zd = f.local_z(float(x), float(y))
            top = zd + DECK_LANE_STAND_M if d <= 0.0 and not f.slab else zd - 0.05  # (beside the lanes it may stand)
            if z1 > zd - DECK_DEPTH_M - DECK_UNDER_M and z0 < top and (best is None or d < best[2]):
                best = (f, zd, d)
        return None if best is None else best[:2]

    def _driveable_candidates(self, geom, z: float | None, layer: int | None, z_tol: float) -> list[SurfaceFeature]:
        if self._tree is None:
            return []
        idxs = self._tree.query(geom)
        out: list[SurfaceFeature] = []
        pt = geom.centroid
        px, py = float(pt.x), float(pt.y)
        for i in idxs:
            feat = self.features[int(i)]
            if feat.priority < DRIVEABLE_MIN_PRIORITY:
                continue
            if z is not None:
                if abs(feat.local_z(px, py) - z) >= z_tol:
                    continue
            elif layer is not None and feat.layer != layer:
                continue
            out.append(feat)
        return out

    def contains(
        self,
        x: float,
        y: float,
        z: float | None = None,
        layer: int | None = None,
        margin_m: float | None = None,
        z_tol: float = LOCAL_Z_TOL_M,
        gaps: bool = True,
    ) -> bool:
        """True if (x, y[, z]) falls inside any driveable carriageway + margin_m (default 0.40 m); gaps: or in a closed
        gap between two."""
        m = self.default_prop_margin_m if margin_m is None else float(margin_m)
        pt = Point(float(x), float(y))
        query_geom = pt.buffer(m) if m > 0.0 else pt
        for feat in self._driveable_candidates(query_geom, z=z, layer=layer, z_tol=z_tol):
            if feat.poly.distance(pt) <= m:
                return True
        for gap in self._gaps_near(query_geom, z, layer, z_tol) if gaps else ():
            if gap.distance(pt) <= m:
                return True
        return False

    def clearance_m(
        self,
        x: float,
        y: float,
        z: float | None = None,
        layer: int | None = None,
        margin_m: float | None = None,
        search_m: float = 25.0,
        z_tol: float = LOCAL_Z_TOL_M,
    ) -> float:
        """Signed distance (m) outside the nearest driveable carriageway + margin_m.

        Negative means inside the exclusion zone; +inf if no carriageway within search_m.
        """
        m = self.default_prop_margin_m if margin_m is None else float(margin_m)
        pt = Point(float(x), float(y))
        q = pt.buffer(float(search_m))
        cands = [f.poly for f in self._driveable_candidates(q, z=z, layer=layer, z_tol=z_tol)]
        cands += self._gaps_near(q, z, layer, z_tol)
        if not cands:
            return float("inf")
        best = float("inf")
        for poly in cands:
            if poly.contains(pt):
                # negative distance to boundary
                d = -float(poly.exterior.distance(pt))
            else:
                d = float(poly.distance(pt))
            if d < best:
                best = d
        return best - m

    def clip_lower_priority(
        self,
        target: SurfaceFeature,
        z_tol: float = LOCAL_Z_TOL_M,
        min_area_m2: float = MIN_POLY_AREA_M2,
    ) -> list[Polygon]:
        """Clip `target` against all strictly higher-priority locally coplanar features.

        Uses exact margin_m = 0.0 (no curb-to-sidewalk gap) and evaluates local
        |Z_a(x, y) - Z_b(x, y)| < z_tol at the actual overlap so sloped ramps and
        bridge abutments clip cleanly without deleting lower-level roads underneath.
        """
        if self._tree is None or target.poly.is_empty:
            return _extract_clean_polygons(target.poly, min_area_m2=min_area_m2)

        geom = target.poly
        idxs = self._tree.query(geom)
        for i in idxs:
            hi = self.features[int(i)]
            if hi is target or hi.priority <= target.priority:
                continue
            if not geom.intersects(hi.poly):
                continue
            inter = geom.intersection(hi.poly)
            if inter.is_empty or float(inter.area) < 1e-6:
                continue
            # Evaluate local Z at the actual overlap (per part if MultiPolygon)
            inter_parts = _extract_clean_polygons(inter, min_area_m2=1e-4)
            coplanar = False
            for part in inter_parts:
                rp = part.representative_point()
                if abs(target.local_z(rp.x, rp.y) - hi.local_z(rp.x, rp.y)) < z_tol:
                    coplanar = True
                    break
            if coplanar:
                geom = geom.difference(hi.poly)
                if geom.is_empty:
                    return []
        return _extract_clean_polygons(geom, min_area_m2=min_area_m2)

    @staticmethod
    def _project_to_feature(feat: SurfaceFeature, x: float, y: float) -> tuple[float, float, float, float, float, float]:
        """Project (x, y) onto feat.centerline_xy -> (dist, cx, cy, tx, ty, side)."""
        xy = feat.centerline_xy
        if len(xy) < 2:
            cx, cy = float(xy[0, 0]), float(xy[0, 1])
            return math.hypot(x - cx, y - cy), cx, cy, 1.0, 0.0, 1.0
        a = xy[:-1]
        b = xy[1:]
        d = b - a
        l2 = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
        px = x - a[:, 0]
        py = y - a[:, 1]
        t = np.where(l2 > 1e-12, (px * d[:, 0] + py * d[:, 1]) / np.maximum(l2, 1e-12), 0.0)
        t = np.clip(t, 0.0, 1.0)
        cx_arr = a[:, 0] + t * d[:, 0]
        cy_arr = a[:, 1] + t * d[:, 1]
        dist2 = (x - cx_arr) ** 2 + (y - cy_arr) ** 2
        idx = int(np.argmin(dist2))
        L = max(math.sqrt(float(l2[idx])), 1e-9)
        tx, ty = float(d[idx, 0]) / L, float(d[idx, 1]) / L
        cx, cy = float(cx_arr[idx]), float(cy_arr[idx])
        side = 1.0 if ((x - cx) * (-ty) + (y - cy) * tx) >= 0.0 else -1.0
        return math.sqrt(float(dist2[idx])), cx, cy, tx, ty, side

    def on_bridge_deck(
        self,
        x: float,
        y: float,
        z: float | None = None,
        layer: int | None = None,
        margin_m: float | None = None,
        z_tol: float = LOCAL_Z_TOL_M,
    ) -> bool:
        """True if (x, y) falls on or within margin_m of a driveable bridge=yes deck."""
        m = self.default_prop_margin_m if margin_m is None else float(margin_m)
        pt = Point(float(x), float(y))
        query_geom = pt.buffer(m) if m > 0.0 else pt
        for feat in self._driveable_candidates(query_geom, z=z, layer=layer, z_tol=z_tol):
            if feat.is_bridge and feat.poly.distance(pt) <= m:
                return True
        return False

    def merged_junction_boxes(self, cluster_radius_m: float = 28.0) -> list[Polygon]:
        """Merge nearby crossing carriageway overlaps (within cluster_radius_m) into convex-hull
        conflict polygons so divided dual-carriageway junctions (e.g. Kalvariju g. x Konstitucijos pr.)
        cover their entire hollow interior conflict box."""
        if getattr(self, "_merged_jboxes", None) is not None:
            return self._merged_jboxes
        if self._tree is None or not self.features:
            self._merged_jboxes = []
            return self._merged_jboxes
        from shapely.ops import unary_union
        drive = [f for f in self.features if f.priority >= 50]
        overlaps = []
        for i in range(len(drive)):
            fa = drive[i]
            for j in range(i + 1, len(drive)):
                fb = drive[j]
                if not fa.poly.intersects(fb.poly):
                    continue
                inter = fa.poly.intersection(fb.poly)
                if not inter.is_empty and float(inter.area) >= 2.0:
                    overlaps.append(inter)
        if not overlaps:
            self._merged_jboxes = []
            return self._merged_jboxes
        # Cluster overlaps within cluster_radius_m
        clusters: list[list] = []
        for ov in overlaps:
            oc = ov.centroid
            placed = False
            for cl in clusters:
                if any(oc.distance(x.centroid) <= cluster_radius_m for x in cl):
                    cl.append(ov)
                    placed = True
                    break
            if not placed:
                clusters.append([ov])
        boxes = []
        for cl in clusters:
            u = unary_union(cl)
            hull = u.convex_hull.buffer(1.5)
            if isinstance(hull, Polygon) and not hull.is_empty:
                boxes.append(hull)
        self._merged_jboxes = boxes
        return boxes

    def is_in_junction(
        self,
        x: float,
        y: float,
        z: float | None = None,
        layer: int | None = None,
        margin_m: float | None = None,
        z_tol: float = LOCAL_Z_TOL_M,
        cos_thresh: float = 0.85,
    ) -> bool:
        """True if (x, y) lies inside the conflict box of >= 2 non-parallel driveable carriageways."""
        m = self.default_prop_margin_m if margin_m is None else float(margin_m)
        pt = Point(float(x), float(y))
        query_geom = pt.buffer(m) if m > 0.0 else pt
        hits: list[tuple[str, float, float]] = []
        for feat in self._driveable_candidates(query_geom, z=z, layer=layer, z_tol=z_tol):
            if feat.poly.distance(pt) <= m:
                _, _, _, tx, ty, _ = self._project_to_feature(feat, x, y)
                for ofid, otx, oty in hits:
                    if ofid != feat.fid and abs(tx * otx + ty * oty) < cos_thresh:
                        return True
                hits.append((feat.fid, tx, ty))
        # Also ban poles/signs (like 533 crosswalk posts) inside the hollow center of divided-carriageway yellow boxes
        for jb in self.merged_junction_boxes(cluster_radius_m=18.0):
            if jb.contains(pt):
                return True
        return False

    def relocate_to_curb(
        self,
        x: float,
        y: float,
        z: float | None = None,
        layer: int | None = None,
        margin_m: float | None = None,
        target_offset_m: float = CURB_TARGET_OFFSET_M,
        max_shift_m: float = MAX_RELOCATE_SHIFT_M,
        allow_bridge_fascia: bool = False,
        z_tol: float = LOCAL_Z_TOL_M,
        gaps: bool = True,
    ) -> tuple[str, float | None, float | None]:
        """Enforce carriageway clearance by relocating outward along the local road normal to edge + target_offset_m.

        Never deletes blindly first: tries outward curb projection (<= max_shift_m) and re-checks against ALL
        neighboring carriageways (including intersecting streets and slip lanes), junction conflict boxes, and
        bridge decks. Returns ('kept', x, y) | ('relocated', nx, ny) | ('dropped', None, None).
        """
        m = self.default_prop_margin_m if margin_m is None else float(margin_m)
        x, y = float(x), float(y)
        in_road = self.contains(x, y, z=z, layer=layer, margin_m=m, z_tol=z_tol, gaps=gaps)
        in_junc = self.is_in_junction(x, y, z=z, layer=layer, margin_m=m, z_tol=z_tol)
        on_br = (not allow_bridge_fascia) and self.on_bridge_deck(x, y, z=z, layer=layer, margin_m=m, z_tol=z_tol)

        if not in_road and not in_junc and not on_br:
            return "kept", x, y

        # Non-overhead props/poles on bridge decks are rejected unless explicitly mounted to outer fascia
        if on_br:
            return "dropped", None, None

        pt = Point(x, y)
        cands = self._driveable_candidates(pt.buffer(max(max_shift_m + 12.0, 15.0)), z=z, layer=layer, z_tol=z_tol)
        if not cands:
            return "dropped", None, None

        # Sort candidate roads by signed edge distance (most intrusive first)
        scored = []
        for feat in cands:
            dist, cx, cy, tx, ty, side = self._project_to_feature(feat, x, y)
            edge_d = dist - feat.half_width
            scored.append((edge_d, feat, cx, cy, tx, ty, side))
        scored.sort(key=lambda s: s[0])

        _, feat0, cx, cy, tx, ty, side0 = scored[0]
        # Try outward along preferred side first, then opposite side if very close to centerline
        sides = (side0, -side0) if abs(scored[0][0] + feat0.half_width) < 1.0 else (side0,)
        offsets = (target_offset_m, target_offset_m + 0.45, target_offset_m + 1.0, target_offset_m + 1.6)

        for sgn in sides:
            nx, ny = -ty * sgn, tx * sgn
            for off in offsets:
                px = cx + nx * (feat0.half_width + off)
                py = cy + ny * (feat0.half_width + off)
                if math.hypot(px - x, py - y) > max_shift_m:
                    continue
                if self.contains(px, py, z=z, layer=layer, margin_m=m, z_tol=z_tol, gaps=gaps):
                    continue
                if self.is_in_junction(px, py, z=z, layer=layer, margin_m=m, z_tol=z_tol):
                    continue
                if (not allow_bridge_fascia) and self.on_bridge_deck(px, py, z=z, layer=layer, margin_m=m, z_tol=z_tol):
                    continue
                return "relocated", float(px), float(py)

        return "dropped", None, None

    def _slide_along_road(self, members, elev_at, others):
        """A lower road's pole (members: its assembly's rows) moved along that road, its distance to it and its turn to it
        kept, to the nearest spot clear of the decks, the lanes and the other posts: (x, y, z shift, turn deg), or None."""
        base = members[0]
        x, y = float(base[1]), float(base[2])
        pt = Point(x, y)
        near = []
        for f in self._driveable_candidates(pt.buffer(SLIDE_ROAD_M + 1.0), z=None, layer=None, z_tol=LOCAL_Z_TOL_M):
            if not f.is_bridge:
                near.append((float(f.poly.distance(pt)), f.fid, f))
        if not near:
            return None
        f = min(near, key=lambda q: q[:2])[2]
        line = LineString(f.centerline_xy)
        s0 = float(line.project(pt))
        dist, _cx, _cy, tx, ty, side = self._project_to_feature(f, x, y)
        n = int(SLIDE_MAX_M / SLIDE_STEP_M)
        spots = []
        for k in range(1, n + 1):
            for sgn in (1.0, -1.0):
                s = s0 + sgn * k * SLIDE_STEP_M
                if not 0.5 <= s <= line.length - 0.5:
                    continue
                q0, q1 = line.interpolate(s - 0.5), line.interpolate(s + 0.5)
                ux, uy = float(q1.x - q0.x), float(q1.y - q0.y)
                ln = math.hypot(ux, uy)
                if ln < 1e-6:
                    continue
                ux, uy = ux / ln, uy / ln
                c = line.interpolate(s)
                spots.append((float(c.x) - uy * side * dist, float(c.y) + ux * side * dist,
                              math.degrees(dmath.atan2(tx * uy - ty * ux, tx * ux + ty * uy))))
        if not spots:
            return None
        gz = elev_at(np.array([x] + [q[0] for q in spots]), np.array([y] + [q[1] for q in spots]))
        for (px, py, turn), g in zip(spots, gz[1:]):
            dz = float(g - gz[0])
            if any(self.deck_conflict(*q) for q in _probes(_moved(members, px, py, dz, turn))):
                continue
            if self.contains(px, py) or self.is_in_junction(px, py):
                continue
            if any(math.hypot(px - ox, py - oy) < SLIDE_APART_M for ox, oy in others if (ox, oy) != (x, y)):
                continue
            return px, py, dz, turn
        return None

    def _onto_deck_edge(self, members, deck, elev_at, others):
        """A sign seen on the bridge, planted on the ground under it: its foot at the deck's edge (the parapet's strip) at
        the deck's height: (x, y, z shift, turn), the nearer edge first, a few steps along it where another post stands;
        None where every spot lies in another deck, a lane or a post."""
        base = members[0]
        x, y, z = float(base[1]), float(base[2]), float(base[3])
        pt = Point(x, y)
        whole = [f for f in self.decks if f.slab and f.fid == deck.fid]     # (its sidewalks and tapers with it)
        if whole:
            deck = min(whole, key=lambda f: float(f.poly.distance(pt)))
        side = self._project_to_feature(deck, x, y)[5]
        line = LineString(deck.centerline_xy)
        s0 = float(line.project(pt))
        for sgn in (side, -side):
            for step in (0, 1, -1, 2, -2, 3, -3):
                s = s0 + step * SLIDE_APART_M
                if step and not 0.0 <= s <= line.length:
                    continue
                c = line.interpolate(s)
                _d, cx, cy, tx, ty, _side = self._project_to_feature(deck, float(c.x), float(c.y))
                zd = deck.local_z(cx, cy)
                off = deck.half_at(cx, cy) + 0.5 * DECK_EDGE_M
                px, py = cx - ty * sgn * off, cy + tx * sgn * off
                if any(math.hypot(px - ox, py - oy) < 0.9 * SLIDE_APART_M for ox, oy in others if (ox, oy) != (x, y)):
                    continue
                if any(self.deck_conflict(*q, pad=0.0) for q in _probes(_moved(members, px, py, zd - z, 0.0))):
                    continue
                if self.contains(px, py, margin_m=0.0, gaps=False) and \
                        zd - float(elev_at([px], [py])[0]) < DECK_DEPTH_M + SIGN_ROOM_M:    # (a road beside it, not under)
                    continue
                return px, py, zd - z, 0.0
        return None

    def _clear_of_deck(self, members, hit, elev_at, others):
        """What becomes of an assembly that goes through the deck hit (deck, its height): the spot it moves to
        (x, y, z shift, turn), or None: it goes."""
        deck, zd = hit
        g = str(members[0][0])
        x, y, foot = float(members[0][1]), float(members[0][2]), float(members[0][3])
        if g.startswith(SIGN_POST_PREFIXES):
            room = zd - DECK_DEPTH_M - foot
            own_road = room >= SIGN_ROOM_M and self.contains(x, y, margin_m=SIGN_ROAD_M, gaps=False)
            if not own_road:
                return self._onto_deck_edge(members, deck, elev_at, others) if g.startswith("lts_post") else None
            return self._slide_along_road(members, elev_at, others)
        return self._slide_along_road(members, elev_at, others) if _is_pole(g) else None

    def enforce_props_clearance(
        self,
        rows: list,
        elev_fn=None,
        frame=None,
        margin_m: float = PROP_MARGIN_M,
        target_offset_m: float = CURB_TARGET_OFFSET_M,
        max_shift_m: float = MAX_RELOCATE_SHIFT_M,
        stats: dict | None = None,
        wires: list | None = None,
    ) -> list:
        """Filter / relocate Forest prop rows against the carriageways and the bridge decks, each assembly (assemblies) as
        one: judged by its post, moved or dropped whole. The foot follows the ground after a move. wires: the tile's
        wires (furniture.with_ends), whose ends follow the posts they hang on and which go with a dropped one."""
        if not rows or (self._tree is None and self._deck_tree is None):
            return rows
        st = stats if stats is not None else {}

        def bump(k, n=1):
            st[k] = st.get(k, 0) + n

        def elev_at(xs, ys):
            if elev_fn is None or frame is None:
                return np.zeros(len(xs))
            la, lo, _ = frame.enu_to_geodetic(np.asarray(xs, np.float64), np.asarray(ys, np.float64), np.zeros(len(xs)))
            _, _, z = frame.geodetic_to_enu(la, lo, np.asarray(elev_fn(la, lo), np.float64))
            return np.asarray(z, np.float64).ravel()

        new = [list(r) if r and len(r) >= 4 else r for r in rows]
        gone = set()
        moves = {}              # (group, x, y) of a post -> its (dx, dy, dz), None: dropped
        groups = assemblies(rows)
        posts = [(float(rows[g[0]][1]), float(rows[g[0]][2])) for g in groups
                 if rows[g[0]] and len(rows[g[0]]) >= 4
                 and (_is_pole(str(rows[g[0]][0])) or str(rows[g[0]][0]).startswith(SIGN_POST_PREFIXES))]

        ground = {}             # (x, y) of a plate that hangs on nothing here -> the ground there, asked for at once
        lone = [(float(rows[g[0]][1]), float(rows[g[0]][2])) for g in groups
                if rows[g[0]] and len(rows[g[0]]) >= 4 and str(rows[g[0]][0]).startswith("lts_k")]
        if lone and elev_fn is not None and frame is not None:
            ground = dict(zip(lone, elev_at([q[0] for q in lone], [q[1] for q in lone]).tolist()))

        def judge(members):
            """None: as it is; "drop"; or (x, y, z shift, turn)."""
            base = members[0]
            g = str(base[0])
            x, y = float(base[1]), float(base[2])
            got = None
            cur = members
            # Overhead sign plates hanging >= 4.5 m above road surface (a signal mast's: no row of its own) stay
            hang = (x, y) in ground and g.startswith("lts_k") and float(base[3]) - ground[x, y] >= 4.5
            if not hang and self._tree is not None:
                status, nx, ny = self.relocate_to_curb(x, y, margin_m=margin_m, target_offset_m=target_offset_m,
                                                       max_shift_m=max_shift_m, gaps=not g.startswith(GAP_FREE_PREFIXES))
                if status == "dropped" or nx is None:
                    return "drop"
                if status == "relocated":
                    gz = elev_at([x, nx], [y, ny])
                    got = (nx, ny, float(gz[1] - gz[0]), 0.0)
                    cur = _moved(members, *got)
            if self._deck_tree is None or g.startswith(DECK_FREE_PREFIXES):
                return got
            hit = next((h for h in (self.deck_conflict(*q) for q in _probes(cur)) if h is not None), None)
            if hit is None:
                return got
            to = self._clear_of_deck(cur, hit, elev_at, posts)
            bump("deck_dropped" if to is None else "deck_moved")
            if to is not None:
                posts.append(to[:2])        # (the next one keeps its distance from where this one went)
            if to is None:
                return "drop"
            dz = to[2] + (got[2] if got else 0.0)
            return to[0], to[1], dz, to[3]

        for idx in groups:
            base = rows[idx[0]]
            if not base or len(base) < 4 or str(base[0]) in OVERHEAD_EXEMPT_GROUPS:
                bump("kept", len(idx))
                continue
            verdict = judge([rows[i] for i in idx])
            key = (str(base[0]), round(float(base[1]), 2), round(float(base[2]), 2))
            if verdict is None:
                moves[key] = (0.0, 0.0, 0.0)
                bump("kept", len(idx))
            elif verdict == "drop":
                gone.update(idx)
                moves[key] = None
                bump("dropped", len(idx))
            else:
                for i, r in zip(idx, _moved([rows[i] for i in idx], *verdict)):
                    new[i] = r
                moves[key] = (verdict[0] - float(base[1]), verdict[1] - float(base[2]), verdict[2])
                bump("relocated", len(idx))
        if wires:
            self._wires_follow(wires, moves, judge)
        return [r for i, r in enumerate(new) if i not in gone]

    @staticmethod
    def _wires_follow(wires, moves, judge):
        """wires with the ends on a moved post moved with it, those on a dropped one gone. A span's support in the next
        tile (its row on the span only: furniture.Span.ends) is judged here as that tile judges it."""
        import furniture
        out = []
        for w in wires:
            ends = furniture.wire_ends(w)
            if not ends or not any(e is not None for e in ends):
                out.append(w)
                continue
            shift, rows, lost = [], [], False
            for e in ends:
                if e is None:
                    shift.append(np.zeros(3))
                    rows.append(None)
                    continue
                key = (str(e[0]), round(float(e[1]), 2), round(float(e[2]), 2))
                if key not in moves:
                    v = judge([e])
                    moves[key] = (0.0, 0.0, 0.0) if v is None else None if v == "drop" else (
                        v[0] - float(e[1]), v[1] - float(e[2]), v[2])
                m = moves[key]
                if m is None:
                    lost = True
                    break
                shift.append(np.asarray(m, np.float64))
                q = list(e)
                q[1], q[2], q[3] = float(e[1]) + m[0], float(e[2]) + m[1], float(e[3]) + m[2]
                rows.append(q)
            if lost:
                continue
            if not any(np.any(s) for s in shift):
                out.append(w)
                continue
            pts, r = w if isinstance(w, tuple) else (w, None)
            p = np.array(pts, np.float64)
            s = np.r_[0.0, np.cumsum(dnp.hypot(np.diff(p[:, 0]), np.diff(p[:, 1])))]
            t = s / s[-1] if s[-1] > 1e-9 else s
            if ends[0] is not None and ends[1] is not None:     # (a dropper hangs part way between its two posts)
                a = np.array([float(ends[0][1]), float(ends[0][2])])
                ab = np.array([float(ends[1][1]), float(ends[1][2])]) - a
                l2 = float(ab[0] * ab[0] + ab[1] * ab[1])
                if l2 > 1e-6:
                    t = np.clip(((p[:, 0] - a[0]) * ab[0] + (p[:, 1] - a[1]) * ab[1]) / l2, 0.0, 1.0)
            t = t[:, None]
            q = p + (1.0 - t) * shift[0] + t * shift[1]
            la, lb = furniture.wire_mounted(w)
            for m, d in ((la, shift[0]), (lb, shift[1])):
                if m is not None:
                    m[1], m[2], m[3] = float(m[1]) + d[0], float(m[2]) + d[1], float(m[3]) + d[2]
            span = w[0] if isinstance(w, tuple) else w
            out += furniture.with_ends([q if r is None else (q, r)], rows[0], rows[1], la, lb,
                                       getattr(span, "support_ids", None), getattr(span, "span_id", None))
        wires[:] = out

    def export_compact_mask(
        self,
        box: tuple[float, float, float, float],
        margin_m: float = TREE_MARGIN_M,
    ) -> list[list[float]]:
        """Export a compact quantized per-tile carriageway exclusion list for trees.lua.

        Returns [[x0, y0, x1, y1, half_width_plus_margin], ...] rounded to 0.1 m (no bloated GeoJSON).
        """
        x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        pad = float(margin_m) + 12.0
        segs: list[list[float]] = []
        for feat in self.features:
            if feat.priority < DRIVEABLE_MIN_PRIORITY:
                continue
            xy = feat.centerline_xy
            if len(xy) < 2:
                continue
            r = round(float(feat.half_width) + float(margin_m) + 0.10, 2)
            for i in range(len(xy) - 1):
                ax, ay = float(xy[i, 0]), float(xy[i, 1])
                bx, by = float(xy[i + 1, 0]), float(xy[i + 1, 1])
                if max(ax, bx) < x0 - pad or min(ax, bx) > x1 + pad or max(ay, by) < y0 - pad or min(ay, by) > y1 + pad:
                    continue
                segs.append([round(ax, 1), round(ay, 1), round(bx, 1), round(by, 1), r])
        return segs
