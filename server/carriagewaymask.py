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


class CarriagewayMask:
    """Layer- and local-Z-aware 2D spatial index over individual surface polygons.

    Uses shapely.STRtree over individual polygons (no upfront unary_union).
    """

    def __init__(self, features: Sequence[SurfaceFeature], default_prop_margin_m: float = PROP_MARGIN_M,
                 close_gaps_m: float = 0.0):
        self.features: list[SurfaceFeature] = list(features)
        self.default_prop_margin_m = float(default_prop_margin_m)
        self._polys = [f.poly for f in self.features]
        self._tree = STRtree(self._polys) if self._polys else None
        self.close_gaps_m = float(close_gaps_m or 0.0)
        self._gaps = None           # (polygons, their z, STRtree): made on the first query (_gap_index)

    def _gap_index(self):
        """The closed gaps (MEDIAN_CLOSE_M's): what a closing of the ground carriageways' union adds to it, with the
        local z of the carriageway beside each; ([], [], None) when close_gaps_m is 0."""
        if self._gaps is not None:
            return self._gaps
        self._gaps = ([], [], None)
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

    def _gaps_near(self, geom, z: float | None, layer: int | None, z_tol: float) -> list:
        polys, zs, tree = self._gap_index() if self.close_gaps_m > 0.0 else ([], [], None)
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
    ) -> "CarriagewayMask":
        """Build a CarriagewayMask from BeamNG.Earth road tuples/dicts. close_gaps_m: MEDIAN_CLOSE_M's closing (0: off);
        floor_halves: trunk / primary / secondary half-widths floored (floored_half_width), where neither an explicit
        polygon nor width says otherwise.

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
                    )
                )
        return cls(feats, default_prop_margin_m=margin_m, close_gaps_m=close_gaps_m)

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
    ) -> bool:
        """True if (x, y[, z]) falls inside any driveable carriageway + margin_m (default 0.40 m)."""
        m = self.default_prop_margin_m if margin_m is None else float(margin_m)
        pt = Point(float(x), float(y))
        query_geom = pt.buffer(m) if m > 0.0 else pt
        for feat in self._driveable_candidates(query_geom, z=z, layer=layer, z_tol=z_tol):
            if feat.poly.distance(pt) <= m:
                return True
        for gap in self._gaps_near(query_geom, z, layer, z_tol):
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
    ) -> tuple[str, float | None, float | None]:
        """Enforce carriageway clearance by relocating outward along the local road normal to edge + target_offset_m.

        Never deletes blindly first: tries outward curb projection (<= max_shift_m) and re-checks against ALL
        neighboring carriageways (including intersecting streets and slip lanes), junction conflict boxes, and
        bridge decks. Returns ('kept', x, y) | ('relocated', nx, ny) | ('dropped', None, None).
        """
        m = self.default_prop_margin_m if margin_m is None else float(margin_m)
        x, y = float(x), float(y)
        in_road = self.contains(x, y, z=z, layer=layer, margin_m=m, z_tol=z_tol)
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
                if self.contains(px, py, z=z, layer=layer, margin_m=m, z_tol=z_tol):
                    continue
                if self.is_in_junction(px, py, z=z, layer=layer, margin_m=m, z_tol=z_tol):
                    continue
                if (not allow_bridge_fascia) and self.on_bridge_deck(px, py, z=z, layer=layer, margin_m=m, z_tol=z_tol):
                    continue
                return "relocated", float(px), float(py)

        return "dropped", None, None

    def enforce_props_clearance(
        self,
        rows: list,
        elev_fn=None,
        frame=None,
        margin_m: float = PROP_MARGIN_M,
        target_offset_m: float = CURB_TARGET_OFFSET_M,
        max_shift_m: float = MAX_RELOCATE_SHIFT_M,
        stats: dict | None = None,
    ) -> list:
        """Filter/relocate Forest prop rows against CarriagewayMask and re-sample ground Z after any lateral shift."""
        if not rows or self._tree is None:
            return rows
        out = []
        relocated_indices: list[tuple[int, float, float, float, float]] = []
        st = stats if stats is not None else {}

        for row in rows:
            if not row or len(row) < 4:
                out.append(row)
                continue
            grp = str(row[0])
            if grp in OVERHEAD_EXEMPT_GROUPS:
                out.append(row)
                st["kept"] = st.get("kept", 0) + 1
                continue
            x, y, z = float(row[1]), float(row[2]), float(row[3])
            # Overhead sign plates hanging >= 4.5 m above road surface (cantilever/gantry) stay
            if grp.startswith("lts_k") and elev_fn is not None and frame is not None:
                try:
                    la, lo, _ = frame.enu_to_geodetic(np.array([x]), np.array([y]), np.zeros(1))
                    _, _, gz = frame.geodetic_to_enu(la, lo, np.asarray(elev_fn(la, lo), np.float64))
                    if z - float(gz[0]) >= 4.5:
                        out.append(row)
                        st["kept"] = st.get("kept", 0) + 1
                        continue
                except Exception:
                    pass
            status, nx, ny = self.relocate_to_curb(
                x, y, margin_m=margin_m, target_offset_m=target_offset_m, max_shift_m=max_shift_m
            )
            if status == "kept":
                out.append(row)
                st["kept"] = st.get("kept", 0) + 1
            elif status == "relocated" and nx is not None and ny is not None:
                new_row = list(row)
                new_row[1] = round(nx, 2)
                new_row[2] = round(ny, 2)
                relocated_indices.append((len(out), x, y, nx, ny))
                out.append(new_row)
                st["relocated"] = st.get("relocated", 0) + 1
            else:
                st["dropped"] = st.get("dropped", 0) + 1

        # Re-sample bare-earth DTM / sidewalk Z for all relocated items so none float > 0.15 m
        if relocated_indices and elev_fn is not None and frame is not None:
            try:
                old_x = np.array([r[1] for r in relocated_indices], dtype=np.float64)
                old_y = np.array([r[2] for r in relocated_indices], dtype=np.float64)
                new_x = np.array([r[3] for r in relocated_indices], dtype=np.float64)
                new_y = np.array([r[4] for r in relocated_indices], dtype=np.float64)
                ola, olo, _ = frame.enu_to_geodetic(old_x, old_y, np.zeros(len(old_x)))
                nla, nlo, _ = frame.enu_to_geodetic(new_x, new_y, np.zeros(len(new_x)))
                _, _, oz = frame.geodetic_to_enu(ola, olo, np.asarray(elev_fn(ola, olo), np.float64))
                _, _, nz = frame.geodetic_to_enu(nla, nlo, np.asarray(elev_fn(nla, nlo), np.float64))
                for (out_i, _, _, _, _), oz_v, nz_v in zip(relocated_indices, oz.ravel(), nz.ravel()):
                    dz = float(out[out_i][3]) - float(oz_v)
                    out[out_i][3] = round(float(nz_v) + dz, 2)
            except Exception:
                pass

        return out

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
