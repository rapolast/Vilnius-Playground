"""Non-car ways (footways, paths, cycleways, pedestrian streets) for the Vilnius QC gates.

The car QC set (data/lithuania/city/vilnius_qc_roads.json) holds car classes only. scripts/vilnius_walkways.py writes
vilnius_qc_walks.json beside it from OpenStreetMap (Layercake). The QC scripts keep these ways in a category of their
own: never part of a carriageway mask, lane-marking or carriageway-width check, only measured for overlap with the
carriageways (a walk line running inside a car road away from crossings) and for props standing on them. Those are
reported; a gate fails on them only with --strict-walks (a mapped sidewalk lies within a metre or two of a kerb, and
the car widths here are estimates, so the numbers are guides, not hard limits).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

NON_CAR_CLASSES = ("footway", "path", "cycleway", "pedestrian", "bridleway", "steps")
NON_CAR_WIDTH = {"footway": 1.8, "path": 1.5, "cycleway": 2.5, "pedestrian": 4.0, "bridleway": 1.5, "steps": 2.0,
                 "bike": 2.5}
CROSSING_FOOTWAY = ("crossing", "traffic_island")
SAMPLE_M = 2.0
OVERLAP_ALONG_M = 10.0      # a walk line inside a carriageway for this long in one run counts as an overlap


def load(data_root: Path) -> list:
    p = Path(data_root) / "city" / "vilnius_qc_walks.json"
    if not p.is_file():
        return []
    try:
        return list(json.load(open(p, encoding="utf-8")).get("ways") or [])
    except Exception:
        return []


def is_bike(w: dict) -> bool:
    return w.get("cls") == "cycleway" or str(w.get("bicycle") or "") == "designated"


def width(w: dict) -> float:
    try:
        v = float(str(w.get("width") or "").split()[0])
        if 0.5 <= v <= 8.0:
            return v
    except (ValueError, IndexError):
        pass
    return NON_CAR_WIDTH["bike"] if is_bike(w) else NON_CAR_WIDTH.get(str(w.get("cls")), 1.5)


def off_ground(w: dict) -> bool:
    """A bridge, tunnel, covered or off-level way (painted nowhere on the ground)."""
    if str(w.get("bridge") or "no") not in ("no", "") or str(w.get("tunnel") or "no") not in ("no", ""):
        return True
    if str(w.get("covered") or "no") not in ("no", ""):
        return True
    try:
        return int(float(w.get("layer") or 0)) != 0
    except ValueError:
        return False


def near(walks: list, lat0: float, lon0: float, half_m: float) -> list:
    """[(way dict, (k, 2) local metres)] of the walk lines inside the square of half_m round (lat0, lon0)."""
    kx = 111320.0 * math.cos(math.radians(lat0))
    ky = 110574.0
    la0, la1 = lat0 - half_m / ky, lat0 + half_m / ky
    lo0, lo1 = lon0 - half_m / kx, lon0 + half_m / kx
    out = []
    for w in walks:
        if w.get("cls") not in NON_CAR_CLASSES:
            continue
        p = np.asarray(w.get("pts") or (), np.float64)
        if len(p) < 2 or p[:, 0].max() < la0 or p[:, 0].min() > la1 or p[:, 1].max() < lo0 or p[:, 1].min() > lo1:
            continue
        out.append((w, np.column_stack([(p[:, 1] - lon0) * kx, (p[:, 0] - lat0) * ky])))
    return out


def _samples(xy: np.ndarray) -> np.ndarray:
    seg = np.diff(xy, axis=0)
    ln = np.hypot(seg[:, 0], seg[:, 1])
    out = [xy[:1]]
    for a, d, l_ in zip(xy[:-1], seg, ln):
        k = max(1, int(math.ceil(l_ / SAMPLE_M)))
        t = (np.arange(1, k + 1) / k)[:, None]
        out.append(a + t * d)
    return np.concatenate(out)


def overlap(near_walks: list, inside) -> dict:
    """Carriageway overlap of the walk lines: inside(x, y) -> bool (the car mask). A crossing (footway=crossing, a
    cycleway crossing) and a bridge / tunnel are exempt; a run of samples inside the mask OVERLAP_ALONG_M or longer
    is one overlap."""
    stats = {"walk_lines": 0, "bike_lines": 0, "walk_km": 0.0, "bike_km": 0.0, "overlaps": 0, "overlap_m": 0.0,
             "spots": []}
    for w, xy in near_walks:
        seg = np.diff(xy, axis=0)
        km = float(np.hypot(seg[:, 0], seg[:, 1]).sum()) / 1000.0
        stats["walk_lines"] += 1
        stats["walk_km"] += km
        if is_bike(w):
            stats["bike_lines"] += 1
            stats["bike_km"] += km
        if off_ground(w) or str(w.get("footway") or "") in CROSSING_FOOTWAY or w.get("cls") == "steps":
            continue
        s = _samples(xy)
        hit = np.fromiter((bool(inside(float(x), float(y))) for x, y in s), bool, len(s))
        run = 0
        for k, h in enumerate(hit.tolist() + [False]):
            if h:
                run += 1
                continue
            if run * SAMPLE_M >= OVERLAP_ALONG_M:
                stats["overlaps"] += 1
                stats["overlap_m"] += run * SAMPLE_M
                mid = s[k - run // 2 - 1]
                stats["spots"].append((w.get("id"), w.get("cls"), round(float(mid[0]), 1), round(float(mid[1]), 1),
                                       run * SAMPLE_M))
            run = 0
    stats["walk_km"] = round(stats["walk_km"], 2)
    stats["bike_km"] = round(stats["bike_km"], 2)
    stats["overlap_m"] = round(stats["overlap_m"], 1)
    return stats


def on_walk(near_walks: list, x: float, y: float, margin_m: float = 0.0) -> bool:
    """Whether point (x, y) stands on a ground walk line (inside its half width less margin_m; crossings, steps
    and bridges / tunnels exempt)."""
    p = np.array([x, y], np.float64)
    for w, xy in near_walks:
        if off_ground(w) or str(w.get("footway") or "") in CROSSING_FOOTWAY or w.get("cls") == "steps":
            continue
        half = width(w) / 2.0 - margin_m
        if half <= 0:
            continue
        a, b = xy[:-1], xy[1:]
        d = b - a
        l2 = np.maximum((d * d).sum(1), 1e-9)
        t = np.clip(((p - a) * d).sum(1) / l2, 0.0, 1.0)
        q = a + t[:, None] * d
        if float(np.min(np.hypot(*(q - p).T))) <= half:
            return True
    return False
