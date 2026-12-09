"""Vilnius's advertising boards and city info boards from the municipality's register (Rapolas, 2026-12-08: "explore
billboards", then "Yes, plus city info signs").

tools_vilnius_citystreets.py downloads the register (gis.vplanas.lt Reklaminiai_irenginiai_VMSA layer 1: ~1,800
devices with their type, height, faces and plate area) into data/lithuania/city/vilnius_ads.json (BNE_VILNIUS_ADS
overrides the path; BNE_VILNIUS_ADS=off turns them off). rows(frame, box, lines) gives worldprops the Forest rows of the
devices in a road tile: the mod's own models (tools/build_vilnius_ads.py, trees.lua CATALOG lt_*), each turned to the
nearest drivable road (the register has no facing): one-faced boards, three-sided columns and info boards face it,
two-faced city-lights and pylons stand across it (a face for each direction of traffic). Posters on kiosks and stop
shelters (TIPAS 2500) are left out: their shelters come from shelters.py.

The register's X / Y are LKS-94 (EPSG:3346) northing / easting; the downloader converts them to WGS84.
"""
import hashlib
import json
import logging
import math
import os
import threading

import numpy as np

log = logging.getLogger("earthd.vilniusads")

ENV = "BNE_VILNIUS_ADS"
_REL = ("data", "lithuania", "city", "vilnius_ads.json")
ROAD_M = 60.0                   # the nearest drivable road within this decides the facing (else a hashed yaw)
MIN_GAP_M = 1.2                 # two devices nearer than this: the second is left out

# register TIPAS -> (group, catalog height m, height clamp (lo, hi) as a share of it, across the road)
GROUPS = {
    "lt_ad_large": (14.0, (0.75, 1.15)),
    "lt_ad_medium": (6.0, (0.6, 1.4)),
    "lt_ad_city": (2.6, (0.9, 1.3)),
    "lt_ad_triple": (3.6, (0.9, 1.3)),
    "lt_pylon_l": (6.0, (0.8, 1.5)),
    "lt_pylon_s": (2.0, (0.5, 1.6)),
    "lt_info": (4.0, (0.85, 1.1)),
}
ACROSS = {"lt_ad_city", "lt_pylon_l", "lt_pylon_s"}


def _on():
    return os.environ.get(ENV, "").strip().lower() != "off"


def path():
    env = os.environ.get(ENV, "").strip()
    if env and env.lower() != "off":
        return env
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))        # BeamNG.Earth/
    for base in (os.path.dirname(here), here):
        cand = os.path.join(base, *_REL)
        if os.path.isfile(cand):
            return cand
    return os.path.join(os.path.dirname(here), *_REL)


def key():
    """A hash of the register file (revisit.code_key: road tiles built again when it changes), '' without it."""
    if not _on():
        return ""
    try:
        with open(path(), "rb") as fh:
            return hashlib.sha1(fh.read()).hexdigest()[:16]
    except OSError:
        return ""


def group_of(ad):
    """(group, row height m) of one register device, None for one not drawn."""
    t = int(ad.get("type") or 0)
    h = ad.get("h")
    faces = int(ad.get("faces") or 1) or 1
    area = float(ad.get("area") or 0.0)
    if t == 1100:
        g = "lt_ad_large"
    elif t == 1300:
        per = area / faces if area > 0 else 17.0
        g = "lt_ad_large" if (per >= 30.0 and (h or 0) >= 9.0) else "lt_ad_medium"
    elif t == 1410:
        g = "lt_ad_triple"
    elif t == 1420:
        g = "lt_ad_city"
    elif t == 1510:
        g = "lt_pylon_l"
    elif t == 1520:
        g = "lt_pylon_s"
    elif t in (1600, 1430):
        g = "lt_info"
    else:
        return None
    base, (lo, hi) = GROUPS[g]
    try:
        hh = float(h)
    except (TypeError, ValueError):
        hh = float("nan")
    if not math.isfinite(hh) or hh <= 0:
        hh = base
    return g, min(max(hh, base * lo), base * hi)


_LOCK = threading.Lock()
_STATE = None


def _load():
    """(lat array, lon array, list of (id, group, height)); empty without the file."""
    global _STATE
    with _LOCK:
        p = path() if _on() else ""
        stamp = None
        if p:
            try:
                stamp = os.path.getmtime(p)
            except OSError:
                stamp = None
        if _STATE is not None and _STATE[0] == (p, stamp):
            return _STATE[1]
        lat, lon, info = [], [], []
        if stamp is not None:
            try:
                with open(p, encoding="utf-8") as fh:
                    doc = json.load(fh)
                for ad in doc.get("ads") or ():
                    try:
                        la, lo = float(ad["lat"]), float(ad["lon"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    got = group_of(ad)
                    if got is None or not (54.0 < la < 55.5 and 24.5 < lo < 26.0):
                        continue
                    lat.append(la)
                    lon.append(lo)
                    info.append((str(ad.get("id") or f"{la:.6f},{lo:.6f}"), got[0], got[1]))
                log.info("vilnius ads: %d devices from %s", len(info), p)
            except Exception as ex:
                log.warning("vilnius ads: %s unreadable (%s: %s)", p, type(ex).__name__, ex)
                lat, lon, info = [], [], []
        data = (np.asarray(lat, np.float64), np.asarray(lon, np.float64), info)
        _STATE = ((p, stamp), data)
        return data


def rows(frame, box, lines, placed):
    """Append to placed (worldprops' dicts) the register's devices whose position lies in box (x0, y0, x1, y1, the
    road tile's square in frame metres). lines() gives the drivable road polylines (frame metres) near the tile."""
    lat, lon, info = _load()
    if not len(info):
        return 0
    x0, y0, x1, y1 = box
    # (a cheap lat/lon prefilter: the tile's corners back to geodetic, a margin of ~100 m)
    la_c, lo_c, _ = frame.enu_to_geodetic(np.array([x0, x1, x0, x1], np.float64), np.array([y0, y0, y1, y1], np.float64),
                                          np.zeros(4))
    m = ((lat >= np.min(la_c) - 0.001) & (lat <= np.max(la_c) + 0.001)
         & (lon >= np.min(lo_c) - 0.0015) & (lon <= np.max(lo_c) + 0.0015))
    idx = np.flatnonzero(m)
    if not len(idx):
        return 0
    e, n, _ = frame.geodetic_to_enu(lat[idx], lon[idx], np.zeros(len(idx)))
    import furniture
    import worldprops as wp
    got = 0
    for k, x, y in zip(idx.tolist(), np.asarray(e, np.float64).tolist(), np.asarray(n, np.float64).tolist()):
        if not (x0 <= x < x1 and y0 <= y < y1):
            continue
        fid, group, h = info[k]
        if any(p["group"].startswith("lt_") and (p["x"] - x) ** 2 + (p["y"] - y) ** 2 < MIN_GAP_M ** 2 for p in placed):
            continue
        delta = wp._road_delta(np.array([x, y]), lines(), ROAD_M)
        if delta is None:
            yaw = wp._hash(fid, "ad") * 360.0
        else:
            to_road = furniture._yaw(float(delta[0]), float(delta[1]))
            # the models' front is local -Y (+X turned 90 deg clockwise): front to the road, or +X to it (across)
            yaw = to_road if group in ACROSS else (to_road + 90.0) % 360.0
        la, lo = lat[k], lon[k]
        placed.append({"group": group, "x": x, "y": y, "lat": float(la), "lon": float(lo), "lift": 0.0, "h": h,
                       "yaw": yaw, "rank": wp._hash(fid, "poster") * 0.3})
        got += 1
    return got
