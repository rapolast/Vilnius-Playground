"""Vilnius: buildings the city's 3D model only has a fragment of, whole, at their measured heights (2026-12-23).

For some buildings 3d.vilnius.lt holds a stairwell or one wing and nothing else. Their outline is OpenStreetMap's, their
height, roof form and height steps are read from the city's 2025 surface survey over its 2022 ground
(data/lithuania/city/vilnius_measured_buildings.json). Old pitched houses ("draw": "model") go into the static city model
(scripts/vilnius_whole_buildings.py, which also takes the fragments out); the others ("generator") are drawn here, by
buildings.tile_buildings, with the measured height in place of a guessed one, a part per height step.

Off: BNE_VILNIUS_MEASURED=0. Without the file nothing changes.
"""
import hashlib
import json
import logging
import os

import numpy as np

import dmath

log = logging.getLogger("earthd.vilniusmeasured")
_REL = ("data", "lithuania", "city", "vilnius_measured_buildings.json")
_CACHE = {"path": None, "mtime": None, "data": None}


def path():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.environ.get("BNE_VILNIUS_ROOT") or os.path.join(here, "..", "..")
    return os.environ.get("BNE_VILNIUS_MEASURED_FILE") or os.path.join(root, *_REL)


def on():
    return os.environ.get("BNE_VILNIUS_MEASURED", "1").strip() != "0"


def load():
    """{OSM record: building} of the file, or None."""
    c, p = _CACHE, path()
    try:
        mt = os.stat(p).st_mtime_ns
    except OSError:
        return None
    if c["path"] != p or c["mtime"] != mt:
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)["buildings"]
        except Exception as ex:
            log.warning("vilniusmeasured: cannot read %s: %s", p, ex)
            d = None
        c["path"], c["mtime"], c["data"] = p, mt, d
    return c["data"]


def key():
    """A short hash of the file: '' without it or switched off (revisit.code_key)."""
    if not on():
        return ""
    try:
        with open(path(), "rb") as f:
            return hashlib.sha1(f.read()).hexdigest()[:12]
    except OSError:
        return ""


def of(record):
    """The measured building of an OSM record ("w123@4"), or None."""
    d = load() if on() and record is not None else None
    b = d.get(str(record).split("@", 1)[0]) if d else None
    return b if b and b["draw"] == "generator" and b["parts"] else None


def _look(p):
    return {"roof_shape": "hipped" if p["pitched"] else "flat", "roof_height": float(p["rise"]) if p["pitched"] else None}


def fill(at, b):
    """The building's attributes with its measured height and roof (one of several heights: its tallest part's)."""
    p = max(b["parts"], key=lambda q: q["eave"] + q["rise"])
    at.update(_look(p), height=float(p["eave"] + p["rise"]), height_src="vilnius_measured")


def parts(b, frame):
    """The building's height steps as _PartsOf gives them, [(ring in the anchor frame, (own height, bottom), attrs)],
    or None for one of a single height."""
    if len(b["parts"]) < 2:
        return None
    out = []
    for p in b["parts"]:
        r = np.asarray(p["ring"], np.float64)
        e, n, _ = frame.geodetic_to_enu(r[:, 1], r[:, 0], 0.0)
        out.append((np.stack([e, n], 1), (float(p["eave"] + p["rise"]), 0.0), _look(p)))
    return out


def drawn_here(ring):
    """Whether a footprint (n, 2) in vilnius_classifier local metres is a measured building the server draws."""
    d = load() if on() else None
    if not d:
        return False
    if _CACHE.get("boxes_of") is not d:
        import vilnius_classifier as vc
        got = []
        for b in d.values():
            if b["draw"] == "generator" and b["parts"]:
                q = np.asarray(b["outline"][0], np.float64)
                k = np.pi / 180 * 6378137.0
                x = (q[:, 0] - vc.ORIGIN_LON) * k * dmath.cos(np.pi / 180 * vc.ORIGIN_LAT)
                y = (q[:, 1] - vc.ORIGIN_LAT) * k
                got.append((x.min(), y.min(), x.max(), y.max()))
        _CACHE["boxes"], _CACHE["boxes_of"] = np.array(got, np.float64).reshape(-1, 4), d
    r = np.asarray(ring, np.float64)[:, :2]
    box = np.concatenate([r.min(0), r.max(0)])
    return bool((np.abs(_CACHE["boxes"] - box) < 1.0).all(1).any())
