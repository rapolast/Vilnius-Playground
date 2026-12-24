"""The faces of the modelled Vilnius house fronts (scripts/vilnius_facades.py), for what the server puts on or in front of
them: they stand a little in front of the building outlines the road tiles know, so cafe tables cut into them and shop
signs sat inside them (2026-12-22).

data/lithuania/city/vilnius_facade_walls.json = {"walls": [[lat0, lon0, lat1, lon1], ...]}, written when the facades are
installed; the street is on the right of each line. Its hash is part of vilniusprops.key(). Without the file nothing moves.
"""
import hashlib
import json
import logging
import os
import threading

import numpy as np

log = logging.getLogger("earthd.vilniuswalls")
VERSION = "fwalls-v1"
_REL = ("data", "lithuania", "city", "vilnius_facade_walls.json")
_LOCK = threading.Lock()
_STATE = None


def path():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))        # BeamNG.Earth/
    for base in (os.path.dirname(here), here):
        cand = os.path.join(base, *_REL)
        if os.path.isfile(cand):
            return cand
    return ""


def key():
    """vilniusprops.key() part."""
    try:
        with open(path(), "rb") as fh:
            return VERSION + hashlib.sha1(fh.read()).hexdigest()[:16]
    except OSError:
        return ""


def load():
    """(n, 4) lat0, lon0, lat1, lon1."""
    global _STATE
    with _LOCK:
        p = path()
        stamp = os.path.getmtime(p) if p else None
        if _STATE is None or _STATE[0] != (p, stamp):
            a = np.zeros((0, 4))
            if p:
                try:
                    with open(p, encoding="utf-8") as fh:
                        a = np.array(json.load(fh)["walls"], np.float64).reshape(-1, 4)
                except Exception as ex:
                    log.warning("vilnius facade walls: %s unreadable (%s: %s)", p, type(ex).__name__, ex)
            _STATE = ((p, stamp), a)
        return _STATE[1]


class Walls:
    """The fronts near a tile in its frame's metres."""

    def __init__(self, a, b):
        t = b - a
        self.len = np.hypot(t[:, 0], t[:, 1])
        ok = self.len > 0.05
        self.a, self.len, t = a[ok], self.len[ok], t[ok]
        self.t = t / self.len[:, None]
        self.n = np.column_stack((self.t[:, 1], -self.t[:, 0]))

    def front(self, x, y, nx, ny, reach=2.5, ahead=False):
        """How far (x, y) stands in front of the modelled wall that looks the same way (nx, ny) (< 0: inside it); the
        nearest one, or with ahead the one that sticks out most; None without one within reach."""
        q = np.array([x, y]) - self.a
        s = (q * self.t).sum(1)
        d = (q * self.n).sum(1)
        k = (self.n @ np.array([nx, ny]) > 0.9) & (s > -0.3) & (s < self.len + 0.3) & (np.abs(d) < reach)
        if not k.any():
            return None
        return float(d[k].min() if ahead else d[k][np.argmin(np.abs(d[k]))])


def near(frame, la_c, lo_c, pad=0.0004):
    """Walls in the lat/lon corners' box (+pad), or None."""
    w = load()
    if not len(w):
        return None
    m = ((w[:, 0] >= np.min(la_c) - pad) & (w[:, 0] <= np.max(la_c) + pad)
         & (w[:, 1] >= np.min(lo_c) - pad * 1.7) & (w[:, 1] <= np.max(lo_c) + pad * 1.7))
    w = w[m]
    if not len(w):
        return None
    ax, ay, _ = frame.geodetic_to_enu(w[:, 0], w[:, 1], np.zeros(len(w)))
    bx, by, _ = frame.geodetic_to_enu(w[:, 2], w[:, 3], np.zeros(len(w)))
    return Walls(np.column_stack((ax, ay)), np.column_stack((bx, by)))
