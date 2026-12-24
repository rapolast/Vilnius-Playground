"""Map roads that a hand-built Vilnius landmark model replaces (Rapolas, 2026-12-10: Baltasis tiltas).

scripts/vilnius_landmark_models.py builds landmark shapes (a footbridge with its deck, piers and railings) that the mod
places beside the baked city. The map has the same bridge as a road way, and the server would build its own deck for it:
two decks through each other (z-fighting) and two sets of piers. This module takes such ways out of the decoded roads
layer, by the rules in data/lithuania/landmarks/vilnius_landmark_roads.json (BNE_VILNIUS_LANDMARK_ROADS overrides the
path; BNE_VILNIUS_LANDMARKS=off turns it off):

    {"drop": [{"landmark": "baltasis_tiltas", "name": "Baltasis tiltas", "classes": ["path", "footway", "cycleway"],
               "bbox": [lon0, lat0, lon1, lat1], "bridge_only": true}]}

A way is dropped when its name matches, its class is listed, every point lies in the box and (bridge_only) it carries
an is_bridge flag. Names, not Overture ids: the ids change between releases, the name and place do not.
Nothing happens without the file. key() goes into revisit.code_key, so road tiles are built again when the rules change.
"""
import hashlib
import json
import logging
import os

import numpy as np

log = logging.getLogger("earthd.vilniuslandmarks")

ENV = "BNE_VILNIUS_LANDMARK_ROADS"
ON = os.environ.get("BNE_VILNIUS_LANDMARKS", "on").strip().lower() != "off"
_REL = ("data", "lithuania", "landmarks", "vilnius_landmark_roads.json")
_RULES = None
_RULES_KEY = None
_BARE = []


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


def _read():
    try:
        with open(path(), "rb") as fh:
            return fh.read()
    except OSError:
        return None


def key():
    """A hash of the rules file ('' without one or when off): revisit.code_key."""
    if not ON:
        return ""
    b = _read()
    return hashlib.sha1(b).hexdigest()[:16] if b else ""


def rules():
    global _RULES, _RULES_KEY, _BARE
    b = _read() if ON else None
    k = hashlib.sha1(b).hexdigest() if b else ""
    if k != _RULES_KEY:
        _RULES_KEY = k
        _RULES, _BARE = [], []
        if b:
            try:
                d = json.loads(b.decode("utf-8"))
                _BARE = [tuple(map(float, r["bbox"])) for r in d.get("bare", [])]
                _RULES = list(d.get("drop", []))
            except (ValueError, UnicodeDecodeError) as e:
                log.warning("landmark roads %s: %s", path(), e)
    return _RULES


def _bridged(feats):
    fl = feats.rules.get("flags") if getattr(feats, "rules", None) else None
    out = set()
    if fl is not None and len(fl.feature):
        v = np.asarray(fl.value).astype(str)
        out = set(np.asarray(fl.feature)[v == "is_bridge"].tolist())
    return out


def matches(feats, rule_list=None):
    """Row indices (sorted) of the ways in feats that the rules drop."""
    rl = rules() if rule_list is None else rule_list
    if not rl or feats is None or not len(feats):
        return []
    names = feats.attrs.get("name")
    cls = feats.attrs.get("class")
    if names is None or cls is None:
        return []
    names = np.asarray(names).astype(str)
    cls = np.asarray(cls).astype(str)
    bridged = None
    out = set()
    for r in rl:
        want = np.flatnonzero(names == str(r.get("name", "")))
        if not len(want):
            continue
        classes = set(r.get("classes") or ())
        lo0, la0, lo1, la1 = r.get("bbox", (-180, -90, 180, 90))
        for i in want.tolist():
            if classes and cls[i] not in classes:
                continue
            if r.get("bridge_only", True):
                if bridged is None:
                    bridged = _bridged(feats)
                if i not in bridged:
                    continue
            pts = [np.asarray(ring, np.float64) for part in feats.parts(i) for ring in part]
            if not pts:
                continue
            ll = np.concatenate(pts)
            if ll[:, 0].min() >= lo0 and ll[:, 0].max() <= lo1 and ll[:, 1].min() >= la0 and ll[:, 1].max() <= la1:
                out.add(i)
    return sorted(out)


def subset(f, keep):
    """Features f with only the rows in the bool mask keep (ids, geometry, attrs and rule rows, feature indices
    renumbered). Caches kept in f.__dict__ are not carried over (they index the old rows)."""
    import mapgeom
    keep = np.asarray(keep, bool)
    n = len(f)
    rows = np.flatnonzero(keep)
    po = np.asarray(f.part_off, np.int64)
    ro = np.asarray(f.ring_off, np.int64)
    co = np.asarray(f.coord_off, np.int64)
    parts, rings, coords = [], [], []
    new_po, new_ro, new_co = [0], [0], [0]
    for i in rows.tolist():
        for p in range(po[i], po[i + 1]):
            for r in range(ro[p], ro[p + 1]):
                coords.append(np.arange(co[r], co[r + 1]))
                new_co.append(new_co[-1] + int(co[r + 1] - co[r]))
            new_ro.append(new_ro[-1] + int(ro[p + 1] - ro[p]))
        new_po.append(new_po[-1] + int(po[i + 1] - po[i]))
    ci = np.concatenate(coords) if coords else np.zeros(0, np.int64)
    g = lambda a: None if a is None else np.asarray(a)[keep[:len(a)]] if len(a) == n else a  # noqa: E731
    out = mapgeom.Features(f.layer, np.asarray(f.ids)[rows], np.asarray(f.kind)[rows],
                           np.asarray(new_po, np.int64), np.asarray(new_ro, np.int64), np.asarray(new_co, np.int64),
                           np.asarray(f.lonlat)[ci].reshape(-1, 2),
                           None if f.en is None else np.asarray(f.en)[ci].reshape(-1, 2),
                           g(f.own), g(f.clipped))
    out.attrs = {k: (np.asarray(v)[rows] if v is not None and hasattr(v, "__len__") and len(v) == n else v)
                 for k, v in f.attrs.items()}
    remap = np.full(n, -1, np.int64)
    remap[rows] = np.arange(len(rows))
    rules_ = {}
    for k, t in f.rules.items():
        fe = np.asarray(t.feature, np.int64)
        m = remap[fe] >= 0 if len(fe) else np.zeros(0, bool)
        rules_[k] = mapgeom.RuleTable(remap[fe[m]].astype(np.asarray(t.feature).dtype), np.asarray(t.value)[m],
                                      np.asarray(t.start)[m], np.asarray(t.end)[m])
    out.rules = rules_
    return out


def drop(f):
    """f without the ways a landmark model replaces (f itself when none)."""
    if not ON or f is None:
        return f
    try:
        rows = matches(f)
    except Exception as e:      # (the roads as they are)
        log.debug("landmark roads: %s: %s", type(e).__name__, e)
        return f
    if not rows:
        return f
    keep = np.ones(len(f), bool)
    keep[rows] = False
    log.info("landmark roads: %d way(s) left to landmark models: %s", len(rows),
             ", ".join(str(np.asarray(f.attrs["name"])[i]) for i in rows))
    return subset(f, keep)


def _bare(frame, xy):
    """Per point of xy (anchor m): inside a "bare" rule's box, {"bare": [{"landmark": ..., "bbox": [lon0, lat0, lon1,
    lat1]}]}: a road bridge that keeps its deck, but whose steel and piers are a landmark model's (Mindaugas bridge:
    the map gave it an arch under the deck and piers in the river)."""
    rules()
    out = np.zeros(len(xy), bool)
    if _BARE and len(xy):
        la, lo, _ = frame.enu_to_geodetic(xy[:, 0], xy[:, 1], 0.0)
        for x0, y0, x1, y1 in _BARE:
            out |= (lo >= x0) & (lo <= x1) & (la >= y0) & (la <= y1)
    return out


def own_steel(frame, beams, piers):
    """(beams, piers) of a bridge's drawn structure without those a landmark model stands in for."""
    if not ON:
        return beams, piers
    try:
        if beams:
            hit = _bare(frame, np.array([[(b[0][0] + b[1][0]) / 2, (b[0][1] + b[1][1]) / 2] for b in beams], np.float64))
            beams = [b for b, h in zip(beams, hit) if not h]
        if piers:
            hit = _bare(frame, np.array([[p[0], p[1]] for p in piers], np.float64))
            piers = [p for p, h in zip(piers, hit) if not h]
    except Exception as e:      # (the bridge as the map has it)
        log.debug("landmark bridges: %s: %s", type(e).__name__, e)
    return beams, piers
