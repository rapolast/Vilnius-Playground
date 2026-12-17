"""Vilnius traffic lights (round_lt_traffic_lights, Rapolas 2026-12-16): live switchable heads only.

Every signal head is a TSStatic navgraph.lua raises per signalised approach (core_trafficSignals switches its lamps
through the instance colours of the stock `instanced_trafficlight` lens mesh); never a Forest item. This module

  * picks the head variant of each LT approach for the server's graph (navgraph._signals -> app[13]; navgraph.lua maps
    it to a shape in art/shapes/beamngEarth/lt_traffic_lights, built by tools/build_lt_traffic_lights.py):
      1 lt_tl_pole_plain            straight 5.2 m mast, black 3-aspect head with visors
      2 lt_tl_pole_arrow            the same + the white zalioji rodykle plate beside the red lens
      3 lt_tl_cantilever_plain      mast + arm over the lanes (multi-lane arterials outside the Old Town)
      4 lt_tl_cantilever_backplate  the same with the white contrast screens (primary / trunk)
  * in a road tile (vilniussigns.streetscape, before the KET signs): takes the static stock boom rows ("signal",
    furniture.junction_props) out of the props (they stood where the live heads now stand; the static ones could never
    switch) and hands their spots to vilniussigns as poles the signs strap onto (TL_POLE), above SIGN_FLOOR_Z.

The static Forest kit of P1-B2 (lt_tl_* rows, reskinned single-aspect booms, ped heads) is retired; its assets are in
_backup_before_claude_fixes/round_lt_traffic_lights/retired_assets_repo.

BNE_VILNIUS_TRAFFIC_LIGHTS=off: the stock boom heads in Lithuania too (no variant), the static booms stay in the tiles
(the stock behaviour: navgraph.lua hides each one a live head stands for).
"""
from __future__ import annotations

import hashlib
import math
import os

VERSION = "vtl-v2"
LT_BOX = (54.57, 25.02, 54.83, 25.48)

PLAIN, ARROW, CANTILEVER, BACKPLATE = 1, 2, 3, 4
NAMES = {PLAIN: "lt_tl_pole_plain", ARROW: "lt_tl_pole_arrow", CANTILEVER: "lt_tl_cantilever_plain",
         BACKPLATE: "lt_tl_cantilever_backplate"}
LEGACY_SIGNAL_GROUPS = frozenset({"signal", "signal_left"})

# the heads' geometry (tools/build_lt_traffic_lights.py): signs strapped to a signal mast start above the kerb head
HEAD_TOP_Z = 2.98          # the kerb head's housing top (all four variants)
SIGN_FLOOR_Z = 3.35        # the lowest strapped plate's bottom edge (>= HEAD_TOP_Z + 0.35)
SIGN_CEIL_Z = 5.15         # the highest strapped plate's top edge (straight mast 5.2 m, cap 0.05: two plates + a sub-plate)
TL_POLE = "lt_tl_live"     # the strap-pole group vilniussigns sees for a live head's mast (no row of its own)

CANTILEVER_CLASSES = frozenset({"trunk", "primary", "trunk_link", "primary_link"})
BACKPLATE_CLASSES = frozenset({"trunk", "primary"})
CANTILEVER_LANES = 3        # an approach of this many lanes per direction (or this wide) outside the Old Town: the arm
CANTILEVER_WIDTH_M = 9.5
ARROW_RIGHT_DOT = 0.6       # another arm this far to the right of the travel direction: a right turn there
ARROW_SHARE = 3             # untagged approaches with a right turn: one in ARROW_SHARE gets the plate (hashed)


def _on() -> bool:
    return os.environ.get("BNE_VILNIUS_TRAFFIC_LIGHTS", "on").strip().lower() not in ("off", "0", "false")


def in_old_town(lat: float, lon: float) -> bool:
    import vilniusprops
    return bool(vilniusprops._in_poly(float(lat), float(lon), vilniusprops._POLY["senamiestis"]))


def _turn_lanes(tags, end, oneway) -> str | None:
    """OpenStreetMap's turn:lanes of the traffic entering the junction on this arm (end -1: at the way's end, travel
    forward; 0: at its start, travel backward), or None when untagged."""
    if not tags:
        return None
    if end == 0 and not oneway:
        v = tags.get("turn:lanes:backward")
    else:
        v = tags.get("turn:lanes:forward") or tags.get("turn:lanes")
    return str(v) if v not in (None, "") else None


def _h(key: str) -> int:
    return int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=4).digest(), "little")


def variant(spec, tags, end, inc, other_arms, old_town, key) -> int:
    """The head variant of one signalised approach. spec: its road (roads.Spec: cls, lanes, width, oneway); tags: its
    lane tags (roads.lane_tags) or None; end: the arm's end of the way (0 start / -1 end); inc: the travel direction
    into the junction (2-vector); other_arms: the other arms' unit vectors away from the junction; old_town: inside
    Senamiestis; key: a stable id for the hashed share. Pure."""
    cls = str(getattr(spec, "cls", "") or "")
    lanes = int(getattr(spec, "lanes", 0) or 0)
    width = float(getattr(spec, "width", 0.0) or 0.0)
    oneway = bool(getattr(spec, "oneway", False))
    if not old_town:
        if cls in BACKPLATE_CLASSES:
            return BACKPLATE
        dir_lanes = lanes if oneway else lanes / 2.0          # (this approach's own lanes and carriageway width)
        dir_width = width if oneway else width / 2.0
        if cls in CANTILEVER_CLASSES or dir_lanes >= CANTILEVER_LANES or dir_width >= CANTILEVER_WIDTH_M:
            return CANTILEVER
    # straight pole: the green arrow plate where traffic can turn right
    tl = _turn_lanes(tags, end, oneway)
    if tl is not None:
        return ARROW if "right" in tl.split("|")[-1] else PLAIN     # (the kerb lane: the last one)
    ix, iy = float(inc[0]), float(inc[1])
    rx, ry = iy, -ix                       # the right of the travel direction
    right_turn = any(float(u[0]) * rx + float(u[1]) * ry > ARROW_RIGHT_DOT for u in other_arms)
    if right_turn and _h(key) % ARROW_SHARE == 0:
        return ARROW
    return PLAIN


def tile(frame, tx, ty, props, elev, near_roads, country):
    """A road tile's pass (vilniussigns.streetscape): inside the Vilnius box, the static stock boom rows out of props.
    Returns [(x, y, TL_POLE)] of their spots (the live heads' masts) for the KET signs to strap onto."""
    if country != "LT" or not _on() or not props:
        return []
    import numpy as np
    import roads as roadsmod
    box = roadsmod.tile_bbox(tx, ty)
    la_c, lo_c, _ = frame.enu_to_geodetic(
        np.array([box[0], box[2], box[0], box[2]], np.float64),
        np.array([box[1], box[1], box[3], box[3]], np.float64),
        np.zeros(4),
    )
    if np.max(la_c) < LT_BOX[0] or np.min(la_c) > LT_BOX[2] or np.max(lo_c) < LT_BOX[1] or np.min(lo_c) > LT_BOX[3]:
        return []
    poles = [(round(float(r[1]), 2), round(float(r[2]), 2), TL_POLE)
             for r in props if r and str(r[0]) in LEGACY_SIGNAL_GROUPS]
    if poles:
        props[:] = [r for r in props if not (r and str(r[0]) in LEGACY_SIGNAL_GROUPS)]
    return poles


def merge_sign_poles(props) -> int:
    """Retired (round_lt_traffic_lights): vilniussigns straps the KET signs onto the live heads' masts itself."""
    return 0
