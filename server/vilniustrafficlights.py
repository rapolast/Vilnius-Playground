"""P1-B2: Vilnius Modular Traffic Lights (Backplates, Cantilevers, Ped Heads & Sign-Pole Merging).

Replaces legacy American booms (signal / signal_left) inside Vilnius with modular instanced
Lithuanian/European traffic light shapes sharing one 1024x1024 DDS atlas (bne_lt_traffic_lights):
  - lt_tl_pole_straight
  - lt_tl_pole_cantilever  (overhead arm at z = 5.6 m -> >= 5.2 m vertical clearance)
  - lt_tl_head_3aspect_bare
  - lt_tl_head_3aspect_backplate
  - lt_tl_head_arrow
  - lt_tl_head_ped
"""
from __future__ import annotations

import math
import os
import numpy as np
from shapely.geometry import Point

VERSION = "vtl-v1"
LT_BOX = (54.57, 25.02, 54.83, 25.48)

POLE_STRAIGHT = "lt_tl_pole_straight"
POLE_CANTILEVER = "lt_tl_pole_cantilever"
POLE_CANTILEVER_R = "lt_tl_pole_cantilever_r"
HEAD_BARE = "lt_tl_head_3aspect_bare"
HEAD_BACKPLATE = "lt_tl_head_3aspect_backplate"
HEAD_ARROW = "lt_tl_head_arrow"
HEAD_PED = "lt_tl_head_ped"

POLE_GROUPS = frozenset({POLE_STRAIGHT, POLE_CANTILEVER, POLE_CANTILEVER_R})
LEGACY_SIGNAL_GROUPS = frozenset({"signal", "signal_left"})

# Derived from s_trafficlight_boom_sn.cdae (lt_tl_boom_metrics.json):
# overhead_head_xyz = [-5.44, 0.10, 5.87], shaft_head_top_z = 3.55, arm_attach_z = 5.39 -> sign_merge_z = 4.47
CANTILEVER_ARM_Z = 5.87       # stock s_trafficlight_boom_sn overhead head Z (>= 5.2 m clearance)
CANTILEVER_HEAD_Z = 5.87
CANTILEVER_HEAD_ARM_X = 5.44  # distance along arm (-rx) to overhead head
CURB_HEAD_Z = 2.60
PED_HEAD_Z = 2.20             # bne_lt_tl_head_ped.cdae Z=[-0.32,0.32] -> [1.88, 2.52] m
STRAIGHT_POLE_H = 3.20        # bne_lt_tl_pole_straight.cdae Z=[-0.25, 3.20] m
SIGN_MERGE_Z = 4.47           # cantilever midpoint between shaft_head_top_z (3.55) and arm_attach_z (5.39)
STRAIGHT_SIGN_MERGE_Z = 3.12  # straight pole: 0.60m sign [2.82, 3.42] -> exact 0.30m clearance above head_ped (2.52)
SIGN_MERGE_RADIUS_M = 2.0
ISLAND_INSET_M = 0.35
CANTILEVER_DEDUP_M = 10.0     # max 1 primary cantilever per incoming approach (kills pole forest)

# KET sign codes eligible for direct mounting onto traffic light pole shafts
MERGE_SIGN_PREFIXES = ("lts_k201", "lts_k202", "lts_k203", "lts_k204",
                       "lts_k533", "lts_k534", "lts_k517", "lts_k518", "lts_k519")


def _on() -> bool:
    return os.environ.get("BNE_VILNIUS_TRAFFIC_LIGHTS", "on").strip().lower() not in ("off", "0", "false")


def _front_yaw(heading_deg: float) -> float:
    return (float(heading_deg) + 90.0) % 360.0


def _on_valid_island(x: float, y: float, island_polys) -> bool:
    if not island_polys:
        return False
    pt = Point(float(x), float(y))
    for poly in island_polys:
        if poly is not None and not poly.is_empty:
            inset = poly.buffer(-ISLAND_INSET_M)
            if not inset.is_empty and inset.contains(pt):
                return True
    return False


def suppress_legacy_signals(props: list) -> int:
    """Remove stock American s_trafficlight_boom_sn rows in Vilnius so they never overlap the modular kit."""
    if not props:
        return 0
    before = len(props)
    props[:] = [r for r in props if not (r and str(r[0]) in LEGACY_SIGNAL_GROUPS)]
    return before - len(props)


def _find_incoming_approaches(jx: float, jy: float, near_roads, radius_m: float = 22.0):
    """Find incoming road approaches near a center-of-junction traffic_signals node.

    Respects oneway direction so divided dual-carriageways bind to the INCOMING carriageway's
    own centerline (cx, cy) rather than the outgoing carriageway on the opposite side of the median.
    Returns list of dicts: {tx, ty, cx, cy, half_w, lanes, cls, turn_lanes} where (tx, ty) points
    INTO the junction (so oncoming traffic travels along (tx, ty) and the signal head faces (-tx, -ty)).
    """
    candidates = []
    for _fid, sp, pts3, *_ in near_roads or ():
        if sp is None:
            continue
        xy = np.asarray(pts3, dtype=np.float64)[:, :2]
        if len(xy) < 2:
            continue
        a, b = xy[:-1], xy[1:]
        d = b - a
        l2 = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
        t = np.clip(((jx - a[:, 0]) * d[:, 0] + (jy - a[:, 1]) * d[:, 1]) / np.maximum(l2, 1e-9), 0.0, 1.0)
        c = a + t[:, None] * d
        dist = np.hypot(c[:, 0] - jx, c[:, 1] - jy)
        k = int(np.argmin(dist))
        if float(dist[k]) > radius_m:
            continue
        L = max(math.sqrt(float(l2[k])), 1e-6)
        ux, uy = float(d[k, 0]) / L, float(d[k, 1]) / L
        hw = max(1.75, float(getattr(sp, "width", 6.0) or 6.0) * 0.5)
        lanes = int(getattr(sp, "lanes", 0) or max(1, round((hw * 2.0) / 3.25)))
        cls = str(getattr(sp, "cls", "residential") or "residential")
        tl = str(getattr(sp, "turn_lanes", "") or "")
        is_ow = bool(getattr(sp, "oneway", False))
        ow_dir = int(getattr(sp, "dir", 1) or 1)
        sgns = (1.0 if ow_dir >= 0 else -1.0,) if is_ow else (1.0, -1.0)
        for sgn in sgns:
            tx, ty = ux * sgn, uy * sgn
            # Right-hand normal of incoming travel direction (tx, ty)
            rx, ry = ty, -tx
            # For divided roads, the incoming carriageway sits on the RIGHT side (+rx) of (jx, jy)
            lat_right = (float(c[k, 0]) - jx) * rx + (float(c[k, 1]) - jy) * ry
            # Score: prefer wider/higher-class roads and carriageways on the right-hand side of the intersection
            score = (10.0 if is_ow and lat_right >= -1.0 else 0.0) + hw + lat_right * 0.25 - float(dist[k]) * 0.15
            candidates.append((score, {
                "tx": tx, "ty": ty,
                "cx": float(c[k, 0]), "cy": float(c[k, 1]),
                "half_w": hw, "lanes": lanes, "cls": cls, "turn_lanes": tl,
            }))

    # Sort best-scoring incoming carriageway first per >= 45 deg angular bin (cos < 0.707)
    candidates.sort(key=lambda item: -item[0])
    approaches = []
    seen_dirs = []
    for _score, ap in candidates:
        tx, ty = ap["tx"], ap["ty"]
        if any(tx * sx + ty * sy > 0.707 for sx, sy in seen_dirs):
            continue
        seen_dirs.append((tx, ty))
        approaches.append(ap)
    return approaches


def place(
    sig_nodes: list[dict],
    xing_nodes: list[dict],
    near_roads,
    mask,
    in_senamiestis_fn,
    island_polys=None,
    elev_fn=None,
    frame=None,
) -> list:
    """Generate modular Vilnius traffic light Forest rows for a tile.

    Handles center-of-junction OSM nodes by projecting poles back along each incoming approach
    to the stop-line right-hand curb (or valid P1-C refuge island >= 0.35 m inset).
    """
    rows = []
    placed_poles = []  # (x, y, z, head_yaw, tx, ty)

    def _ground_z(x: float, y: float) -> float:
        if elev_fn is None or frame is None:
            return 0.0
        try:
            la, lo, _ = frame.enu_to_geodetic(np.array([x]), np.array([y]), np.zeros(1))
            _, _, gz = frame.geodetic_to_enu(la, lo, np.asarray(elev_fn(la, lo), np.float64))
            return float(gz[0])
        except Exception:
            return 0.0

    # 1. Cluster nearby traffic_signals nodes (within 30 m) into one combined junction per cluster
    #    so divided dual-carriageway intersections never spawn a pole forest or interior-box poles.
    jboxes = mask.merged_junction_boxes(cluster_radius_m=18.0) if hasattr(mask, "merged_junction_boxes") else []
    sig_clusters: list[list[dict]] = []
    for node in sig_nodes:
        nx_, ny_ = float(node["x"]), float(node["y"])
        placed = False
        for cl in sig_clusters:
            if any(math.hypot(nx_ - float(c["x"]), ny_ - float(c["y"])) <= 30.0 for c in cl):
                cl.append(node)
                placed = True
                break
        if not placed:
            sig_clusters.append([node])

    def _in_merged_box(x: float, y: float) -> bool:
        if not jboxes:
            return False
        pt = Point(float(x), float(y))
        return any(jb.contains(pt) for jb in jboxes)

    for cl in sig_clusters:
        jx = float(np.mean([float(c["x"]) for c in cl]))
        jy = float(np.mean([float(c["y"]) for c in cl]))
        cl_rad = max((math.hypot(float(c["x"]) - jx, float(c["y"]) - jy) for c in cl), default=0.0)
        is_old_town = bool(in_senamiestis_fn(jx, jy))
        approaches = _find_incoming_approaches(jx, jy, near_roads, radius_m=max(26.0, cl_rad + 16.0))
        if not approaches:
            continue
        base_backup = max(7.5, cl_rad + 2.0)
        for ap in approaches:
            tx, ty = ap["tx"], ap["ty"]
            hw = ap["half_w"]
            lanes = ap["lanes"]
            # Project back along the INCOMING carriageway's own centerline (ap["cx"], ap["cy"])
            # to its RIGHT-HAND CURB (+rx * (hw + extra)) so arms always extend left over incoming lanes
            # and never sit on a left-side grass median overhanging opposing traffic.
            rx, ry = ty, -tx  # right-hand normal of incoming traffic direction
            lat_off = max(0.0, (ap["cx"] - jx) * rx + (ap["cy"] - jy) * ry)
            px = py = None
            for step_i in range(24):
                back_m = base_backup + step_i * 1.5
                if back_m > 46.0:
                    break
                for curb_extra in (0.60, 1.10, 1.80):
                    cx_try = jx - tx * back_m + rx * (lat_off + hw + curb_extra)
                    cy_try = jy - ty * back_m + ry * (lat_off + hw + curb_extra)
                    if _in_merged_box(cx_try, cy_try) or mask.is_in_junction(cx_try, cy_try):
                        continue
                    if not mask.contains(cx_try, cy_try, margin_m=0.40):
                        px, py = cx_try, cy_try
                        break
                    status, nx, ny = mask.relocate_to_curb(cx_try, cy_try, margin_m=0.40, target_offset_m=0.55, max_shift_m=3.5)
                    if status == "dropped" or nx is None or ny is None:
                        continue
                    if mask.is_in_junction(nx, ny) or _in_merged_box(nx, ny):
                        continue
                    # Ensure relocated point stayed on the RIGHT-HAND side of the incoming carriageway
                    if (nx - ap["cx"]) * rx + (ny - ap["cy"]) * ry < hw * 0.5:
                        continue
                    px, py = nx, ny
                    break
                if px is not None:
                    break
            if px is None or py is None:
                continue

            # Deduplicate poles within 5.0 m and cap cantilevers to 1 per incoming approach (no cluster within 10 m)
            if any(math.hypot(px - ox, py - oy) < 5.0 for ox, oy, *_ in placed_poles):
                continue

            gz = _ground_z(px, py)
            # Head faces oncoming traffic (-tx, -ty)
            face_heading = math.degrees(math.atan2(-ty, -tx)) % 360.0
            head_yaw = _front_yaw(face_heading)

            # Keep un-mirrored cantilever booms strictly on RIGHT-HAND CURBS so arm never swings over opposing traffic
            wide_arterial = (lanes >= 3 or hw >= 4.5 or ap["cls"] in ("trunk", "primary")) and (not is_old_town)
            if wide_arterial and any(math.hypot(px - ox, py - oy) < CANTILEVER_DEDUP_M for ox, oy, *_ in placed_poles):
                wide_arterial = False
            use_backplate = (not is_old_town) and (wide_arterial or ap["cls"] in ("secondary", "tertiary"))
            # Single-aspect phase: N/S approaches green-lit, E/W approaches red-lit (never all 3 lit at once)
            ns_phase = abs(ty) >= abs(tx)
            pole_grp = (POLE_CANTILEVER if ns_phase else POLE_CANTILEVER_R) if wide_arterial else POLE_STRAIGHT

            pole_yaw = head_yaw
            pole_h = 9.36 if wide_arterial else STRAIGHT_POLE_H

            rows.append([pole_grp, round(px, 2), round(py, 2), round(gz, 2), round(pole_yaw, 1), 1.0, pole_h, 0.0])
            if wide_arterial:
                # Attach solid white rounded ekranas flush 4 cm behind the stock boom's exact overhead head (-5.44 m along arm, z=5.87 m)
                oh_x = px - rx * CANTILEVER_HEAD_ARM_X + tx * 0.04
                oh_y = py - ry * CANTILEVER_HEAD_ARM_X + ty * 0.04
                tl = ap["turn_lanes"].lower()
                has_turn = ("left" in tl or "right" in tl) or (lanes >= 4)
                bp_grp = HEAD_ARROW if has_turn else HEAD_BACKPLATE
                rows.append([bp_grp, round(oh_x, 2), round(oh_y, 2), round(gz + CANTILEVER_HEAD_Z, 2), round(head_yaw, 1), 1.0, 1.16, 0.0])
            elif use_backplate:
                rows.append([HEAD_BACKPLATE, round(px + tx * 0.04, 2), round(py + ty * 0.04, 2), round(gz + CURB_HEAD_Z, 2), round(head_yaw, 1), 1.0, 1.16, 0.0])
            else:
                rows.append([HEAD_BARE, round(px, 2), round(py, 2), round(gz, 2), round(head_yaw, 1), 1.0, 2.94, 0.0])

            # Automatically emit perpendicular 2-aspect pedestrian head (head_ped) at every signalized crosswalk
            ped_heading = math.degrees(math.atan2(-rx, -ry)) % 360.0
            rows.append([HEAD_PED, round(px, 2), round(py, 2), round(gz + PED_HEAD_Z, 2), round(_front_yaw(ped_heading), 1), 1.0, 0.65, 0.0])
            # Opposite-side pedestrian head on slender 3.2 m pole ONLY if on a verified outer sidewalk curb
            # (never on bare asphalt, inside conflict boxes, or on a narrow grass median between divided carriageways).
            opp_x = px - rx * (hw * 2.0 + 1.4)
            opp_y = py - ry * (hw * 2.0 + 1.4)
            if not _in_merged_box(opp_x, opp_y) and not mask.contains(opp_x, opp_y, margin_m=0.60):
                # Reject if stepping 3.0 m further along (-rx, -ry) hits an opposing carriageway (divided median gap)
                far_x, far_y = opp_x - rx * 3.0, opp_y - ry * 3.0
                if not mask.contains(far_x, far_y, margin_m=0.0):
                    ogz = _ground_z(opp_x, opp_y)
                    opp_yaw = _front_yaw(math.degrees(math.atan2(rx, ry)) % 360.0)
                    rows.append([POLE_STRAIGHT, round(opp_x, 2), round(opp_y, 2), round(ogz, 2), round(opp_yaw, 1), 1.0, STRAIGHT_POLE_H, 0.0])
                    rows.append([HEAD_PED, round(opp_x, 2), round(opp_y, 2), round(ogz + PED_HEAD_Z, 2), round(opp_yaw, 1), 1.0, 0.65, 0.0])

            placed_poles.append((px, py, gz, head_yaw, tx, ty))

    # 2. Signalized pedestrian crossings (crossing=traffic_signals)
    for xnode in xing_nodes:
        xx, xy = float(xnode["x"]), float(xnode["y"])
        # Mount on nearest signal pole within 6 m if present, else standalone curb pole (mid-block)
        near_pole = None
        for ox, oy, oz, hy, tx, ty in placed_poles:
            if math.hypot(xx - ox, xy - oy) <= 6.0:
                near_pole = (ox, oy, oz, hy, tx, ty)
                break
        if near_pole is not None:
            ox, oy, oz, _hy, tx, ty = near_pole
            # Perpendicular to traffic, facing across the crosswalk
            ped_heading = math.degrees(math.atan2(-tx, ty)) % 360.0
            rows.append([HEAD_PED, round(ox, 2), round(oy, 2), round(oz + PED_HEAD_Z, 2), round(_front_yaw(ped_heading), 1), 1.0, 0.65, 0.0])
        else:
            status, nx, ny = mask.relocate_to_curb(xx, xy, margin_m=0.40, target_offset_m=0.55, max_shift_m=3.5)
            if status == "dropped" or nx is None or ny is None or mask.is_in_junction(nx, ny):
                continue
            gz = _ground_z(nx, ny)
            ped_yaw = _front_yaw(math.degrees(math.atan2(xy - ny, xx - nx)) % 360.0)
            rows.append([POLE_STRAIGHT, round(nx, 2), round(ny, 2), round(gz, 2), round(ped_yaw, 1), 1.0, 3.0, 0.0])
            rows.append([HEAD_PED, round(nx, 2), round(ny, 2), round(gz + PED_HEAD_Z, 2), round(ped_yaw, 1), 1.0, 0.65, 0.0])
            placed_poles.append((nx, ny, gz, ped_yaw, 1.0, 0.0))

    return rows


def merge_sign_poles(props: list) -> int:
    """Mount KET priority/crosswalk/lane signs within 2.0 m directly onto traffic light poles
    and delete the redundant standalone sign post (kills double poles)."""
    if not props:
        return 0
    tl_poles = [
        (float(r[1]), float(r[2]), float(r[3]), str(r[0]) in (POLE_CANTILEVER, POLE_CANTILEVER_R))
        for r in props if r and str(r[0]) in POLE_GROUPS
    ]
    if not tl_poles:
        return 0

    merged = 0
    out = []
    for r in props:
        if not r:
            continue
        grp = str(r[0])
        x, y = float(r[1]), float(r[2])
        # Delete redundant standalone sign post within 2.0 m of a traffic light pole
        if grp.startswith("lts_post_"):
            if any(math.hypot(x - px, y - py) <= SIGN_MERGE_RADIUS_M for px, py, _, _ in tl_poles):
                merged += 1
                continue
        # Snap eligible KET sign plates within 2.0 m directly onto the traffic light pole shaft
        # using pole-specific CDAE-derived Z (4.47 m on cantilevers, 3.12 m on 3.20 m straight poles)
        elif grp.startswith(MERGE_SIGN_PREFIXES):
            for px, py, pz, is_cant in tl_poles:
                if math.hypot(x - px, y - py) <= SIGN_MERGE_RADIUS_M:
                    nr = list(r)
                    nr[1] = round(px, 2)
                    nr[2] = round(py, 2)
                    nr[3] = round(pz + (SIGN_MERGE_Z if is_cant else STRAIGHT_SIGN_MERGE_Z), 2)
                    r = nr
                    break
        out.append(r)
    props[:] = out
    return merged


def tile(frame, tx, ty, props, elev, near_roads, country, island_polys=None) -> int:
    """Tile entry point called from vilniussigns.streetscape()."""
    if country != "LT" or not _on() or not near_roads:
        return 0
    import carriagewaymask as cm
    import roads as roadsmod
    import vilniusprops

    box = roadsmod.tile_bbox(tx, ty)
    la_c, lo_c, _ = frame.enu_to_geodetic(
        np.array([box[0], box[2], box[0], box[2]], np.float64),
        np.array([box[1], box[1], box[3], box[3]], np.float64),
        np.zeros(4),
    )
    if np.max(la_c) < LT_BOX[0] or np.min(la_c) > LT_BOX[2] or np.max(lo_c) < LT_BOX[1] or np.min(lo_c) > LT_BOX[3]:
        return 0

    suppress_legacy_signals(props)
    data = vilniusprops.load()
    if not len(data["lat"]):
        return 0
    pad = 0.0004
    m = ((data["lat"] >= np.min(la_c) - pad) & (data["lat"] <= np.max(la_c) + pad) &
         (data["lon"] >= np.min(lo_c) - pad * 1.7) & (data["lon"] <= np.max(lo_c) + pad * 1.7))
    idx = np.flatnonzero(m)
    if not len(idx):
        return 0
    e, n, _ = frame.geodetic_to_enu(data["lat"][idx], data["lon"][idx], np.zeros(len(idx)))
    sig_nodes, xing_nodes = [], []
    for k, x, y in zip(idx.tolist(), np.asarray(e).tolist(), np.asarray(n).tolist()):
        q = data["pts"][k]
        if not (box[0] <= x < box[2] and box[1] <= y < box[3]):
            continue
        if q["k"] == "traffic_signals":
            sig_nodes.append({"x": x, "y": y, "t": q.get("t") or {}})
        elif q["k"] == "crossing" and (q.get("t") or {}).get("crossing") == "traffic_signals":
            xing_nodes.append({"x": x, "y": y, "t": q.get("t") or {}})

    if not sig_nodes and not xing_nodes:
        return 0

    mask = cm.CarriagewayMask.from_roads(near_roads, margin_m=0.40)

    def _in_senamiestis(x, y):
        la, lo, _ = frame.enu_to_geodetic(np.array([x]), np.array([y]), np.zeros(1))
        return vilniusprops._in_poly(float(la[0]), float(lo[0]), vilniusprops._POLY["senamiestis"])

    new_rows = place(sig_nodes, xing_nodes, near_roads, mask, _in_senamiestis, island_polys=island_polys,
                     elev_fn=elev, frame=frame)
    props.extend(new_rows)
    return len(new_rows)
