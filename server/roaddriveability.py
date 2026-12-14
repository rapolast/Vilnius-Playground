"""P3-B Road Driveability, Seamless Bridge/Viaduct Transitions & Clearance Solvers.

Provides deterministic, halo-invariant geometry passes for:
  1. Longitudinal spike/pit elimination (uniform resampling + class-proportional
     Savitzky-Golay smoothing + bump-cap a_z <= 3.4 m/s^2, skipping traffic_calming).
  2. Junction & tile-seam C1 continuity (|dZ| <= 0.005 m, |d(dZ/ds)| <= 0.015).
  3. Seamless bridge & viaduct transitions (4.0 m LiDAR abutment exclusion buffer,
     12-25 m Cubic Hermite C1 approach ramps, visual-only -0.06 m tucked overlap
     apron excluded from active Colmesh).
  4. Underpass, tunnel & viaduct clearance (>= 4.5 m headroom + extended C1 portal
     approach ramps keeping a_z <= 3.4 m/s^2 + portal terrain-carve bounds).
"""
from __future__ import annotations

import math
import os
from typing import Sequence

import numpy as np
from scipy.signal import savgol_filter

P3B_DRIVEABILITY_ON = os.environ.get("BNE_P3B_DRIVEABILITY", "on").lower() not in ("0", "off", "false")

TILE_HALO_M = 30.0
DEFAULT_STEP_M = 2.0
STEEP_STEP_M = 1.5
MAX_STEP_M = 0.005
MAX_SLOPE_KINK = 0.015
MAX_AZ_MS2 = 3.4  # ~0.35 g
ABUTMENT_BUFFER_M = 4.0
BRIDGE_RAMP_MIN_M = 12.0
BRIDGE_RAMP_MAX_M = 25.0
TUCK_DROP_M = -0.06
TUCK_OVERLAP_M = 0.60
MIN_CLEARANCE_M = 4.5

DESIGN_SPEED_MS = {
    "motorway": 110.0 / 3.6,
    "motorway_link": 80.0 / 3.6,
    "trunk": 110.0 / 3.6,
    "trunk_link": 80.0 / 3.6,
    "primary": 80.0 / 3.6,
    "primary_link": 60.0 / 3.6,
    "secondary": 80.0 / 3.6,
    "secondary_link": 60.0 / 3.6,
    "tertiary": 50.0 / 3.6,
    "tertiary_link": 50.0 / 3.6,
    "residential": 50.0 / 3.6,
    "unclassified": 50.0 / 3.6,
    "living_street": 30.0 / 3.6,
    "service": 30.0 / 3.6,
    "busway": 60.0 / 3.6,
}

SAVGOL_WINDOW_PTS = {
    "motorway": 35,
    "motorway_link": 25,
    "trunk": 31,
    "trunk_link": 25,
    "primary": 23,
    "primary_link": 19,
    "secondary": 21,
    "secondary_link": 17,
    "tertiary": 15,
    "tertiary_link": 13,
    "residential": 13,
    "unclassified": 13,
    "living_street": 9,
    "service": 9,
    "busway": 19,
}


def design_speed_ms(cls: str) -> float:
    return DESIGN_SPEED_MS.get(str(cls or "").lower(), 50.0 / 3.6)


def resample_uniform(
    xy: np.ndarray,
    z: np.ndarray,
    step_m: float = DEFAULT_STEP_M,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample a 3D polyline (xy, z) to uniform arc-length spacing `step_m`.

    Always preserves exact start and end coordinates/heights.
    """
    xy = np.asarray(xy, dtype=np.float64)[:, :2]
    z = np.asarray(z, dtype=np.float64)
    if len(xy) < 2:
        return xy.copy(), z.copy(), np.zeros(len(xy), dtype=np.float64)
    ds = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    s0 = np.r_[0.0, np.cumsum(ds)]
    total = float(s0[-1])
    if total <= 1e-6:
        return xy[:1].copy(), z[:1].copy(), np.zeros(1, dtype=np.float64)
    n = max(2, int(math.ceil(total / max(float(step_m), 0.25))) + 1)
    s = np.linspace(0.0, total, n)
    x_new = np.interp(s, s0, xy[:, 0])
    y_new = np.interp(s, s0, xy[:, 1])
    z_new = np.interp(s, s0, z)
    return np.column_stack([x_new, y_new]), z_new, s


def compute_driveability_metrics(
    xy: np.ndarray,
    z: np.ndarray,
    cls: str = "residential",
    traffic_calming_s: Sequence[float] = (),
    calming_pad_m: float = 4.0,
) -> dict:
    """Compute max kinematic vertical acceleration a_z = v^2 * kappa and max slope kink."""
    xy = np.asarray(xy, dtype=np.float64)[:, :2]
    z = np.asarray(z, dtype=np.float64)
    if len(xy) < 3:
        return {"max_az": 0.0, "max_dslope": 0.0, "max_az_idx": 0, "max_dslope_idx": 0}
    ds = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    s = np.r_[0.0, np.cumsum(ds)]
    valid = (ds[:-1] > 0.20) & (ds[1:] > 0.20)
    if not valid.any():
        return {"max_az": 0.0, "max_dslope": 0.0, "max_az_idx": 0, "max_dslope_idx": 0}

    slopes = np.diff(z) / np.maximum(ds, 1e-6)
    dslope = np.abs(np.diff(slopes))
    ds_mid = 0.5 * (ds[:-1] + ds[1:])
    kappa = np.where(valid, dslope / np.maximum(ds_mid, 0.5), 0.0)
    v = design_speed_ms(cls)
    az = (v * v) * kappa

    if traffic_calming_s:
        s_mid = s[1:-1]
        mask = np.ones(len(s_mid), dtype=bool)
        for cs in traffic_calming_s:
            mask &= np.abs(s_mid - float(cs)) > calming_pad_m
        az = np.where(mask, az, 0.0)
        dslope = np.where(mask, dslope, 0.0)

    az = np.where(valid, az, 0.0)
    dslope = np.where(valid, dslope, 0.0)
    ia = int(np.argmax(az))
    ik = int(np.argmax(dslope))
    return {
        "max_az": float(az[ia]),
        "max_dslope": float(dslope[ik]),
        "max_az_idx": ia + 1,
        "max_dslope_idx": ik + 1,
    }


def smooth_road_profile(
    xy: np.ndarray,
    z: np.ndarray,
    cls: str = "residential",
    step_m: float = DEFAULT_STEP_M,
    traffic_calming_s: Sequence[float] = (),
    pin_ends: bool = True,
    max_az_ms2: float = MAX_AZ_MS2,
    max_dslope: float = MAX_SLOPE_KINK,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uniformly resample + Savitzky-Golay smooth + iterative curvature/kink cap.

    Resamples to uniform `step_m` (automatically tightened to `STEEP_STEP_M` if raw
    slopes exceed 6%) BEFORE Savitzky-Golay so filter weights are strictly metric.
    """
    xy_in = np.asarray(xy, dtype=np.float64)[:, :2]
    z_in = np.asarray(z, dtype=np.float64)
    if len(xy_in) < 3:
        return xy_in.copy(), z_in.copy(), np.zeros(len(xy_in), dtype=np.float64)

    ds_raw = np.hypot(np.diff(xy_in[:, 0]), np.diff(xy_in[:, 1]))
    raw_slopes = np.abs(np.diff(z_in) / np.maximum(ds_raw, 0.5))
    use_step = STEEP_STEP_M if (len(raw_slopes) and float(np.max(raw_slopes)) > 0.06) else step_m

    xy_u, z_u, s_u = resample_uniform(xy_in, z_in, step_m=use_step)
    n = len(z_u)
    if n < 3:
        return xy_u, z_u, s_u

    z0_start, z0_end = float(z_u[0]), float(z_u[-1])

    # 1. Class-proportional Savitzky-Golay filter on uniform grid
    win = SAVGOL_WINDOW_PTS.get(str(cls or "").lower(), 13)
    win = min(win, n if n % 2 == 1 else n - 1)
    if win >= 5:
        polyorder = min(3, win - 2)
        z_s = savgol_filter(z_u, window_length=win, polyorder=polyorder, mode="interp")
    else:
        z_s = z_u.copy()

    if pin_ends:
        z_s[0] = z0_start
        z_s[-1] = z0_end

    # Preserve intentional traffic_calming bumps
    calming_mask = np.zeros(n, dtype=bool)
    for cs in traffic_calming_s:
        calming_mask |= np.abs(s_u - float(cs)) <= 3.0
    if calming_mask.any():
        z_s[calming_mask] = z_u[calming_mask]

    # 2. Iterative curvature/kink cap: enforce a_z <= max_az_ms2 and |d(dZ/ds)| <= max_dslope
    #    using actual local segment chord lengths (handles sharp 2D bends accurately).
    v = design_speed_ms(cls)
    ds_seg = np.maximum(np.hypot(np.diff(xy_u[:, 0]), np.diff(xy_u[:, 1])), 0.25)
    ds_mid = 0.5 * (ds_seg[:-1] + ds_seg[1:])
    dk_limit = np.minimum(max_az_ms2 * np.maximum(ds_mid, 0.5) / max(v * v, 1.0), max_dslope)

    for _ in range(1200):
        slopes = np.diff(z_s) / ds_seg
        dk = np.abs(np.diff(slopes))
        if calming_mask.any():
            dk = np.where(calming_mask[1:-1], 0.0, dk)
        if float(np.max(dk / np.maximum(dk_limit, 1e-6))) <= 0.96:
            break
        excess = dk > dk_limit * 0.90
        w_l = ds_seg[1:] / (ds_seg[:-1] + ds_seg[1:])
        avg = w_l * z_s[:-2] + (1.0 - w_l) * z_s[2:]
        z_s[1:-1] = np.where(excess & (~calming_mask[1:-1]), 0.35 * z_s[1:-1] + 0.65 * avg, z_s[1:-1])
        if pin_ends:
            z_s[0] = z0_start
            z_s[-1] = z0_end

    return xy_u, z_s, s_u


def enforce_junction_continuity(
    plans: list[dict],
    radius_m: float = 0.75,
    blend_m: float = 18.0,
) -> list[dict]:
    """Eliminate vertical steps at coincident road endpoints using C1 cosine-blended ramps.

    Each plan dict has keys: 'xy' (Nx2), 'z' (N,), 'cls' (str), 'fid' (str).
    Modifies and returns copies of plans with |dZ| <= 0.005 m at all coincident nodes.
    """
    out = [{"xy": np.asarray(p["xy"], float).copy(), "z": np.asarray(p["z"], float).copy(),
            "cls": p.get("cls", "residential"), "fid": p.get("fid", "")} for p in plans]
    # Cluster endpoints within radius_m
    grid: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for i, p in enumerate(out):
        if len(p["xy"]) < 2:
            continue
        for end in (0, -1):
            x, y = float(p["xy"][end, 0]), float(p["xy"][end, 1])
            grid.setdefault((int(math.floor(x / 2.0)), int(math.floor(y / 2.0))), []).append((i, end))

    visited: set[tuple[int, int]] = set()
    for (gx, gy), items in grid.items():
        for i, end in items:
            if (i, end) in visited:
                continue
            p0 = out[i]["xy"][end]
            z0 = float(out[i]["z"][end])
            cluster = [(i, end)]
            visited.add((i, end))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for j, e2 in grid.get((gx + dx, gy + dy), ()):
                        if (j, e2) in visited:
                            continue
                        p2 = out[j]["xy"][e2]
                        z2 = float(out[j]["z"][e2])
                        if math.hypot(p0[0] - p2[0], p0[1] - p2[1]) <= radius_m and abs(z0 - z2) < 2.5:
                            cluster.append((j, e2))
                            visited.add((j, e2))
            if len(cluster) < 2:
                continue
            z_target = float(np.mean([out[idx]["z"][e] for idx, e in cluster]))
            for idx, e in cluster:
                dz = z_target - float(out[idx]["z"][e])
                if abs(dz) <= 1e-6:
                    continue
                xy = out[idx]["xy"]
                ds = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
                s = np.r_[0.0, np.cumsum(ds)]
                dist_from_end = s if e == 0 else (s[-1] - s)
                L = min(blend_m, max(float(s[-1]) * 0.5, 1.0))
                t = np.clip(dist_from_end / L, 0.0, 1.0)
                # C1 cosine blend: 1 at end (t=0), 0 at t=1, zero slope at both ends
                w = 0.5 * (1.0 + np.cos(math.pi * t))
                out[idx]["z"] += dz * w
    return out


def cubic_hermite_ramp(
    s: np.ndarray,
    s0: float,
    s1: float,
    z0: float,
    m0: float,
    z1: float,
    m1: float,
) -> np.ndarray:
    """Evaluate C1 Cubic Hermite spline on s in [s0, s1] matching (z0, m0) and (z1, m1)."""
    L = max(float(s1 - s0), 1e-6)
    t = np.clip((s - s0) / L, 0.0, 1.0)
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    return h00 * z0 + h10 * (L * m0) + h01 * z1 + h11 * (L * m1)


def blend_bridge_approaches(
    s: np.ndarray,
    z_terrain: np.ndarray,
    bridge_s0: float,
    bridge_s1: float,
    deck_z0: float,
    deck_z1: float,
    abutment_buffer_m: float = ABUTMENT_BUFFER_M,
    ramp_min_m: float = BRIDGE_RAMP_MIN_M,
    ramp_max_m: float = BRIDGE_RAMP_MAX_M,
) -> np.ndarray:
    """Exclude raw LiDAR inside bridge + abutment_buffer_m and apply C1 Hermite ramps.

    - Inside [bridge_s0, bridge_s1]: linear deck profile between deck_z0 and deck_z1.
    - Approach [bridge_s0 - L0, bridge_s0] and [bridge_s1, bridge_s1 + L1]:
      C1 Cubic Hermite matching terrain (Z, dZ/ds) outside abutment_buffer_m and
      exact deck (Z, deck_slope) at the bridge ends.
    """
    s = np.asarray(s, dtype=np.float64)
    z_out = np.asarray(z_terrain, dtype=np.float64).copy()
    span = max(float(bridge_s1 - bridge_s0), 1e-6)
    deck_slope = (float(deck_z1) - float(deck_z0)) / span

    # Deck interior
    on_deck = (s >= bridge_s0) & (s <= bridge_s1)
    if on_deck.any():
        z_out[on_deck] = deck_z0 + deck_slope * (s[on_deck] - bridge_s0)

    # Compute local terrain slope outside the abutment buffer
    ds = np.maximum(np.gradient(s), 1e-6)
    dz_ds = np.gradient(z_terrain) / ds

    # Left approach (ending at bridge_s0)
    s_ref0 = max(float(s[0]), bridge_s0 - abutment_buffer_m)
    z_ref0 = float(np.interp(s_ref0, s, z_terrain))
    L0 = float(np.clip(ramp_min_m + 2.5 * abs(deck_z0 - z_ref0), ramp_min_m, ramp_max_m))
    s_start0 = max(float(s[0]), bridge_s0 - L0)
    if bridge_s0 - s_start0 > 1.0:
        z_a0 = float(np.interp(s_start0, s, z_terrain))
        m_a0 = float(np.interp(s_start0, s, dz_ds))
        mask0 = (s >= s_start0) & (s < bridge_s0)
        if mask0.any():
            z_out[mask0] = cubic_hermite_ramp(s[mask0], s_start0, bridge_s0, z_a0, m_a0, deck_z0, deck_slope)

    # Right approach (starting at bridge_s1)
    s_ref1 = min(float(s[-1]), bridge_s1 + abutment_buffer_m)
    z_ref1 = float(np.interp(s_ref1, s, z_terrain))
    L1 = float(np.clip(ramp_min_m + 2.5 * abs(deck_z1 - z_ref1), ramp_min_m, ramp_max_m))
    s_end1 = min(float(s[-1]), bridge_s1 + L1)
    if s_end1 - bridge_s1 > 1.0:
        z_a1 = float(np.interp(s_end1, s, z_terrain))
        m_a1 = float(np.interp(s_end1, s, dz_ds))
        mask1 = (s > bridge_s1) & (s <= s_end1)
        if mask1.any():
            z_out[mask1] = cubic_hermite_ramp(s[mask1], bridge_s1, s_end1, deck_z1, deck_slope, z_a1, m_a1)

    return z_out


def build_tucked_deck_apron(
    end_xy: np.ndarray,
    tangent_xy: np.ndarray,
    deck_z: float,
    half_width: float,
    overlap_m: float = TUCK_OVERLAP_M,
    tuck_m: float = TUCK_DROP_M,
) -> dict:
    """Build a non-active bridge deck overlap apron tucked -0.06 m below the active Colmesh.

    Tagged `visual_only=True, colmesh=False` so no hidden vertical lip can ever snag tires.
    """
    t = np.asarray(tangent_xy, dtype=np.float64)[:2]
    t = t / max(float(np.hypot(t[0], t[1])), 1e-9)
    n = np.array([-t[1], t[0]], dtype=np.float64)
    p0 = np.asarray(end_xy, dtype=np.float64)[:2]
    p1 = p0 + t * max(float(overlap_m), 0.50)
    z_top = float(deck_z) + min(float(tuck_m), -0.06)
    verts = np.array([
        [p0[0] - n[0] * half_width, p0[1] - n[1] * half_width, float(deck_z) - 0.002],
        [p0[0] + n[0] * half_width, p0[1] + n[1] * half_width, float(deck_z) - 0.002],
        [p1[0] + n[0] * half_width, p1[1] + n[1] * half_width, z_top],
        [p1[0] - n[0] * half_width, p1[1] - n[1] * half_width, z_top],
    ], dtype=np.float64)
    return {
        "verts": verts,
        "overlap_m": float(max(overlap_m, 0.50)),
        "tuck_m": float(min(tuck_m, -0.06)),
        "visual_only": True,
        "colmesh": False,
    }


def enforce_vertical_clearance(
    s: np.ndarray,
    z_lower: np.ndarray,
    overhead_s0: float,
    overhead_s1: float,
    overhead_soffit_z: float,
    min_clearance_m: float = MIN_CLEARANCE_M,
    cls: str = "primary",
) -> tuple[np.ndarray, dict]:
    """Ensure lower road has >= min_clearance_m (4.5 m) under an overpass/tunnel ceiling.

    Automatically extends C1 Hermite portal approach ramps so vertical acceleration
    stays strictly <= 3.4 m/s^2 (0.35 g) at design speed.
    """
    s = np.asarray(s, dtype=np.float64)
    z_out = np.asarray(z_lower, dtype=np.float64).copy()
    max_allowed_z = float(overhead_soffit_z) - float(min_clearance_m)
    under = (s >= overhead_s0) & (s <= overhead_s1)
    if not under.any():
        return z_out, {"lowered_m": 0.0, "min_clearance_m": float("inf"), "ramp_m": 0.0}

    cur_max = float(np.max(z_out[under]))
    drop = max(0.0, cur_max - max_allowed_z)
    if drop <= 1e-6:
        actual_clear = float(overhead_soffit_z - cur_max)
        return z_out, {"lowered_m": 0.0, "min_clearance_m": actual_clear, "ramp_m": 0.0}

    # Required C1 Hermite ramp length to keep a_z = 6 * drop * v^2 / L^2 <= 2.8 m/s^2 (< 3.4 m/s^2)
    v = design_speed_ms(cls)
    L_ramp = max(20.0, math.sqrt(6.0 * drop * v * v / 2.8))

    z_out[under] = np.minimum(z_out[under], max_allowed_z)
    ds = np.maximum(np.gradient(s), 1e-6)
    dz_ds = np.gradient(z_lower) / ds

    # Left portal ramp
    s_l0 = max(float(s[0]), overhead_s0 - L_ramp)
    if overhead_s0 - s_l0 > 1.0:
        z_a = float(np.interp(s_l0, s, z_lower))
        m_a = float(np.interp(s_l0, s, dz_ds))
        m_mask = (s >= s_l0) & (s < overhead_s0)
        if m_mask.any():
            z_out[m_mask] = cubic_hermite_ramp(s[m_mask], s_l0, overhead_s0, z_a, m_a, max_allowed_z, 0.0)

    # Right portal ramp
    s_r1 = min(float(s[-1]), overhead_s1 + L_ramp)
    if s_r1 - overhead_s1 > 1.0:
        z_b = float(np.interp(s_r1, s, z_lower))
        m_b = float(np.interp(s_r1, s, dz_ds))
        m_mask = (s > overhead_s1) & (s <= s_r1)
        if m_mask.any():
            z_out[m_mask] = cubic_hermite_ramp(s[m_mask], overhead_s1, s_r1, max_allowed_z, 0.0, z_b, m_b)

    actual_clear = float(overhead_soffit_z - np.max(z_out[under]))
    return z_out, {"lowered_m": drop, "min_clearance_m": actual_clear, "ramp_m": L_ramp}


def apply_to_cell_plans(plans, specs) -> int:
    """Apply P3-B junction continuity + longitudinal smoothing to grading.py cell plans.

    Runs BEFORE calming.apply() and BEFORE cell box trim so:
      - intentional OSM traffic_calming bumps are preserved untouched, and
      - roads crossing tile seams retain their full halo.
    Updates each Plan's z array in-place (preserving exact len(p.z) and p.xy shape).
    Returns the number of plans processed.
    """
    if not P3B_DRIVEABILITY_ON or not plans:
        return 0
    limit = min(len(plans), len(specs))
    indices: list[int] = []
    work: list[dict] = []
    for i in range(limit):
        fid, p = plans[i]
        spec = specs[i]
        if spec is None or ":tun" in str(fid):
            continue
        xy = np.asarray(p.xy, dtype=np.float64)
        z = np.asarray(p.z, dtype=np.float64)
        if xy.ndim != 2 or len(xy) < 3 or len(z) != len(xy):
            continue
        cls = str(getattr(spec, "cls", getattr(spec, "kind", "residential")) or "residential")
        indices.append(i)
        work.append({"xy": xy[:, :2], "z": z, "cls": cls, "fid": str(fid)})

    if not work:
        return 0

    aligned = enforce_junction_continuity(work, radius_m=0.75, blend_m=18.0)
    for idx, item in zip(indices, aligned):
        _fid, p = plans[idx]
        xy_orig = item["xy"]
        _, z_s, s_s = smooth_road_profile(xy_orig, item["z"], cls=item["cls"], pin_ends=True)
        ds_orig = np.hypot(np.diff(xy_orig[:, 0]), np.diff(xy_orig[:, 1]))
        s_orig = np.r_[0.0, np.cumsum(ds_orig)]
        z_interp = np.interp(s_orig, s_s, z_s)
        if isinstance(p.z, np.ndarray) and p.z.flags.writeable:
            p.z[:] = z_interp.astype(p.z.dtype, copy=False)
        else:
            p.z = z_interp
    return len(indices)
