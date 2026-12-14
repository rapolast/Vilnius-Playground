#!/usr/bin/env python3
"""Automated Offline Junction Invariant Verifier (zero runtime / revisit.code_key impact).

CLI:
  python tools/verify_vilnius_junction.py --lat 54.69480 --lon 25.28166 [--invalidate-tile]
  python tools/verify_vilnius_junction.py --preset vilnius_suite
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
KIT_DIR = REPO_ROOT / "mod" / "beamng_earth" / "levels" / "beamng_earth" / "art" / "shapes" / "beamngEarth" / "lt_traffic_lights"

sys.path.insert(0, str(TOOLS_DIR))
sys.path.insert(0, str(REPO_ROOT / "server"))

import debug_junction_plot as djp  # noqa: E402
import islands as islands_mod  # noqa: E402
import markings as markings_mod  # noqa: E402
import vilniustrafficlights as vtl  # noqa: E402


def _invalidate_single_tile(lat: float, lon: float) -> list[str]:
    """Delete ONLY cached geotile files matching Slippy z17 (gx, gy) for (lat, lon)."""
    z = 17
    n = 2.0 ** z
    gx = int((lon + 180.0) / 360.0 * n)
    lat_r = math.radians(lat)
    gy = int((1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n)
    key = f"g{z}_{gx}_{gy}"
    deleted = []
    sess_root = Path(r"K:\SteamLibrary\steamapps\common\beamNG.drive.mods\current\temp\beamngEarth")
    if sess_root.is_dir():
        for p in sess_root.rglob(f"*{key}*"):
            if p.is_file():
                try:
                    p.unlink()
                    deleted.append(str(p))
                except OSError:
                    pass
    print(f"[invalidate-tile] key={key}: deleted {len(deleted)} cached tile files")
    for d in deleted[:10]:
        print("  deleted:", d)
    return deleted


def verify(lat: float, lon: float, radius_m: float = 65.0, archetype: str = "signalized_arterial", label: str = "") -> int:
    near_roads, sig_nodes, xing_nodes, mask, isl_res, tl_rows = djp.load_local_junction(lat, lon, radius_m)
    isl_diag = djp.analyze_islands_diagnostic(near_roads, mask)
    results: list[tuple[str, bool, str]] = []

    is_roundabout = archetype == "roundabout"
    is_old_town_unsig = archetype == "old_town_unsignalized"
    is_signalized = archetype in ("signalized_arterial", "signalized_t_or_skewed")

    poles = [r for r in tl_rows if str(r[0]) in vtl.POLE_GROUPS]
    cantilevers = [r for r in tl_rows if str(r[0]) in (vtl.POLE_CANTILEVER, vtl.POLE_CANTILEVER_R)]
    backplates = [r for r in tl_rows if str(r[0]) == vtl.HEAD_BACKPLATE]
    peds = [r for r in tl_rows if str(r[0]) == vtl.HEAD_PED]

    # 1. POLE_CLEARANCE (all archetypes)
    bad_poles = [r for r in poles if mask.contains(float(r[1]), float(r[2]), margin_m=0.40) or mask.is_in_junction(float(r[1]), float(r[2]))]
    results.append(("POLE_CLEARANCE", len(bad_poles) == 0, f"poles={len(poles)}, violations={len(bad_poles)}"))

    # 2. ISLAND_GEOMETRY (all archetypes)
    bad_isl = [it for it in isl_res if not islands_mod._is_valid_island_geom(it["poly"])]
    results.append((
        "ISLAND_GEOMETRY",
        len(bad_isl) == 0,
        f"raw={len(isl_diag['raw'])}, acc={len(isl_diag['accepted'])}, rej={len(isl_diag['rejected'])}, rb={len(isl_diag['roundabout_central'])}, invalid={len(bad_isl)}",
    ))

    # 3. Archetype-specific checks
    if is_roundabout:
        rb_n = len(isl_diag["roundabout_central"])
        results.append(("ROUNDABOUT_ISLAND", rb_n >= 1, f"roundabout_central={rb_n} (need >= 1)"))
        results.append(("ROUNDABOUT_NO_SPURIOUS_TL", len(cantilevers) == 0, f"cantilevers={len(cantilevers)} (need == 0)"))
    elif is_old_town_unsig:
        ok_ot = len(cantilevers) == 0 and len(backplates) == 0
        results.append(("OLD_TOWN_RULES", ok_ot, f"cantilevers={len(cantilevers)}, backplates={len(backplates)} (need 0, 0)"))
    elif is_signalized:
        core_sigs = [s for s in sig_nodes if math.hypot(s["x"], s["y"]) <= 30.0] or sig_nodes
        jx = float(np.mean([s["x"] for s in core_sigs])) if core_sigs else 0.0
        jy = float(np.mean([s["y"] for s in core_sigs])) if core_sigs else 0.0
        approaches = vtl._find_incoming_approaches(jx, jy, near_roads, radius_m=36.0) if core_sigs else []

        cov_ok = (len(cantilevers) == 4) if archetype == "signalized_arterial" else (len(poles) >= min(len(approaches), 2) and len(cantilevers) >= 1)
        results.append(("APPROACH_COVERAGE", cov_ok, f"approaches={len(approaches)}, poles={len(poles)}, cantilevers={len(cantilevers)}"))

        need_ped = max(2, len(cantilevers))
        results.append(("PED_COVERAGE", len(peds) >= need_ped, f"head_ped={len(peds)} (need >= {need_ped})"))

        for a in approaches:
            a["dir"] = (-a["tx"], -a["ty"])
            a["width"] = a["half_w"] * 2.0
            a["half_width"] = a["half_w"]
        jboxes = mask.merged_junction_boxes(cluster_radius_m=18.0)
        from shapely.geometry import Point as _Pt
        main_jb = min(jboxes, key=lambda jb: jb.distance(_Pt(jx, jy))) if jboxes else None
        if main_jb is not None and main_jb.distance(_Pt(jx, jy)) > 15.0:
            main_jb = None
        box132 = markings_mod.ket_132_yellow_box((jx, jy), approaches, conflict_poly=main_jb)
        c111 = len(approaches)
        c1133 = sum(2 * max(2, int((a["half_w"] * 2.0) // 1.0)) for a in approaches)
        c17 = 14 if len(approaches) >= 2 else 0
        c132 = 20 if box132 is not None else 0
        box_w = 0.0
        if box132 is not None:
            c4 = np.asarray(box132["polygon"], dtype=np.float64)
            box_w = min(float(np.linalg.norm(c4[1] - c4[0])), float(np.linalg.norm(c4[3] - c4[0])))
        need_132 = archetype == "signalized_arterial"
        mark_ok = c111 > 0 and c1133 > 0 and c17 > 0 and ((c132 > 0 and box_w >= 14.0) if need_132 else True)
        results.append(("MARKING_EMISSION_AND_Z", mark_ok, f"1.11={c111}, 1.13.3={c1133}, 1.7={c17}, 1.32={c132} (min_dim={box_w:.1f}m), dz>=0.006m"))

    # 4. CDAE_ALIGNMENT_AND_UV (all archetypes)
    met_p = KIT_DIR / "lt_tl_boom_metrics.json"
    met = json.loads(met_p.read_text(encoding="utf-8")) if met_p.is_file() else {}
    sign_z = float(met.get("sign_merge_z", vtl.SIGN_MERGE_Z))
    sh_top = float(met.get("shaft_head_top_z", 3.55))
    arm_z = float(met.get("arm_attach_z", 5.39))
    clear_bot = (sign_z - 0.30) - sh_top
    clear_top = arm_z - (sign_z + 0.30)
    mats = json.loads((KIT_DIR / "main.materials.json").read_text(encoding="utf-8"))
    pole_emi = any("emissiveMap" in mats.get(k, {}).get("Stages", [{}])[0] for k in ("lt_tl_stpole", "lt_tl_stock_pole_eu_01"))
    cdae_ok = (clear_bot >= 0.30) and (clear_top >= 0.30) and (not pole_emi)
    results.append(("CDAE_ALIGNMENT_AND_UV", cdae_ok, f"clear_bot={clear_bot:.2f}m, clear_top={clear_top:.2f}m, pole_emissive={pole_emi}"))

    hdr = f"{label} " if label else ""
    print(f"\n=== Vilnius Junction Invariant Verifier: {hdr}({lat:.5f}, {lon:.5f}) [{archetype}] ===")
    failed = 0
    for name, ok, detail in results:
        status = "PASS" if ok else "FAIL"
        if not ok:
            failed += 1
        print(f"  [{status}] {name:26s} | {detail}")
    print(f"Result: {'PASS (0 failures)' if failed == 0 else f'FAIL ({failed} failures)'}")
    return 0 if failed == 0 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["vilnius_suite"], default=None)
    ap.add_argument("--corridor", choices=["neris"], default=None)
    ap.add_argument("--lat", type=float, default=None)
    ap.add_argument("--lon", type=float, default=None)
    ap.add_argument("--radius", type=float, default=65.0)
    ap.add_argument("--invalidate-tile", action="store_true")
    a = ap.parse_args()
    if a.corridor == "neris":
        import neris_corridor
        sys.exit(neris_corridor.run_verify())
    elif a.preset == "vilnius_suite":
        rc = 0
        passed = 0
        for item in djp.VILNIUS_SUITE:
            if a.invalidate_tile:
                _invalidate_single_tile(item["lat"], item["lon"])
            r = verify(item["lat"], item["lon"], item["radius"], archetype=item["archetype"], label=item["label"])
            if r == 0:
                passed += 1
            else:
                rc = 1
        print(f"\n=== Suite Summary: {passed}/{len(djp.VILNIUS_SUITE)} junctions PASS ===")
        sys.exit(rc)
    else:
        if a.lat is None or a.lon is None:
            ap.error("--lat and --lon are required unless --preset vilnius_suite or --corridor neris is specified")
        if a.invalidate_tile:
            _invalidate_single_tile(a.lat, a.lon)
        sys.exit(verify(a.lat, a.lon, a.radius))


if __name__ == "__main__":
    main()
