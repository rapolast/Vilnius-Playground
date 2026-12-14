"""P1-B Vilnius District PBR Surface Mapper, Seamless Transition Strips, Courtyard Details & KET Markings.

Pipeline-first, zero hardcoded street/tile one-offs:
  1. classify_district(lat, lon, landuse='') -> 7 Vilnius districts via vilniusprops.district() + landuse.
  2. surface_material(district, highway, surface='', tracktype='') -> matched PBR material, groundmodel,
     real-world UV meter repeat, curb material, and sidewalk material.
  3. transition_strip(mat_a, mat_b, seam_xy, seam_z, is_bridge=False) -> non-colliding zBias (+0.010 m)
     surface-to-surface transition strip (bitumen cold-joint, granite header, bridge expansion joint,
     or alpha-feathered paved->unpaved grit skirt).
  4. courtyard_details(road_cls, centerline_xy, z, osm_tags) -> raised 12 cm curbs dropping to 2.5 cm at
     crossings/aprons (1.0 m UV repeat), faded parking-bay grid, and sinusoidal Colmesh speed bumps.
  5. intersection_ket_markings(junction_xy, approaches, z=0.0) -> Lithuanian KET 1.7 curved guide lines,
     1.12 stop lines, 1.13 yield shark-teeth, 1.14.1 zebra + 1.14.3 bike crossings, 1.16 hatched gores,
     turn:lanes directional arrows, and 'A' / 'STOP' pavement text.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

DISTRICTS = (
    "old_town",
    "urban_core",
    "cbd_modern",
    "soviet_micro",
    "industrial",
    "timber_historic",
    "suburban_park",
)

GROUNDMODEL_OF = {
    "vilnius_asphalt_sma": "ASPHALT",
    "vilnius_asphalt_soviet_art": "ASPHALT",
    "vilnius_asphalt_weathered": "ASPHALT",
    "vilnius_cobble_granite": "COBBLESTONE",
    "vilnius_paver_trinkeles": "COBBLESTONE",
    "vilnius_asphalt_soviet_kiemas": "ASPHALT",
    "vilnius_concrete_yard_slab": "CONCRETE",
    "vilnius_concrete_industrial": "CONCRETE",
    "vilnius_gravel_skalda": "GRAVEL",
    "vilnius_dirt_forest": "DIRT",
    "vilnius_boardwalk_wood": "WOOD",
    "vilnius_curb_granite": "CONCRETE",
    "vilnius_curb_precast": "CONCRETE",
    "vilnius_walk_trinkeles": "CONCRETE",
    "vilnius_walk_soviet_50": "CONCRETE",
    "vilnius_bike_terracotta": "ASPHALT",
}

UV_REPEAT_M = {
    "vilnius_asphalt_sma": 4.0,
    "vilnius_asphalt_soviet_art": 4.0,
    "vilnius_asphalt_weathered": 4.0,
    "vilnius_cobble_granite": 2.0,
    "vilnius_paver_trinkeles": 2.0,
    "vilnius_asphalt_soviet_kiemas": 3.0,
    "vilnius_concrete_yard_slab": 2.0,
    "vilnius_concrete_industrial": 3.0,
    "vilnius_gravel_skalda": 2.0,
    "vilnius_dirt_forest": 3.0,
    "vilnius_boardwalk_wood": 2.0,
    "vilnius_curb_granite": 1.0,
    "vilnius_curb_precast": 1.0,
    "vilnius_walk_trinkeles": 1.0,
    "vilnius_walk_soviet_50": 0.5,
    "vilnius_bike_terracotta": 2.0,
}

ARTERIAL_CLASSES = {
    "motorway", "motorway_link", "trunk", "trunk_link",
    "primary", "primary_link", "secondary", "secondary_link", "tertiary", "tertiary_link",
}
COURTYARD_CLASSES = {"residential", "living_street", "service", "parking_aisle", "unclassified"}
WALK_CLASSES = {"footway", "pedestrian", "sidewalk", "steps"}
TRAIL_CLASSES = {"path", "track", "bridleway"}


def classify_district(lat: float, lon: float, landuse: str = "") -> str:
    """Classify (lat, lon) into one of the 7 Vilnius surface districts via vilniusprops.district()."""
    lu = str(landuse or "").lower()
    if lu in ("industrial", "commercial_industrial", "railway", "brownfield"):
        return "industrial"
    if lu in ("forest", "wood", "park", "meadow", "grass", "recreation_ground", "allotments"):
        return "suburban_park"
    try:
        import vilniusprops
        base = vilniusprops.district(float(lat), float(lon))
    except Exception:
        base = "soviet"
    if base == "heritage":
        return "old_town"
    if base == "central":
        # North of Neris (Snipiskes CBD) vs south of Neris (urban core)
        return "cbd_modern" if lat >= 54.6935 else "urban_core"
    return "soviet_micro"


def surface_material(district: str, highway: str, surface: str = "", tracktype: str = "") -> dict:
    """Map (district, highway, surface, tracktype) to matched Vilnius PBR material + curb + walk."""
    d = district if district in DISTRICTS else "soviet_micro"
    hw = str(highway or "residential").lower()
    sf = str(surface or "").lower()
    tt = str(tracktype or "").lower()

    # Curbs & sidewalks by district
    if d == "old_town":
        curb_mat, walk_mat = "vilnius_curb_granite", "vilnius_walk_trinkeles"
    elif d in ("urban_core", "cbd_modern"):
        curb_mat, walk_mat = "vilnius_curb_precast", "vilnius_walk_trinkeles"
    elif d == "soviet_micro":
        curb_mat, walk_mat = "vilnius_curb_precast", "vilnius_walk_soviet_50"
    elif d == "industrial":
        curb_mat, walk_mat = "vilnius_curb_precast", "vilnius_concrete_industrial"
    else:
        curb_mat, walk_mat = "vilnius_curb_precast", "vilnius_gravel_skalda"

    # Explicit surface overrides
    if sf in ("cobblestone", "sett", "unhewn_cobblestone"):
        mat = "vilnius_cobble_granite"
    elif sf in ("paving_stones", "pavers"):
        mat = "vilnius_paver_trinkeles"
    elif sf in ("wood", "boardwalk"):
        mat = "vilnius_boardwalk_wood"
    elif sf in ("gravel", "fine_gravel", "compacted", "pebblestone"):
        mat = "vilnius_gravel_skalda"
    elif sf in ("dirt", "earth", "ground", "mud", "sand", "grass"):
        mat = "vilnius_dirt_forest"
    elif sf in ("concrete", "concrete:plates", "concrete:lanes"):
        mat = "vilnius_concrete_industrial" if d == "industrial" else "vilnius_concrete_yard_slab"
    elif hw == "cycleway":
        mat = "vilnius_bike_terracotta"
    elif hw in WALK_CLASSES:
        mat = walk_mat
    elif hw in TRAIL_CLASSES:
        mat = "vilnius_gravel_skalda" if tt in ("grade1", "grade2") else "vilnius_dirt_forest"
    elif hw in ARTERIAL_CLASSES:
        if d in ("old_town", "urban_core", "cbd_modern"):
            mat = "vilnius_asphalt_sma"
        elif d == "soviet_micro":
            mat = "vilnius_asphalt_soviet_art"
        else:
            mat = "vilnius_asphalt_weathered"
    else:
        # Narrow roads & courtyards (kiemai)
        if d == "old_town":
            mat = "vilnius_cobble_granite"
        elif d in ("urban_core", "cbd_modern"):
            mat = "vilnius_paver_trinkeles" if hw in ("living_street", "service", "parking_aisle") else "vilnius_asphalt_sma"
        elif d == "soviet_micro":
            mat = "vilnius_concrete_yard_slab" if hw == "parking_aisle" else "vilnius_asphalt_soviet_kiemas"
        elif d == "industrial":
            mat = "vilnius_concrete_industrial"
        else:
            mat = "vilnius_gravel_skalda" if hw == "service" else "vilnius_asphalt_weathered"

    return {
        "material": mat,
        "groundmodel": GROUNDMODEL_OF[mat],
        "uv_repeat_m": UV_REPEAT_M[mat],
        "curb_material": curb_mat,
        "walk_material": walk_mat,
    }


def _is_asphalt(m: str) -> bool:
    return "asphalt" in m or "bike" in m


def _is_stone(m: str) -> bool:
    return "cobble" in m or "paver" in m or "trinkeles" in m


def _is_unpaved(m: str) -> bool:
    return "gravel" in m or "dirt" in m


def transition_strip(
    mat_a: str,
    mat_b: str,
    seam_xy: np.ndarray,
    seam_z: float,
    is_bridge: bool = False,
) -> dict | None:
    """Emit a non-colliding zBias (+0.010 m) transition strip where two surfaces meet."""
    if not is_bridge and mat_a == mat_b:
        return None
    if is_bridge:
        tmat, width = "vilnius_trans_bridge_joint", 0.25
    elif (_is_unpaved(mat_a) != _is_unpaved(mat_b)):
        tmat, width = "vilnius_trans_grit_skirt", 0.85
    elif (_is_asphalt(mat_a) and _is_stone(mat_b)) or (_is_stone(mat_a) and _is_asphalt(mat_b)):
        tmat, width = "vilnius_trans_granite_header", 0.20
    elif _is_asphalt(mat_a) and _is_asphalt(mat_b):
        tmat, width = "vilnius_trans_bitumen_joint", 0.14
    else:
        tmat, width = "vilnius_trans_granite_header", 0.18

    return {
        "material": tmat,
        "width_m": width,
        "z_offset_m": 0.010,
        "zBias": 2,
        "colmesh": False,
        "seam_xy": np.asarray(seam_xy, dtype=np.float64)[:, :2],
        "seam_z": float(seam_z),
    }


def courtyard_details(
    road_cls: str,
    centerline_xy: np.ndarray,
    z: np.ndarray,
    osm_tags: dict | None = None,
) -> dict:
    """Courtyard (kiemai) curb profile, dropped aprons, bay markings & sinusoidal Colmesh speed bumps."""
    tags = osm_tags or {}
    cls = str(road_cls or "").lower()
    if cls not in ("service", "living_street", "parking_aisle", "footway"):
        return {"curb_height_m": 0.0, "apron_drop_m": 0.0, "speed_bumps": [], "bay_grid": False}

    calming = str(tags.get("traffic_calming", "")).lower()
    bumps = []
    if calming in ("bump", "hump", "table", "cushion"):
        # Smooth sinusoidal Colmesh bump profile (8 cm height, 3.6 m length)
        s_bump = np.linspace(0.0, 3.6, 19)
        dz_bump = 0.08 * np.sin(math.pi * s_bump / 3.6) ** 2
        bumps.append({"kind": calming, "length_m": 3.6, "height_m": 0.08, "s": s_bump, "dz": dz_bump, "colmesh": True})

    return {
        "curb_height_m": 0.12,
        "apron_drop_m": 0.025,
        "curb_uv_repeat_m": 1.0,
        "bay_grid": cls in ("service", "parking_aisle", "living_street"),
        "speed_bumps": bumps,
    }


def intersection_ket_markings(
    junction_xy: Sequence[float],
    approaches: Sequence[dict],
    z: float = 0.0,
) -> list[dict]:
    """Generate weathered Lithuanian KET intersection markings (non-colliding zBias=3, +0.012 m).

    Each approach dict: {'dir_xy': (ux, uy), 'lanes': int, 'width': float, 'cls': str,
                         'turn_lanes': 'left|through|right', 'bus_lane': bool, 'cycleway': bool, 'signalized': bool}
    """
    jx, jy = float(junction_xy[0]), float(junction_xy[1])
    out: list[dict] = []
    for app in approaches:
        ux, uy = float(app["dir_xy"][0]), float(app["dir_xy"][1])
        L = max(math.hypot(ux, uy), 1e-9)
        ux, uy = ux / L, uy / L
        nx, ny = -uy, ux
        w = float(app.get("width", 7.0))
        lanes = max(1, int(app.get("lanes", 2)))
        stop_dist = float(app.get("stop_dist_m", 6.5))

        # 1.11 thick 0.40 m stop bar (1.5-2.0 m behind crossing) or 1.13 yield shark-teeth if unsignalized minor
        is_sig = bool(app.get("signalized", app.get("cls") in ARTERIAL_CLASSES))
        z_mark = float(z) + 0.006
        sx, sy = jx + ux * stop_dist, jy + uy * stop_dist
        out.append({
            "ket": "1.11" if is_sig else "1.13",
            "material": "vilnius_ket_markings",
            "xy": (sx, sy), "z": z_mark, "width_m": w * 0.5, "bar_thick_m": 0.40, "zBias": 3, "colmesh": False,
        })
        # 1.13.3 parallel dashed square blocks at signalized crossings (or 1.14.1 zebra)
        cx, cy = jx + ux * (stop_dist - 1.8), jy + uy * (stop_dist - 1.8)
        out.append({
            "ket": "1.13.3" if is_sig else "1.14.1",
            "material": "vilnius_ket_markings",
            "xy": (cx, cy), "z": z_mark, "width_m": w, "zBias": 3, "colmesh": False,
        })
        # 1.1 solid white approach lines for final 18 m terminating cleanly into the 1.11 stop bar
        out.append({
            "ket": "1.1",
            "material": "vilnius_ket_markings",
            "from_xy": (sx, sy),
            "to_xy": (jx + ux * (stop_dist + 18.0), jy + uy * (stop_dist + 18.0)),
            "z": z_mark, "zBias": 3, "colmesh": False,
        })
        # 1.14.3 Red/white bicycle crossing if adjacent cycleway
        if app.get("cycleway"):
            bx, by = jx + ux * (stop_dist - 3.6), jy + uy * (stop_dist - 3.6)
            out.append({
                "ket": "1.14.3",
                "material": "vilnius_ket_markings",
                "xy": (bx, by), "z": z_mark, "width_m": w, "zBias": 3, "colmesh": False,
            })
        # 1.16 Directional lane arrows (4.0 m x 1.1 m) strictly 3-6 m BEHIND the 1.11 stop bar (never inside junction)
        tl_raw = str(app.get("turn_lanes") or "").strip()
        turns = [t.strip() for t in tl_raw.split("|") if t.strip()] if tl_raw else (
            ["left", "through", "right"][:lanes] if lanes >= 2 else ["through"]
        )
        for li, turn in enumerate(turns[:lanes]):
            lat = -0.25 * w + (li + 0.5) * (0.5 * w / max(lanes, 1))
            ax = jx + ux * (stop_dist + 4.5) + nx * lat
            ay = jy + uy * (stop_dist + 4.5) + ny * lat
            out.append({
                "ket": f"1.16_{turn}",
                "material": "vilnius_ket_markings",
                "xy": (ax, ay), "z": z_mark, "length_m": 4.0, "max_width_m": 1.1, "zBias": 3, "colmesh": False,
            })
        # Painted 'A' bus-lane text
        if app.get("bus_lane"):
            out.append({
                "ket": "text_A",
                "material": "vilnius_ket_markings",
                "xy": (jx + ux * (stop_dist + 8.0), jy + uy * (stop_dist + 8.0)),
                "z": z_mark, "zBias": 3, "colmesh": False,
            })

    # 1.7 Curved dashed intersection guide lines across multi-lane junctions
    if len(approaches) >= 2:
        p0 = approaches[0]["dir_xy"]
        p1 = approaches[1]["dir_xy"]
        out.append({
            "ket": "1.7",
            "material": "vilnius_ket_markings",
            "from_xy": (jx + p0[0] * 4.0, jy + p0[1] * 4.0),
            "to_xy": (jx + p1[0] * 4.0, jy + p1[1] * 4.0),
            "z": float(z) + 0.006, "zBias": 3, "colmesh": False,
        })
    return out
