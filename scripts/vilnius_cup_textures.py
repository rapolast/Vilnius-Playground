"""BeamNG's own textures on the CUP shapes (2026-12-22): real tileable maps with normals and roughness, UVs in metres.

The builders (vilnius_landmark_cup.py, vilnius_cup_garage.py) only name a surface ("cup_cream", "cup_concrete" ...).
apply() runs on the finished drawn mesh: it splits a surface where the real one differs (floors from walls, terraces
from pavements, wide shop glazing from single windows) and lays the UVs along the building, walls by height. The maps
come with the game (content/assets/materials/tileable.zip and trim.zip): nothing is copied into the mod.
"""
import math
import numpy as np

A = "/assets/materials/"
# texture: (folder + stem, colour suffix, normal suffix, has roughness / ao / metal map, mean colour 0..255)
SRC = {
    "slabs":    ("tileable/concrete/slabs_brutalist/t_slabs_brutalist", "rao", (240, 233, 219)),
    "precast":  ("tileable/concrete/concrete_precast1/t_concrete_precast1", "rao", (208, 208, 208)),
    "insitu":   ("tileable/concrete/concrete_insitu/concrete_insitu", "old", (202, 202, 201)),
    "polish":   ("tileable/concrete/m_concrete_floor_polish/t_concrete_smooth_large", "rao", (212, 209, 206)),
    "plain":    ("tileable/concrete/concrete_plain/t_concrete_plain", "rao", (194, 193, 191)),
    "painted":  ("tileable/concrete/concrete_painted/t_concrete_painted", "r", (239, 239, 239)),
    "strip":    ("tileable/glass/modernstripwindow/t_window_strips_01", "rm", (87, 94, 98)),
    "shop":     ("trim/metal/m_facade_corporate/t_windows_corporate", "rm", (83, 83, 81)),
    "roof":     ("tileable/roofing/asphalt_roof/t_asphalt_roof", "rao", (110, 110, 110)),
    "asphalt":  ("tileable/road/m_asphalt/t_asphalt", "", (130, 130, 129)),
    "paver":    ("tileable/tile/italy_sidewalk_tiles_2/italy_sidewalk_tiles_2", "old", (172, 172, 172)),
    "fabric":   ("tileable/fabric/tarpaulin/tarpaulin", "old", (233, 233, 233)),
    "grass":    ("tileable/soil/grass_garden/grass_garden", "flat", (121, 132, 84)),
    "paint":    ("tileable/metal/metal_paint/t_metal_paint", "r", (225, 218, 216)),
    "zinc":     ("tileable/metal/cladding_zinc/t_metal_cladded_zinc", "raom", (163, 163, 163)),
    "stucco":   ("tileable/plaster/stucco1_white/t_stucco1_white", "rao", (242, 241, 242)),
}
# surface: (texture, metres per repeat across, up, colour wanted, roughness when there is no map, metal)
LOOK = {
    "cup_cream":        ("slabs", 2.4, 1.2, (0.82, 0.80, 0.735), None, 0.0),        # cladding slabs of 1.2 x 0.6 m
    "cup_cream_seam":   ("slabs", 2.4, 1.2, (0.58, 0.565, 0.52), None, 0.0),
    "cup_sign_band":    ("slabs", 2.4, 1.2, (0.82, 0.80, 0.735), None, 0.0),
    "cup_burgundy":     ("precast", 2.4, 1.2, (0.50, 0.17, 0.17), None, 0.0),
    "cup_glass_dark":   ("strip", None, None, (0.32, 0.36, 0.39), None, None),
    "cup_glass_green":  ("strip", None, None, (0.17, 0.35, 0.30), None, None),
    "cup_glass_shop":   ("shop", None, None, (0.33, 0.33, 0.32), None, None),
    "cup_frame":        ("paint", 1.5, 1.5, (0.20, 0.21, 0.22), None, 0.4),
    "cup_red":          ("paint", 2.0, 2.0, (0.70, 0.09, 0.09), None, 0.0),
    "cup_white":        ("paint", 2.0, 2.0, (0.90, 0.90, 0.88), None, 0.0),
    "cup_vault":        ("fabric", 5.0, 5.0, (0.92, 0.92, 0.91), 0.75, 0.0),
    "cup_tar":          ("roof", 4.0, 4.0, (0.34, 0.41, 0.35), None, 0.0),         # the green roofing felt
    "cup_gravel":       ("asphalt", 1.6, 1.6, (0.50, 0.49, 0.47), 0.95, 0.0),
    "cup_hvac":         ("zinc", 1.0, 1.0, (0.64, 0.65, 0.66), None, None),
    "cup_louver":       ("zinc", 0.5, 0.5, (0.20, 0.21, 0.21), None, 0.3),
    "cup_slat":         ("paint", 1.5, 1.5, (0.42, 0.43, 0.42), None, 0.4),
    "cup_concrete":     ("plain", 8.0, 2.0, (0.66, 0.65, 0.63), None, 0.0),
    "cup_concrete_old": ("insitu", 5.0, 5.0, (0.55, 0.54, 0.52), 0.9, 0.0),
    "cup_floor":        ("polish", 5.0, 5.0, (0.56, 0.55, 0.54), None, 0.0),
    "cup_asphalt":      ("asphalt", 2.5, 2.5, (0.42, 0.42, 0.42), 0.92, 0.0),
    "cup_line_white":   ("painted", 1.5, 3.0, (0.88, 0.88, 0.85), None, 0.0),
    "cup_line_yellow":  ("painted", 1.5, 3.0, (0.86, 0.68, 0.12), None, 0.0),
    "cup_yellow":       ("painted", 1.5, 3.0, (0.86, 0.69, 0.12), None, 0.0),
    "cup_blue":         ("paint", 2.0, 2.0, (0.09, 0.25, 0.62), None, 0.0),
    "cup_grass":        ("grass", 3.0, 3.0, (0.42, 0.48, 0.28), 0.95, 0.0),
    "cup_paving":       ("paver", 2.0, 2.0, (0.58, 0.57, 0.55), 0.88, 0.0),
    "cup_terrace":      ("paver", 1.2, 1.2, (0.47, 0.29, 0.24), 0.85, 0.0),        # the red-brown terrace paving
    "cup_galv":         ("paint", 1.0, 1.0, (0.60, 0.61, 0.62), None, 0.6),
    "cup_interior":     ("stucco", 2.0, 4.0, (0.52, 0.47, 0.40), None, 0.0),
}
NEW = {"cup_floor": ((0.56, 0.55, 0.54), 0.6, 0.0), "cup_terrace": ((0.47, 0.29, 0.24), 0.85, 0.0),
       "cup_slat": ((0.42, 0.43, 0.42), 0.5, 0.4)}
ROOT = {"cup_floor": {"groundmodelName": "CONCRETE"}, "cup_vault": {"doubleSided": True}}
PANE_M, STRIP_PANES = 1.25, 6           # one pane of the strip window; the map holds six
SHOP_M = 3.0                            # a shop front lower than this or narrower is glazed with plain panes


def factor(name):
    tex, _u, _v, want, _r, _m = LOOK[name]
    return [round(min(1.0, w / (c / 255.0)), 3) for w, c in zip(want, SRC[tex][2])]


def files():
    """Every game file the materials name (as in the zips: .dds)."""
    out = set()
    for name in LOOK:
        for k, v in stage(name).items():
            if k.endswith("Map"):
                out.add(v[1:])
    return sorted(out)


def stage(name):
    tex, _u, _v, _w, rough, metal = LOOK[name]
    stem, maps, _mean = SRC[tex]
    p = A + stem
    st = {"baseColorFactor": [*factor(name), 1.0], "useAnisotropic": True}
    if maps in ("old", "flat"):
        st["baseColorMap"] = p + "_d.dds"
        if maps == "old":
            st["normalMap"] = p + "_n.dds"
        maps = ""
    else:
        st["baseColorMap"], st["normalMap"] = p + "_b.color.dds", p + "_nm.normal.dds"
    if "r" in maps:
        st["roughnessMap"] = p + "_r.data.dds"
    else:
        st["roughnessFactor"] = 0.85 if rough is None else rough
    if "ao" in maps:
        st["ambientOcclusionMap"] = p + "_ao.data.dds"
    if metal is None and maps.endswith("m"):
        st["metallicMap"] = p + "_m.data.dds"
    else:
        st["metallicFactor"] = metal or 0.0
    return st


def materials(names, old):
    """The material entries of `names`; `old`: material_json's (their root fields are kept)."""
    out = {}
    for n in names:
        m = dict(old[n])
        if n in LOOK:
            for k in ("translucent", "doubleSided"):
                m.pop(k, None)
            m["translucentBlendOp"] = "None"
            m.update(ROOT.get(n, {}))
            m["Stages"] = [stage(n), {}, {}, {}]
        elif n == "cup_mesh":                             # our own perforated sheet (nothing like it in the game)
            m["Stages"] = [dict(old[n]["Stages"][0], baseColorFactor=[0.58, 0.60, 0.61, 1.0], roughnessFactor=0.45,
                                metallicFactor=0.5), {}, {}, {}]
        out[n] = m
    return out


def register():
    import vilnius_landmark_models as vlm
    for k, v in NEW.items():
        if k not in vlm.MATERIALS:
            vlm.MATERIALS[k] = v
            vlm.MAT_NAMES.append(k)


def apply(mesh, F, terrace_z=None):
    """Lays the textures on a drawn mesh, in place. terrace_z: paving above it is terrace."""
    import vilnius_landmark_models as vlm
    register()
    N = vlm.MAT_NAMES
    for i, P in enumerate(mesh.P):
        name = N[int(mesh.M[i][0])]
        if name not in LOOK:
            continue
        T = mesh.T[i] - mesh.T[i].min()
        q = P[:, :2] - F.o
        a, b, z = q @ F.u, q @ F.n, P[:, 2]
        n = np.cross(P[T[0, 1]] - P[T[0, 0]], P[T[0, 2]] - P[T[0, 0]])
        n = n / (np.linalg.norm(n) or 1.0)
        tube = len(P) == 2 * len(np.unique(np.round(P, 6), axis=0)) // 2 and len(T) >= len(P)       # (rings, shared corners)
        flat = abs(n[2]) > 0.7 and not tube
        if flat:
            if name == "cup_concrete" and n[2] > 0:
                name = "cup_floor"
            elif name == "cup_red" and np.ptp(a) * np.ptp(b) > 12:
                name = "cup_tar"
            elif name == "cup_paving" and terrace_z is not None and z.min() > terrace_z:
                name = "cup_terrace"
            s, t = b, a
        else:
            na, nb = n[:2] @ F.u, n[:2] @ F.n
            s, t = a * nb - b * na, z                    # along the wall, left to right seen from outside
        if name == "cup_glass_shop" and (np.ptp(s) < SHOP_M or flat) and not (2.8 < np.ptp(z) < 4.5):
            name = "cup_glass_dark"
        tex, su, sv = LOOK[name][:3]
        if tube:
            uv = mesh.UV[i] / su
        elif tex == "strip":
            L, h = np.ptp(s), np.ptp(t)
            panes = max(1, round(L / PANE_M))
            rows = max(1, round(h / 3.4))
            uv = np.c_[(s - s.min()) / max(L, 1e-6) * panes / STRIP_PANES, (t - t.min()) / max(h, 1e-6) * rows]
        elif tex == "shop":                               # the map's lower half: doors and fixed panes, one storey
            h = max(np.ptp(t), 1e-6)
            uv = np.c_[s / (2.0 * h), 0.5 * (t - t.min()) / h]
        else:
            uv = np.c_[s / su, t / sv]
        mesh.UV[i] = uv
        mesh.M[i] = np.full(len(mesh.M[i]), N.index(name), np.int64)
    return mesh
