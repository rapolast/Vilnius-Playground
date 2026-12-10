"""Vilnius generated-look trim (the user, 2026-12-10: Old Town buildings' "fake old" details - window surrounds, sills,
pediments, string courses, rusticated ground floors, cornices - and the Soviet blocks' repeating patterns - panel
joints, stairwell columns with slit windows, balcony stacks - on the buildings the look rules give the generator).

A building drawn by buildings.build with spec.vstyle set ("oldtown" / "panel") has plain walls with laid-over windows
(spec.wall: earthfast.building_walls places them, HOUSE_BAY_M apart, WIN_W x WIN_H at WIN_SILL over each floor); draw()
puts the trim around those same windows (the kernel's layout, repeated here) as thin boxes, in plain stucco / concrete
tinted from the facade's own colour. Near tiles only (lite: none). Generic: no place, coordinate or id in it."""
import numpy as np

import dnp

STYLES = ("oldtown", "panel")

# Old Town
FRAME_W = 0.13              # m: a window surround's width
FRAME_D = 0.06              # m it stands proud of the wall
SILL_D, SILL_H, SILL_OVER = 0.14, 0.08, 0.16
HOOD_D, HOOD_H, HOOD_OVER = 0.15, 0.12, 0.22    # the moulding over each window
PED_RISE = 0.45             # m: a pediment's rise over the piano nobile's windows
COURSE_D, COURSE_H = 0.10, 0.18                 # a string course at each floor line
RUST_STEP, RUST_H, RUST_D = 0.45, 0.05, 0.025   # the ground floor's horizontal grooves (raised bands between them)
QUOIN_W, QUOIN_D = 0.45, 0.05
CORNICE_D, CORNICE_H = 0.38, 0.28
TRIM_TONE = (0.96, 0.95, 0.91)     # white-ish mouldings
RUST_TONE = 0.90                   # the rustication bands: the wall's colour a little darker

# Soviet panel blocks
PANEL_W = 3.0               # m between vertical panel joints
JOINT_W, JOINT_D = 0.05, 0.015
JOINT_TONE = 0.72
STAIR_W, STAIR_D = 2.6, 0.22     # the stairwell column on the entrance wall
STAIR_SECTION_M = 18.0           # m of wall per entrance section
SLIT_W, SLIT_H, SLIT_N = 0.11, 1.5, 6
SLIT_TONE = 0.35
BALC_W, BALC_D, BALC_SLAB, BALC_RAIL = 3.0, 1.0, 0.16, 1.0
BALC_TONE = 1.06


def _pick(bld, spec, key, options):
    """One of options for this building, hashed from its seed (the same every time it is drawn)."""
    return options[int(bld._hash01(spec.seed, "vtrim_" + key) * len(options)) % len(options)]


def _tok(mi, rgb, f=1.0):
    return mi, tuple(int(max(0, min(255, round(255.0 * float(c) * f)))) for c in rgb) + (255,)


def _wall_rgb(spec, mat_idx):
    _mi, c = mat_idx[spec.facade]
    return tuple(v / 255.0 for v in c[:3])


def _edges(ring):
    r = np.asarray(ring, np.float64)[:, :2]
    for i in range(len(r)):
        a, b = r[i], r[(i + 1) % len(r)]
        dx, dy = float(b[0] - a[0]), float(b[1] - a[1])
        l = float(dnp.hypot(dx, dy))
        if l < 0.05:
            continue
        d = (dx / l, dy / l)
        yield i, a, b, l, d, (d[1], -d[0])          # (outward: earthfast.building_walls' win_out side)


def _slab(bld, m, a, d, o, s0, s1, depth, z0, z1, mat, off=0.0):
    """A box against the wall from s0 to s1 along it (m from a), depth out of it, z0..z1."""
    if s1 - s0 < 0.02 or z1 - z0 < 0.005:
        return
    sc = 0.5 * (s0 + s1)
    c = (a[0] + d[0] * sc + o[0] * (off + depth / 2.0), a[1] + d[1] * sc + o[1] * (off + depth / 2.0))
    bld._box(m, c, d, 0.5 * (s1 - s0), depth / 2.0, float(z0), float(z1), mat)


def windows(bld, spec, ring, z_top):
    """[(edge, a, d, o, s, zf, floor)] of the laid-over windows earthfast.building_walls draws (spec.wall) under
    z_top: the kernel's layout (HOUSE_BAY_M bays, the ground floor's middle bay of an odd count left for the door)."""
    out = []
    floors, fh = int(spec.floors or 1), float(spec.floor_h or 3.0)
    base = z_top - floors * fh
    for i, a, _b, l, d, o in _edges(ring):
        nb = int(l // bld.HOUSE_BAY_M)
        if nb < 1 or l < 2.0:
            continue
        for f in range(floors):
            zf = base + f * fh + bld.WIN_SILL
            if zf + bld.WIN_H > z_top - 0.2:
                continue
            for k in range(nb):
                if f == 0 and nb % 2 == 1 and k == nb // 2:
                    continue
                out.append((i, a, d, o, l * (k + 0.5) / nb, zf, f))
    return out


def draw(m, spec, ring, z0, z_top, z_eave, mat_idx, lite=False):
    style = getattr(spec, "vstyle", None)
    if lite or style not in STYLES:
        return
    import buildings as bld
    stucco = bld.MATERIALS.index(bld.STUCCO)
    rgb = _wall_rgb(spec, mat_idx)
    if style == "oldtown":
        _oldtown(bld, m, spec, ring, z0, z_top, z_eave, stucco, rgb)
    else:
        _panel(bld, m, spec, ring, z0, z_top, z_eave, mat_idx, stucco, rgb)


def _oldtown(bld, m, spec, ring, z0, z_top, z_eave, stucco, rgb):
    # variations (hashed per building): trim colour, which mouldings, how much of the ground floor is rusticated
    tone = _pick(bld, spec, "tone", ("white", "white", "cream", "darker", "lighter"))
    trim = {"white": _tok(stucco, TRIM_TONE), "cream": _tok(stucco, (0.93, 0.88, 0.76)),
            "darker": _tok(stucco, rgb, 0.80), "lighter": _tok(stucco, rgb, 1.18)}[tone]
    rust = _tok(stucco, rgb, RUST_TONE)
    hoods = _pick(bld, spec, "hoods", ("all", "all", "upper", "none"))
    peds = _pick(bld, spec, "peds", (True, True, False))
    rusticated = _pick(bld, spec, "rust", (True, True, False))
    courses = _pick(bld, spec, "courses", ("all", "all", "first"))
    quoins = _pick(bld, spec, "quoins", (True, False))
    floors, fh = int(spec.floors or 1), float(spec.floor_h or 3.0)
    base = z_top - floors * fh
    hw = bld.WIN_W / 2.0
    for i, a, d, o, s, zf, f in windows(bld, spec, ring, z_top):
        zt = zf + bld.WIN_H
        _slab(bld, m, a, d, o, s - hw - FRAME_W, s - hw, FRAME_D, zf, zt, trim)          # jambs
        _slab(bld, m, a, d, o, s + hw, s + hw + FRAME_W, FRAME_D, zf, zt, trim)
        _slab(bld, m, a, d, o, s - hw - FRAME_W, s + hw + FRAME_W, FRAME_D, zt, zt + FRAME_W, trim)    # head
        _slab(bld, m, a, d, o, s - hw - SILL_OVER, s + hw + SILL_OVER, SILL_D, zf - SILL_H, zf, trim)  # sill
        if f >= 1 and (hoods == "all" or (hoods == "upper" and f >= 2)):
            zh = zt + FRAME_W
            _slab(bld, m, a, d, o, s - hw - HOOD_OVER, s + hw + HOOD_OVER, HOOD_D, zh, zh + HOOD_H, trim)
            if peds and f == 1 and floors >= 3:      # (the piano nobile: a pediment over each window)
                _pediment(m, a, d, o, s, hw + HOOD_OVER, zh + HOOD_H, PED_RISE, HOOD_D, trim)
    for i, a, _b, l, d, o in _edges(ring):
        for f in range(1, floors):          # string courses at the floor lines (the first one deeper)
            if courses == "first" and f > 1:
                break
            z = base + f * fh
            dd = COURSE_D * (1.6 if f == 1 else 1.0)
            _slab(bld, m, a, d, o, 0.0, l, dd, z - COURSE_H / 2.0, z + COURSE_H / 2.0, trim)
        zg = base + fh - COURSE_H / 2.0 if floors > 1 else z_top
        z = max(z0, base - 0.3) + RUST_STEP
        while rusticated and z + RUST_STEP <= zg:          # the rusticated ground floor: raised bands between grooves
            _slab(bld, m, a, d, o, 0.0, l, RUST_D, z - RUST_STEP + RUST_H, z, rust)
            z += RUST_STEP
        if quoins:                          # corner pilasters
            _slab(bld, m, a, d, o, 0.0, min(QUOIN_W, l / 3.0), QUOIN_D, base, z_top, trim)
            _slab(bld, m, a, d, o, max(l - QUOIN_W, 2.0 * l / 3.0), l, QUOIN_D, base, z_top, trim)
        if spec.roof != "flat":             # (flat roofs have buildings._cornice)
            _slab(bld, m, a, d, o, -CORNICE_D, l + CORNICE_D, CORNICE_D, z_eave - CORNICE_H, z_eave, trim)


def _pediment(m, a, d, o, s, half, z, rise, depth, mat):
    """A triangular pediment (front face and the two sloped tops) centred at s along the wall, its base at z."""
    def at(t, zz, off):
        return (float(a[0] + d[0] * t + o[0] * off), float(a[1] + d[1] * t + o[1] * off), float(zz))
    p, q, r = at(s - half, z, depth), at(s + half, z, depth), at(s, z + rise, depth)
    m.tri(p, q, r, (0.0, 0.0), (1.0, 0.0), (0.5, 0.5), mat)
    pb, qb, rb = at(s - half, z, 0.0), at(s + half, z, 0.0), at(s, z + rise, 0.0)
    m.quad(p, r, rb, pb, (0, 0), (1, 0), (1, 1), (0, 1), mat)
    m.quad(r, q, qb, rb, (0, 0), (1, 0), (1, 1), (0, 1), mat)


def _panel(bld, m, spec, ring, z0, z_top, z_eave, mat_idx, stucco, rgb):
    joint = _tok(stucco, rgb, JOINT_TONE)
    stair = _tok(stucco, rgb, _pick(bld, spec, "stair", (1.0, 0.88, 1.12)))
    panel_w = _pick(bld, spec, "panel", (2.4, 3.0, 3.0, 3.6))
    balc_step = _pick(bld, spec, "balc", (2, 2, 1, 3, 0))      # (every other bay, every bay, every third, none)
    slits = _pick(bld, spec, "slits", (SLIT_N, SLIT_N, 4, 0))   # (0: a plain column with a window strip)
    slit = _tok(stucco, (1.0, 1.0, 1.0), SLIT_TONE)
    balc = _tok(stucco, rgb, BALC_TONE)
    floors, fh = int(spec.floors or 1), float(spec.floor_h or 2.8)
    base = z_top - floors * fh
    edges = list(_edges(ring))
    if not edges:
        return
    for i, a, _b, l, d, o in edges:         # panel joints: floor lines and every PANEL_W
        for f in range(1, floors):
            z = base + f * fh
            _slab(bld, m, a, d, o, 0.0, l, JOINT_D, z - JOINT_W / 2.0, z + JOINT_W / 2.0, joint)
        n = max(1, int(round(l / panel_w)))
        for k in range(1, n):
            t = l * k / n
            _slab(bld, m, a, d, o, t - JOINT_W / 2.0, t + JOINT_W / 2.0, JOINT_D, base, z_top, joint)
    long_e = sorted(edges, key=lambda e: -e[3])
    if long_e[0][3] < 10.0 or floors < 3:
        return
    front = long_e[0]
    if spec.front is not None:
        front = next((e for e in edges if e[0] == int(spec.front)), front)
    # the entrance wall: a stairwell column per section, slit windows up it, a canopy over its door
    i, a, _b, l, d, o = front
    ns = max(1, int(round(l / STAIR_SECTION_M)))
    for k in range(ns):
        s = l * (k + 0.5) / ns
        _slab(bld, m, a, d, o, s - STAIR_W / 2.0, s + STAIR_W / 2.0, STAIR_D, z0, z_eave + 0.9, stair)
        for f in range(1, floors):
            zf = base + f * fh + 0.5
            if not slits:
                _slab(bld, m, a, d, o, s - 0.5, s + 0.5, 0.012, zf, zf + SLIT_H, slit, off=STAIR_D)
            for j in range(slits):
                t = s - STAIR_W / 2.0 + STAIR_W * (j + 0.5) / slits
                _slab(bld, m, a, d, o, t - SLIT_W / 2.0, t + SLIT_W / 2.0, 0.012, zf, zf + SLIT_H, slit,
                      off=STAIR_D)
        _slab(bld, m, a, d, o, s - STAIR_W / 2.0 - 0.3, s + STAIR_W / 2.0 + 0.3, 1.3, base + 2.5, base + 2.7, joint)
    # the wall opposite (the next longest one facing away): balcony stacks on every other bay, floors 2 and up
    back = next((e for e in long_e[1:] if e[5][0] * front[5][0] + e[5][1] * front[5][1] < -0.5), None)
    if back is None or not balc_step:
        return
    i, a, _b, l, d, o = back
    nb = int(l // bld.HOUSE_BAY_M)
    for k in range(0, nb, balc_step):
        s = l * (k + 0.5) / max(nb, 1)
        for f in range(1, floors):
            z = base + f * fh
            _slab(bld, m, a, d, o, s - BALC_W / 2.0, s + BALC_W / 2.0, BALC_D, z - BALC_SLAB, z, joint)
            _slab(bld, m, a, d, o, s - BALC_W / 2.0, s + BALC_W / 2.0, 0.06, z, z + BALC_RAIL, balc,
                  off=BALC_D - 0.06)
