#!/usr/bin/env python3
"""Clip baked Vilnius LoD2 building geometry out of a road tunnel's tube (Gelezinio Vilko g. by default).

Why: vilnius_passages.py cuts only 0.4 m (H_INNER) over a long tunnel's middle stretch, assuming the tube's vault lies
at the ground. Under Gelezinio Vilko g. the server's tube stands ~5-7 m over the floor and buildings over it are
seated on the ground at 89-95 m, so their walls (and skirts) hung down through the vault: grey slabs and X-shaped
triangles inside both bores (chunks -3_0 and -3_1). The older clip_gv_tunnel_portals.py used a hand-typed corridor
that missed the real south portal (~110 m further south) and a fixed 96 m floor, and the 2026-12-13 rebake replaced
its output anyway.

What: reads the server's own tunnel meshes for the corridor (cache\\revisit roadsg packs, "tunnel" shapes) to get the
tube's real vault height every metre, cuts every chunk triangle inside each bore corridor (vilnius_passages polylines,
pieces of PIECE_M) below that vault + MARGIN (exact plane split: what is outside stays), writes the chunk as .cdae and
points the manifest at it. Originals: copy them yourself first (AGENTS.md); the source .dae goes to
_archive_vilnius_lod2_dae like compile_vilnius_lod2_cdae.py does.

    python scripts\\vilnius_tunnel_bore_clip.py --check            (report intruding triangles, change nothing)
    python scripts\\vilnius_tunnel_bore_clip.py                    (clip + write)
"""
import argparse, glob, json, math, os, re, shutil, sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(SCRIPT_DIR)
for p in (SCRIPT_DIR, os.path.join(REPO, "server")):
    if p not in sys.path:
        sys.path.insert(0, p)
import vilnius_paths as vpaths          # noqa: E402
import vilnius_passages as vpass        # noqa: E402
import vilnius_classifier as vc         # noqa: E402

LOD2 = vpaths.LOD2_OUT
ARCHIVE = os.path.join(os.path.dirname(REPO), "_archive_vilnius_lod2_dae")
NAME = "Gele\u017einio Vilko g."
BBOX = (54.6880, 25.2600, 54.6935, 25.2660)       # (s, w, n, e) of the tunnel's road tiles
CHUNKS = ("vilnius_chunk_-3_0", "vilnius_chunk_-3_1")
HALF = 11.5         # m each side of a bore line: tube half width 7.7 + wall + portal face (measured: tube verts reach ~11 m)
PIECE_M = 6.0       # m per box along a bore
MARGIN = 0.4        # m over the vault
R_E = 6378137.0
PASSAGES = None


def to_local(lat, lon):
    lat = np.asarray(lat, np.float64); lon = np.asarray(lon, np.float64)
    return (np.radians(lon - vc.ORIGIN_LON) * R_E * math.cos(math.radians(vc.ORIGIN_LAT)),
            np.radians(lat - vc.ORIGIN_LAT) * R_E)


def tube_grid(cache):
    """(lo, hi, x0, y0): per 1 m cell the lowest / highest vertex of the server's tunnel meshes in BBOX."""
    import cdae, geotiles, revisit, revisitpack
    st = revisitpack.store_for(cache)
    keys = set()
    for f in glob.glob(os.path.join(cache, "revisit", "where", "*.tsv")):
        for line in open(f, encoding="utf-8"):
            p = line.rstrip("\n").split("\t")
            if len(p) >= 6 and p[2] == "roadsg":
                la, lo = float(p[4]), float(p[5])
                if BBOX[0] - 0.002 < la < BBOX[2] + 0.002 and BBOX[1] - 0.003 < lo < BBOX[3] + 0.003:
                    keys.add(p[3])
    X, Y, Z = [], [], []
    for k in sorted(keys):
        try:
            blobs, _m = revisit._decode(st.get("roadsg", k))
        except Exception:
            continue
        jn = [b for b in blobs if b.endswith(".json")][0]
        j = json.loads(blobs[jn])
        m = re.match(r"rg_g(\d+)_(\d+)_(\d+)", jn)
        tf = geotiles.geobox(int(m.group(2)), int(m.group(3))).frame
        for name, v in j.items():
            if not (isinstance(v, dict) and "shape" in v and name.startswith("tunnel")):
                continue
            d = cdae.decode(blobs[os.path.basename(v["shape"])])
            pos = v.get("pos") or [0, 0, 0]
            for mm in d["meshes"]:
                if mm.get("type") != 0:
                    continue
                P = np.asarray(cdae.mesh_arrays(mm)["verts"], np.float64)
                la, lo, h = tf.enu_to_geodetic(P[:, 0] + pos[0], P[:, 1] + pos[1], P[:, 2] + pos[2])
                x, y = to_local(la, lo)
                X.append(x); Y.append(y); Z.append(np.asarray(h, np.float64))
    if not X:
        raise SystemExit("no tunnel meshes in the road cache for the corridor: drive through it once with the server up")
    X, Y, Z = np.concatenate(X), np.concatenate(Y), np.concatenate(Z)
    x0, y0 = X.min() - 2, Y.min() - 2
    nx, ny = int(X.max() - x0) + 3, int(Y.max() - y0) + 3
    lo = np.full((ny, nx), np.inf); hi = np.full((ny, nx), -np.inf)
    ix, iy = (X - x0).astype(int), (Y - y0).astype(int)
    np.minimum.at(lo, (iy, ix), Z); np.maximum.at(hi, (iy, ix), Z)
    print(f"tube: {len(keys)} road tiles, {len(Z)} tunnel vertices, floor {Z.min():.1f}..vault {Z.max():.1f} m")
    return lo, hi, x0, y0


def boxes(grid):
    lo, hi, x0, y0 = grid
    ny, nx = hi.shape
    out = []
    for ps in vpass.load(PASSAGES):
        if ps.get("name") != NAME:
            continue
        pts = np.array([to_local(la, lo_) for lo_, la in ps["pts"]], np.float64)
        seg = np.hypot(*(pts[1:] - pts[:-1]).T)
        s = np.concatenate([[0], np.cumsum(seg)])
        n = max(1, int(math.ceil(s[-1] / PIECE_M)))
        ss = np.linspace(0, s[-1], n + 1)
        q = np.stack([np.interp(ss, s, pts[:, 0]), np.interp(ss, s, pts[:, 1])], 1)
        for i in range(n):
            a, b = q[i], q[i + 1]
            # vault: highest tube vertex within the piece's footprint
            xs = np.arange(int(min(a[0], b[0]) - HALF - x0), int(max(a[0], b[0]) + HALF - x0) + 1)
            ys = np.arange(int(min(a[1], b[1]) - HALF - y0), int(max(a[1], b[1]) + HALF - y0) + 1)
            xs, ys = xs[(xs >= 0) & (xs < nx)], ys[(ys >= 0) & (ys < ny)]
            if not len(xs) or not len(ys):
                continue
            win = hi[np.ix_(ys, xs)]
            if not np.isfinite(win).any():
                continue
            zc = float(win[np.isfinite(win)].max()) + MARGIN
            out.append((a[0], a[1], b[0], b[1], HALF, zc, HALF * 0.5, HALF * 0.5))
    print(f"boxes: {len(out)} pieces along {NAME}")
    return out


def load_chunk(stem):
    import compile_vilnius_lod2_cdae as C
    dae = os.path.join(LOD2, stem + ".dae")
    src = dae if os.path.exists(dae) else os.path.join(ARCHIVE, stem + ".dae")
    P, N, UV, Cc, T, TM, names = C.parse_dae(src)
    return src, P, N, UV, Cc, T, TM, names


def intruding(P, T, grid, pad=0.3):
    lo, hi, x0, y0 = grid
    ny, nx = hi.shape
    from numpy.lib.stride_tricks import sliding_window_view as sw
    k = int(os.environ.get("KDIL","2"))
    lo2 = sw(np.pad(lo, k, constant_values=np.inf), (2 * k + 1,) * 2).min((-1, -2))
    hi2 = sw(np.pad(hi, k, constant_values=-np.inf), (2 * k + 1,) * 2).max((-1, -2))
    tri = P[T].astype(np.float64)
    w = [(a / 6, b / 6, 1 - a / 6 - b / 6) for a in range(7) for b in range(7 - a)]
    S = np.stack([tri[:, 0] * a + tri[:, 1] * b + tri[:, 2] * c for a, b, c in w], 1)
    gx, gy = np.floor(S[..., 0] - x0).astype(int), np.floor(S[..., 1] - y0).astype(int)
    ok = (gx >= 0) & (gx < nx) & (gy >= 0) & (gy < ny)
    fl, vt = lo2[np.clip(gy, 0, ny - 1), np.clip(gx, 0, nx - 1)], hi2[np.clip(gy, 0, ny - 1), np.clip(gx, 0, nx - 1)]
    return (ok & np.isfinite(fl) & (S[..., 2] > fl + pad) & (S[..., 2] < vt - pad)).any(1)


def clip(P, N, UV, Cc, T, TM, bx):
    cols = [P.astype(np.float64), N.astype(np.float64), UV.astype(np.float64)]
    if Cc is not None:
        cols.append(Cc.astype(np.float64))
    V = np.hstack(cols)
    # per-triangle material: carry it by duplicating vertices per triangle so it survives the split
    Vt = V[T].reshape(-1, V.shape[1])
    Vt = np.hstack([Vt, np.repeat(TM, 3)[:, None].astype(np.float64)])
    Tt = np.arange(len(Vt)).reshape(-1, 3)
    V2, T2, n_cut = vpass.cut(Vt, Tt, bx, 0.0, lining=False)
    tri_m = np.rint(V2[T2[:, 0], -1]).astype(np.int32)
    o = 0
    P2 = V2[:, 0:3]; o = 3
    N2 = V2[:, o:o + 3]; o += 3
    nl = np.linalg.norm(N2, axis=1, keepdims=True); N2 = np.where(nl > 1e-8, N2 / np.maximum(nl, 1e-8), N2)
    UV2 = V2[:, o:o + 2]; o += 2
    C2 = np.clip(np.rint(V2[:, o:o + Cc.shape[1]]), 0, 255).astype(Cc.dtype) if Cc is not None else None
    used = np.unique(T2)
    remap = -np.ones(len(V2), np.int64); remap[used] = np.arange(len(used))
    return (P2[used].astype(np.float32), N2[used].astype(np.float32), UV2[used].astype(np.float32),
            None if C2 is None else C2[used], remap[T2].astype(np.int32), tri_m, n_cut)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--lod2", default=None, help="vilnius_lod2 folder (default: vilnius_paths.LOD2_OUT)")
    ap.add_argument("--passages", default=None, help="vilnius_passages.json (default: vilnius_passages.path())")
    args = ap.parse_args()
    global LOD2, PASSAGES
    if args.lod2:
        LOD2 = args.lod2
    if args.passages:
        PASSAGES = args.passages
    elif not vpass.load():
        alt = os.path.join(os.path.dirname(REPO), "data", "lithuania", "passages", "vilnius_passages.json")
        if os.path.exists(alt):
            PASSAGES = alt
    cache = vpaths.CACHE
    for c in (vpaths.CACHE, os.path.join(os.path.dirname(vpaths.ROOT), "cache"), os.path.join(os.path.dirname(REPO), "cache")):
        if glob.glob(os.path.join(c, "revisit", "where", "*.tsv")):
            cache = c
            break
    grid = tube_grid(cache)
    bx = boxes(grid)
    import cdae
    mp = os.path.join(LOD2, "chunks_manifest.json")
    man = json.load(open(mp, encoding="utf-8"))
    for stem in CHUNKS:
        src, P, N, UV, Cc, T, TM, names = load_chunk(stem)
        bad = intruding(P, T, grid)
        print(f"{stem}: {len(T)} tris, {int(bad.sum())} inside the tube (from {os.path.basename(src)})")
        if args.check:
            continue
        P2, N2, UV2, C2, T2, TM2, n_cut = clip(P, N, UV, Cc, T, TM, bx)
        bad2 = intruding(P2, T2, grid)
        print(f"  clipped: {len(T2)} tris, {int(bad2.sum())} still inside the tube")
        raw = cdae.encode(P2, T2, normals=N2, uvs=UV2, material=names, tri_materials=TM2, colors=C2,
                          close=False, split_drawn=(len(P2) > cdae.VERTS_MAX))
        out = os.path.join(LOD2, stem + ".cdae")
        with open(out + ".tmp", "wb") as f:
            f.write(raw)
        os.replace(out + ".tmp", out)
        if src.startswith(LOD2):            # a live .dae: archive it, as compile_vilnius_lod2_cdae does
            os.makedirs(ARCHIVE, exist_ok=True)
            shutil.copy2(src, os.path.join(ARCHIVE, stem + ".dae"))
            os.replace(src, src + ".pre_bore_clip")
        for e in man.get("chunks", []):
            if e.get("file") == stem + ".dae":
                e["file"] = stem + ".cdae"
        print(f"  wrote {out}")
    if not args.check:
        with open(mp + ".tmp", "w", encoding="utf-8") as f:
            json.dump(man, f, indent=2)
        os.replace(mp + ".tmp", mp)


if __name__ == "__main__":
    main()
