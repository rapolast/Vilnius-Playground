#!/usr/bin/env python3
"""Vilnius road smoothness check: what you actually drive on, measured offline from the server's cache.

What it reads (nothing is changed, the game and server can stay closed or running):
- the graded terrain blocks the server kept (cache\\blocks: the ground every on-ground road is driven on, after the road
  grading), placed in the anchor frame by matching them against the 1 m LiDAR DEM (data\\lithuania\\terrarium);
- the bridge decks of the road tiles the server kept (cache\\revisit packs, kind "roadsg": the *_deck.cdae meshes);
- the Overture road centre lines cached for the map (cache\\mapdata\\v2\\overture-pmt2\\<release>\\roads.10\\14);
- the LiDAR DEM itself, as "the real street" to compare with.

What it flags, along every car road's centre line sampled each metre (only where the cache has ground):
  bump      vertical acceleration at the road's speed over a 6 m chord (crest / dip / hump) > 2.5 m/s^2
  step      a ledge: the 1 m height change departs from the 10 m grade by > 8 cm
  steep     the 10 m grade over the class limit AND more than 3 %-points steeper than the real street (LiDAR)
  off_real  the ground road stands > 1.5 m above / below the real street (LiDAR), not under a bridge
  deck_end  the step between a bridge deck's road surface and the ground road meeting it > 15 cm
  poke      ground standing > 15 cm above a deck's road surface inside the deck's footprint (terrain through the deck)
Flagged samples within 25 m of each other (same kind) are one spot; spots are ranked by severity (value / threshold).

Output (in <install>\\logs\\road_check\\ unless --out): report.html (ranked table, Google Maps links, close-up hill shades
of the worst spots), spots.csv, and a summary on the console. Intermediate results are cached there too (placement.json,
decks\\*.npz), so a second run takes a fraction of the time.

    python scripts\\vilnius_road_check.py                 (everything in the cache)
    python scripts\\vilnius_road_check.py --near 54.6664,25.2511 --radius 600
    python scripts\\vilnius_road_check.py --stage blocks   (only stage 1; then decks, then roads: for short time slots)

Needs the server's Python modules and their native earthfast library (the venv the server runs with).
"""
import argparse
import base64
import csv
import glob
import io
import json
import math
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    import vilnius_paths as vp
    ROOT, REPO = vp.ROOT, vp.REPO
except Exception:           # (a copy outside the repo)
    REPO = os.path.dirname(HERE)
    ROOT = os.environ.get("BNE_VILNIUS_ROOT") or os.path.dirname(REPO)
SERVER = os.path.join(REPO, "server")
sys.path.insert(0, SERVER)

R_EARTH = 6371000.0
CHUNK = 128
ANCHOR = (54.67, 25.25)     # the Vilnius anchor the server snaps to (dev panel: "anchor #1 (54.67000, 25.25000)")

# design speed (km/h) by class when the map has no max speed; links: their own
SPEED = {"motorway": 130, "trunk": 90, "primary": 70, "secondary": 60, "tertiary": 50, "unclassified": 50,
         "residential": 40, "living_street": 20}
LINK_SPEED = {"motorway": 70, "trunk": 60, "primary": 50}
# steepest sensible grade by class (a real Vilnius street can be steeper: steep is only flagged when the game is
# also STEEP_OVER_REAL steeper than the LiDAR street)
GRADE_MAX = {"motorway": 0.05, "trunk": 0.07, "primary": 0.09, "secondary": 0.11, "tertiary": 0.12}
GRADE_DEFAULT = 0.14
CAR_CLASSES = set(SPEED)
# footways, paths, cycleways, pedestrian streets: a non-car category (painted on the ground, server/vilniuscity.walk_paint),
# counted per class but never bump / grade / deck checked as car roads (their grades and steps are not a car's)
NON_CAR_CLASSES = ("footway", "path", "cycleway", "pedestrian", "bridleway", "steps")
NON_CAR_STATS = {}

BUMP_MS2 = 2.5
STEP_M = 0.08
STEEP_OVER_REAL = 0.03
OFF_REAL_M = 1.5
DECK_END_M = 0.15
POKE_M = 0.15
POKE_MAX_M = 3.0          # (ground far above a deck: a tunnel's or a cutting's floor, not a bridge)
CLUSTER_M = 25.0
KIND_TEXT = {
    "bump": "crest/dip/hump: vertical acceleration at the road's speed (m/s²)",
    "step": "ledge: height jump over 1 m beyond the road's grade (m)",
    "steep": "grade steeper than sensible and than the real street (%)",
    "off_real": "ground road this far above (+) / below (-) the real street (LiDAR) (m)",
    "deck_end": "step between a bridge deck's road and the ground road meeting it (m)",
    "poke": "terrain standing above a bridge deck's road surface (m)",
}
THRESH = {"bump": BUMP_MS2, "step": STEP_M, "steep": STEEP_OVER_REAL * 100, "off_real": OFF_REAL_M,
          "deck_end": DECK_END_M, "poke": POKE_M}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- frames, DEM

class Frames:
    def __init__(self, lat0, lon0):
        import geodesy
        self.anchor = geodesy.EnuFrame(lat0, lon0)

    def to_enu(self, lat, lon):
        e, n, _u = self.anchor.geodetic_to_enu(np.asarray(lat, np.float64), np.asarray(lon, np.float64),
                                                np.zeros(np.shape(lat)))
        return np.asarray(e, np.float64), np.asarray(n, np.float64)

    def to_ll(self, e, n):
        la, lo, _u = self.anchor.enu_to_geodetic(np.asarray(e, np.float64), np.asarray(n, np.float64),
                                                 np.zeros(np.shape(e)))
        return np.asarray(la, np.float64), np.asarray(lo, np.float64)


class Dem:
    """The local LiDAR Terrarium tiles (z16, 512 px): geodetic height at lat / lon, NaN where none."""

    def __init__(self, folder, zoom=16):
        self.dir, self.z = folder, zoom
        self.tp = None
        self.tiles = {}

    def _tile(self, x, y):
        k = (x, y)
        if k not in self.tiles:
            p = os.path.join(self.dir, str(self.z), str(x), f"{y}.webp")
            if not os.path.exists(p):
                p = p[:-5] + ".png"
            h = None
            if os.path.exists(p):
                try:
                    from PIL import Image
                    a = np.asarray(Image.open(p).convert("RGB"), np.float32)
                    h = a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768
                    h[h < -1000] = np.nan
                    self.tp = h.shape[0]
                except Exception:
                    h = None
            if len(self.tiles) > 600:
                self.tiles.clear()
            self.tiles[k] = h
        return self.tiles[k]

    def at(self, lat, lon, nearest=False):
        lat = np.asarray(lat, np.float64).ravel()
        lon = np.asarray(lon, np.float64).ravel()
        if self.tp is None:     # (the tile size from any tile)
            n = 2 ** self.z
            self._tile(int((lon[0] + 180) / 360 * n), int((1 - math.log(math.tan(math.radians(lat[0])) + 1 / math.cos(math.radians(lat[0]))) / math.pi) / 2 * n))
        tp = self.tp or 512
        n = 2 ** self.z
        gx = (lon + 180) / 360 * n * tp - 0.5
        lr = np.radians(lat)
        gy = (1 - np.log(np.tan(lr) + 1 / np.cos(lr)) / math.pi) / 2 * n * tp - 0.5
        x0 = np.floor(gx).astype(np.int64)
        y0 = np.floor(gy).astype(np.int64)
        fx, fy = gx - x0, gy - y0
        out = np.zeros(len(lat))
        corners = ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy))
        if nearest:
            x0, y0 = np.round(gx).astype(np.int64), np.round(gy).astype(np.int64)
            corners = ((0, 0, 1.0),)
        for dx, dy, w in corners:
            X, Y = x0 + dx, y0 + dy
            v = np.full(len(lat), np.nan)
            tid = (X // tp) * 1000003 + (Y // tp)
            order = np.argsort(tid, kind="stable")
            uniq, start = np.unique(tid[order], return_index=True)
            ends = np.r_[start[1:], len(order)]
            for a, b in zip(start, ends):        # (each tile read once, its points together)
                idx = order[a:b]
                t = self._tile(int(X[idx[0]] // tp), int(Y[idx[0]] // tp))
                if t is not None:
                    v[idx] = t[Y[idx] % tp, X[idx] % tp]
            out += w * v
        return out


def u_to_h(e, n, u):
    """ENU up -> height above the ellipsoid (the earth's curvature under the tangent plane)."""
    return u + (np.asarray(e) ** 2 + np.asarray(n) ** 2) / (2 * R_EARTH)


# ---------------------------------------------------------------- stage 1: terrain blocks

def anchors_from_logs(root, default):
    """The anchors the server used (it snaps them to 0.01 deg): from its logs ("anchor N (lat, lon"), the default first."""
    found = [default]
    for p in glob.glob(os.path.join(root, "logs", "server_*.log")):
        try:
            text = open(p, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        for la, lo in re.findall(r"anchor \d+ \((-?\d+\.\d+), (-?\d+\.\d+)", text):
            a = (round(float(la), 5), round(float(lo), 5))
            if a not in found:
                found.append(a)
    return found


def akey(a):
    return f"{a[0]:.5f}_{a[1]:.5f}"


def stage_blocks(args, anchors, dem):
    """Every block note placed: its anchor (the one whose DEM it matches best) and lattice position. Writes
    heights_<anchor>.npz per anchor (newest block first: what the game shows now wins)."""
    import fast
    ef = fast._ef
    bdir = os.path.join(args.cache, "blocks")
    notes = glob.glob(os.path.join(bdir, "*", "*.latest.json"))
    if args.since_days:
        cut = time.time() - args.since_days * 86400
        notes = [n for n in notes if os.path.getmtime(n) >= cut]
    notes.sort(key=os.path.getmtime, reverse=True)
    log(f"blocks: {len(notes)} block notes, {len(anchors)} anchors")
    pcache_p = os.path.join(args.out, "placement.json")
    pcache = json.load(open(pcache_p)) if os.path.exists(pcache_p) else {}
    S, R = 32, args.search_m
    G = np.arange(-R, R, S) + S / 2
    grids = {}

    def grid(a):
        if a not in grids:
            gfile = os.path.join(args.out, f"demgrid_{S}_{R}_{akey(a)}.npy")
            if os.path.exists(gfile):
                grids[a] = np.load(gfile).astype(np.float32)
            else:
                fr = Frames(*a)
                XX, YY = np.meshgrid(G, G)
                la, lo = fr.to_ll(XX.ravel(), YY.ravel())
                log(f"blocks: reading the DEM on a {S} m grid {R / 1000:.0f} km round anchor {a} (once)")
                DG = Dem(dem.dir, 14).at(la, lo, nearest=True).reshape(XX.shape)   # (z14 ~2.4 m: plenty) - (XX ** 2 + YY ** 2) / (2 * R_EARTH)   # (as ENU up)
                np.save(gfile, DG)
                grids[a] = DG.astype(np.float32)
        return grids[a]
    key_pos = {}        # chunk key hex -> (anchor key, kx, ky): a key belongs to one anchor (the frame is in it)
    for rec in pcache.values():
        if rec and rec.get("ok") and rec.get("keys"):
            for h, kx, ky in rec["keys"]:
                key_pos[h] = (rec["anchor"], kx, ky)
    heights = {akey(a): {} for a in anchors}
    t0 = time.time()
    placed = skipped = 0
    from numpy.lib.stride_tricks import sliding_window_view as swv
    for n in notes:
        if args.time_limit and time.time() - t0 > args.time_limit:
            log("blocks: time limit reached, run again to continue")
            break
        try:
            r = json.load(open(n))
            ch = list(r["chunks"])
        except Exception:
            continue
        nc = int(round(math.sqrt(len(ch))))
        if nc * nc != len(ch) or nc == 0:
            continue
        name = os.path.basename(n)
        rec = pcache.get(name)
        mt = os.path.getmtime(n)
        if not (rec is not None and rec.get("mtime") == mt and rec.get("block") == r.get("block")
                and rec.get("v") == 2):
            rec = None
            u, found = ef.blockstore_get_heights(bdir, [bytes.fromhex(h) for h in ch], CHUNK)
            if not all(found):
                pcache[name] = {"v": 2, "mtime": mt, "block": r.get("block"), "ok": False, "why": "chunks gone"}
                skipped += 1
                continue
            M = np.zeros((nc * CHUNK, nc * CHUNK), np.float32)
            for i in range(len(ch)):
                ci, cj = i % nc, i // nc
                M[cj * CHUNK:(cj + 1) * CHUNK, ci * CHUNK:(ci + 1) * CHUNK] = np.asarray(u[i]).reshape(CHUNK, CHUNK)
            got = None
            for i, h in enumerate(ch):      # (a chunk another block already placed: its anchor and place)
                if h in key_pos:
                    ak, kx, ky = key_pos[h]
                    got = (ak, kx - i % nc, ky - i // nc, 0.0, "key")
                    break
            if got is None:
                sub = np.arange(S // 2, nc * CHUNK, S)
                samp = M[np.ix_(sub, sub)]
                k = len(sub)
                st = CHUNK // S
                best = []
                for a in anchors:
                    W = swv(grid(a), (k, k))[::st, ::st]
                    d = W - samp[None, None]
                    ok = np.isfinite(d)
                    cnt = ok.sum(axis=(2, 3))
                    dz = np.where(ok, d, 0.0)
                    mean = dz.sum(axis=(2, 3)) / np.maximum(cnt, 1)
                    var = (np.where(ok, (d - mean[..., None, None]) ** 2, 0.0)).sum(axis=(2, 3)) / np.maximum(cnt, 1)
                    var[cnt < k * k * 0.5] = np.inf
                    oy, ox = np.unravel_index(np.argmin(var), var.shape)
                    v1, off = float(var[oy, ox]), float(mean[oy, ox])
                    var[max(0, oy - 2):oy + 3, max(0, ox - 2):ox + 3] = np.inf
                    v2 = float(var.min())
                    # (heights are the anchor's ENU up: only the right anchor's curvature leaves no offset)
                    best.append((math.sqrt(v1) + 2 * abs(off), v1, v2, a, oy, ox, off))
                best.sort(key=lambda b: b[0])
                _sc, v1, v2, a, oy, ox, off = best[0]
                rms, rms2 = math.sqrt(v1), math.sqrt(v2)
                other = best[1][0] if len(best) > 1 else 99.0
                # (a sure match: close to the DEM, clearly better than anywhere else and than any other anchor)
                if not (rms < 1.0 and abs(off) < 0.35 and rms2 > max(1.6 * rms, rms + 0.5)
                        and other > max(1.3 * _sc, _sc + 0.2)):
                    pcache[name] = {"v": 2, "mtime": mt, "block": r.get("block"), "ok": False,
                                    "why": f"no sure match rms {rms:.2f} / {rms2:.2f} / {other:.2f}"}
                    skipped += 1
                    continue
                x0 = G[0] - S / 2 + ox * st * S
                y0 = G[0] - S / 2 + oy * st * S
                got = (akey(a), int(round(x0 / CHUNK)), int(round(y0 / CHUNK)), rms, "dem")
            ak, kx0, ky0 = got[0], got[1], got[2]
            keys = [[h, kx0 + i % nc, ky0 + i // nc] for i, h in enumerate(ch)]
            for h, kx, ky in keys:
                key_pos[h] = (ak, kx, ky)
            pcache[name] = {"v": 2, "mtime": mt, "block": r.get("block"), "ok": True, "anchor": ak, "kx0": kx0,
                            "ky0": ky0, "keys": keys, "rms": got[3], "how": got[4]}
            hs = heights.setdefault(ak, {})
            for i in range(len(ch)):
                kk = (kx0 + i % nc, ky0 + i // nc)
                if kk not in hs:
                    hs[kk] = M[(i // nc) * CHUNK:(i // nc + 1) * CHUNK, (i % nc) * CHUNK:(i % nc + 1) * CHUNK].copy()
            placed += 1
            continue
        if not rec.get("ok"):
            skipped += 1
            continue
        hs = heights.setdefault(rec["anchor"], {})
        kx0, ky0 = rec["kx0"], rec["ky0"]
        miss = [i for i in range(len(ch)) if (kx0 + i % nc, ky0 + i // nc) not in hs]
        if miss:
            u, found = ef.blockstore_get_heights(bdir, [bytes.fromhex(ch[i]) for i in miss], CHUNK)
            for j, i in enumerate(miss):
                if found[j]:
                    hs[(kx0 + i % nc, ky0 + i // nc)] = np.asarray(u[j], np.float32).reshape(CHUNK, CHUNK)
        placed += 1
    json.dump(pcache, open(pcache_p, "w"))
    total = dropped = 0
    dem14 = Dem(dem.dir, 14)
    for ak, hs in heights.items():
        # each chunk checked against the DEM: a misplaced one (wrong anchor or place) sits off it as a whole
        fr = Frames(*anchor_of(ak))
        for kk in list(hs):
            xs = kk[0] * CHUNK + np.arange(4, CHUNK, 8)
            ys = kk[1] * CHUNK + np.arange(4, CHUNK, 8)
            XX, YY = np.meshgrid(xs, ys)
            la, lo = fr.to_ll(XX.ravel(), YY.ravel())
            rz = dem14.at(la, lo, nearest=True) - (XX.ravel() ** 2 + YY.ravel() ** 2) / (2 * R_EARTH)
            gz = hs[kk][4::8, 4::8].ravel()
            d = gz - rz
            d = d[np.isfinite(d)]
            if len(d) > 50 and abs(float(np.median(d))) > 0.35:
                del hs[kk]
                dropped += 1
        p = os.path.join(args.out, f"heights_{ak}.npz")
        if hs:
            ks = sorted(hs)
            np.savez_compressed(p, keys=np.array(ks, np.int32), h=np.stack([hs[k] for k in ks]))
            total += len(hs)
        elif os.path.exists(p):
            os.remove(p)
    log(f"blocks: {placed} placed, {skipped} skipped (no sure match / gone), {dropped} chunks off the DEM dropped, "
        f"{total} chunks of 128 m "
        f"({total * 0.016384:.1f} km², overlaps between anchors counted twice)")
    return heights


def load_heights(args):
    """{anchor key: {(kx, ky): (CHUNK, CHUNK) heights}}"""
    out = {}
    for p in glob.glob(os.path.join(args.out, "heights_*.npz")):
        ak = os.path.basename(p)[8:-4]
        z = np.load(p)
        h = z["h"]          # (once: each z["h"] decompresses the whole array again)
        out[ak] = {tuple(k): h[i] for i, k in enumerate(z["keys"].tolist())}
    return out


def anchor_of(ak):
    la, lo = ak.split("_")
    return float(la), float(lo)


# ---------------------------------------------------------------- stage 2: bridge decks

def _deck_tris(blob):
    import cdae
    d = cdae.decode(blob)
    P, T, nv = [], [], 0
    for m in d["meshes"]:
        if m.get("type") != 0:
            continue
        a = cdae.mesh_arrays(m)
        v = np.asarray(a["verts"], np.float64)
        idx = np.asarray(a["indices"], np.int64)
        for s, c, _f in np.asarray(a["primitives"]).reshape(-1, 3):
            T.append(idx[s:s + c].reshape(-1, 3) + nv)
        P.append(v)
        nv += len(v)
    if not T:
        return None, None
    return np.vstack(P), np.vstack(T)


def _raster_tops(E, N, Z, T, step=1.0):
    """Up-facing triangles rasterised on the 1 m lattice: (x0, y0, lowest top, highest top) arrays."""
    A, B, C = np.stack([E[T[:, 0]], N[T[:, 0]], Z[T[:, 0]]], 1), np.stack([E[T[:, 1]], N[T[:, 1]], Z[T[:, 1]]], 1), \
        np.stack([E[T[:, 2]], N[T[:, 2]], Z[T[:, 2]]], 1)
    nrm = np.cross(B - A, C - A)
    up = nrm[:, 2] > 0.6 * np.linalg.norm(nrm, axis=1) + 1e-12
    upd = -nrm[:, 2] > 0.6 * np.linalg.norm(nrm, axis=1) + 1e-12
    up = up | upd if up.sum() < upd.sum() else up       # (winding either way: the bigger set is the top)
    A, B, C = A[up], B[up], C[up]
    if not len(A):
        return None
    x0 = math.floor(min(A[:, 0].min(), B[:, 0].min(), C[:, 0].min()))
    y0 = math.floor(min(A[:, 1].min(), B[:, 1].min(), C[:, 1].min()))
    x1 = math.ceil(max(A[:, 0].max(), B[:, 0].max(), C[:, 0].max()))
    y1 = math.ceil(max(A[:, 1].max(), B[:, 1].max(), C[:, 1].max()))
    W, H = x1 - x0 + 1, y1 - y0 + 1
    lo = np.full((H, W), np.inf)
    hi = np.full((H, W), -np.inf)
    for a, b, c in zip(A, B, C):
        i0, i1 = int(math.ceil(min(a[0], b[0], c[0]) - x0)), int(math.floor(max(a[0], b[0], c[0]) - x0))
        j0, j1 = int(math.ceil(min(a[1], b[1], c[1]) - y0)), int(math.floor(max(a[1], b[1], c[1]) - y0))
        if i1 < i0 or j1 < j0:
            continue
        gx, gy = np.meshgrid(x0 + np.arange(i0, i1 + 1), y0 + np.arange(j0, j1 + 1))
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-9:
            continue
        l1 = ((b[1] - c[1]) * (gx - c[0]) + (c[0] - b[0]) * (gy - c[1])) / d
        l2 = ((c[1] - a[1]) * (gx - c[0]) + (a[0] - c[0]) * (gy - c[1])) / d
        l3 = 1 - l1 - l2
        ins = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
        if not ins.any():
            continue
        z = l1 * a[2] + l2 * b[2] + l3 * c[2]
        sl = lo[j0:j1 + 1, i0:i1 + 1]
        sh = hi[j0:j1 + 1, i0:i1 + 1]
        sl[ins] = np.minimum(sl[ins], z[ins])
        sh[ins] = np.maximum(sh[ins], z[ins])
    lo[~np.isfinite(lo)] = np.nan
    hi[~np.isfinite(hi)] = np.nan
    return x0, y0, lo.astype(np.float32), hi.astype(np.float32)


def stage_decks(args, fr, heights, ak):
    import revisit
    import revisitpack
    import geotiles
    st = revisitpack.store_for(args.cache)
    rows = {}
    for f in sorted(glob.glob(os.path.join(args.cache, "revisit", "where", "*.tsv")), key=os.path.getmtime):
        try:
            for line in open(f, encoding="utf-8"):
                p = line.rstrip("\n").split("\t")
                if len(p) >= 6 and p[2] == "roadsg":
                    rows[(p[4], p[5])] = (p[3], float(p[4]), float(p[5]))      # (the newest file's wins)
        except OSError:
            pass
    have = set(heights)
    todo = []
    for k, la, lo in rows.values():
        e, n = fr.to_enu(np.array([la]), np.array([lo]))
        kk = (int(e[0] // CHUNK), int(n[0] // CHUNK))
        if any((kk[0] + a, kk[1] + b) in have for a in (-1, 0, 1) for b in (-1, 0, 1)):
            todo.append((k, la, lo))
    ddir = os.path.join(args.out, "decks", ak)
    os.makedirs(ddir, exist_ok=True)
    log(f"decks [{ak}]: {len(rows)} road tiles kept, {len(todo)} over the measured ground")
    t0 = time.time()
    done = 0
    for k, la, lo in todo:
        outp = os.path.join(ddir, k + ".npz")
        if os.path.exists(outp):
            continue
        if args.time_limit and time.time() - t0 > args.time_limit:
            log("decks: time limit reached, run again to continue")
            return False
        try:
            raw = st.get("roadsg", k)
        except Exception:
            raw = None
        parts = []
        if raw:
            try:
                blobs, _meta = revisit._decode(raw)
                jn = [b for b in blobs if b.endswith(".json")][0]
                j = json.loads(blobs[jn])
                m = re.match(r"rg_g(\d+)_(\d+)_(\d+)", jn)
                gx, gy = int(m.group(2)), int(m.group(3))
                tf = geotiles.geobox(gx, gy).frame
                for name, v in j.items():
                    if not (isinstance(v, dict) and "shape" in v and re.fullmatch(r"deck\d*", name)):
                        continue
                    blob = blobs.get(os.path.basename(v["shape"]))
                    if blob is None:
                        continue
                    P, T = _deck_tris(blob)
                    if P is None:
                        continue
                    pos = v.get("pos") or [0, 0, 0]
                    x, y, z = P[:, 0] + pos[0], P[:, 1] + pos[1], P[:, 2] + pos[2]
                    vla, vlo, _u = tf.enu_to_geodetic(x, y, np.zeros(len(x)))
                    h = z + (x ** 2 + y ** 2) / (2 * R_EARTH)
                    E, N = fr.to_enu(vla, vlo)
                    U = h - (E ** 2 + N ** 2) / (2 * R_EARTH)        # (as the blocks' ENU up)
                    got = _raster_tops(E, N, U, T)
                    if got is not None:
                        parts.append(got)
            except Exception as ex:
                log(f"decks: tile {k[:10]}: {type(ex).__name__}: {ex}")
        np.savez_compressed(outp, n=len(parts), **{f"p{i}_{w}": a for i, p in enumerate(parts)
                                                   for w, a in zip(("x0", "y0", "lo", "hi"), p)})
        done += 1
    log(f"decks: {done} tiles read")
    return True


def load_decks(args, ak):
    """{(kx, ky): (lo, hi) (CHUNK, CHUNK) arrays}: the lowest / highest deck top per lattice sample."""
    out = {}
    for p in glob.glob(os.path.join(args.out, "decks", ak, "*.npz")):
        z = np.load(p)
        for i in range(int(z["n"])):
            x0, y0, lo, hi = int(z[f"p{i}_x0"]), int(z[f"p{i}_y0"]), z[f"p{i}_lo"], z[f"p{i}_hi"]
            H, W = lo.shape
            for ky in range(y0 // CHUNK, (y0 + H - 1) // CHUNK + 1):
                for kx in range(x0 // CHUNK, (x0 + W - 1) // CHUNK + 1):
                    a, b = out.setdefault((kx, ky), (np.full((CHUNK, CHUNK), np.nan, np.float32),
                                                     np.full((CHUNK, CHUNK), np.nan, np.float32)))
                    cx0, cy0 = kx * CHUNK, ky * CHUNK
                    sx0, sx1 = max(x0, cx0), min(x0 + W, cx0 + CHUNK)
                    sy0, sy1 = max(y0, cy0), min(y0 + H, cy0 + CHUNK)
                    if sx1 <= sx0 or sy1 <= sy0:
                        continue
                    src_lo = lo[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
                    src_hi = hi[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
                    da = a[sy0 - cy0:sy1 - cy0, sx0 - cx0:sx1 - cx0]
                    db = b[sy0 - cy0:sy1 - cy0, sx0 - cx0:sx1 - cx0]
                    da[...] = np.fmin(da, src_lo)
                    db[...] = np.fmax(db, src_hi)
    return out


# ---------------------------------------------------------------- sampling

def sample(store, e, n, nearest=False):
    """Values of a {(kx, ky): (CHUNK, CHUNK)} lattice store at points (bilinear; NaN where none)."""
    e = np.asarray(e, np.float64)
    n = np.asarray(n, np.float64)
    if nearest:
        X, Y = np.round(e).astype(np.int64), np.round(n).astype(np.int64)
        out = np.full(len(e), np.nan)
        kx, ky = X // CHUNK, Y // CHUNK
        for key in set(zip(kx.tolist(), ky.tolist())):
            a = store.get(key)
            if a is None:
                continue
            m = (kx == key[0]) & (ky == key[1])
            out[m] = a[Y[m] - key[1] * CHUNK, X[m] - key[0] * CHUNK]
        return out
    x0, y0 = np.floor(e).astype(np.int64), np.floor(n).astype(np.int64)
    fx, fy = e - x0, n - y0
    out = np.zeros(len(e))
    for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        X, Y = x0 + dx, y0 + dy
        v = np.full(len(e), np.nan)
        kx, ky = X // CHUNK, Y // CHUNK
        for key in set(zip(kx.tolist(), ky.tolist())):
            a = store.get(key)
            if a is None:
                continue
            m = (kx == key[0]) & (ky == key[1])
            v[m] = a[Y[m] - key[1] * CHUNK, X[m] - key[0] * CHUNK]
        out += w * v
    return out


# ---------------------------------------------------------------- stage 3: roads

def load_roads(args, fr, heights):
    base = sorted(glob.glob(os.path.join(args.cache, "mapdata", "v2", "overture-pmt2", "*", "roads.10", "14")))
    if not base:
        log("roads: no cached Overture road cells")
        return []
    base = base[-1]
    ks = np.array(sorted(heights), np.float64)
    e = np.r_[ks[:, 0].min(), ks[:, 0].max() + 1] * CHUNK
    n = np.r_[ks[:, 1].min(), ks[:, 1].max() + 1] * CHUNK
    la, lo = fr.to_ll(np.array([e[0], e[1], e[0], e[1]]), np.array([n[0], n[0], n[1], n[1]]))
    z = 14
    tn = 2 ** z

    def tx(lon):
        return int((lon + 180) / 360 * tn)

    def ty(lat):
        return int((1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * tn)
    roads, seen = [], set()
    for x in range(tx(lo.min()), tx(lo.max()) + 1):
        for y in range(ty(la.max()), ty(la.min()) + 1):
            p = os.path.join(base, str(x), f"{y}.npz")
            if not os.path.exists(p):
                continue
            Z = np.load(p)
            rules = {}
            for k in Z.files:
                if k.startswith("rule.") and k.endswith(".feature"):
                    nm = k[5:-8]
                    if nm in ("flags", "max_speed_kmh"):
                        rules[nm] = (Z[k], Z[f"rule.{nm}.value"], Z[f"rule.{nm}.start"], Z[f"rule.{nm}.end"])
            cls_all, ids = Z["attr.class"], Z["ids"]
            co = Z["coord_off"]
            for i in range(len(ids)):
                cls = str(cls_all[i])
                if cls in NON_CAR_CLASSES and ids[i] not in seen:
                    seen.add(ids[i])
                    ll = Z["lonlat"][co[i]:co[i + 1]]
                    if len(ll) >= 2:
                        E, N = fr.to_enu(ll[:, 1], ll[:, 0])
                        st = NON_CAR_STATS.setdefault(cls, [0, 0.0])
                        st[0] += 1
                        st[1] += float(np.hypot(np.diff(E), np.diff(N)).sum()) / 1000.0
                    continue
                if cls not in CAR_CLASSES or ids[i] in seen:
                    continue
                seen.add(ids[i])
                ll = Z["lonlat"][co[i]:co[i + 1]]
                if len(ll) < 2:
                    continue
                r = {nm: [(v[j], float(s[j]), float(t[j])) for j in np.nonzero(f == i)[0]]
                     for nm, (f, v, s, t) in rules.items()}
                flags = r.get("flags", [])
                link = any(str(v) == "is_link" for v, _a, _b in flags)
                sp = [float(v) for v, _a, _b in r.get("max_speed_kmh", [])]
                kmh = max(sp) if sp else (LINK_SPEED.get(cls, 40) if link else SPEED[cls])
                E, N = fr.to_enu(ll[:, 1], ll[:, 0])
                roads.append(dict(id=str(ids[i]), cls=cls, link=link, name=str(Z["attr.name"][i]), kmh=kmh,
                                  xy=np.stack([E, N], 1),
                                  bridge=[(a, b) for v, a, b in flags if str(v) == "is_bridge"],
                                  tunnel=[(a, b) for v, a, b in flags if str(v) in ("is_tunnel", "is_covered")]))
    log(f"roads: {len(roads)} car road parts in the measured area (cells {base})")
    if NON_CAR_STATS:
        log("non-car ways (not car-checked): " + ", ".join(f"{c} {n} / {km:.1f} km" for c, (n, km) in
                                                          sorted(NON_CAR_STATS.items(), key=lambda kv: -kv[1][1])))
    return roads


def _driven(g, lo, hi, on_bridge, start):
    """The surface a road drives along, sample by sample: the ground or a deck's top (its lowest or highest: stacked
    decks, kerbs and parapets), whichever continues the profile from start (the ground is preferred within 0.3 m; on
    a mapped bridge only a deck). A deck several metres over or under the road (an overpass, the road under it) is not
    this road's; a road onto a deck past its mapped bridge range is (its own ledge is what is measured)."""
    z = np.full(len(g), np.nan)
    src = np.zeros(len(g), np.int8)     # 0 none, 1 ground, 2 deck
    prev = start
    for i in range(len(g)):
        c = [(v, 2) for v in (lo[i], hi[i]) if np.isfinite(v)]
        if not on_bridge[i] and np.isfinite(g[i]):
            c.append((g[i], 1))
        if not c:
            continue
        if not np.isfinite(prev):
            v, k = next((x for x in c if x[1] == 1), min(c))
        else:
            v, k = min(c, key=lambda x: abs(x[0] - prev) - (0.3 if x[1] == 1 else 0.0))
            if abs(v - prev) > 3.0:
                if not on_bridge[i] and np.isfinite(g[i]) and abs(g[i] - prev) > 3.0:
                    v, k = g[i], 1      # (the ground itself jumps: measured)
                else:
                    continue
        z[i], src[i] = v, k
        prev = v
    return z, src


def stage_roads(args, fr, dem, heights, decks, ak):
    roads = load_roads(args, fr, heights)
    flags = []      # (kind, e, n, value, severity, road, detail, anchor)

    def flag(kind, e, n, val, road, extra=""):
        flags.append((kind, float(e), float(n), float(val), abs(float(val)) / THRESH[kind], road, extra, ak))
    deck_lo = {k: v[0] for k, v in decks.items()}
    deck_hi = {k: v[1] for k, v in decks.items()}
    km = 0.0
    for rd in roads:
        xy = rd["xy"]
        seg = np.hypot(*np.diff(xy, axis=0).T)
        s = np.r_[0, np.cumsum(seg)]
        L = s[-1]
        if L < 12:
            continue
        ss = np.arange(0, L, 1.0)
        E = np.interp(ss, s, xy[:, 0])
        N = np.interp(ss, s, xy[:, 1])
        fr_ = ss / L
        on_bridge = np.zeros(len(ss), bool)
        for a, b in rd["bridge"]:
            on_bridge |= (fr_ >= a) & (fr_ <= b)
        in_tunnel = np.zeros(len(ss), bool)
        for a, b in rd["tunnel"]:
            in_tunnel |= (fr_ >= a - 0.002) & (fr_ <= b + 0.002)
        g = sample(heights, E, N)
        if not np.isfinite(g).any():
            continue
        dlo = sample(deck_lo, E, N, nearest=True) if deck_lo else np.full(len(ss), np.nan)
        dhi = sample(deck_hi, E, N, nearest=True) if deck_hi else np.full(len(ss), np.nan)
        d = dhi
        la, lo = fr.to_ll(E, N)
        real = dem.at(la, lo) - (E ** 2 + N ** 2) / (2 * R_EARTH)
        # the surface driven: ground or deck, whichever continues the road (see _driven)
        first = np.nonzero(np.isfinite(g) & ~on_bridge)[0]
        start = g[first[0]] if len(first) else (real[0] if np.isfinite(real[0]) else np.nan)
        z, src = _driven(g, dlo, dhi, on_bridge, start)
        z[in_tunnel] = np.nan
        ok = np.isfinite(z)
        if ok.sum() < 10:
            continue
        km += ok.sum() / 1000.0
        v = rd["kmh"] / 3.6
        label = (rd["name"] or "(unnamed)") + f" [{rd['cls']}{' link' if rd['link'] else ''}]"
        # bump: chord curvature over 3 m either side
        h = 3
        if len(z) > 2 * h:
            c2 = (z[2 * h:] - 2 * z[h:-h] + z[:-2 * h]) / (h * h)
            acc = np.abs(c2) * v * v
            for i in np.nonzero(np.isfinite(acc) & (acc > BUMP_MS2))[0]:
                k = i + h
                flag("bump", E[k], N[k], acc[i], label, f"{'crest' if c2[i] < 0 else 'dip'} at {rd['kmh']:.0f} km/h")
        # grade over 10 m, step over 1 m
        w = 5
        if len(z) > 2 * w:
            gr = (z[2 * w:] - z[:-2 * w]) / (2 * w)
            grr = (real[2 * w:] - real[:-2 * w]) / (2 * w)
            gmax = GRADE_MAX.get(rd["cls"], GRADE_DEFAULT)
            if rd["link"]:
                gmax = max(gmax, 0.08)
            # (on a deck the "real" street is the DEM's, which holds the bridge: compare its grade too)
            bad = np.isfinite(gr) & (np.abs(gr) > gmax) & (~np.isfinite(grr) | (np.abs(gr) > np.abs(grr) + STEEP_OVER_REAL))
            for i in np.nonzero(bad)[0]:
                k = i + w
                flag("steep", E[k], N[k], abs(gr[i]) * 100 - (abs(grr[i]) * 100 if np.isfinite(grr[i]) else gmax * 100),
                     label, f"{abs(gr[i]) * 100:.1f} % (real {abs(grr[i]) * 100:.1f} %)" if np.isfinite(grr[i]) else "")
            d1 = np.diff(z)
            gctx = np.full(len(d1), np.nan)
            gctx[w:w + len(gr)] = gr
            dev = np.abs(d1 - gctx)
            for i in np.nonzero(np.isfinite(dev) & (dev > STEP_M))[0]:
                flag("step", E[i], N[i], d1[i] - gctx[i], label)
        # off the real street (ground parts not under a deck, nor at a tunnel)
        under = np.isfinite(d) & (d > g + 2.0)
        dz = g - real
        offm = (src == 1) & (~under) & (~in_tunnel) & np.isfinite(dz) & (np.abs(dz) > OFF_REAL_M)
        for i in np.nonzero(offm)[0]:
            flag("off_real", E[i], N[i], dz[i], label, f"game {u_to_h(E[i], N[i], g[i]):.1f} m, real {u_to_h(E[i], N[i], real[i]):.1f} m")
        # deck ends: where the driven surface goes from ground to deck or back, the deck's top vs the ground there
        for i in np.nonzero((src[:-1] > 0) & (src[1:] > 0) & (src[:-1] != src[1:]))[0]:
            zd, zg = (z[i + 1], z[i]) if src[i + 1] == 2 else (z[i], z[i + 1])
            if abs(zd - zg) > DECK_END_M:
                flag("deck_end", E[i], N[i], zd - zg, label, f"deck {u_to_h(E[i], N[i], zd):.2f} m, ground {u_to_h(E[i], N[i], zg):.2f} m")
    # terrain through decks: every deck sample with ground above its road surface
    for (kx, ky), hi in deck_hi.items():
        gh = heights.get((kx, ky))
        if gh is None:
            continue
        dd = gh - hi
        m = np.isfinite(dd) & (dd > POKE_M) & (dd < POKE_MAX_M)
        if not m.any():
            continue
        jj, ii = np.nonzero(m)
        for j, i in zip(jj[::3], ii[::3]):
            flag("poke", kx * CHUNK + i, ky * CHUNK + j, dd[j, i], "(bridge deck)")
    log(f"roads: {km:.1f} km of car roads measured, {len(flags)} flagged samples")
    return flags, km


def cluster(flags):
    spots = []
    by_kind = {}
    for f in flags:
        by_kind.setdefault(f[0], []).append(f)
    for kind, fs in by_kind.items():
        fs.sort(key=lambda f: -f[4])
        P = np.array([[f[8], f[9]] for f in fs])
        used = np.zeros(len(fs), bool)
        for i, f in enumerate(fs):
            if used[i]:
                continue
            d = np.hypot(P[:, 0] - f[8], P[:, 1] - f[9])
            m = (~used) & (d <= CLUSTER_M)
            used |= m
            spots.append(dict(kind=kind, e=f[1], n=f[2], value=f[3], sev=f[4], road=f[5], extra=f[6], anchor=f[7],
                              lat=f[10], lon=f[11], n_samples=int(m.sum())))
    # a spot's severity: its worst sample, a little more for a longer one
    for s in spots:
        s["score"] = s["sev"] * (1 + 0.1 * math.log1p(s["n_samples"]))
    spots.sort(key=lambda s: -s["score"])
    return spots


# ---------------------------------------------------------------- report

def _thumb(heights, decks, dem, fr, e, n, half=80):
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return None
    xs = np.arange(int(e) - half, int(e) + half)
    ys = np.arange(int(n) - half, int(n) + half)
    XX, YY = np.meshgrid(xs, ys)
    g = sample(heights, XX.ravel(), YY.ravel(), nearest=True).reshape(XX.shape)
    if not np.isfinite(g).any():
        return None
    la, lo = fr.to_ll(XX.ravel()[::4], YY.ravel()[::4])
    gf = np.nan_to_num(g, nan=np.nanmedian(g))
    gy, gx = np.gradient(gf)
    ls = np.clip((-gx * 0.7 - gy * 0.7) / np.sqrt(1 + gx ** 2 + gy ** 2) * 0.9 + 0.5, 0, 1) * 190
    rgb = np.repeat(ls[..., None], 3, axis=2)
    dl = sample({k: v[1] for k, v in decks.items()}, XX.ravel(), YY.ravel(), nearest=True).reshape(XX.shape) \
        if decks else np.full(XX.shape, np.nan)
    dk = np.isfinite(dl)
    rgb[dk] = rgb[dk] * 0.5 + np.array([40, 40, 140])
    pk = dk & (g - dl > POKE_M)
    rgb[pk] = (255, 60, 60)
    img = Image.fromarray(np.clip(rgb[::-1], 0, 255).astype(np.uint8)).resize((320, 320), Image.NEAREST)
    d = ImageDraw.Draw(img)
    d.ellipse([152, 152, 168, 168], outline=(255, 220, 0), width=2)
    b = io.BytesIO()
    img.save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


def report(args, spots, km, area_km2, thumb):
    os.makedirs(args.out, exist_ok=True)
    rows = list(spots)
    with open(os.path.join(args.out, "spots.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "kind", "score", "value", "lat", "lon", "road", "detail", "samples"])
        for i, s in enumerate(rows):
            w.writerow([i + 1, s["kind"], f"{s['score']:.2f}", f"{s['value']:.3f}", f"{s['lat']:.6f}", f"{s['lon']:.6f}",
                        s["road"], s["extra"], s["n_samples"]])
    counts = {}
    for s in rows:
        counts[s["kind"]] = counts.get(s["kind"], 0) + 1
    top = rows[:args.top]
    h = ["<!DOCTYPE html><html><head><meta charset='utf-8'><title>Vilnius road smoothness check</title><style>",
         "body{font-family:Segoe UI,Arial,sans-serif;margin:24px;color:#222;max-width:1200px}",
         "table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ddd;padding:4px 6px;text-align:left;",
         "font-size:13px;vertical-align:top}th{background:#f3f3f3}.k{font-weight:600}.grid{display:flex;flex-wrap:wrap;",
         "gap:12px}.card{border:1px solid #ddd;padding:6px;width:330px;font-size:12px}</style></head><body>",
         f"<h1>Vilnius road smoothness check</h1><p>{time.strftime('%Y-%m-%d %H:%M')} &middot; {km:.1f} km of car roads "
         f"measured on the server's cached ground (~{area_km2:.1f} km²) &middot; {len(rows)} spots</p>",
         "<ul>" + "".join(f"<li><span class='k'>{k}</span> ({counts.get(k, 0)} spots): {t}; flagged over {THRESH[k]:g}</li>"
                          for k, t in KIND_TEXT.items()) + "</ul>",
         "<p>Score = how many times over its threshold the worst point is. Roads only where you have driven or the "
         "pre-bake built (the cache). Real street = the 1 m LiDAR ground; it holds bridges as ground, so under "
         "bridges it is skipped.</p><h2>Worst spots</h2><table><tr><th>#</th><th>kind</th><th>score</th><th>value</th>"
         "<th>road</th><th>detail</th><th>where</th></tr>"]
    for i, s in enumerate(top):
        url = f"https://www.google.com/maps/@{s['lat']:.6f},{s['lon']:.6f},19z"
        h.append(f"<tr><td>{i + 1}</td><td class='k'>{s['kind']}</td><td>{s['score']:.1f}</td><td>{s['value']:.2f}</td>"
                 f"<td>{s['road']}</td><td>{s['extra']}</td><td><a href='{url}'>{s['lat']:.5f}, {s['lon']:.5f}</a></td></tr>")
    h.append("</table><h2>Close-ups of the worst 12</h2><p>Hill shade of the game's ground, 160 m across, north up; "
             "blue = bridge deck, red = ground above the deck's road, yellow ring = the spot.</p><div class='grid'>")
    for i, s in enumerate(top[:12]):
        b = thumb(s)
        if b:
            h.append(f"<div class='card'><img src='data:image/png;base64,{b}'><br><b>#{i + 1} {s['kind']}</b> "
                     f"{s['value']:.2f} &middot; {s['road']}<br>{s['lat']:.5f}, {s['lon']:.5f}</div>")
    h.append("</div></body></html>")
    with open(os.path.join(args.out, "report.html"), "w", encoding="utf-8") as f:
        f.write("\n".join(h))
    log(f"report: {os.path.join(args.out, 'report.html')}")
    print("\nkind counts:", counts)
    print(f"\n{'#':>3} {'kind':9} {'score':>6} {'value':>7}  lat, lon              road / detail")
    for i, s in enumerate(top[:args.print_top]):
        print(f"{i + 1:3} {s['kind']:9} {s['score']:6.1f} {s['value']:7.2f}  {s['lat']:.5f}, {s['lon']:.5f}  "
              f"{s['road']}  {s['extra']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=os.path.join(ROOT, "cache"))
    ap.add_argument("--dem", default=os.environ.get("BNE_LOCAL_DEM_DIR") or os.path.join(ROOT, "data", "lithuania", "terrarium"))
    ap.add_argument("--out", default=os.path.join(ROOT, "logs", "road_check"))
    ap.add_argument("--anchor", default=f"{ANCHOR[0]},{ANCHOR[1]}", help="the first anchor tried (the others: logs)")
    ap.add_argument("--search-m", type=int, default=8192, help="how far from an anchor blocks are looked for (m)")
    ap.add_argument("--since-days", type=float, default=3, help="only blocks kept in the last N days (0: all)")
    ap.add_argument("--near", default="", help="lat,lon: only report spots within --radius of here")
    ap.add_argument("--radius", type=float, default=500.0)
    ap.add_argument("--stage", choices=("all", "blocks", "decks", "roads"), default="all")
    ap.add_argument("--time-limit", type=float, default=0, help="s per stage before stopping (resumable)")
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument("--print-top", type=int, default=25)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    first = tuple(float(v) for v in args.anchor.split(","))
    anchors = anchors_from_logs(ROOT, first)
    dem = Dem(args.dem)
    if args.stage in ("all", "blocks"):
        stage_blocks(args, anchors, dem)
        if args.stage == "blocks":
            return
    H = load_heights(args)
    if args.stage in ("all", "decks"):
        done = True
        for ak, hs in H.items():
            if hs:
                done = stage_decks(args, Frames(*anchor_of(ak)), hs, ak) and done
        if not done or args.stage == "decks":
            return
    common = Frames(*first)
    flags, km, area, per = [], 0.0, 0.0, {}
    for ak, hs in sorted(H.items(), key=lambda kv: -len(kv[1])):
        if not hs:
            continue
        fr = Frames(*anchor_of(ak))
        decks = load_decks(args, ak)
        log(f"roads [{ak}]: {len(hs)} chunks, {len(decks)} with decks")
        f, k = stage_roads(args, fr, dem, hs, decks, ak)
        if f:
            E = np.array([x[1] for x in f])
            N = np.array([x[2] for x in f])
            la, lo = fr.to_ll(E, N)
            ce, cn = common.to_enu(la, lo)
            f = [x + (float(ce[i]), float(cn[i]), float(la[i]), float(lo[i])) for i, x in enumerate(f)]
        flags += f
        km += k
        area += len(hs) * 0.016384
        per[ak] = (fr, hs, decks)
    spots = cluster(flags)
    if args.near:
        la, lo = (float(v) for v in args.near.split(","))
        e, n = common.to_enu(np.array([la]), np.array([lo]))
        ce, cn = common.to_enu(np.array([s["lat"] for s in spots]), np.array([s["lon"] for s in spots]))
        spots = [s for i, s in enumerate(spots) if math.hypot(ce[i] - e[0], cn[i] - n[0]) <= args.radius]

    def thumb(s):
        fr, hs, decks = per[s["anchor"]]
        return _thumb(hs, decks, dem, fr, s["e"], s["n"])
    report(args, spots, km, area, thumb)


if __name__ == "__main__":
    main()
