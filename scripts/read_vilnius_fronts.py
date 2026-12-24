"""Reads the real street fronts off the city photos: window axes, floors, ground-floor openings, balconies and wall colour.

Needs the photos of fetch_city_photos.bat and the fronts that vilnius_facades.py wrote down at its last build.

STEP 1  the skyline in every 360 photo near a front (a small street-scene network, on the processor)
STEP 2  each photo's true place: its skyline laid on the city model's (Mapillary's places are 1 to 2 m off)
STEP 3  up to five photos straightened onto each front, laid over one another and read by a facade network
        Fronts that trees, cars or scaffolding hide stay as they are.

    python read_vilnius_fronts.py [--jobs N] [--again]        (--again: also the skylines anew)

Writes data\\lithuania\\city\\vilnius_facade_recipes_photos.json; vilnius_facades.py uses it where no front was read by hand.
Networks (in data\\lithuania\\city\\nets): facade_cmp.onnx = Xpitfire/segformer-finetuned-segments-cmp-facade (MIT),
street_ade.onnx = Xenova/segformer-b0-finetuned-ade-512-512 (NVIDIA SegFormer licence: non-commercial use).
Photos: (c) Mapillary contributors, CC BY-SA 4.0.
"""
import argparse
import collections
import functools
import glob
import json
import os
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vilnius_ground_floor as gf  # noqa: E402
import vilnius_passthroughs as vpt  # noqa: E402
from vilnius_facade_progress import Progress  # noqa: E402

CITY = os.path.join(os.path.dirname(vpt.data_dir()), "city")
PHOTO_DIRS = (os.path.join(HERE, "..", "data", "lithuania", "city", "street_photos_city"), os.path.join(CITY, "street_photos_city"))
NETS = os.path.join(CITY, "nets")
WORK = os.path.join(CITY, "fronts_work")
NEAR_M = 26.0                   # a photo this near may show a front
PHOTOS = 5                      # photos of one front laid over one another
PX = 24                         # pixels a metre of a straightened photo


# ------------------------------------------------------------------ the networks and the photos
_S = {}


def net(name, a):
    """Class probabilities (classes, h, w) of an RGB picture."""
    if name not in _S:
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads, o.enable_cpu_mem_arena = 1, False
        _S[name] = ort.InferenceSession(os.path.join(NETS, name + ".onnx"), o, providers=["CPUExecutionProvider"])
    s = _S[name]
    x = ((a / 255. - [.485, .456, .406]) / [.229, .224, .225]).astype(np.float32).transpose(2, 0, 1)[None]
    y = s.run(None, {s.get_inputs()[0].name: x})[0][0]
    e = np.exp(y - y.max(0))
    return e / e.sum(0)


@functools.lru_cache(6)
def picture(path):
    return np.asarray(Image.open(path).convert("RGB"))


def rot(v):
    v = np.array(v, float)
    t = np.linalg.norm(v)
    k = v / max(t, 1e-12)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def turned(R, w):
    c, q = np.cos(-w), np.sin(-w)
    return R @ np.array([[c, -q, 0], [q, c, 0], [0, 0, 1]])


def sample(cam, P):
    """The photo's colours at the points P of the world; cam = (path, place, rotation)."""
    a = picture(cam[0])
    d = (P - cam[1]) @ cam[2].T
    h, w = a.shape[:2]
    lon, lat = np.arctan2(d[..., 0], d[..., 2]), np.arctan2(-d[..., 1], np.hypot(d[..., 0], d[..., 2]))
    u, v = (lon / (2 * np.pi) + .5) * w - .5, h / 2 - lat / (2 * np.pi) * w - .5
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    fu, fv = (u - u0)[..., None], (v - v0)[..., None]
    g = lambda y, x: a[np.clip(y, 0, h - 1), x % w]                                                    # noqa: E731
    return ((g(v0, u0) * (1 - fu) + g(v0, u0 + 1) * fu) * (1 - fv)
            + (g(v0 + 1, u0) * (1 - fu) + g(v0 + 1, u0 + 1) * fu) * fv).astype(np.uint8)


# ------------------------------------------------------------------ step 1 and 2: where each photo stands
def skyline(job):
    """(id, directions in the world where a building meets the sky) of one photo."""
    pid, path, r = job
    try:
        a = np.asarray(Image.open(path).convert("RGB").resize((1024, 512), Image.BILINEAR))[8:264]
    except OSError:
        return pid, None
    p = net("street_ade", np.concatenate([a[:, -32:], a, a[:, :32]], 1))[:, :, 8:-8]
    b, t, R = p[[1, 0, 25, 48, 84]].sum(0), p[[4, 17, 72, 9]].sum(0), rot(r)       # buildings; trees and the like
    out = []
    for c in range(b.shape[1]):
        y = np.flatnonzero((b[:, c] > .5) | (t[:, c] > .45))
        if len(y) and y[0] > 1 and b[y[0], c] > .5:
            i = y[0]
            f = np.clip((b[i, c] - .5) / max(b[i, c] - b[i - 1, c], 1e-3), 0, 1)
            lat, lon = np.pi / 2 - (8 + (i + .5 - f) * 4) / 512 * np.pi, ((c + .5) * 4 / 1024 - .5) * 2 * np.pi
            out.append(np.array([np.sin(lon) * np.cos(lat), -np.sin(lat), np.cos(lon) * np.cos(lat)]) @ R)
    return pid, np.array(out, np.float32).reshape(-1, 3)


ST = np.r_[np.arange(1.5, 20, .25), np.arange(20, 80, 1.)]


@functools.lru_cache(1)
def solid(k):
    """The roofs of the city model around batch k."""
    s = gf.Solid(0, 0, 1, 1)
    with np.load(os.path.join(WORK, f"solid_{k}.npz")) as z:
        (s.x0, s.y0), s.top = z["at"], z["top"]
    return s


def make_solid(job):
    k, box = job
    s, lod2 = gf.Solid(*box), gf.lod2_dir()
    for c in gf.chunk_list(lod2):
        a, b, size = gf.chunk_box(c)
        p = gf.chunk_path(lod2, c) if a < box[2] and a + size > box[0] and b < box[3] and b + size > box[1] else None
        if p:
            g = vpt.chunk_read(p)
            s.add(g[0], g[4])
    np.savez(os.path.join(WORK, f"solid_{k}.npz"), top=s.top, at=np.array(box[:2]))
    return k


def descend(f, S, iters=160, xtol=.02, ftol=1e-5):
    """The lowest place of f from the simplex S (Nelder-Mead)."""
    S, v = np.array(S, float), None
    v = np.array([f(p) for p in S])
    for _ in range(iters):
        o = np.argsort(v)
        S, v = S[o], v[o]
        if np.abs(S[1:] - S[0]).max() < xtol and v[-1] - v[0] < ftol:
            break
        c = S[:-1].mean(0)
        r = c + (c - S[-1])
        fr = f(r)
        if fr < v[0]:
            e = c + 2 * (c - S[-1])
            fe = f(e)
            S[-1], v[-1] = (e, fe) if fe < fr else (r, fr)
        elif fr < v[-2]:
            S[-1], v[-1] = r, fr
        else:
            q = c + .5 * ((r if fr < v[-1] else S[-1]) - c)
            fq = f(q)
            if fq < min(fr, v[-1]):
                S[-1], v[-1] = q, fq
            else:
                S[1:] = S[0] + .5 * (S[1:] - S[0])
                v[1:] = [f(p) for p in S[1:]]
    i = int(v.argmin())
    return S[i], float(v[i])


def settle(job):
    """(id, [dx, dy, dz, turn, share of the skyline that fits]) of one photo. prior: where its neighbours went."""
    k, pid, at, q, prior, w = job
    s, az, el = solid(k), np.arctan2(q[:, 1], q[:, 0]), np.arctan2(q[:, 2], np.hypot(q[:, 0], q[:, 1]))

    def miss(p, j=slice(None)):
        a = az[j] + p[3]
        z = at[2] + p[2]
        h = s(at[0] + p[0] + np.outer(np.cos(a), ST), at[1] + p[1] + np.outer(np.sin(a), ST))
        return np.abs(np.arctan2(np.where(h > -1e8, h - z, -5), ST).max(1) - el[j])

    def cost(p, j=slice(None)):
        return float(np.minimum(miss(p, j), .12).mean()) + w * ((p[0] - prior[0]) ** 2 + (p[1] - prior[1]) ** 2) \
            + .004 * (p[2] - prior[2]) ** 2 + 1.5 * p[3] ** 2
    R, half = 4 if w < .0008 else 2, slice(None, None, 2)
    g = sorted((cost((prior[0] + dx, prior[1] + dy, prior[2], 0), half), prior[0] + dx, prior[1] + dy)
               for dx in np.arange(-R, R + .1) for dy in np.arange(-R, R + .1))
    best = None
    for _, x, y in (g[0], next((v for v in g[1:] if np.hypot(v[1] - g[0][1], v[2] - g[0][2]) > 1.6), g[1])):
        p0 = np.array([x, y, prior[2], 0.])
        r = descend(cost, p0 + np.array([[0] * 4, [.6, 0, 0, 0], [0, .6, 0, 0], [0, 0, .5, 0], [0, 0, 0, .03]]))
        if best is None or r[1] < best[1]:
            best = r
    return pid, [float(v) for v in best[0]] + [float((miss(best[0]) < .02).mean())]


# ------------------------------------------------------------------ step 3: reading a front
RES = .08                       # m a pixel of the class maps
PAD = 1.5                       # m seen on either side of the front
BG, FAC, WIN, DOOR, CORN, SILL, BALC, BLIND, MOLD, DECO, PILL, SHOP = range(1, 13)
LUM = np.array([.2126, .7152, .0722])


def straight(f, cam):
    """The photo as seen square on, from PAD left of the front to PAD right, 1 m under the ground to 1.5 m over the eaves."""
    org, tan, _n, s0, s1, zg, H = f
    S, Z = np.meshgrid(np.arange(s0 - PAD, s1 + PAD, 1 / PX), np.arange(zg + H + 1.5, zg - 1, -1 / PX))
    return sample(cam, np.dstack([org[0] + tan[0] * S, org[1] + tan[1] * S, Z]))


def classes(a):
    """(class probabilities, colours) of a straightened photo, RES a pixel."""
    h, w = a.shape[:2]
    W = min(1280, max(128, int(round(w * 640 / h / 32)) * 32))
    p = net("facade_cmp", np.asarray(Image.fromarray(a).resize((W, 640), Image.BILINEAR)))
    size = int(round(w / PX / RES)), int(round(h / PX / RES))
    return (np.stack([np.asarray(Image.fromarray(q).resize(size, Image.BILINEAR)) for q in p.astype(np.float32)]),
            np.asarray(Image.fromarray(a).resize(size, Image.BOX)))


def shift(a, dy, dx):
    o, (h, w) = np.zeros_like(a), a.shape[-2:]
    o[..., max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)] = a[..., max(0, -dy):h + min(0, -dy), max(0, -dx):w + min(0, -dx)]
    return o


def overlay(Ps):
    """The photos brought onto one another and averaged where they see the house: (map, weight, [(which, dy, dx)])."""
    win = [p[WIN] + p[SHOP] * .7 + p[BLIND] + p[DOOR] * .5 for p in Ps]
    r = int(np.argmax([(w - w.mean()).std() * (1 - p[BG] - p[0]).mean() for w, p in zip(win, Ps)]))
    R, my, mx, off = win[r] - win[r].mean(), int(.9 / RES), int(1.3 / RES), {}
    size = R.shape[0] * 2, R.shape[1] * 2
    F, dy, dx = np.fft.rfft2(R, s=size), np.r_[0:my + 1, -my:0], np.r_[0:mx + 1, -mx:0]
    for k, w in enumerate(win):
        if k == r:
            off[k] = (0, 0)
            continue
        c = np.fft.irfft2(F * np.conj(np.fft.rfft2(w - w.mean(), s=size)), s=size) / (R.std() * w.std() * R.size + 1e-9)
        c = c[np.ix_(dy, dx)]
        i = np.unravel_index(c.argmax(), c.shape)
        if c[i] > .35:
            off[k] = (int(dy[i[0]]), int(dx[i[1]]))
    m = np.median(list(off.values()), 0).round().astype(int)      # (all to the middle of their places, not to one photo's)
    use, S, N = [(k, a - m[0], b - m[1]) for k, (a, b) in sorted(off.items())], 0, 0
    for k, a, b in use:
        p = shift(Ps[k], a, b)
        v = np.clip(1 - p[BG] - p[0] - (p.sum(0) < .5), 0, 1) + 1e-4
        S, N = S + p * v, N + v
    return S / N, N, use


def lab(a):
    a = (np.asarray(a, float) / 255.) ** 2.2
    M = np.array([[.4124, .3576, .1805], [.2126, .7152, .0722], [.0193, .1192, .9505]]) / np.array([[.9505], [1], [1.089]])
    t = np.cbrt(np.maximum(a @ M.T, 1e-5))
    return np.dstack([116 * t[..., 1] - 16, 500 * (t[..., 0] - t[..., 1]), 200 * (t[..., 1] - t[..., 2])])


def edges(cols, Ms, H):
    """How strongly the look changes at each place along the wall (another paint, a gap, sky): the ends of a house."""
    n, E, gz = int(.7 / RES), 0, Ms[0].shape[1] - 1 / RES

    def sides(x):                                                  # sums over the n columns left and right of each place
        c = np.pad(np.cumsum(x, 1), ((0, 0), (1, 0)) + ((0, 0),) * (x.ndim - 2))
        i = np.arange(x.shape[1] + 1)
        return c[:, i] - c[:, np.maximum(i - n, 0)], c[:, np.minimum(i + n, x.shape[1])] - c[:, i]
    for a, M in zip(cols, Ms):
        rows = slice(max(0, int(gz - (H - .4) / RES)), int(gz - min(3.6, H * .5) / RES))
        w = (np.clip(M[FAC] + M[MOLD] + M[CORN] * .5, 0, 1) * (a.sum(2) > 0))[rows]
        (wl, wr), (l, r) = sides(w), sides(lab(a)[rows] * w[..., None])
        ok = (wl > 2) & (wr > 2)
        d = np.where(ok[..., None], l / np.maximum(wl, 1e-6)[..., None] - r / np.maximum(wr, 1e-6)[..., None], 0) * [.6, 1.3, 1.3]
        paint = np.hypot.reduce(d.sum(0) / np.maximum(ok.sum(0), 8)[:, None], axis=1) * (ok.mean(0) > .25)
        l, r = sides(M[BG][rows])
        E = E + np.minimum(paint / 14, 1.) + np.minimum(np.abs((l - r).mean(0)) / n * 1.6, 1.)
    return E / len(cols)


def place(E, L, boxes):
    """Metres to go along the photos so that the wall's ends fall on the ends of the house."""
    E, best = np.array([E[max(0, i - 2):i + 3].max() for i in range(len(E))]), None
    at = lambda v: E[np.clip(int(round((v + PAD) / RES)), 0, len(E) - 1)]                              # noqa: E731
    up = [(q[2], q[3]) for q in boxes if q[1] > 4.4]
    for d in np.arange(-1.6, 1.61, RES):
        cut = sum(a + .12 < d < b - .12 or a + .12 < L + d < b - .12 for a, b in up)
        ins = [(a, b) for a, b in up if a > d - .1 and b < L + d + .1]
        lop = abs(min(a for a, _ in ins) - d - (L + d - max(b for _, b in ins))) if ins else 0
        q = at(d) + at(L + d) - .13 * d * d - .35 * cut - .10 * min(lop, 2.5)
        if best is None or q > best[0]:
            best = float(q), float(d)
    return best[1]


def comps(b):
    """Connected patches: [(y0, y1, x0, x1, pixels)]."""
    lb, out, (h, w) = np.zeros(b.shape, bool), [], b.shape
    for y, x in zip(*np.nonzero(b)):
        if lb[y, x]:
            continue
        lb[y, x] = True
        todo, n, y0, y1, x0, x1 = [(y, x)], 0, y, y, x, x
        while todo:
            a, c = todo.pop()
            n, y0, y1, x0, x1 = n + 1, min(y0, a), max(y1, a), min(x0, c), max(x1, c)
            for d, e in ((a + 1, c), (a - 1, c), (a, c + 1), (a, c - 1)):
                if 0 <= d < h and 0 <= e < w and b[d, e] and not lb[d, e]:
                    lb[d, e] = True
                    todo.append((d, e))
        out.append((y0, y1 + 1, x0, x1 + 1, n))
    return out


def groups(v, w, tol):
    g = []
    for i in np.argsort(v):
        if g and v[i] - np.average(v[g[-1]], weights=w[g[-1]]) < tol:
            g[-1].append(i)
        else:
            g.append([i])
    return g


def grid(B, vis, L, H, gz, pad):
    """(rows, axes, width, how sure 0..1) agreed on by the upper windows."""
    up = [q for q in B if (q[0] + q[1]) / 2 > 3.7 and q[1] < H + .3 and q[1] - q[0] < 3.6 and q[3] - q[2] < 3.4
          and .3 < (q[2] + q[3]) / 2 < L - .3]
    if not up:
        return [], [], 1., 0.
    U = np.array(up)
    zc, xc, ar = U[:, :2].mean(1), U[:, 2:4].mean(1), np.sqrt(U[:, 4])
    R = sorted(((float(np.average(zc[g], weights=ar[g])), float(ar[g].sum()), g) for g in groups(zc, ar, .7)), key=lambda t: -t[1])
    K = []
    for z, sc, g in R:
        if all(abs(z - q[0]) > 2.1 for q in K) and sc > .3 * R[0][1]:
            K.append((z, sc, g))
    K.sort(key=lambda q: q[0])
    row = {k: i for i, q in enumerate(K) for k in q[2]}
    ins = np.array(sorted(row))
    rows = [(float(np.median(U[q[2], 0])), float(np.median(U[q[2], 1]))) for q in K]
    A = []
    for g in sorted((ins[g] for g in groups(xc[ins], ar[ins], .5)), key=lambda g: -ar[g].sum()):
        x = float(np.average(xc[g], weights=ar[g]))
        if .35 < x < L - .35 and all(abs(x - q[0]) > .95 for q in A):
            A.append((x, len({row[k] for k in g})))
    good = []
    for x, n in sorted(A):
        seen = 0
        for a, b in rows:
            y, c = int(gz - (a + b) / 2 / RES), int((x + pad) / RES)
            v = vis[max(0, y - 6):y + 6, max(0, c - 4):c + 4]
            seen += v.size > 0 and v.mean() > .25
        if n >= .5 * max(seen, 1):
            good.append((x, n, max(seen, n, 1)))
    if not good:
        return [], [], 1., 0.
    return (rows, [q[0] for q in good], float(np.median(U[ins, 3] - U[ins, 2])),
            sum(q[1] for q in good) / sum(q[2] for q in good))


def kind(q):
    _x, w, z0, z1, door, shop = q
    if door > .45:
        return "gate" if w > 2. else "door"
    return "shop" if w > 1.9 or shop > .35 and w > 1.2 or z1 - z0 > 1.9 and z0 < .75 and w > 1.35 else "window"


def ground_floor(M, L, first, gz, pad):
    """The recipe's ground-floor openings: [[kind, place, width]], shop fronts in panes."""
    y0, y1, G = max(int(gz - first / RES), 0), int(gz + .5 / RES), []
    for a, c, x0, x1, n in comps((M[DOOR] + M[WIN] + M[SHOP] + M[BLIND])[y0:y1] > .45):
        z1, z0, w, x = (gz - a - y0) * RES, (gz - c - y0) * RES, (x1 - x0) * RES, (x0 + x1) / 2 * RES - pad
        if n * RES * RES < .45 or z1 - z0 < .7 or w < .45 or not .3 < x < L - .3 or (z1 - z0 < 1. and z0 > 1.9):
            continue                                               # (too small, a neighbour's, a sign or an awning)
        q = M[:, y0:y1][:, a:c, x0:x1].mean((1, 2))
        G.append((x, w, z0, z1, float(q[DOOR] / (q[DOOR] + q[WIN] + q[SHOP] + q[BLIND])), float(q[SHOP])))
    keep = []
    for q in sorted(G, key=lambda q: -q[1] * (q[3] - q[2])):
        a, b = q[0] - q[1] / 2, q[0] + q[1] / 2
        hit = [k for k in keep if min(b, k[0] + k[1] / 2) - max(a, k[0] - k[1] / 2) > .3 * min(q[1], k[1])]
        if not hit:
            keep.append(q)
        elif len(hit) == 1 and kind(q) == "door" and kind(hit[0]) == "shop" and q[1] < .5 * hit[0][1]:
            h = hit[0]                                             # (a door in the middle of a shop front)
            keep.remove(h)
            keep += [q] + [((u + v) / 2, v - u) + h[2:] for u, v in ((h[0] - h[1] / 2, a - .15), (b + .15, h[0] + h[1] / 2)) if v - u > .8]
    out = []
    for q in sorted(keep):
        k, x, w = kind(q), q[0], q[1]
        n = max(1, int(np.ceil(w / 3.7))) if k == "shop" else 1
        for j in range(n):
            e = [k, round(float(x - w / 2 + w * (j + .5) / n), 2)]
            if k in ("shop", "gate"):
                e.append(round(float(np.clip(w / n - (.25 if n > 1 else 0), 1.5 if k == "shop" else 2.2, 3.6)), 2))
            out.append(e)
    return out


def paint(views):
    """The wall's paint in even daylight from [(colours, wall pixels, front pixels)]; None when too little shows."""
    acc, wt = [], []
    for a, wall, front in views:
        lin, lit = (a / 255.) ** 2.2, a.sum(2) > 30
        m, ok = wall & lit, front & lit & ~(a[..., 2] > a[..., 0] * 1.15)
        if m.sum() < 150 or ok.sum() < 150:
            continue
        v, Y = np.median(lin[m], 0), lin @ LUM
        ref = np.median(lin[ok & (Y >= np.percentile(Y[ok], 94))], 0)     # trim, or the brightest wall: sets the light
        sat = lambda c: 1 - c.min() / max(c.max(), 1e-6)                                               # noqa: E731
        g = np.ones(3)
        if sat(ref) < .6 * sat(v) or v[2] > v[0]:                         # white trim beside a coloured wall: also the tint
            g = np.array([1, .975, .90]) / np.maximum(ref / ref.max(), .3)
            g = 1 + .65 * (g / g.mean() - 1)
        acc.append(v * g / max(float(ref @ LUM), .02) * .80)
        wt.append(.12 if v.max() > .93 else 1.)
    if not acc:
        return None
    v = np.average(acc, axis=0, weights=wt)
    Y = float(v @ LUM)
    v = np.clip(v * np.clip(Y, .13, .76) / Y, 0, 1) ** (1 / 2.2)
    return "#%02x%02x%02x" % tuple(int(round(x * 255)) for x in v)


def tinted(wall, ratio, k=1.):
    """The wall's paint in another light (linear, a channel): (#rrggbb, its step in hue, in lightness); k makes the step larger."""
    c = (np.array([int(wall[i:i + 2], 16) for i in (1, 3, 5)]) / 255.) ** 2.2
    v = np.clip(c * ratio, .008, .84)
    a, b = lab(np.array([[c, v]]) ** (1 / 2.2) * 255)[0]
    if k != 1:
        v = np.clip(v * (v / c) ** (k - 1), .02, .84)
    if v[2] > v[0]:                                                    # (the sky's light in the shade, hardly ever paint)
        v = np.array([v[0], v[0] + .3 * (v[1] - v[0]), v[0] + .3 * (v[2] - v[0])])
    return "#%02x%02x%02x" % tuple(int(round(x * 255)) for x in v ** (1 / 2.2)), float(np.hypot(*(b - a)[1:])), float(b[0] - a[0])


def second_paints(wall, low, ring):
    """{ground_colour, trim} where the ground floor's or the window surrounds' paint is clearly another one than the wall's.
    low, ring: [their light over the wall's] in each photo. The lower floor mostly lies in the shade: its hue tells, not its lightness."""
    out = {}
    if len(low) > 1:
        r = np.median(low, 0)
        _, hue, _ = tinted(wall, r)
        y = float(r @ LUM)
        if hue > 8.5 and .3 < y < 1.8:
            out["ground_colour"] = tinted(wall, r / y * np.clip(y / .65, .5, 1.15))[0]
    if ring:
        r = np.median(ring, 0)
        _, hue, dl = tinted(wall, r)
        if hue > 7 or dl > 6 or (dl < -5 and hue > 4.5):               # (the strip measured is half wall: the step is larger)
            out["trim"] = tinted(wall, r, 2.4 if dl < 0 else 1.5)[0]
    return out


def details(M, Cs, Ps, part, up, wall, L, rows, A, w, pad):
    """The recipe's other paints and its pilasters."""
    low, ring = np.zeros(up.shape, bool), np.zeros(up.shape, bool)
    part(low, .3, L - .3, .9, min(3.2, rows[0][0] - .7))[...] = True
    for a in A:
        for z0, z1 in rows:
            for x in (a - w / 2 - .17, a + w / 2 + .17):
                part(ring, x - .08, x + .08, z0 + .2, z1 - .2)[...] = True
    lows, rings = [], []
    for c, p in zip(Cs, Ps):
        lin, seen = (c / 255.) ** 2.2, (c.sum(2) > 30) & (p[BG] < .3)
        k = seen & up & (M[FAC] > .6) & ~ring
        if k.sum() < 150:
            continue
        v = np.median(lin[k], 0) + 1e-4
        k = seen & low & (M[FAC] > .55) & (p[FAC] > .5)
        if k.sum() > max(120, .06 * low.sum()):
            lows.append(np.median(lin[k], 0) / v)
        k = seen & ring
        if k.sum() > 25:
            rings.append(np.median(lin[k], 0) / v)
    e, pil = second_paints(wall, lows, rings), []
    for y0, y1, x0, x1, _ in comps(M[PILL] > .35):
        x, wide = ((x0 + x1) / 2) * RES - pad, (x1 - x0) * RES
        if (y1 - y0) * RES > 3 and .25 < wide < .95 and wide / 2 + .1 < x < L - wide / 2 - .1:
            pil.append([round(float(x), 2), round(float(wide), 2)])
    if pil:
        e["pilasters"] = pil
    return e


def front(job):
    """(recipe or None, why not) of one front; cams: the photos that see it, best first."""
    f, cams = job
    try:
        got = [classes(straight(f, c)) for c in cams]
    except OSError:
        return None, "a photo is missing"
    M, vis, use = overlay([g[0] for g in got])
    Ps = [shift(got[k][0], a, b) for k, a, b in use]
    Cs = [shift(got[k][1].transpose(2, 0, 1), a, b).transpose(1, 2, 0) for k, a, b in use]
    org, tan, n, s0, s1, _zg, H = f
    L, gz, pad = s1 - s0, M.shape[1] - 1 / RES, PAD
    B = []
    for y0, y1, x0, x1, a in comps(M[WIN] + M[BLIND] + .6 * M[SHOP] > .45):
        h, w = (y1 - y0) * RES, (x1 - x0) * RES
        if a * RES * RES >= .35 and h >= .6 and w >= .4 and a >= .5 * (y1 - y0) * (x1 - x0):
            B.append(((gz - y1) * RES, (gz - y0) * RES, x0 * RES - pad, x1 * RES - pad, a * RES * RES))
    d = place(edges(Cs, Ps, H), L, B)
    B, pad = [(a, b, c - d, e - d, s) for a, b, c, e, s in B], pad + d
    rows, A, w, sure = grid(B, vis, L, H, gz, pad)
    if not A:
        return None, "no windows to be seen"
    if sure < .7:
        return None, "windows unsure"
    if L / len(A) > 6.5 or max(np.diff([0] + A + [L])) > 7.5:
        return None, "part of it hidden"
    if any(b[0] - a[0] > 5.4 for a, b in zip(rows, rows[1:])) or H - rows[-1][1] > 4.7 or rows[0][0] > 6.8:
        return None, "a floor hidden"
    w = float(np.clip(w - .1, .75, 1.5))
    A = [a for a in A if w / 2 + .1 < a < L - w / 2 - .1]
    if not A:
        return None, "no windows to be seen"

    def part(m, x0, x1, z0, z1):
        return m[max(0, int(gz - z1 / RES)):max(0, int(gz - z0 / RES)), max(0, int((x0 + pad) / RES)):max(0, int((x1 + pad) / RES))]

    def mean(*a):
        q = part(*a)
        return float(q.mean()) if q.size else 0.
    up = np.zeros(M.shape[1:], bool)
    part(up, .2, L - .2, 3.6, H - .5)[...] = True
    wall = paint([(c.astype(float), (p[FAC] > .6) & up, up & (p[BG] < .4)) for c, p in zip(Cs, Ps)])
    best = int(np.argmax([(1 - p[BG]).mean() for p in Ps]))
    G = lab(Cs[best])
    px = G[(M[FAC] > .6) & up & (Cs[best].sum(2) > 0)]
    if wall is None or len(px) < 150:
        return None, "no wall to be seen"
    base = float(np.median(px[:, 0]))
    ledge = np.mean([mean(M[CORN] + M[DECO] * .6, a - w / 2, a + w / 2, z1 + .05, z1 + .5) for a in A for _, z1 in rows])
    ring = [part(G, x - .08, x + .08, z0 + .2, z1 - .2) for a in A for z0, z1 in rows for x in (a - w / 2 - .18, a + w / 2 + .18)]
    ring = [float(np.median(q[..., 0])) - base for q in ring if q.size]
    e = {"mid": [round(float(v), 2) for v in org + tan * (s0 + s1) / 2], "n": [round(float(v), 4) for v in n],
         "length": round(float(L), 2), "axes": [round(a, 2) for a in A], "rows": [[round(a + .05, 2), round(b - .05, 2)] for a, b in rows],
         "width": round(w, 2), "wall": wall, "surround": "ledge" if ledge > .3 else "frame" if ring and np.median(ring) > 4 else "none",
         "photos": len(use)}
    # (balconies: [axis, floor counted from the top])
    bal = [[i, len(rows) - 1 - j] for i, a in enumerate(A) for j, (z0, _) in enumerate(rows) if mean(M[BALC], a - w / 2, a + w / 2, z0 - .5, z0 + .6) > .4]
    if bal and len(bal) <= .5 * len(A) * len(rows) + 1:
        e["balconies"] = bal
    O = ground_floor(M, L, min(4.4, rows[0][0] - .4), gz, pad)
    e.update(details(M, Cs, Ps, part, up, wall, L, rows, A, w, pad))
    if "trim" in e and e["surround"] == "none":
        e["surround"] = "frame"
    if O and 1 - mean(M[BG], .3, L - .3, .8, 2.8) > .55 and sum((q[2:] or [1.1])[0] for q in O) > .14 * L:
        e["ground"] = O
    return e, None


def sees(s, c, p, n):
    """Nothing of the city model between the photo and the front."""
    a = p + n
    d = c[1][:2] - a
    L = max(np.hypot(*d), 1e-6)
    return bool((s(*(a + d / L * np.arange(0, L, .5)[:, None]).T) < c[1][2] + 1.0).all())


def choose(f, s, cams):
    """The photos that show the front best, best first."""
    org, tan, n, s0, s1 = f[:5]
    m, o = org + tan * (s0 + s1) / 2, []
    for i, c in enumerate(cams):
        d = c[1][:2] - m
        D = np.hypot(*d)
        a = d @ n
        if D < NEAR_M and a > 2.5 and a / D > .45:
            o.append((D * D / a + max(0, 6 - a) * 2, i))
    out = []
    for _, i in sorted(o):
        if sees(s, cams[i], m, n):
            out.append(cams[i])
            if len(out) == PHOTOS:
                break
    return out


def few(job):
    """Some fronts of one batch: [(recipe, why)]."""
    k, fs, cams = job
    s, out = solid(k), []
    for f in fs:
        f = (np.array(f[:2]), np.array(f[2:4]), np.array(f[4:6]), *f[6:])
        got = choose(f, s, cams)
        out.append(front((f, got)) if got else (None, "no photo of it"))
    return out


# ------------------------------------------------------------------ everything
def photos():
    """{id: record} of the 360 photos with a pose, with their folder; and x, y."""
    root = next((d for d in PHOTO_DIRS if os.path.isfile(os.path.join(d, "photos.jsonl"))), None)
    if not root:
        sys.exit("No city photos yet: run fetch_city_photos.bat first.")
    out = {}
    with open(os.path.join(root, "photos.jsonl"), encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("is_pano") and d.get("computed_rotation") and d.get("computed_geometry"):
                out[d["id"]] = d
    lo, la = np.array([d["computed_geometry"]["coordinates"] for d in out.values()]).T
    return root, list(out.values()), np.column_stack(vpt.to_local(la, lo))


def written(folder):
    """The street fronts of the last facade build by batch, None when it did not write them down."""
    out = [gf._json(p).get("fronts") for p in sorted(glob.glob(os.path.join(folder, "gf_batch_*.json")))]
    return None if not out or None in out else [v for v in out if v]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 2)), help="processes at once")
    ap.add_argument("--again", action="store_true", help="read the skylines anew as well")
    ap.add_argument("--fronts", default=os.path.join(gf.lod2_dir(), gf.SUBDIR), help="folder of the last facade build")
    ap.add_argument("--out", default=os.path.join(CITY, "vilnius_facade_recipes_photos.json"))
    a = ap.parse_args()
    B = written(a.fronts)
    if B is None:
        print("First the houses are built once, to know where every front stands (about 5 minutes)\n", flush=True)
        if subprocess.call([sys.executable, os.path.join(HERE, "vilnius_facades.py"), "--tier1"]):
            sys.exit("The houses could not be built.")
        B = written(a.fronts)
    if not B:
        sys.exit("No street fronts found in the last facade build.")
    os.makedirs(WORK, exist_ok=True)
    root, P, xy = photos()
    mid = [np.array([[f[0] + f[2] * (f[6] + f[7]) / 2, f[1] + f[3] * (f[6] + f[7]) / 2] for f in v]) for v in B]
    near, boxes = [], []
    for m in mid:
        i = np.flatnonzero(((xy > m.min(0) - NEAR_M) & (xy < m.max(0) + NEAR_M)).all(1))
        near.append([j for j in i if np.hypot(*(m - xy[j]).T).min() < NEAR_M])
        boxes.append([float(v) for v in (*(m.min(0) - 115), *(m.max(0) + 115))])
    use = sorted({j for v in near for j in v})
    print(f"{sum(map(len, B)):,} street fronts, {len(use):,} photos near them, {a.jobs} at once", flush=True)
    store, sky = os.path.join(WORK, "skylines.npz"), {}
    if os.path.isfile(store) and not a.again:
        with np.load(store) as z:
            sky = {k: z[k] for k in z.files}
    home = {}                                                      # each photo is settled in one batch
    for k, v in enumerate(near):
        for j in v:
            home.setdefault(j, k)

    def save():
        with open(store + ".part", "wb") as f:
            np.savez(f, **sky)
        os.replace(store + ".part", store)
    with Pool(a.jobs) as pool:
        todo = [(P[j]["id"], os.path.join(root, P[j]["file"]), P[j]["computed_rotation"]) for j in use if P[j]["id"] not in sky]
        print(f"\nSTEP 1 of 3  The skyline in each photo ({len(use) - len(todo):,} are done already)", flush=True)
        if todo:
            with Progress(len(todo), parallel=True) as bar:
                bar.start("photos")
                try:
                    for i, (pid, q) in enumerate(pool.imap_unordered(skyline, todo, 4), 1):
                        sky[pid] = q if q is not None else np.zeros((0, 3), np.float32)
                        bar.done("photos looked at" if i % 1000 == 0 else None)
                        if i % 2000 == 0:
                            save()
                finally:
                    save()
        print("\nSTEP 2 of 3  Where each photo really stands", flush=True)
        at = {}
        for j in use:
            la, lo = vpt.from_local(*xy[j])
            at[j] = [float(xy[j][0]), float(xy[j][1]), float(vpt.ground(float(la), float(lo))) + 2.4]
        ok = [j for j in use if len(sky[P[j]["id"]]) >= 30]
        with Progress(len(B) + 2 * len(ok), parallel=True) as bar:
            bar.start("roofs of the city model")
            for _ in pool.imap_unordered(make_solid, list(enumerate(boxes))):
                bar.done()
            bar.start("photos put in place, first round")
            ok.sort(key=lambda j: home[j])
            one = {}
            for pid, r in pool.imap_unordered(settle, [(home[j], P[j]["id"], at[j], sky[P[j]["id"]], (0, 0, 0), .0004) for j in ok], 8):
                one[pid] = r
                bar.done()
            # second round: neighbours of the same drive are off by about the same
            bar.start("photos put in place, second round")
            drive = collections.defaultdict(list)
            for j in ok:
                if one[P[j]["id"]][4] > .5:
                    drive[P[j]["sequence"]].append(j)
            jobs = []
            for j in ok:
                nb = [i for i in drive[P[j]["sequence"]] if np.hypot(*(xy[i] - xy[j])) < 45]
                pr = tuple(np.median([one[P[i]["id"]][:3] for i in nb], 0)) if len(nb) >= 3 else (0, 0, 0)
                jobs.append((home[j], P[j]["id"], at[j], sky[P[j]["id"]], pr, .002 if len(nb) >= 3 else .0006))
            two = {}
            for pid, r in pool.imap_unordered(settle, jobs, 8):
                two[pid] = r
                bar.done()
        cams = {j: (os.path.join(root, P[j]["file"]), np.array(at[j]) + two[P[j]["id"]][:3],
                    turned(rot(P[j]["computed_rotation"]), two[P[j]["id"]][3])) for j in ok if two[P[j]["id"]][4] > .4}
        print(f"  {len(cams):,} of {len(use):,} photos could be placed well")
        print("\nSTEP 3 of 3  Reading the fronts", flush=True)
        jobs = []
        for k, v in enumerate(B):
            c = [(j, cams[j]) for j in near[k] if j in cams]
            for i in range(0, len(v), 6):
                m = mid[k][i:i + 6]
                jobs.append((k, v[i:i + 6], [q for j, q in c if np.hypot(*(m - q[1][:2]).T).min() < NEAR_M]))
        out, why = [], collections.Counter()
        with Progress(sum(map(len, B)), parallel=True) as bar:
            bar.start("fronts")
            for got in pool.imap_unordered(few, jobs):
                for e, w in got:
                    out += [e] if e else []
                    why[w or "read"] += 1
                    n = sum(why.values())
                    bar.done(f"fronts, {len(out):,} read" if n % 500 == 0 else None)
    out.sort(key=lambda e: e["mid"])
    gf._write(a.out, json.dumps({"source": "read from Mapillary street photos, (c) Mapillary contributors, CC BY-SA 4.0",
                                 "fronts": out}, separators=(",", ":")).encode())
    for p in glob.glob(os.path.join(WORK, "solid_*.npz")):
        try:
            os.remove(p)
        except OSError:
            pass
    print(f"\n  {len(out):,} of {sum(why.values()):,} fronts read; the others stay as they are: "
          + ", ".join(f"{n:,} {w}" for w, n in why.most_common() if w != "read"))


if __name__ == "__main__":
    main()
