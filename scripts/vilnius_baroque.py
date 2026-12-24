#!/usr/bin/env python3
"""A kit of parts for Vilnius's Baroque churches: walls with deep windows, pilasters, swept cornices, urns, helmets.

Everything is authored in a church's own frame (u along the nave, v across it, z in metres above sea level). A wall
follows a Path: (s along it, z up, d out of it). Used by build_st_catherine.py; the next church takes the same parts.
The two details of a piece follow vilnius_ground_floor.Mesh: far=False near only, True both, FAR (2) from afar only.
"""
import math

import numpy as np

import vilnius_ground_floor as gf

FAR = gf.FAR
GLASS = "vilnius_church_glass"
MATS = [gf.M_PLASTER, gf.M_STONE, gf.M_CLAY, gf.M_METAL, gf.M_FLAT, GLASS]
SMOOTH = math.radians(32)       # a bend of a path softer than this is a curve: shaded round


class Mesh:
    """Convex faces with a normal a corner; corners in any turning sense, the normals say which side is out."""

    def __init__(self):
        self.P, self.N, self.UV, self.C, self.M, self.F = [], [], [], [], [], []

    def face(self, p, n, col, mat, far=True, uv=None):
        p, n = np.asarray(p, np.float64), np.asarray(n, np.float64)
        if n.ndim == 1:
            n = np.repeat(n[None], len(p), 0)
        a = np.zeros(3)
        for i in range(1, len(p) - 1):
            a += np.cross(p[i] - p[0], p[i + 1] - p[0])
        if np.linalg.norm(a) < 2e-6:
            return
        if a @ n.mean(0) < 0:
            p, n = p[::-1], n[::-1]
            uv = None if uv is None else np.asarray(uv)[::-1]
        if uv is None:                                      # laid flat on the face, upright on a wall
            m = a / np.linalg.norm(a)
            if abs(m[2]) > 0.97:
                h, w = np.array([1., 0, 0]), np.array([0, 1., 0])
            else:
                h = np.cross([0, 0, 1.], m)
                h /= np.linalg.norm(h)
                w = np.cross(m, h)
            uv = np.c_[p @ h, p @ w]
        self.P.append(p)
        self.N.append(n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12))
        self.UV.append(np.asarray(uv, np.float64) / gf.SCALE.get(mat, (1.0, 1.0)))
        self.C.append(np.repeat((np.asarray(col, np.float64) / gf.REF.get(mat, 1.0))[None], len(p), 0))
        self.M.append(MATS.index(mat))
        self.F.append(int(far))

    def ntris(self, far=False):
        return sum(len(p) - 2 for p, f in zip(self.P, self.F) if (f if far else f != FAR))

    def arrays(self, far, frame):
        """frame: (origin xy, u axis, v axis) of the church on the city grid."""
        k = [i for i in range(len(self.P)) if (self.F[i] if far else self.F[i] != FAR)]
        O, eu, ev = (np.asarray(x, np.float64) for x in frame)
        P, N = np.vstack([self.P[i] for i in k]), np.vstack([self.N[i] for i in k])
        G = np.c_[O + P[:, :1] * eu + P[:, 1:2] * ev, P[:, 2]]
        GN = np.c_[N[:, :1] * eu + N[:, 1:2] * ev, N[:, 2]]
        turn = eu[0] * ev[1] - eu[1] * ev[0] < 0            # a mirrored frame turns the corners round
        T, M, at = [], [], 0
        for i in k:
            n = len(self.P[i])
            for j in range(1, n - 1):
                T.append((at, at + j + 1, at + j) if turn else (at, at + j, at + j + 1))
                M.append(self.M[i])
            at += n
        C = np.clip(np.vstack([self.C[i] for i in k]) * 255 + .5, 0, 255).astype(np.uint8)
        return {"positions": G, "normals": GN, "tris": np.array(T, np.int64), "uvs": np.vstack([self.UV[i] for i in k]),
                "colors": np.c_[C, np.full(len(C), 255, np.uint8)], "tri_materials": np.array(M, np.int64)}


class Path:
    """A wall's line on the ground; `inside`: a point behind the wall."""

    def __init__(self, pts, inside, closed=False):
        self.p = np.asarray(pts, np.float64)
        self.closed = closed
        q = np.vstack([self.p, self.p[:1]]) if closed else self.p
        d = np.diff(q, axis=0)
        self.len = np.hypot(*d.T)
        self.S = np.r_[0, np.cumsum(self.len)]
        self.L = self.S[-1]
        t = d / self.len[:, None]
        n = np.c_[-t[:, 1], t[:, 0]]
        side = np.sum(((q[:-1] + q[1:]) / 2 - np.asarray(inside, np.float64)) * n * self.len[:, None])
        self.q, self.t, self.n = q, t, n * (1 if side > 0 else -1)
        m = len(d)
        self.mitre, self.shade = np.zeros((m + 1, 2)), np.zeros((m, 2, 2))
        self.shade[:, 0] = self.shade[:, 1] = self.n
        for i in range(m + 1):
            a, b = (i - 1) % m, i % m
            if not closed and i in (0, m):
                a = b = min(i, m - 1)
            x = self.n[a] + self.n[b]
            self.mitre[i] = x / max(0.15, x @ self.n[a])
            if a != b and math.acos(np.clip(self.n[a] @ self.n[b], -1, 1)) < SMOOTH:
                x = x / np.linalg.norm(x)
                if self.len[a] < 1.6:
                    self.shade[a, 1] = x
                if self.len[b] < 1.6:
                    self.shade[b, 0] = x

    def at(self, s, d, hint=None):
        """(u, v) at s along and d out; hint: a place on the edge meant, for its shading normal."""
        if self.closed:
            k = math.floor(((s if hint is None else hint) - 1e-9) / self.L)
            s, hint = s - k * self.L, None if hint is None else hint - k * self.L
        x = s if hint is None else hint
        i = int(np.clip(np.searchsorted(self.S, x, "right") - 1, 0, len(self.len) - 1))
        w = np.clip((s - self.S[i]) / self.len[i], 0, 1)
        n = self.shade[i, 0] * (1 - w) + self.shade[i, 1] * w
        for j in (i, i + 1):
            if abs(s - self.S[j]) < 1e-6:
                return self.q[j] + self.mitre[j] * d, n
        return self.q[i] + self.t[i] * (s - self.S[i]) + self.n[i] * d, n

    def cuts(self, a, b):
        """a, the bends between, b."""
        s = [x + k * self.L for k in ((-1, 0, 1) if self.closed else (0,)) for x in self.S]
        return [a] + sorted({round(x, 6) for x in s if a + 1e-4 < x < b - 1e-4}) + [b]


# --- outlines of openings and panels: rows of (s, lowest z, highest z) from left to right --------------------------------
def outline(s0, s1, z0, z1, head="flat", rise=0.0, n=8, foot=0.0):
    """head: flat | arch (half round or rise) | notch (corners cut in a small quarter, foot too)."""
    c, w = (s0 + s1) / 2, (s1 - s0) / 2
    if head == "arch":
        h = rise or w
        if abs(h - w) < 1e-6:
            x = -np.cos(np.linspace(0, math.pi, n + 1)) * w
            z = np.sqrt(np.maximum(0, w * w - x * x))
        else:
            r = (w * w + h * h) / (2 * h)
            x = np.linspace(-w, w, n + 1)
            z = np.sqrt(r * r - x * x) - (r - h)
        return [(c + a, z0, z1 - h + b) for a, b in zip(x, z)]
    if head == "notch":
        r, t = rise or 0.2, np.linspace(0, math.pi / 2, 4)
        x, z = r * np.sin(t), r * (1 - np.cos(t)) * 0 + r * np.cos(t)       # a quarter bitten out of the corner
        f = z if foot else z * 0
        left = [(s0 + a, z0 + q, z1 - b) for a, b, q in zip(x, z, f)]
        return left + [(s0 + s1 - a, lo, hi) for a, lo, hi in left[::-1]]
    return [(s0, z0, z1), (s1, z0, z1)]


def _lohi(shape, s):
    x = [p[0] for p in shape]
    return float(np.interp(s, x, [p[1] for p in shape])), float(np.interp(s, x, [p[2] for p in shape]))


def loop(shape):
    """Its corners once round: along the top, back along the foot."""
    return [(s, hi) for s, _lo, hi in shape] + [(s, lo) for s, lo, _hi in shape[::-1]]


class Kit:
    def __init__(self, mesh, path):
        self.m, self.w = mesh, path

    def pt(self, s, z, d, hint=None):
        q, n = self.w.at(s, d, hint)
        return [*q, z], [*n, 0.0]

    def quads(self, sz, d, col, mat, far, hint):
        a = [self.pt(s, z, d, hint) for s, z in sz]
        uv = [(s, z) for s, z in sz]
        self.m.face([x[0] for x in a], [x[1] for x in a], col, mat, far, uv)

    def fill(self, shape, d, col, mat, far=True):
        self.wall(None, d, col, mat, [], far, shape)

    def wall(self, box, d, col, mat, holes=(), far=True, shape=None):
        """A field s0, s1, z0, z1 (or a shape) with the holes' shapes left open."""
        shape = shape or [(box[0], box[2], box[3]), (box[1], box[2], box[3])]
        a, b = shape[0][0], shape[-1][0]
        xs = set(self.w.cuts(a, b)) | {p[0] for p in shape}
        for h in holes:
            xs |= {p[0] for p in h if a < p[0] < b}
        xs = sorted(xs)
        xs = [x for i, x in enumerate(xs) if i == 0 or x - xs[i - 1] > 1e-5]
        for x0, x1 in zip(xs[:-1], xs[1:]):
            m = (x0 + x1) / 2
            lo, hi = [_lohi(shape, x) for x in (x0, x1)], []
            for h in holes:
                if h[0][0] < m < h[-1][0]:
                    hi.append([_lohi(h, x) for x in (x0, x1)])
            hi.sort(key=lambda h: h[0][0] + h[1][0])
            z = (lo[0][0], lo[1][0])
            for h in hi + [[(lo[0][1], 0), (lo[1][1], 0)]]:
                top = (h[0][0], h[1][0])
                if top[0] - z[0] > 1e-4 or top[1] - z[1] > 1e-4:
                    self.quads([(x0, z[0]), (x1, z[1]), (x1, top[1]), (x0, top[0])], d, col, mat, far, m)
                z = (h[0][1], h[1][1])

    def between(self, a, da, b, db, col, mat, far=False, inward=True):
        """The strip from one outline to another of as many corners (a reveal, a frame's face, its outer edge)."""
        A, B = loop(a), loop(b)
        cs, cz = np.mean([p[0] for p in A]), np.mean([p[1] for p in A])
        for i in range(len(A)):
            j = (i + 1) % len(A)
            f = [(A[i], da), (A[j], da), (B[j], db), (B[i], db)]
            p = [self.pt(s, z, d, cs)[0] for (s, z), d in f]
            q, n = self.w.at(cs, 0)
            if abs(da - db) < 0.02:
                nn = [*n, 0.0]
            else:                                           # sideways: to the middle of the hole, or away from it
                g = np.array(self.pt(cs, cz, 0)[0]) - np.mean(p, 0)
                g -= np.array([*n, 0]) * (g @ np.array([*n, 0]))
                e = np.cross(np.subtract(p[1], p[0]), np.subtract(p[3], p[0]))
                if np.linalg.norm(e) < 1e-7:
                    e = np.cross(np.subtract(p[2], p[1]), np.subtract(p[3], p[1]))
                nn = e if (e @ g > 0) == inward else -e
            if np.linalg.norm(nn) > 1e-9:
                self.m.face(p, nn, col, mat, far)

    def box(self, s0, s1, z0, z1, d0, d1, col, mat, far=False, top=True, bottom=True, ends=True):
        self.wall((s0, s1, z0, z1), d1, col, mat, far=far)
        self.sides(s0, s1, [(d0, z0), (d1, z0)] if bottom else [], col, mat, far)
        self.sides(s0, s1, [(d1, z1), (d0, z1)] if top else [], col, mat, far)
        if ends:
            self.ends(s0, s1, [(d1, z0), (d1, z1)], d0, col, mat, far)

    def sides(self, s0, s1, prof, col, mat, far):
        """The profile's lines (d, z), foot to top, drawn along the wall."""
        if len(prof) < 2:
            return
        xs = self.w.cuts(s0, s1)
        for x0, x1 in zip(xs[:-1], xs[1:]):
            m = (x0 + x1) / 2
            for (da, za), (db, zb) in zip(prof[:-1], prof[1:]):
                f = [(x0, za, da), (x1, za, da), (x1, zb, db), (x0, zb, db)]
                p = [self.pt(*g, m) for g in f]
                nz, nd = da - db, zb - za
                l = math.hypot(nz, nd)
                if l < 1e-6:
                    continue
                run = np.r_[0, l]
                self.m.face([x[0] for x in p], [[x[1][0] * nd / l, x[1][1] * nd / l, nz / l] for x in p], col, mat, far,
                            [(x0, za), (x1, za), (x1, za + run[1]), (x0, za + run[1])])

    def ends(self, s0, s1, prof, d0, col, mat, far):
        for s, sg in ((s0, -1), (s1, 1)):
            if self.w.closed and s1 - s0 > self.w.L - 1e-3:
                return
            q, _n = self.w.at(s, 0, s - sg * 1e-3)
            q2, _n = self.w.at(s - sg * 0.01, 0, s - sg * 0.01)
            t = [*(q - q2), 0.0]
            for (da, za), (db, zb) in zip(prof[:-1], prof[1:]):
                if zb - za > 1e-5:
                    self.m.face([self.pt(s, z, d, s - sg * 1e-3)[0] for z, d in ((za, d0), (za, da), (zb, db), (zb, d0))],
                                t, col, mat, far)

    def cornice(self, s0, s1, prof, col, mat, over=(), step=0.12, d0=0.0, cap=None):
        """A moulding along the wall that steps out over the pilasters `over` [(a, b)]. From afar: a plain band.
        cap: (colour, material) of its sloped top sheet."""
        xs, runs = s0, []
        for a, b in sorted(over):
            a, b = max(a, s0), min(b, s1)
            if b <= a:
                continue
            if a > xs + 1e-3:
                runs.append((xs, a, 0.0))
            runs.append((a, b, step))
            xs = b
        if s1 > xs + 1e-3:
            runs.append((xs, s1, 0.0))
        for a, b, e in runs:
            p = [(d + d0 + e if d > 0 else 0.0, z) for d, z in prof]
            body = p if cap is None else p[:-1]
            self.sides(a, b, body, col, mat, False)
            if cap is not None:
                self.sides(a, b, p[-2:], cap[0], cap[1], False)
            if len(runs) > 1 or not self.w.closed:
                self.ends(a, b, p, d0 - 0.02, col, mat, False)
        dm, z0, z1 = max(p[0] for p in prof), prof[0][1], prof[-1][1]
        zm = next(z for d, z in prof if d > 0.55 * dm)
        far = [(d0 + .02, z0), (d0 + .02, zm - .01), (d0 + dm, zm), (d0 + dm, z1 - .1), (0, z1)]
        self.sides(s0, s1, far, col, mat, FAR)
        self.ends(s0, s1, far[1:-1], d0, col, mat, FAR)

    def pilaster(self, s0, s1, z0, z1, d, col, mat, cap=None, base=0.0, d0=0.0):
        """base: height of its foot moulding. cap: (height, colour, material) of a carved leaf capital on its top."""
        top = z1 - (cap[0] if cap else 0)
        self.box(s0, s1, z0, top, d0, d0 + d, col, mat, far=True, top=not cap, bottom=False)
        if base:
            self.box(s0 - .05, s1 + .05, z0, z0 + base * .6, d0, d0 + d + .07, col, mat, bottom=False)
            self.box(s0 - .025, s1 + .025, z0 + base * .6, z0 + base, d0, d0 + d + .035, col, mat, bottom=False)
        if cap:
            self.capital(s0, s1, top, z1, d0 + d, cap[1], cap[2], d0)

    def capital(self, s0, s1, z0, z1, d, col, mat, d0=0.0):
        h = z1 - z0
        self.box(s0 - .03, s1 + .03, z0, z0 + .12 * h, d0, d + .05, col, mat)
        self.box(s0 + .02, s1 - .02, z0 + .1 * h, z0 + .85 * h, d0, d + .02, col, mat, top=False, bottom=False, far=True)
        self.box(s0 - .1, s1 + .1, z0 + .84 * h, z1, d0, d + .14, col, mat, far=True)
        n = max(2, int(round((s1 - s0) / 0.28)))
        for row, (a, b, out) in enumerate(((.12, .5, .11), (.42, .8, .17))):
            k = n - row
            w = (s1 - s0 + .04) / n
            x0 = (s0 + s1) / 2 - k * w / 2
            for i in range(k):
                c = x0 + (i + .5) * w
                self.leaf(c, w * .46, z0 + a * h, z0 + b * h, d + .02, out, col, mat)
        for c in (s0 + .02, s1 - .02):                      # the volutes at the corners
            self.boss(c, z0 + .74 * h, .13, .14 * h + .03, d - .02, .2, col, mat, n=7, rings=2)

    def leaf(self, c, w, z0, z1, d, out, col, mat):
        zt = z0 + (z1 - z0) * .8
        P = lambda s, z, dd: self.pt(s, z, dd)[0]                                                        # noqa: E731
        _q, n = self.w.at(c, 0)
        for sg in (-1, 1):
            t = self.w.at(c + sg * .01, 0)[0] - self.w.at(c - sg * .01, 0)[0]
            t = t / (np.linalg.norm(t) + 1e-9)
            nn = [n[0] + .35 * sg * t[0], n[1] + .35 * sg * t[1], .15]
            self.m.face([P(c, z0, d + .02), P(c + sg * w, z0, d), P(c + sg * w * .9, zt, d + .04), P(c, zt, d + out)], nn, col, mat, False)
            self.m.face([P(c, zt, d + out), P(c + sg * w * .9, zt, d + .04), P(c, z1, d + out * .8)], [n[0], n[1], .8], col, mat, False)

    def boss(self, c, z, rs, rz, d, out, col, mat, n=10, rings=3, far=False):
        """A half egg on the wall: a cartouche's shield, a scroll's end."""
        q, nn = self.w.at(c, 0)
        a = [2 * math.pi * i / n for i in range(n + 1)]
        r = [math.cos(k * math.pi / 2 / rings) for k in range(rings + 1)]
        o = [math.sin(k * math.pi / 2 / rings) for k in range(rings + 1)]
        t = self.w.at(c + .01, 0)[0] - self.w.at(c - .01, 0)[0]
        t = t / (np.linalg.norm(t) + 1e-9)

        def p(k, i):
            s, zz = math.cos(a[i]) * r[k], math.sin(a[i]) * r[k]
            pos = [*(q + t * s * rs + nn * (d + out * o[k])), z + zz * rz]
            nor = [*(t * s / rs + nn * o[k] / out), zz / rz]
            return pos, nor
        for k in range(rings):
            for i in range(n):
                f = [p(k, i), p(k, i + 1), p(k + 1, i + 1), p(k + 1, i)]
                if k == rings - 1:
                    f = f[:3]
                self.m.face([x[0] for x in f], [x[1] for x in f], col, mat, far)

    def scroll(self, c, z, r, d, out, w, a0, a1, col, mat, n=10, squash=1.0):
        """A curled ribbon lying on the wall: an arc from a0 to a1 (radians), half round in section."""
        q, nn = self.w.at(c, 0)
        t = self.w.at(c + .01, 0)[0] - self.w.at(c - .01, 0)[0]
        t = t / np.linalg.norm(t)
        A = np.linspace(a0, a1, n + 1)
        sec = [(-w / 2, 0.0), (-w * .3, out), (w * .3, out), (w / 2, 0.0)]
        for a, b in zip(A[:-1], A[1:]):
            for (r0, h0), (r1, h1) in zip(sec[:-1], sec[1:]):
                f = [(a, r0, h0), (b, r0, h0), (b, r1, h1), (a, r1, h1)]
                P = [[*(q + t * math.cos(x) * (r + rr) + nn * (d + h)), z + math.sin(x) * (r + rr) * squash] for x, rr, h in f]
                mid, side = (a + b) / 2, h0 - h1
                nr = [*(t * math.cos(mid) * side + nn * (r1 - r0)), math.sin(mid) * side]
                self.m.face(P, nr, col, mat, False)

    def cartouche(self, c, z, w, h, d, col, mat, shield=None):
        self.boss(c, z, w * .3, h * .36, d, .16, shield or col, mat, n=12)
        for sg in (-1, 1):
            q0, q1 = (-.45 * math.pi, 1.0 * math.pi) if sg > 0 else (1.45 * math.pi, 0.0)
            self.scroll(c + sg * w * .33, z + h * .2, w * .15, d, .14, w * .11, q0, q1, col, mat)
            q0, q1 = (.4 * math.pi, -1.0 * math.pi) if sg > 0 else (.6 * math.pi, 2.0 * math.pi)
            self.scroll(c + sg * w * .3, z - h * .2, w * .13, d, .12, w * .1, q0, q1, col, mat, n=8)
        self.boss(c, z + h * .42, w * .16, h * .12, d, .2, col, mat, n=8, rings=2)
        self.boss(c, z - h * .42, w * .1, h * .12, d, .12, col, mat, n=8, rings=2)

    def window(self, s0, s1, z0, z1, d=0.0, head="arch", rise=0.0, frame=0.35, proud=0.07, depth=0.35, splay=0.12, sill=None,
               white=None, back=None, grid=(4, 0.45), n=8, bars=None):
        """Glass s0..s1, z0..z1 set `depth` deep in a splayed white reveal with a proud frame round it.
        Returns the hole the wall must leave. back: (colour, material); grid: (panes across, pane height)."""
        cw, cm = white
        f, e = frame, splay
        lo = frame if sill is None else sill
        r1 = rise + e * .5 if rise else 0.0
        r2 = rise + (e + f) * .6 if rise else 0.0
        inner = outline(s0, s1, z0, z1, head, rise, n)
        mid = outline(s0 - e, s1 + e, z0 - e * .7, z1 + e, head, r1, n)
        out = outline(s0 - e - f, s1 + e + f, z0 - e * .7 - lo, z1 + e + f, head, r2, n)
        bc, bm = back or ((.035, .045, .055), GLASS)
        self.fill(inner, d - depth, bc, bm, False)
        self.fill(inner if mid[0][1] == inner[0][1] else mid, d - .02, bc, bm, FAR)       # from afar flat in its frame
        self.between(mid, d + proud, inner, d - depth, cw, cm, False, True)
        self.between(mid, d + proud, out, d + proud, cw, cm, True)
        if proud > .01:
            self.between(out, d, out, d + proud, cw, cm, False, False)
        if grid:
            k, h = grid
            bc, bm = bars or ((.1, .1, .1), gf.M_FLAT)
            b, dd = .022, d - depth + .03
            for i in range(1, k):
                x = s0 + (s1 - s0) * i / k
                zl, zh = _lohi(inner, x)
                self.wall((x - b, x + b, zl, zh), dd, bc, bm, far=False)
            m = max(1, int(round((z1 - z0) / h)))
            for i in range(1, m):
                z = z0 + (z1 - z0) * i / m
                a = [s for s in np.linspace(s0, s1, 41) if _lohi(inner, s)[1] >= z]
                if len(a) > 1:
                    self.wall((a[0], a[-1], z - b, z + b), dd + .004, bc, bm, far=False)
        return out

    def louvre(self, s0, s1, z0, z1, d=0.0, frame=0.2, white=None, depth=.4, dark=(.06, .055, .055), rise=0.0, slats=True, n=8):
        """A belfry opening: a dark hole with sloping boards."""
        hole = self.window(s0, s1, z0, z1, d, "arch", rise, frame, .05, depth, .04, white=white, back=(dark, gf.M_FLAT), grid=None, n=n)
        if slats:
            inner, m = outline(s0, s1, z0, z1, "arch", rise, n), int((z1 - z0) / .32)
            for i in range(m):
                z = z0 + (i + .5) * (z1 - z0) / m
                a = [s for s in np.linspace(s0, s1, 21) if _lohi(inner, s)[1] >= z + .1]
                if len(a) > 1:
                    self.sides(a[0], a[-1], [(d - depth + .16, z - .08), (d - depth + .02, z + .1)], (.13, .12, .115), gf.M_FLAT, False)
        return hole

    def panel(self, shape, col, mat, d=0.0, deep=0.05, edge=None):
        """A sunk field; returns the hole the wall must leave."""
        self.fill(shape, d - deep, col, mat, True)
        if edge:
            self.between(shape, d, shape, d - deep, edge[0], edge[1], False, True)
        return shape


# --- free standing parts ----------------------------------------------------------------------------------------------
def lathe(m, c, prof, n, col, mat, far=True, phase=0.0, squash=(1.0, 1.0), flat=False, cap=False):
    """(r, z) from foot to top turned round c. flat: an n-sided body with sharp edges."""
    A = phase + np.arange(n + 1) * 2 * math.pi / n
    c, sq = np.asarray(c, np.float64), np.asarray(squash)
    for (r0, z0), (r1, z1) in zip(prof[:-1], prof[1:]):
        l = math.hypot(r1 - r0, z1 - z0)
        if l < 1e-6:
            continue
        nr, nz = (z1 - z0) / l, (r0 - r1) / l
        for a, b in zip(A[:-1], A[1:]):
            f = [(a, r0, z0), (b, r0, z0), (b, r1, z1), (a, r1, z1)]
            if r0 < 1e-6:
                f = f[1:]
            elif r1 < 1e-6:
                f = f[:3]
            P = [[*(c + np.array([math.cos(x), math.sin(x)]) * r * sq), z] for x, r, z in f]
            N = [[math.cos(y) * nr, math.sin(y) * nr, nz] for y in ([(a + b) / 2] * len(f) if flat else [x for x, _r, _z in f])]
            m.face(P, N, col, mat, far)
    if cap:
        r, z = prof[-1]
        m.face([[*(c + np.array([math.cos(x), math.sin(x)]) * r * sq), z] for x in A[:-1]], [0, 0, 1], col, mat, far)


def block(m, c, half, z0, z1, col, mat, far=False, turn=0.0, bottom=False):
    """A box turned `turn` radians round its middle."""
    c = np.asarray(c, np.float64)
    e = np.array([math.cos(turn), math.sin(turn)])
    g = np.array([-e[1], e[0]])
    k = [c + e * a * half[0] + g * b * half[1] for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    for i, nn in enumerate((-g, e, g, -e)):
        j = (i + 1) % 4
        m.face([[*k[i], z0], [*k[j], z0], [*k[j], z1], [*k[i], z1]], [*nn, 0], col, mat, far)
    m.face([[*p, z1] for p in k], [0, 0, 1], col, mat, far)
    if bottom:
        m.face([[*p, z0] for p in k], [0, 0, -1], col, mat, far)


def urn(m, c, z, h, col, mat, n=8):
    p = [(.16, 0), (.2, .05), (.09, .14), (.11, .2), (.27, .38), (.33, .55), (.3, .66), (.14, .74), (.17, .8), (.1, .9), (0, 1.0)]
    lathe(m, c, [(r * h, z + t * h) for r, t in p], n, col, mat, False)
    lathe(m, c, [(.1 * h, z), (.3 * h, z + .5 * h), (0, z + h)], 4, col, mat, FAR)


def cross(m, c, z, h, along, col, mat, rich=True):
    """An iron cross facing across `along`, with rays and round ends."""
    c, t = np.asarray(c, np.float64), math.atan2(along[1], along[0])
    e = np.array([math.cos(t), math.sin(t)])
    b = .035 * h ** .5
    block(m, c, (b, b), z, z + h, col, mat, True, t)
    zm = z + h * .66
    block(m, c, (h * .27, b), zm - b, zm + b, col, mat, True, t, True)
    if rich:
        for x, zz in ((-h * .27, zm), (h * .27, zm), (0, z + h)):
            lathe(m, c + e * x, [(0, zz - .1), (.085, zz - .05), (.085, zz + .05), (0, zz + .1)], 6, col, mat, False)
        for a in (.25, .75, 1.25, 1.75):                    # the rays
            d = np.array([math.cos(a * math.pi), math.sin(a * math.pi)])
            p, q = d * .06 * h, d * .19 * h
            w = np.array([-d[1], d[0]]) * b * .7
            f = [p - w, p + w, q + w * .3, q - w * .3]
            for sg in (1, -1):
                g = np.array([-e[1], e[0]]) * sg
                m.face([[*(c + e * x[0] + g * .01), zm + x[1]] for x in f], [*g, 0], col, mat, False)


def roof(m, poly, col, mat, far=True, under=None):
    """One plane of a roof, tiles running down its slope. under: thickness of the eaves drawn below it."""
    p = np.asarray(poly, np.float64)
    a = np.zeros(3)
    for i in range(1, len(p) - 1):
        a += np.cross(p[i] - p[0], p[i + 1] - p[0])
    if np.linalg.norm(a) < 1e-9:
        return
    m.face(p, a if a[2] > 0 else -a, col, mat, far)


def pipe(m, pts, w, col, mat):
    """A rain pipe through the points."""
    for a, b in zip(pts[:-1], pts[1:]):
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        d = (b - a) / np.linalg.norm(b - a)
        x = np.cross(d, [0, 0, 1.0]) if abs(d[2]) < .9 else np.array([1.0, 0, 0])
        x /= np.linalg.norm(x)
        y = np.cross(d, x)
        k = [x * w, y * w, -x * w, -y * w]
        for i in range(4):
            j = (i + 1) % 4
            m.face([a + k[i], a + k[j], b + k[j], b + k[i]], [k[i], k[j], k[j], k[i]], col, mat, False)


def encode(m, frame, name, lod_px):
    import cdae
    a, b = m.arrays(False, frame), m.arrays(True, frame)
    b.pop("normals")
    return cdae.encode(a["positions"], a["tris"], normals=a["normals"], uvs=a["uvs"], colors=a["colors"], material=list(MATS),
                       tri_materials=a["tri_materials"], object_name=name, lods=[(lod_px, b)], packed=False)
