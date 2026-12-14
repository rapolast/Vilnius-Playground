"""Small numpy z-buffer renderer for P3-A before/after previews (no GPU, no Blender).

render(meshes, eye, target, w, h, fov) -> RGB uint8. A mesh: dict(P (n,3), T (m,3), colour: (m,3) per triangle,
or UV (n,2) + tex (H,W,3) for per-pixel texture lookups). Simple lambert + sky ambient shading.
"""
import math

import numpy as np


def look_at(eye, target, up=(0, 0, 1)):
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return r, u, f


def render(meshes, eye, target, w=1600, h=900, fov=55.0, sun=(0.35, -0.5, 0.8), bg=(200, 214, 230)):
    eye = np.asarray(eye, float)
    r, u, f = look_at(eye, target)
    fpx = 0.5 * w / math.tan(math.radians(fov) / 2)
    img = np.empty((h, w, 3), np.float64)
    img[:] = bg
    zb = np.full((h, w), np.inf)
    sun = np.asarray(sun, float) / np.linalg.norm(sun)
    for m in meshes:
        P = np.asarray(m["P"], float)
        T = np.asarray(m["T"], np.int64)
        if not len(T):
            continue
        rel = P - eye
        cx, cy, cz = rel @ r, rel @ u, rel @ f
        ok_v = cz > 0.5
        sx = w / 2 + fpx * cx / np.where(ok_v, cz, 1)
        sy = h / 2 - fpx * cy / np.where(ok_v, cz, 1)
        A, B, C = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
        n = np.cross(B - A, C - A)
        nl = np.linalg.norm(n, axis=1, keepdims=True)
        n = n / np.maximum(nl, 1e-9)
        n *= np.where((n @ f)[:, None] > 0, -1, 1)          # face the camera (double-sided)
        shade = 0.45 + 0.55 * np.clip(n @ sun, 0, 1)
        col = m.get("colour")
        UV, tex = m.get("UV"), m.get("tex")
        keep = ok_v[T].all(1)
        X, Y, Z = sx[T], sy[T], cz[T]
        keep &= (X.max(1) >= 0) & (X.min(1) < w) & (Y.max(1) >= 0) & (Y.min(1) < h)
        for i in np.where(keep)[0]:
            x, y, z = X[i], Y[i], Z[i]
            x0, x1 = max(int(x.min()), 0), min(int(x.max()) + 1, w - 1)
            y0, y1 = max(int(y.min()), 0), min(int(y.max()) + 1, h - 1)
            if x1 < x0 or y1 < y0 or (x1 - x0) * (y1 - y0) > 400000:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            d = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
            if abs(d) < 1e-9:
                continue
            l0 = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / d
            l1 = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / d
            l2 = 1 - l0 - l1
            ins = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
            if not ins.any():
                continue
            iz = l0 / z[0] + l1 / z[1] + l2 / z[2]
            zz = 1 / np.where(iz > 0, iz, 1e-9)
            sub = zb[y0:y1 + 1, x0:x1 + 1]
            win = ins & (zz < sub - m.get("bias", 0.0))
            if not win.any():
                continue
            sub[win] = zz[win]
            if tex is not None:
                tri = T[i]
                uvz = (l0[..., None] * UV[tri[0]] / z[0] + l1[..., None] * UV[tri[1]] / z[1]
                       + l2[..., None] * UV[tri[2]] / z[2]) * zz[..., None]
                th, tw = tex.shape[:2]
                tc = np.clip((uvz[..., 0] * tw).astype(int), 0, tw - 1)
                tr = np.clip(((1 - uvz[..., 1]) * th).astype(int), 0, th - 1)
                c = tex[tr, tc].astype(float) * shade[i]
                img[y0:y1 + 1, x0:x1 + 1][win] = c[win]
            else:
                img[y0:y1 + 1, x0:x1 + 1][win] = np.asarray(col[i], float) * shade[i]
    # distance haze
    fog = np.clip((zb - 150) / 900, 0, 0.6)
    fog[~np.isfinite(zb)] = 0
    img = img * (1 - fog[..., None]) + np.asarray(bg, float) * fog[..., None]
    return img.clip(0, 255).astype(np.uint8)


def grid_mesh(X, Y, Z, colour=(150, 160, 130)):
    h, w = Z.shape
    vid = np.arange(h * w).reshape(h, w)
    a, b, c, d = vid[:-1, :-1].ravel(), vid[:-1, 1:].ravel(), vid[1:, 1:].ravel(), vid[1:, :-1].ravel()
    T = np.vstack((np.column_stack((a, b, c)), np.column_stack((a, c, d))))
    ok = np.isfinite(Z.ravel())[T].all(1)
    T = T[ok]
    P = np.column_stack((X.ravel(), Y.ravel(), np.nan_to_num(Z.ravel())))
    col = np.tile(np.asarray(colour, float), (len(T), 1))
    return {"P": P, "T": T, "colour": col}
