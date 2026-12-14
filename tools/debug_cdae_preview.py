#!/usr/bin/env python3
"""Offline 3D CDAE/DAE Orthographic & UV Inspector (zero runtime / revisit.code_key impact).

CLI:
  python tools/debug_cdae_preview.py --mesh <path_to_cdae_or_dae> --out tmp/debug_plots/<name>_ortho.png [--sign-z 4.47]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "server"))

import cdae  # noqa: E402

SLOT_COLORS = [
    (165, 175, 185),  # slot 0 (pole / housing)
    (60, 225, 165),   # slot 1 (lens / base)
    (255, 110, 90),   # slot 2 (emissive lens)
    (245, 220, 75),   # slot 3 (backplate / extra)
]


def _load_cdae(path: Path):
    obj = cdae.decode(path.read_bytes())
    mats = [m["name"] if isinstance(m, dict) else str(m) for m in obj.get("materials", [])]
    m0 = obj["meshes"][0]
    vb = m0["verts"]
    v = np.frombuffer(vb[2] if isinstance(vb, tuple) else vb, dtype=np.float32).reshape(-1, 3).copy()
    # Align X to bounds[0] if node-shifted (like s_trafficlight_boom_sn)
    b = obj.get("bounds", [])
    if len(b) == 6 and abs(float(v[:, 0].min()) - float(b[0])) > 0.5:
        v[:, 0] += float(b[0]) - float(v[:, 0].min())
    tb = m0.get("tverts")
    uv = np.frombuffer(tb[2] if isinstance(tb, tuple) else tb, dtype=np.float32).reshape(-1, 2) if tb else np.zeros((len(v), 2), np.float32)
    pb = m0["primitives"]
    prims = np.frombuffer(pb[2] if isinstance(pb, tuple) else pb, dtype=np.int32).reshape(-1, 3)
    ib = m0["indices"]
    idx = np.frombuffer(ib[2] if isinstance(ib, tuple) else ib, dtype=np.uint16)

    by_slot: dict[int, list[tuple[int, int, int]]] = {}
    for st, ne, mi in prims:
        sid = int(mi) & 0x0FFFFFFF
        tri_idx = idx[st : st + ne].reshape(-1, 3)
        by_slot.setdefault(sid, []).append(tri_idx)
    tris_by_slot = {sid: np.vstack(lst) for sid, lst in by_slot.items()}
    return v, uv, mats, tris_by_slot


def render_ortho_uv(mesh_path: Path, out_path: Path, sign_z: float | None = None):
    v, uv, mats, tris_by_slot = _load_cdae(mesh_path)
    PW, PH = 800, 800
    canvas = Image.new("RGB", (PW * 2, PH * 2 + 60), (18, 20, 24))
    dc = ImageDraw.Draw(canvas)

    vmin, vmax = v.min(axis=0), v.max(axis=0)
    span = np.maximum(vmax - vmin, 0.2)

    def draw_proj(ox: int, oy: int, title: str, ax0: int, ax1: int, ruler_z: bool = False):
        panel = Image.new("RGB", (PW, PH), (26, 28, 34))
        dp = ImageDraw.Draw(panel)
        pad = 70
        s_max = float(max(span[ax0], span[ax1])) * 1.15
        c0 = 0.5 * float(vmin[ax0] + vmax[ax0])
        c1 = 0.5 * float(vmin[ax1] + vmax[ax1])

        def to_px(a, b):
            px = pad + (a - (c0 - s_max * 0.5)) / s_max * (PW - 2 * pad)
            py = PH - pad - (b - (c1 - s_max * 0.5)) / s_max * (PH - 2 * pad)
            return px, py

        # 0.5 m grid / Z ruler ticks
        if ruler_z:
            z0 = math.floor(float(vmin[ax1]) * 2.0) / 2.0
            z1 = math.ceil(float(vmax[ax1]) * 2.0) / 2.0
            z = z0
            while z <= z1 + 1e-6:
                _, gy = to_px(c0, z)
                if 30 <= gy <= PH - 20:
                    dp.line([(pad - 10, gy), (PW - pad, gy)], fill=(45, 48, 56), width=1)
                    dp.text((8, gy - 6), f"{z:.1f}m", fill=(150, 160, 175))
                z += 0.5

        for sid, tris in sorted(tris_by_slot.items()):
            col = SLOT_COLORS[sid % len(SLOT_COLORS)]
            pts = v[tris]
            for tri in pts:
                p0 = to_px(float(tri[0, ax0]), float(tri[0, ax1]))
                p1 = to_px(float(tri[1, ax0]), float(tri[1, ax1]))
                p2 = to_px(float(tri[2, ax0]), float(tri[2, ax1]))
                dp.line([p0, p1, p2, p0], fill=col, width=1)

        # Optional KET sign 0.60 x 0.60 m clearance overlay
        if ruler_z and sign_z is not None:
            sx0, sy0 = to_px(-0.30, sign_z - 0.30)
            sx1, sy1 = to_px(0.30, sign_z + 0.30)
            dp.rectangle([sx0, sy1, sx1, sy0], outline=(80, 180, 255), width=3)
            dp.text((sx1 + 6, sy1), f"KET Sign z={sign_z:.2f}m (0.6x0.6m)", fill=(120, 210, 255))

        dp.text((12, 10), title, fill=(235, 240, 245))
        # Per-slot bounding box summary
        y_txt = 30
        for sid, tris in sorted(tris_by_slot.items()):
            sv = v[tris.ravel()]
            mn = mats[sid] if sid < len(mats) else f"slot_{sid}"
            col = SLOT_COLORS[sid % len(SLOT_COLORS)]
            dp.text((12, y_txt), f"[{sid}] {mn}: z=[{sv[:,2].min():.2f},{sv[:,2].max():.2f}]", fill=col)
            y_txt += 16
        canvas.paste(panel, (ox, oy))

    import math
    draw_proj(0, 0, f"1. Front (X-Z) | {mesh_path.name}", 0, 2, ruler_z=True)
    draw_proj(PW, 0, "2. Side (Y-Z)", 1, 2, ruler_z=True)
    draw_proj(0, PH, f"3. Top (X-Y) | x=[{vmin[0]:.2f},{vmax[0]:.2f}] y=[{vmin[1]:.2f},{vmax[1]:.2f}]", 0, 1, ruler_z=False)

    # 4. UV-over-Atlas panel
    uv_panel = Image.new("RGB", (PW, PH), (20, 22, 26))
    du = ImageDraw.Draw(uv_panel)
    pad = 60
    du.rectangle([pad, pad, PW - pad, PH - pad], outline=(90, 96, 110), width=2)
    for sid, tris in sorted(tris_by_slot.items()):
        col = SLOT_COLORS[sid % len(SLOT_COLORS)]
        u_tris = uv[tris]
        for tri in u_tris:
            pts = [(pad + float(u % 1.0) * (PW - 2 * pad), pad + float(1.0 - (vv % 1.0)) * (PH - 2 * pad)) for u, vv in tri]
            du.line([pts[0], pts[1], pts[2], pts[0]], fill=col, width=1)
    du.text((12, 10), "4. UV Wireframe per Material Slot [0..1]", fill=(235, 240, 245))
    canvas.paste(uv_panel, (PW, PH))

    dc.text((16, PH * 2 + 18), f"CDAE Ortho/UV Inspector | {mesh_path.name} | Materials: {mats} | Bounds: {[round(float(x),2) for x in [*vmin, *vmax]]}", fill=(220, 230, 240))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"Saved 4-panel CDAE ortho/UV preview -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sign-z", type=float, default=None)
    a = ap.parse_args()
    render_ortho_uv(a.mesh, a.out, sign_z=a.sign_z)


if __name__ == "__main__":
    main()
