#!/usr/bin/env python3
"""Clip baked LoD2 building skirts/basements invading Geležinio Vilko g. tunnel portals & bores.

Removes any building triangles in vilnius_chunk_-3_1.dae and vilnius_chunk_-3_0.dae
whose vertices intrude into the Geležinio Vilko tunnel clearance envelope
(Z < 101.5 m inside the twin-bore corridor + 12 m portal mouths) and deletes stale .cdae.
"""
from __future__ import annotations

import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import vilnius_paths as vp  # noqa: E402

NS_URI = "http://www.collada.org/2005/11/COLLADASchema"
NS = {"c": NS_URI}
ET.register_namespace("", NS_URI)
LOD2_OUT = Path(vp.LOD2_OUT)

# Geležinio Vilko tunnel corridor in Vilnius ENU (origin 54.6872, 25.2797)
# South portal: (-1077.8, 400.8), Center: (-1052.7, 564.4), North portal: (-1032.8, 712.4)
P_SOUTH = np.array([-1077.8, 400.8], dtype=np.float64)
P_NORTH = np.array([-1032.8, 712.4], dtype=np.float64)
PORTAL_PAD_M = 12.0
HALF_WIDTH_M = 16.0       # covers both northbound & southbound bores + shoulder
CEILING_CLEAR_Z = 101.5   # tunnel floor ~96.0 m + 5.5 m clearance


def in_gv_tunnel_envelope(pts3: np.ndarray) -> bool:
    """True if any vertex of triangle `pts3` (3, 3) intrudes into the GV tunnel clearance envelope."""
    if float(pts3[:, 2].min()) >= CEILING_CLEAR_Z:
        return False
    axis = P_NORTH - P_SOUTH
    L = float(np.hypot(axis[0], axis[1]))
    u = axis / L
    n = np.array([-u[1], u[0]], dtype=np.float64)
    rel = pts3[:, :2] - P_SOUTH
    s = rel @ u
    lat = np.abs(rel @ n)
    inside = (s >= -PORTAL_PAD_M) & (s <= L + PORTAL_PAD_M) & (lat <= HALF_WIDTH_M) & (pts3[:, 2] < CEILING_CLEAR_Z)
    return bool(inside.any())


def clip_chunk(fname: str) -> int:
    dae = LOD2_OUT / fname
    if not dae.exists():
        print(f"SKIP missing {fname}")
        return 0
    tree = ET.parse(dae)
    root = tree.getroot()
    mesh = root.find(".//c:geometry/c:mesh", NS)
    pos = None
    for src in mesh.findall("c:source", NS):
        if "position" in src.attrib.get("id", "").lower():
            pos = np.fromstring(src.find("c:float_array", NS).text, sep=" ", dtype=np.float64).reshape(-1, 3)
            break
    if pos is None:
        return 0

    removed = 0
    for te in mesh.findall("c:triangles", NS) + mesh.findall("c:polylist", NS):
        inps = te.findall("c:input", NS)
        stride = max((int(inp.attrib.get("offset", 0)) for inp in inps), default=0) + 1
        v_off = next((int(inp.attrib.get("offset", 0)) for inp in inps if inp.attrib.get("semantic") == "VERTEX"), 0)
        p_el = te.find("c:p", NS)
        if p_el is None or not p_el.text:
            continue
        raw = np.fromstring(p_el.text, sep=" ", dtype=np.int64).reshape(-1, 3, stride)
        keep = []
        for row in raw:
            if in_gv_tunnel_envelope(pos[row[:, v_off]]):
                removed += 1
            else:
                keep.append(row)
        if len(keep) != len(raw):
            arr = np.asarray(keep, dtype=np.int64) if keep else np.empty((0, 3, stride), dtype=np.int64)
            te.attrib["count"] = str(len(arr))
            p_el.text = " ".join(map(str, arr.reshape(-1).tolist()))
            vc = te.find("c:vcount", NS)
            if vc is not None:
                vc.text = " ".join(["3"] * len(arr))

    if removed > 0:
        tree.write(dae, encoding="utf-8", xml_declaration=True)
        cdae = dae.with_suffix(".cdae")
        if cdae.exists():
            cdae.unlink()
    print(f"  {fname:26s}: clipped {removed:4d} invading tunnel-portal building tris")
    return removed


def main() -> int:
    total = 0
    for fn in ("vilnius_chunk_-3_1.dae", "vilnius_chunk_-3_0.dae"):
        total += clip_chunk(fn)
    print(f"Total GV tunnel portal building tris clipped: {total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
