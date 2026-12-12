"""Turn inside-out walls in the already-baked Vilnius chunks the right way round, without re-baking (2026-12-09).

The chunk bake's chunk-wide recalc_face_normals (fixed in bake_vilnius_lod2_textures.py, see vilnius_orient.py) left
walls of 617 buildings in 212 chunks wound inward: in game they show only from inside and the building looks hollow.
This script compares every wall triangle of each chunk .dae with the same triangle of the Pastatai_3D source (wound
outward per building by vilnius_orient) and reverses the ones that disagree: corner order swapped, their normals
negated. Positions, UVs, colours and the baked atlas are untouched, so it is safe on photo-baked chunks; the next game
start converts the changed .dae again (it is newer than its cached .cdae).

Cannot bring back roofs that the old bake already deleted, and a wall whose photo was baked from inside stays as
baked: re-bake those chunks with the fixed bake for that (--list-rebake prints them).

    python scripts/vilnius_fix_winding.py --dry-run          # report only
    python scripts/vilnius_fix_winding.py                    # patch, originals copied to --backup
    python scripts/vilnius_fix_winding.py --chunk=250_0_0    # one chunk (size_x_y)
"""
import argparse
import collections
import glob
import json
import os
import re
import shutil
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import vilnius_orient as vo  # noqa: E402

try:
    import vilnius_paths as vp  # noqa: E402
    ROOT_DIR, LOD2_OUT = vp.ROOT, vp.LOD2_OUT
except Exception:      # pragma: no cover - outside the install
    ROOT_DIR, LOD2_OUT = os.path.dirname(os.path.dirname(SCRIPT_DIR)), ""

MESHES = os.path.join(ROOT_DIR, "data", "lithuania", "pastatai_3d", "meshes")
FLIP_DOT = -0.5        # a chunk wall flips only when it points against every source triangle at the same place
MIN_REPORT_M2 = 50.0


def _index(meshes_dir):
    """{(chunk_size, cx, cy): [(file, bid)]} by the building's vertex mean, as the bake assigns chunks."""
    per = collections.defaultdict(list)
    for fn in sorted(glob.glob(os.path.join(meshes_dir, "*.obj"))):
        cur, sx, sy, n = None, 0.0, 0.0, 0
        base = os.path.basename(fn)

        def done():
            if cur and n:
                x, y = sx / n, sy / n
                for cs in (250.0, 500.0):
                    per[(cs, int(np.floor(x / cs)), int(np.floor(y / cs)))].append((base, cur))
        with open(fn, encoding="utf-8") as f:
            for line in f:
                if line.startswith("o "):
                    done()
                    cur, sx, sy, n = line[2:].strip(), 0.0, 0.0, 0
                elif line.startswith("v "):
                    p = line.split()
                    sx += float(p[1])
                    sy += float(p[2])
                    n += 1
        done()
    return per


_FILE_CACHE = collections.OrderedDict()


def _buildings(base):
    if base in _FILE_CACHE:
        _FILE_CACHE.move_to_end(base)
        return _FILE_CACHE[base]
    allv, bl, cur = [], {}, None
    with open(os.path.join(MESHES, base), encoding="utf-8") as f:
        for line in f:
            if line.startswith("o "):
                cur = line[2:].strip()
                bl[cur] = []
            elif line.startswith("v "):
                p = line.split()
                allv.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("f ") and cur is not None:
                ii = [int(p.split("/")[0]) - 1 for p in line.split()[1:]]
                for k in range(1, len(ii) - 1):
                    bl[cur].append((ii[0], ii[k], ii[k + 1]))
    allv = np.asarray(allv, np.float64)
    out = {}
    for bid, t in bl.items():
        if not t:
            continue
        t = np.asarray(t, np.int64)
        used, inv = np.unique(t, return_inverse=True)
        out[bid] = (allv[used], inv.reshape(-1, 3))
    _FILE_CACHE[base] = out
    while len(_FILE_CACHE) > 8:
        _FILE_CACHE.popitem(last=False)
    return out


def _key(P):
    return tuple(sorted((int(round(x * 10)), int(round(y * 10))) for x, y in P[:, :2]))


def _source_walls(items):
    """{xy key: [unit normal]} for the wall triangles of these buildings, wound outward; {key: bid}."""
    walls, owner = collections.defaultdict(list), {}
    for base, bid in items:
        got = _buildings(base).get(bid)
        if got is None:
            continue
        V, T = got
        T2 = np.asarray(vo.orient(V, T.tolist()), np.int64)
        P = V[T2]
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        L = np.linalg.norm(n, axis=1)
        for i in np.nonzero(L > 1e-9)[0]:
            nn = n[i] / L[i]
            if abs(nn[2]) >= 0.3:
                continue
            k = _key(P[i])
            walls[k].append(nn)
            owner[k] = bid
    return walls, owner


_RE_TRI = re.compile(r"(<triangles\b[^>]*>)(.*?)(</triangles>)", re.S)
_RE_P = re.compile(r"(<p>)([^<]*)(</p>)")


def _floats(text, sid):
    m = re.search(r'(<float_array id="%s-array" count=")(\d+)(">)([^<]*)(</float_array>)' % re.escape(sid), text)
    return m


def patch_dae(path, walls, owner, write=True):
    """(flipped m2, {bid: m2}, new text or None)."""
    text = open(path, encoding="utf-8").read()
    pos_id = re.search(r'<input semantic="POSITION" source="#([^"]+)"', text).group(1)
    pm = _floats(text, pos_id)
    pos = np.asarray(pm.group(4).split(), np.float64).reshape(-1, 3)
    nrm_id = None
    nm = None
    new_normals = []
    neg_of = {}
    flipped_area = 0.0
    per_b = collections.Counter()
    pieces = []
    last = 0
    for tm in _RE_TRI.finditer(text):
        body = tm.group(2)
        inputs = re.findall(r'<input semantic="(\w+)" source="#([^"]+)" offset="(\d+)"', body)
        stride = max(int(o) for _, _, o in inputs) + 1
        voff = [int(o) for s, _, o in inputs if s == "VERTEX"][0]
        noff = [(int(o), src) for s, src, o in inputs if s == "NORMAL"]
        if noff and nm is None:
            nrm_id = noff[0][1]
            nm = _floats(text, nrm_id)
            normals = np.asarray(nm.group(4).split(), np.float64).reshape(-1, 3)
        pmatch = _RE_P.search(body)
        idx = np.asarray(pmatch.group(2).split(), np.int64).reshape(-1, 3, stride)
        P = pos[idx[:, :, voff]]
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        L = np.linalg.norm(n, axis=1)
        flip = np.zeros(len(idx), bool)
        for i in np.nonzero(L > 1e-9)[0]:
            nn = n[i] / L[i]
            if abs(nn[2]) >= 0.3:
                continue
            cands = walls.get(_key(P[i]))
            if not cands:
                continue
            if all(float(np.dot(nn, c)) < FLIP_DOT for c in cands):
                flip[i] = True
                a = L[i] / 2.0
                flipped_area += a
                per_b[owner[_key(P[i])]] += a
        if flip.any():
            idx2 = idx.copy()
            idx2[flip, 1], idx2[flip, 2] = idx[flip, 2], idx[flip, 1]
            if noff:
                o = noff[0][0]
                for i in np.nonzero(flip)[0]:
                    for c in range(3):
                        ni = int(idx2[i, c, o])
                        if ni not in neg_of:
                            neg_of[ni] = len(normals) + len(new_normals)
                            new_normals.append(-normals[ni])
                        idx2[i, c, o] = neg_of[ni]
            new_p = " ".join(map(str, idx2.ravel().tolist()))
            body = body[:pmatch.start(2)] + new_p + body[pmatch.end(2):]
        pieces.append(text[last:tm.start(2)])
        pieces.append(body)
        last = tm.end(2)
    pieces.append(text[last:])
    if not flipped_area:
        return 0.0, per_b, None
    out = "".join(pieces)
    if new_normals:
        nm2 = _floats(out, nrm_id)
        add = " ".join("%.7g" % v for v in np.asarray(new_normals).ravel())
        cnt = int(nm2.group(2)) + 3 * len(new_normals)
        out = (out[:nm2.start(2)] + str(cnt) + nm2.group(3) + nm2.group(4).rstrip() + " " + add + out[nm2.end(4):])
        acc = re.compile(r'(<accessor source="#%s-array" count=")(\d+)(")' % re.escape(nrm_id))
        out = acc.sub(lambda m: m.group(1) + str(cnt // 3) + m.group(3), out, count=1)
    return flipped_area, per_b, out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=LOD2_OUT, help="vilnius_lod2 folder (chunks_manifest.json)")
    ap.add_argument("--chunk", default="", help="only this chunk: <size>_<x>_<y>, e.g. 250_0_0 or 500_-1_2")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--backup", default=os.path.join(ROOT_DIR, "_backup_before_claude_fixes", "round35_hollow", "dae"))
    ap.add_argument("--report", default=os.path.join(ROOT_DIR, "logs", "vilnius_fix_winding.json"))
    ap.add_argument("--resume", action="store_true", help="skip chunks the last run (same --report) already checked")
    ap.add_argument("--max-seconds", type=float, default=0.0, help="stop after this long (use with --resume)")
    a = ap.parse_args(argv)
    man = json.load(open(os.path.join(a.out_dir, "chunks_manifest.json"), encoding="utf-8"))["chunks"]
    if a.chunk:
        cs, x, y = a.chunk.split("_")
        man = [c for c in man if c["chunk_size_m"] == float(cs) and c["chunk"] == [int(x), int(y)]]
    t0 = time.time()
    print("[winding] indexing Pastatai_3D source buildings ...", flush=True)
    per = _index(MESHES)
    report = {"chunks": {}, "checked": [], "dry_run": a.dry_run}
    if a.resume and os.path.isfile(a.report):
        with open(a.report, encoding="utf-8") as f:
            report = json.load(f)
        report.setdefault("checked", [])
    checked = set(report["checked"])
    tot = 0.0
    n_patched = 0
    for k, c in enumerate(man, 1):
        if c["file"] in checked:
            continue
        if a.max_seconds and time.time() - t0 > a.max_seconds:
            print("[winding] time limit: run again with --resume to go on", flush=True)
            break
        report["checked"].append(c["file"])
        path = os.path.join(a.out_dir, c["file"])
        if not os.path.isfile(path):
            continue
        items = per.get((float(c["chunk_size_m"]), c["chunk"][0], c["chunk"][1]), [])
        walls, owner = _source_walls(sorted(items))
        try:
            area, per_b, out = patch_dae(path, walls, owner)
        except Exception as ex:
            print("[winding] %s: skipped (%s)" % (c["file"], ex), flush=True)
            continue
        if out is None:
            continue
        tot += area
        bad = {b: round(v) for b, v in per_b.items() if v >= MIN_REPORT_M2}
        report["chunks"][c["file"]] = {"flipped_m2": round(area), "buildings": bad, "size": c["chunk_size_m"],
                                       "chunk": c["chunk"]}
        if not a.dry_run:
            os.makedirs(a.backup, exist_ok=True)
            bk = os.path.join(a.backup, c["file"])
            if not os.path.exists(bk):          # keep the first original if run twice
                shutil.copy2(path, bk)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8", newline="") as f:
                f.write(out)
            os.replace(tmp, path)
            n_patched += 1
        print("[winding] %4d/%d %s: %.0f m2 of walls turned outward%s" % (
            k, len(man), c["file"], area, "" if not bad else " (" + ", ".join("%s %d" % kv for kv in bad.items()) + ")"),
            flush=True)
    report["total_flipped_m2"] = report.get("total_flipped_m2", 0) + round(tot) if a.resume else round(tot)
    report["chunks_patched"] = report.get("chunks_patched", 0) + n_patched if a.resume else n_patched
    os.makedirs(os.path.dirname(a.report), exist_ok=True)
    with open(a.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print("[winding] done in %.0f s: %.0f m2 in %d chunks %s; report %s" % (
        time.time() - t0, tot, len(report["chunks"]), "(dry run)" if a.dry_run else "patched", a.report), flush=True)


if __name__ == "__main__":
    main()
