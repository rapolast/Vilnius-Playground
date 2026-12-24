#!/usr/bin/env python3
"""Forget the kept road surfaces of a few road tiles, so that the server lays them over the ground anew.

A tile's road surface is draped over the ground once and kept (cache/revisit/packs, kind "rskin"). The key holds the map and
the code, not the LiDAR ground: after a change of data/lithuania/terrarium_under_bridges the old surface would still be shown.
Only the index entries of the tiles named are blanked, everything else stays kept.

    python scripts/vilnius_drop_skins.py 17_74734_41652 [...] [--go] [--cache DIR] [--part 0/4]      without --go: count only

With the game and its server closed. What was blanked is written beside the packs (dropped_skins.json: file, offset, bytes).
"""
import argparse
import json
import os
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "server")]


def main():
    import revisitpack as rp
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tiles", nargs="+")
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--cache", default="")
    ap.add_argument("--part", default="0/1", help="only every n-th pack: i/n")
    a = ap.parse_args()
    if not a.cache:
        import vilnius_paths as vp
        a.cache = vp.CACHE
        if not os.path.isdir(os.path.join(a.cache, "revisit", rp.SUBDIR)):       # (run without the server's settings)
            a.cache = os.path.join(os.path.dirname(os.path.dirname(HERE)), "cache")
    d = os.path.join(a.cache, "revisit", rp.SUBDIR)
    part, of = (int(v) for v in a.part.split("/"))
    want = [("rs_@A@_g" + t.lstrip("g")).encode() for t in a.tiles]
    tag, t0, seen, found, log = rp.kind_tag("rskin"), time.time(), 0, 0, []
    names = sorted(n[:-len(rp.INDEX_SUFFIX)] for n in os.listdir(d) if n.endswith(rp.INDEX_SUFFIX))[part::of]
    for name in names:
        ix = os.path.join(d, name + rp.INDEX_SUFFIX)
        with open(ix, "rb") as f:
            raw = f.read()
        ents = [(at, *rp.ENT.unpack_from(raw, at)) for at in range(len(rp.IMAGIC), len(raw) - rp.ENT.size + 1, rp.ENT.size)]
        ents = [e for e in ents if e[2] == tag]
        if raw[:len(rp.IMAGIC)] != rp.IMAGIC or not ents:
            continue
        with open(os.path.join(d, name + rp.PACK_SUFFIX), "rb") as f:
            for at, _k, _t, codec, off, n, size, _crc in ents:
                seen += 1
                f.seek(off + rp.REC.size)
                try:
                    b = rp.decode(codec, f.read(n), size)
                    m, = struct.unpack_from("<I", b)
                except (ValueError, RuntimeError, struct.error):
                    continue
                if any(w + e in b[4:4 + m] for w in want for e in (b".", b"_")):
                    found += 1
                    log.append({"file": name + rp.INDEX_SUFFIX, "offset": at, "bytes": raw[at:at + rp.ENT.size].hex()})
    if a.go and log:
        p = os.path.join(d, "..", "dropped_skins.json")
        old = json.load(open(p)) if os.path.isfile(p) else []
        with open(p, "w") as f:
            json.dump(old + log, f)
        for e in log:
            with open(os.path.join(d, e["file"]), "r+b") as f:
                f.seek(e["offset"])
                f.write(bytes(rp.ENT.size))
    print("%d packs, %d kept road surfaces, %d of %s %s (%.0f s)" % (len(names), seen, found, ", ".join(a.tiles),
                                                                    "forgotten" if a.go else "found", time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
