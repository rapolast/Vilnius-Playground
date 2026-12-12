"""Zip Vilnius QA snapshots (Ctrl+Shift+F9 in game) with the matching server log lines, ready to send.

    python scripts\\vilnius_qa_pack.py            every snapshot not packed yet
    python scripts\\vilnius_qa_pack.py --all      every snapshot
    python scripts\\vilnius_qa_pack.py --last 3   the newest 3

Each snapshot folder (<BeamNG user dir>\\vilnius_qa\\<date>_<time>\\) goes into the zip as it is, plus
server_log_window.txt: the server log lines from 3 minutes before to 1 minute after the key press, and
driven_*.csv rows of the same window when the driven-tile recorder has them. The zip also holds the current
vilnius_settings.json and the game's settings\\beamngEarth.json. Output: <install>\\qa_packs\\vilnius_qa_<now>.zip
"""
import argparse
import datetime as dt
import glob
import json
import os
import re
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vilnius_paths as vp  # noqa: E402

BEFORE_S, AFTER_S = 180, 60
QA_DIR = os.path.join(vp.USER_DIR, "vilnius_qa")
OUT_DIR = os.path.join(vp.ROOT, "qa_packs")
PACKED = os.path.join(QA_DIR, "packed.txt")
TS_RE = re.compile(r"(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})")


def _snap_time(folder):
    try:
        with open(os.path.join(folder, "snapshot.json"), encoding="utf-8") as f:
            return dt.datetime.fromtimestamp(int(json.load(f)["unix"]))
    except Exception:
        m = re.match(r"(\d{8}_\d{6})", os.path.basename(folder.rstrip("\\/")))
        return dt.datetime.strptime(m.group(1), "%Y%m%d_%H%M%S") if m else None


def _server_window(t):
    lo, hi = t - dt.timedelta(seconds=BEFORE_S), t + dt.timedelta(seconds=AFTER_S)
    out = []
    logs = sorted(glob.glob(os.path.join(vp.ROOT, "logs", "server_*.log")), key=os.path.getmtime)
    for p in logs:
        if dt.datetime.fromtimestamp(os.path.getmtime(p)) < lo:
            continue
        keep, inside = [], False
        with open(p, encoding="utf-8", errors="replace") as f:
            for line in f:
                m = TS_RE.search(line[:40])
                if m:
                    try:
                        lt = dt.datetime.fromisoformat(m.group(1) + " " + m.group(2))
                        inside = lo <= lt <= hi
                    except ValueError:
                        pass
                if inside:
                    keep.append(line)
        if keep:
            out.append("===== %s =====\n" % os.path.basename(p))
            out.extend(keep)
    if not out and logs:   # log lines without timestamps: give the tail of the newest log instead
        with open(logs[-1], encoding="utf-8", errors="replace") as f:
            out = ["===== %s (last 600 lines, no timestamps matched) =====\n" % os.path.basename(logs[-1])]
            out.extend(f.readlines()[-600:])
    return "".join(out)


def _driven_window(t):
    d = os.environ.get("VILNIUS_DRIVEN_DIR") or os.path.join(vp.EARTH_REPO, "data", "lithuania", "driven")
    lo, hi = t - dt.timedelta(seconds=BEFORE_S), t + dt.timedelta(seconds=AFTER_S)
    res = {}
    for name in ("hitches.csv", "blocks.csv"):
        p = os.path.join(d, name)
        if not os.path.isfile(p):
            continue
        with open(p, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        rows = [lines[0]] if lines else []
        for line in lines[1:]:
            try:   # (first column: unix seconds)
                if lo <= dt.datetime.fromtimestamp(int(line.split(",", 1)[0])) <= hi:
                    rows.append(line)
            except ValueError:
                pass
        if len(rows) > 1:
            res["driven_" + name] = "".join(rows)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--last", type=int, default=0)
    a = ap.parse_args()
    if not os.path.isdir(QA_DIR):
        print("No snapshots yet: press Ctrl+Shift+F9 while driving (folder %s)." % QA_DIR)
        return 1
    snaps = sorted(p for p in glob.glob(os.path.join(QA_DIR, "*")) if os.path.isdir(p))
    done = set()
    if os.path.isfile(PACKED):
        with open(PACKED, encoding="utf-8") as f:
            done = {l.strip() for l in f if l.strip()}
    if a.last:
        snaps = snaps[-a.last:]
    elif not a.all:
        snaps = [s for s in snaps if os.path.basename(s) not in done]
    if not snaps:
        print("Nothing new to pack (use --all or --last N to pack older snapshots again).")
        return 1
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "vilnius_qa_%s.zip" % dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    summary = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for s in snaps:
            name = os.path.basename(s)
            for f in os.listdir(s):
                z.write(os.path.join(s, f), name + "/" + f)
            t = _snap_time(s)
            if t:
                z.writestr(name + "/server_log_window.txt", _server_window(t) or "(no server log found)\n")
                for fn, txt in _driven_window(t).items():
                    z.writestr(name + "/" + fn, txt)
            try:
                with open(os.path.join(s, "snapshot.json"), encoding="utf-8") as f:
                    j = json.load(f)
                summary.append("%s  lat %s lon %s  %s km/h  %s fps" % (
                    name, j.get("lat"), j.get("lon"), round((j.get("vehicle") or {}).get("speedKmh") or 0),
                    round((j.get("frames") or {}).get("fps") or 0)))
            except Exception:
                summary.append(name)
        for p, arc in ((os.path.join(vp.ROOT, "vilnius_settings.json"), "vilnius_settings.json"),
                       (os.path.join(vp.USER_DIR, "settings", "beamngEarth.json"), "beamngEarth_settings.json")):
            if os.path.isfile(p):
                z.write(p, arc)
        z.writestr("README.txt", "Vilnius QA pack, %s\n\n%s\n" % (dt.datetime.now().isoformat(timespec="seconds"),
                                                                  "\n".join(summary)))
    with open(PACKED, "a", encoding="utf-8") as f:
        for s in snaps:
            f.write(os.path.basename(s) + "\n")
    print("Packed %d snapshot(s):\n  %s\n\n%s" % (len(snaps), "\n  ".join(summary), out))
    if os.name == "nt":
        os.system('explorer /select,"%s"' % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
