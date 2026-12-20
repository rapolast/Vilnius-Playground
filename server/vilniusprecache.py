"""Headless fast whole-city pre-cache (vilnius_manager.bat [W] -> [H]).

With VILNIUS_PRECACHE_FAST=1, vilnius_earthd.py calls install(): once the server's Saved Areas start, every unfinished
area enters fast mode synchronously before Areas._pass() checks is_fast() (eliminating the race that left bands
running single-threaded), keeps the fast road-worker pool warm across consecutive bands (avoiding 38x cold-starts),
and absorbs dem.Unpinned on Mapterhorn DEM predownloads (Lithuania's 6-36-20 archive is unpinned and Vilnius uses
local 1 m LiDAR DEM + BNE_MT_ENDPOINT during play). When every area is complete the server stops
(VILNIUS_PRECACHE_EXIT=off: it keeps running).

Nothing keyed changes: this file is outside revisit.source_closure (only vilnius_earthd.py imports it), and the
VILNIUS_* variables are not BNE_* switches. Resumable like the button: Ctrl+C stops, the next run skips built tiles.

VILNIUS_PRECACHE_POOL=<n> (2026-12-12, 32 GB PC): at most n road processes of its own (earthd FAST_POOL_MAX; the
server's own rule gives 10 on a 12-thread 32 GB PC, each ~1-1.5 GB at work, up to ~2.5 GB). Unset = the server's rule.
"""
import logging
import os
import threading
import time

log = logging.getLogger("earthd")
POLL_S = 15.0
STATUS_EVERY_S = 60.0


def _on(name, default="off"):
    return os.environ.get(name, default).strip().lower() in ("1", "on", "yes", "true")


def _driver(areas):
    time.sleep(5.0)
    print("vilnius precache: headless fast pre-cache running (Ctrl+C once to stop; resumable)", flush=True)
    last = 0.0
    while not areas.closed:
        try:
            now = time.monotonic()
            with areas.lock:
                todo = [a for a in areas.areas if not a["complete"] and not a["paused"]]
            if not todo:
                print("vilnius precache: every saved area is complete.", flush=True)
                log.info("vilnius precache: all areas complete")
                if _on("VILNIUS_PRECACHE_EXIT", "on"):
                    time.sleep(5.0)
                    os._exit(0)
                return
            if now - last >= STATUS_EVERY_S:
                last = now
                with areas.lock:
                    rows = [(a.get("name") or a["id"], int(a.get("done") or 0), int(a.get("total") or 0),
                             a.get("state", ""), bool(a["complete"]), a["id"] == getattr(areas, "fast_id", None))
                            for a in areas.areas]
                print(_status(rows, now), flush=True)
        except Exception:
            log.exception("vilnius precache")
        time.sleep(POLL_S)


_T0 = {}


def _hms(sec):
    sec = int(max(0, sec))
    h, m = divmod(sec // 60, 60)
    return f"{h} h {m:02d} min" if h else f"{m} min"


def _status(rows, now):
    """A plain-English progress block: overall steps, areas done, the area working now, speed and a rough ETA."""
    done = sum(t if c else min(d, t) for _, d, t, _, c, _ in rows if t)
    total = sum(t for _, d, t, _, _, _ in rows if t)
    n_done = sum(1 for r in rows if r[4])
    cur = next((r for r in rows if r[5]), None)
    if "t" not in _T0:
        _T0["t"], _T0["d"] = now, done
    el = now - _T0["t"]
    rate = (done - _T0["d"]) / el if el > 30 else 0.0
    eta = f"about {_hms((total - done) / rate)} left (rough: speed varies per area)" if rate > 0 else "estimating..."
    pct = 100.0 * done / total if total else 0.0
    bar = "#" * int(pct / 5) + "-" * (20 - int(pct / 5))
    lines = ["", f"===== HEADLESS PRE-CACHE  {time.strftime('%H:%M')} =====",
             f"  Overall : [{bar}] {pct:4.1f}%   {done:,} of {total:,} steps",
             f"  Areas   : {n_done} of {len(rows)} finished"]
    if cur:
        lines.append(f"  Now     : {cur[0]}  ({cur[1]:,} of {cur[2]:,} steps)")
    lines.append(f"  Speed   : {rate * 60:,.0f} steps/min   ETA: {eta}")
    lines.append("  (Ctrl+C once to stop; it resumes next time. Areas with a few failed steps get another pass at the end.)")
    lines.append("=" * 48)
    return "\n".join(lines)


def _cap_pool(areas):
    """FAST_POOL_MAX in earthd's globals (it runs as __main__ through runpy, so reach them through the server's
    method) lowered to VILNIUS_PRECACHE_POOL. Never raises."""
    try:
        n = int(os.environ.get("VILNIUS_PRECACHE_POOL", "") or 0)
        if n < 2:
            return
        g = type(areas.s).fast_precache.__globals__
        if "FAST_POOL_MAX" in g and n < g["FAST_POOL_MAX"]:
            g["FAST_POOL_MAX"] = n
            print(f"vilnius precache: at most {n} road processes (VILNIUS_PRECACHE_POOL)", flush=True)
    except Exception:
        log.exception("vilnius precache: pool cap")


def install():
    if not _on("VILNIUS_PRECACHE_FAST"):
        return False
    import areas as areasmod
    import dem as demmod

    orig_start = areasmod.Areas.start
    orig_pass = areasmod.Areas._pass
    orig_fetch = areasmod.Areas._fetch

    def _pass(self, a):
        n_todo = 0
        with self.lock:
            if not a["complete"] and not a["paused"]:
                self.fast_id = a["id"]
                n_todo = sum(1 for x in self.areas if not x["complete"] and not x["paused"])
        self._fast_server()
        if n_todo:
            print(f"vilnius precache: area {a['id']} {a.get('name', '')} fast ({n_todo} unfinished)", flush=True)
        return orig_pass(self, a)

    def _fast_end(self, a, why):
        with self.lock:
            if not self.is_fast(a):
                return
            self.fast_id = None
            more = (not self.closed) and any(
                x is not a and not x["complete"] and not x["paused"]
                for x in self.areas
            )
        log.info("areas: %s fast mode ends (%s)%s", a["id"], why,
                 " (keeping pool warm for next area)" if more else "")
        if not more:
            self._fast_server()
        self._changed(force=True)

    def _fetch(self, a, st):
        try:
            return orig_fetch(self, a, st)
        except demmod.Unpinned:
            if st and st[0] == "dem":
                return
            raise

    def start(self):
        _cap_pool(self)
        r = orig_start(self)
        threading.Thread(target=_driver, args=(self,), name="vilnius-precache", daemon=True).start()
        return r

    areasmod.Areas._pass = _pass
    areasmod.Areas._fast_end = _fast_end
    areasmod.Areas._fetch = _fetch
    areasmod.Areas.start = start
    return True
