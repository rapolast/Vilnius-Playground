"""Headless fast whole-city pre-cache (vilnius_manager.bat [W] -> [H]).

With VILNIUS_PRECACHE_FAST=1, vilnius_earthd.py calls install(): once the server's Saved Areas start, a small thread
puts the first unfinished area in fast mode (exactly what the in-game map's Fast button does: areas.command(id,
"fast") -> Server.fast_precache, its own road processes on every core), and the next one when it ends, until every
area is complete. Then the server stops (VILNIUS_PRECACHE_EXIT=off: it keeps running).

Nothing keyed changes: this file is outside revisit.source_closure (only vilnius_earthd.py imports it), and the
VILNIUS_* variables are not BNE_* switches. Resumable like the button: Ctrl+C stops, the next run skips built tiles.
"""
import logging
import os
import threading
import time

log = logging.getLogger("earthd")
POLL_S = 15.0


def _on(name, default="off"):
    return os.environ.get(name, default).strip().lower() in ("1", "on", "yes", "true")


def _driver(areas):
    time.sleep(20.0)                    # (the server's pools and map data come up first)
    print("vilnius precache: headless fast pre-cache running (Ctrl+C once to stop; resumable)", flush=True)
    last = 0.0
    while not areas.closed:
        try:
            now = time.monotonic()
            with areas.lock:
                todo = [a for a in areas.areas if not a["complete"] and not a["paused"]]
                running = areas.fast_id
                ready = [a for a in todo if a.get("retry_at", 0.0) <= now]
            if not todo:
                print("vilnius precache: every saved area is complete.", flush=True)
                log.info("vilnius precache: all areas complete")
                if _on("VILNIUS_PRECACHE_EXIT", "on"):
                    time.sleep(5.0)
                    os._exit(0)
                return
            if running is None and ready:
                a = ready[0]
                if areas.command(a["id"], "fast"):
                    print(f"vilnius precache: area {a['id']} {a.get('name', '')} fast "
                          f"({len(todo)} unfinished)", flush=True)
            if now - last >= 120.0:
                last = now
                with areas.lock:
                    s = "; ".join(f"{a['id']} {a.get('done', 0)}/{a.get('total', '?')} {a.get('state', '')}"
                                  for a in areas.areas if not a["complete"])[:400]
                print(f"vilnius precache: {time.strftime('%H:%M')} {s}", flush=True)
        except Exception:
            log.exception("vilnius precache")
        time.sleep(POLL_S)


def install():
    if not _on("VILNIUS_PRECACHE_FAST"):
        return False
    import areas as areasmod
    orig = areasmod.Areas.start

    def start(self):
        r = orig(self)
        threading.Thread(target=_driver, args=(self,), name="vilnius-precache", daemon=True).start()
        return r

    areasmod.Areas.start = start
    return True
