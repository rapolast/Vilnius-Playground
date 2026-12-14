"""One-click overnight run of the Vilnius bake/rebuild steps (overnight_bake.bat in the install folder).

Order (each step needs the one before it to have worked, now or in an earlier run):
  1. checks     game, server, Blender and another overnight run closed; disk space; RAM; internet (warning only)
  2. backup     look_gen\\, look_apply_state.json, chunk 250_-1_-3's files, cache\\areas\\ -> a dated folder
  3. p3a_step2  p3a_step2_chunk.bat /auto  (Pylimo chunk 250_-1_-3: undo look rules, 4096 re-bake; ~5-10 min)
  4. p3a_step3  p3a_step3_apply.bat /auto  (look rules v2 on all chunks + landmarks + Soviet slice; ~15-25 min)
  5. precache   whole-city road tiles: vilnius_city_areas.py queue --if-missing, then run_vilnius.bat headless
                with VILNIUS_PRECACHE_FAST=1 (the server quits by itself when every saved area is built; ~1-2 h).
                Last, because step 4 changes look_gen, which re-keys every road tile: built before it = wasted.
  6. status     vilnius_city_areas.py status into the log

Resume: a step that worked is remembered in logs\\overnight_state.json and skipped next time (--fresh = run all
again). The pre-cache resumes by itself (built tiles are kept). Nothing waits for a key press: the step .bat files
get /auto, every child gets an empty stdin. Log: logs\\overnight_<date-time>.txt (each step, its time, its output).

  python scripts\\vilnius_overnight.py            run it
  python scripts\\vilnius_overnight.py --check    checks + plan only, changes nothing
  options: --fresh, --skip <step> (repeat), --only <step>, --precache-hours 6, --pool 8
"""
import argparse
import datetime as _dt
import json
import os
import shutil
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ROOT = os.environ.get("BNE_VILNIUS_ROOT") or os.path.dirname(REPO)
LOGS = os.path.join(ROOT, "logs")
STATE = os.path.join(LOGS, "overnight_state.json")
WIN = sys.platform == "win32"


def user_dir():
    d = os.environ.get("BNE_BEAMNG_USER_DIR")
    return d or os.path.join(os.path.dirname(ROOT), "beamNG.drive.mods", "current")


LOD2 = os.path.join(user_dir(), "mods", "unpacked", "beamng_earth", "levels", "beamng_earth", "art", "shapes",
                    "vilnius_lod2")
PY = os.path.join(ROOT, "venv", "Scripts", "python.exe") if WIN else sys.executable
PILOT_CHUNK = "250__-1_-3"            # (file-name spelling of chunk 250_-1_-3)
GAME_EXES = ("beamng.drive.x64.exe", "beamng.drive.exe", "beamng.tech.x64.exe", "beamng.x64.exe")
STEPS = ["backup", "city_bake", "p3a_step2", "p3a_step3", "precache", "status"]
NEEDS = {"p3a_step3": "p3a_step2", "precache": "p3a_step3"}
REMEMBERED = ("p3a_step2", "p3a_step3")     # skipped in a later run once they worked
ESTIMATE_MIN = {"checks": (1, 1), "city_bake": (600, 780), "backup": (1, 3), "p3a_step2": (5, 10), "p3a_step3": (15, 25),
                "precache": (60, 120), "status": (1, 1)}


class Log:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "a", encoding="utf-8") if path else None

    def __call__(self, msg="", echo=True):
        line = f"{time.strftime('%H:%M:%S')}  {msg}" if msg else ""
        if echo:
            try:
                print(line, flush=True)
            except UnicodeEncodeError:
                print(line.encode("ascii", "replace").decode(), flush=True)
        if self.f:
            self.f.write(line + "\n")
            self.f.flush()

    def raw(self, text):
        if self.f:
            self.f.write(text)
            self.f.flush()


def fmt(s):
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m{s % 60:02d}s" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def load_state():
    try:
        with open(STATE, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_state(st):
    tmp = STATE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=1)
    os.replace(tmp, STATE)


# ---------------------------------------------------------------------------------------------------- checks
def processes():
    """[(pid, name lower, command line)] on Windows; [] elsewhere."""
    if not WIN:
        return []
    ps = ("Get-CimInstance Win32_Process | ForEach-Object { \"$($_.ProcessId)`t$($_.Name)`t$($_.CommandLine)\" }")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                             stdin=subprocess.DEVNULL, capture_output=True, timeout=90).stdout
    except Exception:
        out = b""
    rows = []
    for ln in out.decode("utf-8", "replace").splitlines():
        p = ln.split("\t", 2)
        if len(p) == 3 and p[0].strip().isdigit():
            rows.append((int(p[0]), p[1].strip().lower(), p[2]))
    if not rows:                                    # (no PowerShell: names only)
        try:
            out = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], stdin=subprocess.DEVNULL,
                                 capture_output=True, timeout=60).stdout.decode("utf-8", "replace")
            for ln in out.splitlines():
                p = [x.strip('"') for x in ln.split('","')]
                if len(p) > 1 and p[1].isdigit():
                    rows.append((int(p[1]), p[0].lower(), ""))
        except Exception:
            pass
    return rows


def total_ram_gb():
    if not WIN:
        try:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
        except (ValueError, OSError, AttributeError):
            return None
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullTotalPhys / 2 ** 30


def checks(log, args):
    """-> (ok, pool). Problems that would break a step stop the run here, before anything changes."""
    bad = []
    me = os.getpid()
    rows = processes()
    if WIN and not rows:
        log("  ! could not list processes: make sure the game and the server are closed")
    for pid, name, cmd in rows:
        c = cmd.lower()
        if name in GAME_EXES:
            bad.append(f"BeamNG is running ({name}, pid {pid}): close the game")
        elif name.startswith("blender"):
            bad.append(f"Blender is running (pid {pid}): another bake? Let it finish or close it")
        elif name.startswith("python") and pid != me and ("earthd" in c or "vilnius_run_logged" in c):
            bad.append(f"the BeamNG.Earth server is running (pid {pid}): stop it (Ctrl+C in its window)")
        elif name.startswith("python") and pid != me and "vilnius_overnight" in c:
            bad.append(f"another overnight run is going (pid {pid})")
        elif name.startswith("python") and pid != me and "vilnius_batch_pipeline" in c:
            bad.append(f"a chunk bake is running (pid {pid})")
    need = [(PY, "venv python"),
            (os.path.join(ROOT, "p3a_step2_chunk.bat"), "p3a_step2_chunk.bat"),
            (os.path.join(ROOT, "p3a_step3_apply.bat"), "p3a_step3_apply.bat"),
            (os.path.join(ROOT, "run_vilnius.bat"), "run_vilnius.bat"),
            (os.path.join(REPO, "scripts", "vilnius_city_areas.py"), "vilnius_city_areas.py"),
            (os.path.join(REPO, "scripts", "vilnius_look_apply.py"), "vilnius_look_apply.py"),
            (os.path.join(REPO, "scripts", "vilnius_batch_pipeline.py"), "vilnius_batch_pipeline.py"),
            (os.path.join(REPO, "server", "vilniusprecache.py"), "server\\vilniusprecache.py"),
            (os.path.join(ROOT, "data", "lithuania", "p3a_step2_chunks.txt"), "p3a_step2_chunks.txt"),
            (os.path.join(LOD2, "chunks_manifest.json"), "vilnius_lod2\\chunks_manifest.json")]
    for p, what in need:
        if not os.path.exists(p):
            bad.append(f"missing {what}: {p}")
    try:
        free = shutil.disk_usage(ROOT).free / 2 ** 30
        log(f"  disk: {free:.0f} GB free on the install drive")
        if free < 25:
            bad.append(f"only {free:.0f} GB free (the pre-cache pins ~13 GB, backups and bakes need more): free 25 GB")
    except OSError:
        pass
    ram = total_ram_gb()
    pool = args.pool or (10 if (ram or 0) >= 28 else 6 if (ram or 0) >= 20 else 4)
    log(f"  RAM: {ram:.1f} GB -> pre-cache with at most {pool} road processes" if ram else
        f"  RAM: unknown -> pre-cache with at most {pool} road processes")
    try:
        socket.create_connection(("www.openstreetmap.org", 443), timeout=8).close()
        log("  internet: ok")
    except OSError:
        log("  ! internet: no answer. The pre-cache needs it (it will retry, but may stall until the time limit)")
    for b in bad:
        log(f"  X {b}")
    return (not bad), pool


# ---------------------------------------------------------------------------------------------------- steps
def backup(log, run_ts):
    dst = os.path.join(ROOT, "_backup_before_claude_fixes", "round52_overnight", f"run_{run_ts}")
    os.makedirs(dst, exist_ok=True)
    n = 0
    lg = os.path.join(LOD2, "look_gen")
    if os.path.isdir(lg):
        shutil.copytree(lg, os.path.join(dst, "vilnius_lod2", "look_gen"), dirs_exist_ok=True)
        n += len(os.listdir(lg))
    for rel in (os.path.join("data", "lithuania", "look_apply_state.json"),
                os.path.join("data", "lithuania", "look_apply_calibration.json")):
        src = os.path.join(ROOT, rel)
        if os.path.isfile(src):
            os.makedirs(os.path.dirname(os.path.join(dst, rel)), exist_ok=True)
            shutil.copy2(src, os.path.join(dst, rel))
            n += 1
    for base, _dirs, files in os.walk(LOD2):              # the pilot chunk's DAE / atlases / photo_full / prefill
        if os.path.normcase(os.path.join(LOD2, "look_gen")) in os.path.normcase(base):
            continue
        for fn in files:
            if PILOT_CHUNK in fn:
                rel = os.path.relpath(os.path.join(base, fn), LOD2)
                os.makedirs(os.path.dirname(os.path.join(dst, "vilnius_lod2", rel)), exist_ok=True)
                shutil.copy2(os.path.join(base, fn), os.path.join(dst, "vilnius_lod2", rel))
                n += 1
    ad = os.path.join(ROOT, "cache", "areas")
    if os.path.isdir(ad):
        for fn in os.listdir(ad):
            if os.path.isfile(os.path.join(ad, fn)):
                os.makedirs(os.path.join(dst, "cache_areas"), exist_ok=True)
                shutil.copy2(os.path.join(ad, fn), os.path.join(dst, "cache_areas", fn))
                n += 1
    with open(os.path.join(dst, "README.txt"), "w", encoding="utf-8") as f:
        f.write("Overnight run backup (vilnius_overnight.py).\n"
                "vilnius_lod2\\ -> copy back into ...\\mods\\unpacked\\beamng_earth\\levels\\beamng_earth\\art\\"
                "shapes\\vilnius_lod2\\ (same sub-folders)\n"
                "data\\lithuania\\ -> <install>\\data\\lithuania\\ ; cache_areas\\ -> <install>\\cache\\areas\\ "
                "(server stopped)\nThe look rules also undo with: venv python BeamNG.Earth\\scripts\\"
                "vilnius_look_apply.py --undo\n")
    log(f"  {n} files -> {dst}")
    return 0


def run_teed(log, cmd, env=None):
    """cmd with an empty stdin; its output to the console and the log. -> exit code."""
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT)
    for raw in iter(p.stdout.readline, b""):
        t = raw.decode("utf-8", "replace").rstrip("\r\n")
        try:
            print("    " + t, flush=True)
        except UnicodeEncodeError:
            print("    " + t.encode("ascii", "replace").decode(), flush=True)
        log.raw("            | " + t + "\n")
    return p.wait()


def bat(name):
    return ["cmd", "/d", "/c", os.path.join(ROOT, name), "/auto"]


def precache(log, args, pool):
    r = run_teed(log, [PY, os.path.join(REPO, "scripts", "vilnius_city_areas.py"), "queue", "--if-missing"])
    if r != 0:
        log(f"  queue failed (exit {r})")
        return r
    env = dict(os.environ)
    env["VILNIUS_PRECACHE_FAST"] = "1"
    env["VILNIUS_PRECACHE_POOL"] = str(pool)
    env.pop("BNGE_MAX_RAM_GB", None)                 # (run_vilnius.bat: Auto limit for the headless run, 19.2 GB)
    limit = args.precache_hours * 3600
    log(f"  server starting headless (its own log: logs\\server_*.log); stops itself when done, "
        f"or after {args.precache_hours:g} h at the latest")
    p = subprocess.Popen(["cmd", "/d", "/c", os.path.join(ROOT, "run_vilnius.bat")], cwd=ROOT, env=env,
                         stdin=subprocess.DEVNULL)
    t0 = time.time()
    try:
        while p.poll() is None:
            if time.time() - t0 > limit:
                log(f"  time limit {args.precache_hours:g} h reached: stopping the server (built tiles are kept; "
                    f"the next run resumes)")
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], stdin=subprocess.DEVNULL,
                               capture_output=True)
                try:
                    p.wait(60)
                except subprocess.TimeoutExpired:
                    pass
                return 3
            time.sleep(10)
    except KeyboardInterrupt:
        log("  Ctrl+C: waiting up to 60 s for the server to stop")
        try:
            p.wait(60)
        except Exception:
            subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
        raise
    return p.returncode


# ---------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="checks + plan only, nothing changes")
    ap.add_argument("--fresh", action="store_true", help="run steps that already worked in an earlier run again")
    ap.add_argument("--skip", action="append", default=[], choices=STEPS)
    ap.add_argument("--only", action="append", default=[], choices=STEPS)
    ap.add_argument("--city-bake", action="store_true", help="first re-bake EVERY chunk with Blender (photo "
                    "facades, 2 at a time, ~10-13 h): look rules undone first, re-applied by p3a_step3")
    ap.add_argument("--precache-hours", type=float, default=6.0, help="stop the pre-cache after this long (resumes)")
    ap.add_argument("--pool", type=int, default=0, help="pre-cache road processes (default by RAM: 10 on 32 GB)")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    os.makedirs(LOGS, exist_ok=True)
    if WIN and not args.check:                  # keep Windows from sleeping while this runs (released at exit)
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # CONTINUOUS|SYSTEM_REQUIRED
        except Exception:
            pass
    run_ts = time.strftime("%Y%m%d-%H%M%S")
    log = Log(None if args.check else os.path.join(LOGS, f"overnight_{run_ts}.txt"))
    st = {} if args.fresh else load_state()
    log(f"Vilnius overnight run {'CHECK ONLY ' if args.check else ''}{_dt.datetime.now():%Y-%m-%d %H:%M}")
    log(f"  install {ROOT}")
    log(f"  chunks  {LOD2}")

    log("")
    log("[checks]")
    ok, pool = checks(log, args)
    plan = []
    for s in STEPS:
        if args.only and s not in args.only:
            continue
        if s in args.skip:
            continue
        if s == "city_bake" and not args.city_bake:
            continue
        if s in REMEMBERED and st.get(s, {}).get("ok"):
            log(f"  {s}: worked on {st[s].get('end', '?')}, skipped (--fresh runs it again)")
            continue
        plan.append(s)
    lo = sum(ESTIMATE_MIN[s][0] for s in plan) + 1
    hi = sum(ESTIMATE_MIN[s][1] for s in plan) + 1
    log(f"  plan: {' -> '.join(plan) or '(nothing)'}   about {lo}-{hi} min")
    if not ok:
        log("STOPPED before any change: fix the X lines above and run it again.")
        return 2
    if args.check:
        log("Check only: nothing was changed.")
        return 0

    results = []
    failed = set()
    t_all = time.time()
    try:
        for s in plan:
            need = NEEDS.get(s)
            if s in failed:
                log("")
                log(f"[{s}] SKIPPED: no backup")
                results.append((s, "skipped", 0))
                continue
            if need and (need in failed or (need not in plan and not st.get(need, {}).get("ok")
                                            and need not in args.skip)):
                log("")
                log(f"[{s}] SKIPPED: needs {need} to have worked first")
                results.append((s, "skipped", 0))
                failed.add(s)
                continue
            log("")
            log(f"[{s}] start")
            t0 = time.time()
            try:
                if s == "backup":
                    r = backup(log, run_ts)
                elif s == "city_bake":
                    log("  undo look rules on all chunks (photo DAEs back), then the full Blender bake")
                    r = run_teed(log, [PY, os.path.join(REPO, "scripts", "vilnius_look_apply.py"), "--undo"])
                    if r == 0:
                        r = run_teed(log, [PY, os.path.join(REPO, "scripts", "vilnius_batch_pipeline.py"),
                                           "--upgrade-photomesh", "--upgrade-all", "--force", "--workers", "2"])
                    if r == 0:          # (fresh photo chunks: step 3 must run on them again)
                        st.pop("p3a_step3", None)
                        save_state(st)
                elif s == "p3a_step2":
                    r = run_teed(log, bat("p3a_step2_chunk.bat"))
                elif s == "p3a_step3":
                    r = run_teed(log, bat("p3a_step3_apply.bat"))
                elif s == "precache":
                    r = precache(log, args, pool)
                else:
                    r = run_teed(log, [PY, os.path.join(REPO, "scripts", "vilnius_city_areas.py"), "status"])
            except KeyboardInterrupt:
                raise
            except Exception as e:
                log(f"  error: {type(e).__name__}: {e}")
                r = 1
            dt = time.time() - t0
            res = "ok" if r == 0 else ("time limit" if (s == "precache" and r == 3) else f"FAILED (exit {r})")
            log(f"[{s}] {res} in {fmt(dt)}")
            results.append((s, res, dt))
            if r == 0:
                if s in REMEMBERED:
                    st[s] = {"ok": True, "end": time.strftime("%Y-%m-%d %H:%M"), "secs": round(dt)}
                    save_state(st)
            elif s != "status":
                failed.add(s)
                if s == "backup":
                    log("  no backup: the steps that change files are skipped")
                    failed.update(("city_bake", "p3a_step2", "p3a_step3", "precache"))
    except KeyboardInterrupt:
        log("")
        log("Stopped with Ctrl+C. Run overnight_bake.bat again to go on (finished steps are skipped).")
        results.append(("(stopped)", "Ctrl+C", 0))

    log("")
    log("Summary")
    for s, res, dt in results:
        log(f"  {s:<10} {res:<22} {fmt(dt)}")
    log(f"  total {fmt(time.time() - t_all)}")
    if any(r.startswith("FAILED") or r == "skipped" for _s, r, _d in results):
        log("Something did not work: send the log above to Claude. Log: " + (log.path or ""))
        return 1
    log("All done. Start the game with run_vilnius.bat as usual. Log: " + (log.path or ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
