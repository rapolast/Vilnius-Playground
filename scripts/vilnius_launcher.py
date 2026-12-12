"""Vilnius launcher (phase 1: saved settings and the server start; the window comes next).

Started by vilnius.bat (the repo's), which passes the install folder as VL_ROOT. It never reads, runs or edits the
old .bat menus: with the default settings it starts the server exactly as the install folder's run_vilnius.bat does
(the same variables with the same values, so no cache is rebuilt).

    vilnius.bat                          start the server with the saved settings
    vilnius.bat --show                   every setting, its value and what it does
    vilnius.bat --set trees=off view_distance_m=2500
    vilnius.bat --reset                  back to the defaults
    vilnius.bat --check                  can this PC reach every data download source? (downloads nothing)
    vilnius.bat --print-env              the variables and options a start would use (nothing started)
    vilnius.bat --compare-bat <file>     compare those with an old run_vilnius.bat's (reads it; nothing started)
    vilnius.bat --start -- --verbose     anything after -- goes to server/earthd.py
"""
import argparse
import csv
import datetime
import ntpath
import os
import re
import subprocess
import sys
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vilnius_paths as vp          # noqa: E402
import vilnius_settings as vs       # noqa: E402

RESTART_CODE = 85                   # srvrestart: the server asks to be started again


def paths():
    """(root, repo, user_dir): the install folder the starter passed (VL_ROOT) or vilnius_paths' one; the game's user
    folder beside the install folder (this layout: beamNG.drive.mods\\current), VL_USER_DIR overriding."""
    root = os.environ.get("VL_ROOT", "").strip() or vp.ROOT
    repo = vp.EARTH_REPO
    user_dir = os.environ.get("VL_USER_DIR", "").strip() or os.path.join(
        os.path.dirname(root), "beamNG.drive.mods", "current")
    return root, repo, user_dir


def python_exe(root):
    py = os.path.join(root, "venv", "Scripts", "python.exe")
    return py if os.path.isfile(py) else sys.executable


def child_env(vals, root, repo, user_dir):
    env = dict(os.environ)
    env.pop("VL_ROOT", None)
    env.pop("VL_USER_DIR", None)
    env.update(vs.server_env(vals, root, repo, user_dir))
    return env


def show(vals, user_dir):
    group = None
    for s in vs.SETTINGS:
        if s["group"] != group:
            group = s["group"]
            print(f"\n== {group} ==")
        v = vals[s["id"]]
        shown = ("on" if v else "off") if s["kind"] == "toggle" else f"{v}{(' ' + s['unit']) if s.get('unit') else ''}"
        extra = ""
        if s["id"] == "building_mode" and v == "auto":
            extra = f" (now: {vs.resolved_mode(vals, user_dir)})"
        rng = ""
        if s["kind"] == "slider":
            rng = f"  [{s['min']}-{s['max']} {s['unit']}]"
        elif s["kind"] == "choice":
            rng = "  [" + " / ".join(o[0] for o in s["options"]) + "]"
        tag = {"rebuild": "  (roads rebuild once when changed)", "manifest": "  (applies at the next map load)",
               "later": "  (not wired yet)"}.get(s["applies"], "")
        print(f"  {s['id']:16s} {s['label']}: {shown}{extra}{rng}{tag}")
        for line in textwrap.wrap(s["help"], 96):
            print(f"      {line}")
    print()


def parse_bat(path, root):
    """The BNE_*/BNGE* variables and server options an old run_vilnius.bat sets, read as text, as it would run from
    the install folder (HERE = root). Only for --compare-bat."""
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = [ln.rstrip("\r\n") for ln in f]
    var = {"HERE": root, "ROOT": root, "REPO": ntpath.join(root, "BeamNG.Earth")}

    def expand(t):
        return re.sub(r"%(\w+)%", lambda m: var.get(m.group(1), m.group(0)), t)
    args = []
    in_cmd = False
    for ln in lines:
        s = ln.strip()
        if s.lower().startswith("rem") or not s:
            continue
        m = re.match(r'^set "(\w+)=(.*)"$', s)
        if m and m.group(1) not in ("HERE", "ROOT", "REPO"):
            var[m.group(1)] = expand(m.group(2))
            continue
        m = re.match(r'^for %%I in \("%ROOT%\\\.\."\) do set "USER_DIR=%%~fI(.*)"$', s)
        if m:
            var["USER_DIR"] = ntpath.dirname(root) + expand(m.group(1))
            continue
        if s.startswith('"%PYTHON%" "%EARTHD%"'):
            in_cmd = True
            continue
        if in_cmd:
            part = s.rstrip("^").strip()
            if part.endswith("%*"):
                part = part[:-2].strip()
                in_cmd = False
            args += [expand(a.strip('"')) for a in part.split()]
    env = {k: v for k, v in var.items() if k.startswith(("BNE_", "BNGE"))}
    return env, args


def compare_bat(path, vals, root, repo, user_dir):
    old_env, old_args = parse_bat(path, root)
    new_env = vs.server_env(vals, root, repo, user_dir)
    new_args = vs.server_args(vals, user_dir, new_env["BNGE_CACHE_DIR"])
    same = True
    for k in sorted(set(old_env) | set(new_env)):
        a, b = old_env.get(k), new_env.get(k)
        if a != b:
            same = False
            print(f"  DIFF {k}: old={a!r} new={b!r}")
    if old_args != new_args:
        same = False
        print(f"  DIFF options:\n    old {old_args}\n    new {new_args}")
    print("SAME: the launcher starts the server exactly as that .bat does (no cache rebuild)." if same else
          "DIFFERENT: see the lines above (a BNE_* difference rebuilds the affected cache once).")
    return 0 if same else 1


def log_run(root, vals, mode, note=""):
    p = os.path.join(root, "logs", "vilnius_runs.csv")
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        new = not os.path.isfile(p)
        with open(p, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            ids = [s["id"] for s in vs.SETTINGS]
            if new:
                w.writerow(["time", "mode_now"] + ids + ["note"])
            w.writerow([datetime.datetime.now().isoformat(timespec="seconds"), mode] + [vals[i] for i in ids] + [note])
    except OSError as e:
        print(f"(could not write the run log {p}: {e})")


def start(vals, root, repo, user_dir, extra):
    py = python_exe(root)
    env = child_env(vals, root, repo, user_dir)
    lt = os.path.join(root, "data", "lithuania")
    mode = vs.resolved_mode(vals, user_dir)
    print("Starting BeamNG.Earth server (Vilnius) from the Vilnius launcher...")
    print(f"  Building mode: {mode}    Install folder: {root}")
    print(f"  Cache dir : {env['BNGE_CACHE_DIR']}")
    print(f"  User dir  : {user_dir}")
    print()
    try:
        ch = vs.apply_manifest(vals, user_dir)
        if ch:
            print(f"Chunk manifest updated: {ch}")
    except (OSError, ValueError) as e:
        print(f"(chunk manifest not updated: {e})")

    # Street surfaces, bus lanes, surveyed widths and billboards: fetched once, the first start without them
    city = os.path.join(lt, "city")
    if not all(os.path.isfile(p) for p in (os.path.join(city, "vilnius_grpk_widths.json"),
                                           os.path.join(city, "vilnius_ads.json"),
                                           env["BNE_VILNIUS_CITY_ROADS"])):
        print("Fetching Vilnius street data from the city GIS and Geoportal, one time only...")
        subprocess.call([py, os.path.join(repo, "tools_vilnius_citystreets.py"), "--if-missing", "--timeout", "30",
                         "--retries", "1", "--out", city], env=env, cwd=repo)
        print()
    subprocess.call([py, os.path.join(repo, "tools_vilnius_trolley.py"), "--if-missing", "--timeout", "30",
                     "--out", os.path.join(root, "data", "lithuania", "city")], env=env, cwd=repo)
    subprocess.call([py, os.path.join(repo, "scripts", "vilnius_sync_ads.py"), "--mod",
                     os.path.join(user_dir, "mods", "unpacked", "beamng_earth")], env=env, cwd=repo)
    subprocess.call([py, os.path.join(repo, "scripts", "vilnius_mod_check.py"), "--mod",
                     os.path.join(user_dir, "mods", "unpacked", "beamng_earth")], env=env, cwd=repo)

    log_run(root, vals, mode)
    cmd = [py, os.path.join(repo, "server", "vilnius_earthd.py")]   # (as run_vilnius.bat: trees fix, driven tiles, LT speed season) + vs.server_args(vals, user_dir, env["BNGE_CACHE_DIR"]) + extra
    while True:
        proc = subprocess.Popen(cmd, env=env, cwd=repo)
        try:
            code = proc.wait()
        except KeyboardInterrupt:
            try:
                code = proc.wait(timeout=30)
            except (KeyboardInterrupt, subprocess.TimeoutExpired):
                proc.kill()
                code = proc.wait()
        if code == RESTART_CODE:
            print("\nRestarting world server as requested...\n")
            continue
        print("\nThe server has stopped.")
        return code


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description="Vilnius launcher for BeamNG.Earth", add_help=True)
    ap.add_argument("--start", action="store_true", help="start the server (the default with no other option)")
    ap.add_argument("--show", action="store_true", help="list the settings and what they do")
    ap.add_argument("--set", nargs="+", metavar="ID=VALUE", help="change settings (saved)")
    ap.add_argument("--reset", action="store_true", help="all settings back to the defaults")
    ap.add_argument("--print-env", action="store_true", help="the variables and options a start would use")
    ap.add_argument("--check", action="store_true", help="test the connection to every data download source")
    ap.add_argument("--compare-bat", metavar="FILE", help="compare with an old run_vilnius.bat (read only)")
    args = ap.parse_args(argv)

    root, repo, user_dir = paths()
    vals = vs.load(root)
    if args.reset:
        vals = vs.defaults()
        vs.save(root, vals)
        print(f"Settings reset to the defaults ({vs.settings_path(root)}).")
    if args.set:
        for item in args.set:
            if "=" not in item:
                ap.error(f"--set wants id=value, got {item!r}")
            k, v = item.split("=", 1)
            try:
                vals[k.strip()] = vs.parse_value(k.strip(), v)
            except ValueError as e:
                ap.error(str(e))
        vs.save(root, vals)
        for item in args.set:
            k = item.split("=", 1)[0].strip()
            s = vs.BY_ID[k]
            note = {"rebuild": " (roads/tiles rebuild once at the next start)",
                    "manifest": " (applies at the next start / map load)"}.get(s["applies"], "")
            v = ("on" if vals[k] else "off") if s["kind"] == "toggle" else vals[k]
            print(f"Saved {k} = {v}{note}")
    if args.show:
        show(vals, user_dir)
    if args.print_env:
        env = vs.server_env(vals, root, repo, user_dir)
        for k in sorted(env):
            print(f"{k}={env[k]}")
        print("earthd.py " + " ".join(vs.server_args(vals, user_dir, env["BNGE_CACHE_DIR"]) + extra))
        ch = vs.manifest_changes(vals, user_dir)
        print(f"chunk manifest changes: {ch or 'none'}")
    if args.check:
        import vilnius_sources
        return vilnius_sources.check(root)
    if args.compare_bat:
        return compare_bat(args.compare_bat, vals, root, repo, user_dir)
    did = args.show or args.set or args.reset or args.print_env
    if args.start or not did:
        return start(vals, root, repo, user_dir, extra)
    return 0


if __name__ == "__main__":
    sys.exit(main())
