#!/usr/bin/env python3
"""Vilnius helper for the hwTraffic mod (DeRamp/beamng-earth-traffic, "Realistic Highway Traffic").

hwTraffic draws highway traffic in tiers: a few real JBeam physics cars next to the player, the rest as
kinematic look-alike models out to several km. This helper checks that exactly one copy is installed and writes the
"Vilnius 6-Core" preset (Ryzen 5 5600, 6c/12t) into the player's user folder, without touching the mod's own files,
so a mod update keeps working.

    python scripts\\vilnius_hwtraffic.py status
    python scripts\\vilnius_hwtraffic.py apply            # the Vilnius 6-Core preset (BeamNG.drive must be closed)
    python scripts\\vilnius_hwtraffic.py install hwTraffic.zip

What "apply" writes (each file is backed up first to BeamNG.Earth\\_backup_before_claude_fixes\\vilnius_traffic\\):
  <user>/settings/hwTraffic/config.json   physics-car budget, ranges, FPS guard, EU car pool (merged, other keys kept)
  <user>/settings/settings.json           trafficSimpleVehicles = true (the game's "Use simple vehicles")
  <user>/settings/beamngEarth.json        adaptiveTraffic = false (hwTraffic owns the amount), distantTraffic = false

Standard library only. No server/*.py is touched, so cached tiles stay valid.
"""
from __future__ import annotations

import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

MAIN_LUA = "lua/ge/extensions/hwTraffic/main.lua"
CONFIG_LUA = "lua/ge/extensions/hwTraffic/config.lua"
MOD_FILE = "hwTraffic.zip"
PRESET_NAME = "Vilnius 6-Core"

# hwTraffic config.v / config.t keys (mod 0.14.1, lua/ge/extensions/hwTraffic/config.lua). The physics budget:
# our soft bodies + the game's ACTIVE traffic cars <= physicsCap (worldtraffic.lua). On a highway the mod drives up to
# realSlots (5, the mod's floor MIN_SLOTS) and the game keeps at most worldNearHighway (1); in the city the game's own
# traffic gets worldMax (5) and the mod what is left. Either way at most 6 cars drive with physics, plus one hidden
# standby car kept ready for instant swaps (standby 0 made exact-model swaps fall from 92 % to 61 %, config.lua).
PRESET_V = {
    "realSlots": 5,
    "standby": 1,
    "physicsCap": 6,
    "worldMax": 5,
    "worldNearHighway": 1,
    # kinematic tiers: LOD 0 (simplified traffic models on rails), LOD 1 (moving low-poly), LOD 2 (far boxes / lights)
    "nearCap": 20,
    "puppetCap": 100,
    "impostorCap": 2000,
    "impostorRangeDay_m": 6000,
    "impostorRangeNight_m": 8000,
    # FPS guard: trims LOD 1 / LOD 2 and ranges once frames run over 16.7 ms x 1.1 (about 54 fps) for 1 s
    "autoEnabled": True,
    "autoTargetFrame_ms": 16.7,
    # European pool: more cars, fewer SUVs, pickups down to the mod's one-of-each floor, vans up a little
    "poolSize": 24,
    "poolMixCars": 1.6,
    "poolMixSuvs": 0.8,
    "poolMixPickups": 0.0,
    "poolMixVans": 1.2,
}
PRESET_T = {
    "poolCars": "game",       # the game's simplified traffic configs (no traffic pack installed)
    "poolRegion": "EU",       # only configs the game tags Region = europe (Lithuania would resolve to EU on 'auto' too)
    "semis": False,           # US 53 ft semis off (the mod's default; the data's truck share drives as cars)
    "worldTraffic": True,     # the game's own traffic on every road that is not a hwTraffic highway
    "ownPool": True,
}
GAME_SETTINGS = {"trafficSimpleVehicles": True}
EARTH_SETTINGS = {"adaptiveTraffic": False, "distantTraffic": False}


# ------------------------------------------------------------------ paths
def repo_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def user_dir() -> Path:
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import vilnius_paths as vp  # noqa: PLC0415
        return Path(vp.USER_DIR)
    except Exception:
        env = os.environ.get("BNE_BEAMNG_USER_DIR", "").strip()
        if env:
            return Path(env)
        return repo_dir().parent.parent / "beamNG.drive.mods" / "current"


def backup_dir() -> Path:
    return repo_dir() / "_backup_before_claude_fixes" / "vilnius_traffic"


# ------------------------------------------------------------------ finding copies
def _zip_version(names: list[str], read) -> str | None:
    if CONFIG_LUA not in names:
        return None
    try:
        m = re.search(r"M\.VERSION\s*=\s*'([^']+)'", read(CONFIG_LUA).decode("utf-8", "replace"))
        return m.group(1) if m else "?"
    except Exception:
        return "?"


def _mod_db(user: Path) -> dict:
    try:
        return json.loads((user / "mods" / "db.json").read_text(encoding="utf-8")).get("mods", {}) or {}
    except Exception:
        return {}


def _db_active(db: dict, path: Path, user: Path) -> bool | None:
    rel = "/" + path.relative_to(user).as_posix().lower()
    for entry in db.values():
        if isinstance(entry, dict) and str(entry.get("fullpath", "")).lower().rstrip("/") == rel:
            return bool(entry.get("active", True))
    return None


def find_copies(user: Path) -> list[dict]:
    """Every hwTraffic copy in the user folder's mods (zips in mods\\ and mods\\repo\\, unpacked folders)."""
    out: list[dict] = []
    mods = user / "mods"
    db = _mod_db(user)
    zips = sorted(list(mods.glob("*.zip")) + list((mods / "repo").glob("*.zip"))) if mods.is_dir() else []
    for z in zips:
        try:
            with zipfile.ZipFile(z) as zf:
                names = zf.namelist()
                if MAIN_LUA not in names:
                    continue
                ver = _zip_version(names, zf.read)
        except (zipfile.BadZipFile, OSError):
            continue
        out.append({"path": str(z), "kind": "zip", "version": ver, "active": _db_active(db, z, user)})
    unpacked = mods / "unpacked"
    if unpacked.is_dir():
        for d in sorted(p for p in unpacked.iterdir() if p.is_dir()):
            if (d / MAIN_LUA).is_file():
                cfg = d / CONFIG_LUA
                ver = None
                if cfg.is_file():
                    m = re.search(r"M\.VERSION\s*=\s*'([^']+)'", cfg.read_text(encoding="utf-8", errors="replace"))
                    ver = m.group(1) if m else "?"
                out.append({"path": str(d), "kind": "unpacked", "version": ver, "active": _db_active(db, d, user)})
    return out


def read_json(p: Path) -> dict:
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def preset_matches(user: Path) -> tuple[bool, list[str]]:
    """Is the Vilnius preset in place? Returns (ok, the keys that differ)."""
    diff: list[str] = []
    cfg = read_json(user / "settings" / "hwTraffic" / "config.json")
    for k, v in PRESET_V.items():
        if (cfg.get("v") or {}).get(k) != v:
            diff.append(f"hwTraffic {k}")
    for k, v in PRESET_T.items():
        if (cfg.get("t") or {}).get(k) != v:
            diff.append(f"hwTraffic {k}")
    gs = read_json(user / "settings" / "settings.json")
    for k, v in GAME_SETTINGS.items():
        if gs.get(k) != v:
            diff.append(f"game {k}")
    es = read_json(user / "settings" / "beamngEarth.json")
    for k, v in EARTH_SETTINGS.items():
        if es.get(k) != v:
            diff.append(f"Earth {k}")
    return not diff, diff


def status(user: Path | None = None) -> dict:
    user = user or user_dir()
    copies = find_copies(user)
    active = [c for c in copies if c["active"] is not False]
    ok, diff = preset_matches(user)
    cfg = read_json(user / "settings" / "hwTraffic" / "config.json")
    if not copies:
        state, text = "missing", "hwTraffic not installed"
    elif len(active) > 1:
        state, text = "duplicate", f"{len(active)} hwTraffic copies active: keep one"
    else:
        c = active[0] if active else copies[0]
        on = "" if active else " (turned off in the Mods screen)"
        state, text = "ok", f"hwTraffic {c['version']} installed once{on}"
    if state == "ok" and cfg.get("version") and active and cfg.get("version") != active[0]["version"]:
        diff.append(f"preset saved for {cfg.get('version')}, mod is {active[0]['version']} (apply again)")
        ok = False
    text += " | " + (f"{PRESET_NAME} preset applied" if ok else f"{PRESET_NAME} preset not applied")
    return {"state": state, "text": text, "copies": copies, "preset_ok": ok, "preset_diff": diff,
            "mod_enabled": cfg.get("modEnabled", True)}


# ------------------------------------------------------------------ writing
def beamng_running() -> bool:
    if os.name != "nt":
        return False
    try:
        out = subprocess.check_output(["tasklist", "/FO", "CSV", "/NH"], text=True, errors="ignore", timeout=5,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).lower()
        return "beamng.drive" in out
    except Exception:
        return False


def _backup(p: Path, stamp: str) -> None:
    if p.exists():
        dst = backup_dir() / stamp / p.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)


def _write_json(p: Path, data: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def build_config(old: dict, version: str | None) -> dict:
    """hwTraffic config.json with the preset merged in. The mod keeps every saved value only when the file's
    version is its own (main.lua loadConfig), else just the ESC-menu ones: physicsCap is not one of those, so the
    file carries the installed version and 'apply' should run again after a mod update."""
    cfg = dict(old) if isinstance(old, dict) else {}
    v = dict(cfg.get("v") or {})
    t = dict(cfg.get("t") or {})
    v.update(PRESET_V)
    t.update(PRESET_T)
    cfg["v"], cfg["t"] = v, t
    cfg["preset"] = "Custom"          # a named preset would reset realSlots/worldMax/caps on load
    cfg["presetsV"] = 2
    if version:
        cfg["version"] = version
    cfg.setdefault("modEnabled", True)
    return cfg


def apply_preset(user: Path | None = None, force: bool = False) -> list[str]:
    user = user or user_dir()
    if beamng_running() and not force:
        raise RuntimeError("BeamNG.drive is running: close it first (it rewrites its settings when it exits)")
    copies = [c for c in find_copies(user) if c["active"] is not False]
    version = copies[0]["version"] if copies else None
    stamp = "preset_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    done = []
    hw = user / "settings" / "hwTraffic" / "config.json"
    _backup(hw, stamp)
    _write_json(hw, build_config(read_json(hw), version))
    done.append(str(hw))
    for name, vals in (("settings.json", GAME_SETTINGS), ("beamngEarth.json", EARTH_SETTINGS)):
        p = user / "settings" / name
        data = read_json(p)
        if p.exists() and not data:
            raise RuntimeError(f"{p} could not be read as JSON: left alone")
        if all(data.get(k) == v for k, v in vals.items()):
            continue
        _backup(p, stamp)
        data.update(vals)
        _write_json(p, data)
        done.append(str(p))
    return done


def install(zip_path: Path, user: Path | None = None) -> list[str]:
    """Put hwTraffic.zip in <user>/mods and move every other copy to the backup folder (only one may load)."""
    user = user or user_dir()
    if beamng_running():
        raise RuntimeError("BeamNG.drive is running: close it first")
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        if MAIN_LUA not in names or any(n.startswith("/") or ".." in n.split("/") for n in names):
            raise RuntimeError(f"{zip_path} is not a clean hwTraffic zip")
    stamp = "install_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    target = user / "mods" / MOD_FILE
    moved = []
    for c in find_copies(user):
        p = Path(c["path"])
        if p.resolve() == target.resolve():
            continue
        dst = backup_dir() / stamp / "old_copies" / p.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(dst))
        moved.append(f"{p} -> {dst}")
    if target.exists():
        _backup(target, stamp)
    shutil.copy2(zip_path, target)
    return moved + [f"installed {target}"]


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else "status"
    try:
        if cmd == "status":
            s = status()
            print(s["text"])
            for c in s["copies"]:
                print(f"  {c['kind']:8} {c['version'] or '?':8} {'on ' if c['active'] is not False else 'off'} {c['path']}")
            for d in s["preset_diff"]:
                print(f"  differs: {d}")
            return 0 if s["state"] == "ok" else 1
        if cmd == "apply":
            for p in apply_preset(force="--force" in argv):
                print(f"wrote {p}")
            print(f"{PRESET_NAME} preset applied: 5 physics cars on highways (+1 hidden standby), at most 6 with the "
                  "game's own traffic, EU car pool, FPS guard 60 fps. Start BeamNG.drive to use it.")
            return 0
        if cmd == "install" and len(argv) > 1:
            for line in install(Path(argv[1])):
                print(line)
            return 0
    except RuntimeError as e:
        print(f"ERROR: {e}")
        return 2
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main())
