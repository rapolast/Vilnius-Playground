"""Where the Vilnius layer's files are: one place instead of a K:\\SteamLibrary\\... default in every script.

The install folder (ROOT) holds data\\lithuania, cache, tools, venv and the repo (BeamNG.Earth). Found, in order:
BNE_VILNIUS_ROOT (the .bat menus set it), else the first folder up from this file with a data\\lithuania in it (the
repo's scripts\\ sits two levels under it), else the folder above the repo. The game's user folder (the mods) is
BNE_BEAMNG_USER_DIR, else a beamNG.drive.mods\\current beside the install folder, else BeamNG's own default.
Blender: BNE_BLENDER_EXE, else Blender 3.2 (what the bake was written for), else the newest one installed.

    import vilnius_paths as vp
    vp.ROOT, vp.DATA_LT, vp.CACHE, vp.TEXCONV, vp.USER_DIR, vp.UNPACKED_MOD, vp.LOD2_OUT, vp.blender_exe()
"""
import glob
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)                    # (scripts\ is in the repo, or in an older copy beside it)


def _is_repo(d):
    return os.path.isfile(os.path.join(d, "server", "buildings.py"))


def _find_root():
    env = os.environ.get("BNE_VILNIUS_ROOT", "").strip()
    if env:
        return os.path.abspath(env)
    d = HERE
    for _ in range(4):
        if os.path.isdir(os.path.join(d, "data", "lithuania")):
            return d
        up = os.path.dirname(d)
        if up == d:
            break
        d = up
    # (no data yet: a first run) the folder holding the repo when this is the repo's copy, else this copy's parent
    if _is_repo(REPO):
        return os.path.dirname(REPO)
    return REPO


ROOT = _find_root()
# the BeamNG.Earth repo (server\, mod\): this copy's repo, else the one inside the install folder
EARTH_REPO = REPO if _is_repo(REPO) else os.path.join(ROOT, "BeamNG.Earth")
SERVER_DIR = os.path.join(EARTH_REPO, "server")
DATA_LT = os.path.join(ROOT, "data", "lithuania")
CACHE = os.environ.get("BNGE_CACHE_DIR", "").strip() or os.path.join(ROOT, "cache")
TOOLS = os.path.join(ROOT, "tools")
TEXCONV = os.environ.get("BNE_TEXCONV_EXE", "").strip() or os.path.join(TOOLS, "texconv.exe")
VENV_PY = os.path.join(ROOT, "venv", "Scripts", "python.exe")
PASTATAI_DIR = os.environ.get("BNE_PASTATAI_DIR", "").strip() or os.path.join(DATA_LT, "pastatai_3d")
I3S_DIR = os.environ.get("BNE_FACADE_I3S_DIR", "").strip() or os.path.join(DATA_LT, "i3s_vilnius")


def _find_user_dir():
    env = os.environ.get("BNE_BEAMNG_USER_DIR", "").strip()
    if env:
        return os.path.abspath(env)
    beside = os.path.join(os.path.dirname(ROOT), "beamNG.drive.mods", "current")
    if os.path.isdir(beside):
        return beside
    local = os.environ.get("LOCALAPPDATA", "")
    if local:
        for ver in sorted(glob.glob(os.path.join(local, "BeamNG", "BeamNG.drive", "current")) +
                          glob.glob(os.path.join(local, "BeamNG.drive", "current"))):
            return ver
    return beside


USER_DIR = _find_user_dir()
UNPACKED_MOD = os.path.join(USER_DIR, "mods", "unpacked", "beamng_earth")
LOD2_OUT = os.path.join(UNPACKED_MOD, "levels", "beamng_earth", "art", "shapes", "vilnius_lod2")
THREEDMR_CACHE = os.path.join(USER_DIR, "temp", "beamngEarth", "threedmr_cache")


def blender_exe():
    env = os.environ.get("BNE_BLENDER_EXE", "").strip()
    if env:
        return env
    base = os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "Blender Foundation")
    want = os.path.join(base, "Blender 3.2", "blender.exe")
    if os.path.isfile(want):
        return want
    found = []
    for p in glob.glob(os.path.join(base, "Blender *", "blender.exe")):
        m = re.search(r"Blender (\d+)\.(\d+)", p)
        if m:
            found.append(((int(m.group(1)), int(m.group(2))), p))
    return max(found)[1] if found else want


if __name__ == "__main__":
    for k in ("ROOT", "EARTH_REPO", "SERVER_DIR", "DATA_LT", "CACHE", "TEXCONV", "VENV_PY", "PASTATAI_DIR", "I3S_DIR", "USER_DIR", "UNPACKED_MOD",
              "LOD2_OUT"):
        print(f"{k:13s} {globals()[k]}  {'(ok)' if os.path.exists(globals()[k]) else '(missing)'}")
    b = blender_exe()
    print(f"{'BLENDER':13s} {b}  {'(ok)' if os.path.isfile(b) else '(missing)'}")
