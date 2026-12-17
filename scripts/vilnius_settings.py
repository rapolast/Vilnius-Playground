"""The Vilnius launcher's settings: one list of every setting (its label, a plain explanation, its range and default,
and how it reaches the server), the saved file (<install folder>\\vilnius_settings.json) and the server environment
and options made from them.

Every BNE_* variable the server sees is part of its cache keys BY VALUE (server/revisit.py keyed_env / keyed_value:
paths too), so with the default settings server_env() gives exactly the variables run_vilnius.bat (the install
folder's copy) sets, with the same values: switching launchers rebuilds nothing. A setting changed away from that adds,
drops or changes variables only as the old .bat would have with the same change made by hand.

No new BNE_* variable is ever introduced here (the launcher's own values travel as VL_*), for the same reason.

    import vilnius_settings as vs
    s = vs.load(root)            # saved values over the defaults
    env = vs.server_env(s, root, repo, user_dir)
    args = vs.server_args(s, user_dir, cache_dir)
"""
import json
import os

SETTINGS_NAME = "vilnius_settings.json"
VERSION = 1

# Tree cells prepared ahead while parked: the Vilnius box run_vilnius.bat sets (round 18)
VEG_WARM_BOX = "54.57,25.02,54.83,25.48"
# The fixed Mapterhorn endpoint key run_vilnius.bat sets (round 29: Lithuania's archive is not in upstream's bindings)
MT_ENDPOINT = "sc5fdaf851fe797a4d22a0382"

# kind: "choice" (options: [(value, label)]), "slider" (min, max, step, unit), "toggle"
# applies: "start" = at the next Start; "rebuild" = at the next Start, and roads/tiles rebuild once;
#          "manifest" = written to the chunk manifest (the game reads it at level load); "later" = not wired yet
SETTINGS = [
    # ---- Look ----
    dict(id="building_mode", group="Look", label="Building mode", kind="choice", default="auto",
         options=[("auto", "Auto"), ("live", "Live streaming"), ("hybrid", "Hybrid"), ("static", "Static (baked)")],
         applies="start",
         help="How the city's houses get into the game. Live: the map server builds the houses near you from the "
              "city's 3D shapes and wraps them in the 2022 aerial photos while you drive, nothing to prepare. "
              "Static: houses baked in Blender beforehand are loaded as ready-made pieces: sharpest and smoothest, "
              "but only where you baked. Hybrid: baked houses where you have them, live ones everywhere else. "
              "Auto: Hybrid when there are baked chunks, else Live."),
    dict(id="view_distance_m", group="Look", label="Building view distance", kind="slider", default=2000,
         min=800, max=3000, step=100, unit="m", applies="manifest",
         help="How far away the detailed baked houses appear. Bigger looks better from far away, but uses more "
              "graphics memory and loads more while you drive."),
    dict(id="skyline_far_m", group="Look", label="Skyline distance", kind="slider", default=6000,
         min=2000, max=8000, step=500, unit="m", applies="manifest",
         help="Tall buildings past the view distance are shown as simple shapes so the skyline isn't empty. "
              "Further = nicer horizon, a little more work for the graphics card."),
    dict(id="trees", group="Look", label="Real trees", kind="toggle", default=True, applies="rebuild",
         help="Puts trees where the map and the city's tree inventory say they stand. Off = fewer trees, more FPS."),
    dict(id="trees_warm", group="Look", label="Prepare trees ahead", kind="toggle", default=True, applies="start",
         help="While you're parked, the server quietly prepares tree areas for all of Vilnius so they appear at "
              "once later. Uses about 0.5 GB of disk, once."),
    dict(id="grade_major_m", group="Look", label="Road smoothing (big roads)", kind="slider", default=60,
         min=40, max=100, step=5, unit="m", applies="rebuild",
         help="Irons out bumps on motorways and main roads. Higher = smoother for fast laps, but hills get a bit "
              "flatter. 40 is BeamNG.Earth's own value."),
    dict(id="dir_signs", group="Look", label="Direction signs", kind="toggle", default=True, applies="rebuild",
         help="Blue and green signs at junctions that point to towns."),
    dict(id="deshadow", group="Look", label="Shadow removal on ground photos", kind="choice", default="off",
         options=[("off", "Off (recommended)"), ("lambert", "Slopes only"), ("full", "Full")], applies="rebuild",
         help="Aerial photos have shadows baked in; this tries to wipe them so the game's own sun looks right. "
              "Full is cleanest but slower to build tiles. Recommended: off."),
    dict(id="season", group="Look", label="Season of trees and ground photos", kind="choice", default="off",
         options=[("off", "Summer all year (recommended)"), ("auto", "Real date"), ("spring", "Spring"),
                  ("fall", "Autumn"), ("winter", "Winter")], applies="rebuild",
         help="Leaf colour of the trees and the colour grade of the ground photos. 'Real date' turns oaks brown and "
              "verges dull in winter. Summer matches Street View best. Ground photos are made again once after a change."),
    dict(id="weather", group="Look", label="Real weather on the roads", kind="choice", default="game",
         options=[("game", "As set in the game (recommended)"), ("winter", "Force snow, ice and rain"),
                  ("wet", "Force rain only"), ("off", "Always dry")], applies="start",
         help="Grip follows the real weather where you drive: snow and ice in winter (roads cleared by how important "
              "they are), wet roads after rain, bare trees in winter. 'As set in the game' uses the in-game "
              "BeamNG.Earth Experimental switches (Winter, Wet roads); the Force choices override them. In the game, a "
              "Weather preset or Off also turns the real snow and ice off. Always dry = the same grip all year, best "
              "for comparing hotlap times. Nothing is rebuilt when you change it."),
    dict(id="stale_roads", group="Speed", label="Show old roads while rebuilding", kind="toggle", default=True,
         applies="start",
         help="After an update to the map server, roads you already built show at once and are quietly rebuilt "
              "behind you. Off = wait for the new roads. Turn off if roads ever look mismatched."),
    # ---- Speed and memory ----
    dict(id="budget", group="Speed", label="Server memory tier", kind="choice", default="auto",
         options=[("auto", "Auto (by RAM)"), ("desktop", "Desktop"), ("small", "Small"), ("lean", "Lean (8 GB PCs)")],
         applies="start",
         help="How much RAM the map server may use. Lean is for 8 GB PCs: slower loading, but the game won't run "
              "out of memory. Auto picks by your RAM."),
    dict(id="revisit_gb", group="Speed", label="Revisit memory", kind="slider", default=20,
         min=2, max=30, step=1, unit="GB", applies="start",
         help="How much already-built map the server keeps on hand so driving back is instant. Lower it if the PC "
              "feels short of RAM."),
    # ---- Storage ----
    dict(id="cache_cap_gb", group="Storage", label="Map cache size", kind="slider", default=50,
         min=10, max=200, step=5, unit="GB", applies="start",
         help="How much disk the built map may fill. When full, the oldest parts are thrown away and rebuilt if "
              "you go back."),
    # ---- Game ----
    dict(id="start_game", group="Game", label="Also start BeamNG", kind="toggle", default=False, applies="later",
         help="Start the game through Steam too, and stop the server when the game closes. (Comes in the next "
              "launcher step.)"),
]

BY_ID = {s["id"]: s for s in SETTINGS}


def defaults():
    return {s["id"]: s["default"] for s in SETTINGS}


def settings_path(root):
    return os.path.join(root, SETTINGS_NAME)


def _valid(s, v):
    k = s["kind"]
    if k == "toggle":
        return isinstance(v, bool)
    if k == "choice":
        return v in [o[0] for o in s["options"]]
    if k == "slider":
        return isinstance(v, (int, float)) and not isinstance(v, bool) and s["min"] <= v <= s["max"]
    return False


def parse_value(sid, text):
    """A value typed on the command line (--set id=value) as the setting's type; ValueError when it doesn't fit."""
    s = BY_ID.get(sid)
    if s is None:
        raise ValueError(f"no setting called {sid!r}; settings: {', '.join(BY_ID)}")
    t = text.strip().lower()
    if s["kind"] == "toggle":
        if t in ("on", "1", "yes", "true"):
            return True
        if t in ("off", "0", "no", "false"):
            return False
        raise ValueError(f"{sid}: on or off")
    if s["kind"] == "slider":
        v = float(t)
        v = int(v) if v == int(v) else v
    else:
        v = t
    if not _valid(s, v):
        if s["kind"] == "slider":
            raise ValueError(f"{sid}: {s['min']} to {s['max']} {s['unit']}")
        raise ValueError(f"{sid}: one of {', '.join(o[0] for o in s['options'])}")
    return v


def load(root):
    """The saved settings over the defaults (unknown or invalid saved values are ignored)."""
    vals = defaults()
    try:
        with open(settings_path(root), encoding="utf-8") as f:
            saved = json.load(f).get("settings", {})
    except (OSError, ValueError, AttributeError):
        saved = {}
    for k, v in saved.items():
        if k in BY_ID and _valid(BY_ID[k], v):
            vals[k] = v
    return vals


def save(root, vals):
    data = {"version": VERSION, "settings": {k: vals[k] for k in BY_ID if k in vals}}
    p = settings_path(root)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, p)


def manifest_path(user_dir):
    return os.path.join(user_dir, "mods", "unpacked", "beamng_earth", "levels", "beamng_earth", "art", "shapes",
                        "vilnius_lod2", "chunks_manifest.json")


def baked_chunks(user_dir):
    """How many baked chunks the active manifest lists (0 when there is none)."""
    try:
        with open(manifest_path(user_dir), encoding="utf-8") as f:
            return len(json.load(f).get("chunks") or [])
    except (OSError, ValueError, AttributeError):
        return 0


def resolved_mode(vals, user_dir):
    m = vals["building_mode"]
    if m == "auto":
        return "hybrid" if baked_chunks(user_dir) else "live"
    return m


# mode -> (BNE_VILNIUS_STREAM, BNE_VILNIUS_LOD2_STATIC, manifest stream_mode): vilnius_batch_pipeline.set_building_mode
MODES = {"live": ("1", "0", True), "static": ("0", "1", False), "hybrid": ("1", "1", False)}


def server_env(vals, root, repo, user_dir):
    """{variable: value} the server is started with (on top of the launcher's own environment). With the defaults:
    exactly run_vilnius.bat's set lines (install folder copy, hybrid mode)."""
    j = os.path.join
    lt = j(root, "data", "lithuania")
    stream, static, _ = MODES[resolved_mode(vals, user_dir)]
    env = {
        "BNE_VILNIUS_ROOT": root,
        # (the old menus' run_vilnius.bat; kept as the same text whether or not that file still exists: it is part of
        # the cache key, and only vilnius_batch_pipeline --set-mode opens it)
        "BNE_VILNIUS_RUN_BAT": j(root, "run_vilnius.bat"),
        "BNE_LOCAL_DEM_DIR": j(lt, "terrarium"),
        "BNE_LOD2_DIR": j(lt, "lod2"),
        "BNE_VILNIUS_STREAM": stream,
        "BNE_PASTATAI_DIR": j(lt, "pastatai_3d"),
        "BNE_FACADE_I3S_DIR": j(lt, "i3s_vilnius"),
        "BNE_TEXCONV_EXE": j(root, "tools", "texconv.exe"),
        "BNE_CITY_TREES": j(lt, "trees", "vilnius_trees.npz"),
        "BNE_VILNIUS_PASSAGES": j(lt, "passages", "vilnius_passages.json"),
        "BNE_VILNIUS_CITY_ROADS": j(lt, "city", "vilnius_city_roads.json"),
        "BNE_VILNIUS_LOD2_STATIC": static,
        "BNE_GEN_GROUND": "off",
        # Fixed as run_vilnius.bat has them (the game's Experimental page has these too; dropping them from here
        # would re-key every road tile, so that waits for a planned one-time rebuild)
        "BNE_ROADSIGNS": "on",
        "BNE_REGIONAL_POLES": "europe",
        "BNE_RAIL_XING": "1",
        "BNE_CATENARY": "1",
        "BNE_GRADE_MAJOR": _num(vals["grade_major_m"]),
        # round34 (2026-12-09, as run_vilnius.bat): the bridge-end ski-ramp fixes; part of the road tiles' key
        "BNE_FAST_DECK_ENDS": "on",
        "BNE_FAST_GAP": "on",
        "BNE_FAST_DECK_GROUND": "on",
        # round_courtyard_ground (2026-12-16, as run_vilnius.bat): mapped speed bumps; part of the road tiles' key
        "BNE_CALMING": "on",
        "BNGE_CACHE_DIR": j(root, "cache"),
        "BNE_REVISIT_MB": str(int(vals["revisit_gb"] * 1000)),
        "BNGEARTH_RESTARTABLE": "1",
        "BNE_BEAMNG_USER_DIR": user_dir,
    }
    env["BNE_NATURAL_TREES"] = "on" if vals["trees"] else "off"
    if vals["trees_warm"]:
        env["BNE_VEG_WARM_BOX"] = VEG_WARM_BOX
    if vals["dir_signs"]:
        env["BNE_DIRSIGNS"] = "on"
    # (2026-12-09, as run_vilnius.bat: the fixed elevation key and longer-lived road processes; live-only switches,
    # revisit.NOT_SWITCHES: BNE_WINTER / BNE_WET_ROADS / BNE_LEAF_CYCLE / BNE_STALE_REVISIT key nothing)
    env["BNE_MT_ENDPOINT"] = MT_ENDPOINT
    env["BNGE_TASKS_PER_CHILD"] = "200"
    # ("game": nothing set, the in-game Experimental switches decide; set by hand they override them, 2026-12-09)
    if vals["weather"] == "winter":
        env["BNE_WINTER"] = "on"
    if vals["weather"] in ("winter", "wet"):
        env["BNE_WET_ROADS"] = "on"
    if vals["weather"] == "winter":
        env["BNE_LEAF_CYCLE"] = "on"
    if vals["weather"] == "off":
        env["BNE_WINTER"] = "off"
        env["BNE_WET_ROADS"] = "off"
    if vals["stale_roads"]:
        env["BNE_STALE_REVISIT"] = "on"
    if vals["budget"] != "auto":
        env["BNGE_BUDGET"] = vals["budget"]
    return env


def server_args(vals, user_dir, cache_dir):
    """server/earthd.py's options (run_vilnius.bat's, the cache cap and shadow removal from the settings)."""
    return ["--user-dir", user_dir, "--cache-dir", cache_dir, "--cache-cap", _num(vals["cache_cap_gb"]),
            "--deshadow", vals["deshadow"], "--season", vals.get("season", "off"), "--near-visual", "detail", "--airports", "on", "--sea", "on",
            "--trees", "on", "--buildings", "on", "--gas-stations", "on"]


def manifest_changes(vals, user_dir):
    """{key: value} the chunk manifest needs for these settings (only keys whose value differs from what is there;
    the loader's own defaults are left implicit). {} when there is no manifest."""
    p = manifest_path(user_dir)
    try:
        with open(p, encoding="utf-8") as f:
            man = json.load(f)
    except (OSError, ValueError):
        return {}
    want = {"stream_mode": MODES[resolved_mode(vals, user_dir)][2]}
    # vilniuslod2.lua defaults: LOAD_RADIUS_M 2000, SKY_FAR_M 6000
    for key, sid, lua_default in (("load_radius_m", "view_distance_m", 2000), ("skyline_far_m", "skyline_far_m", 6000)):
        v = vals[sid]
        if v != lua_default or key in man:
            want[key] = v
    implicit = {"stream_mode": False}       # (vilniuslod2.lua: a missing stream_mode is false)
    return {k: v for k, v in want.items() if man.get(k, implicit.get(k)) != v}


def apply_manifest(vals, user_dir):
    """Write manifest_changes into the manifest (atomically). Returns the changes made."""
    ch = manifest_changes(vals, user_dir)
    if not ch:
        return ch
    p = manifest_path(user_dir)
    with open(p, encoding="utf-8") as f:
        man = json.load(f)
    man.update(ch)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2)
    os.replace(tmp, p)
    return ch


def _num(v):
    return str(int(v)) if float(v) == int(v) else str(v)
