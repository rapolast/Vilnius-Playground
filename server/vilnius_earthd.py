"""Start the world server (earthd.py) with the Vilnius install's local pool fix, without changing earthd.py or pools.py.

run_vilnius.bat starts this instead of earthd.py, with the same arguments. It swaps pools.SlotPool for
slotaging.AgedSlotPool (the trees' batch is no longer starved by a cold road queue), then runs earthd.py as the main
script, exactly as "python earthd.py ..." would. It also starts vilniusdriven.py's recorder of the road tiles driven
(VILNIUS_DRIVEN=off: none).

Why not edit those two files: the cache keys hold their bytes. pools.py is in the revisit cache's code key
(revisit.source_closure) and earthd.py in the terrain block cache's (blockcache._code_id), so any edit of either makes
the whole city a first visit again. VILNIUS_TREES_FIX=off: earthd.py as it is.
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def lt_speed_season(today=None):
    """Lithuania's speed season on a date: "summer" 1 April - 31 October, else "winter" (navgraph.KMH_COUNTRY)."""
    import datetime
    d = today or datetime.date.today()
    return "summer" if 4 <= d.month <= 10 else "winter"


# The in-game Experimental page's switches that key no cache (revisit.NOT_SWITCHES): live weather and the stale-road
# experiment. upstream's launcher.py / start.py put the page's switches into the server's environment
# (experimental.apply); earthd.py itself never reads them, so a server started from run_vilnius.bat or vilnius.bat ran
# with none of the page's choices (round 37, 2026-12-09). These are applied from the page; the keyed switches (Revamped
# roads, Drop rails ...) are not: each re-keys every road tile and none is checked against the Vilnius patches yet.
# VILNIUS_GAME_SWITCHES=all applies the whole page (as upstream's launcher does), =off none (the old behaviour).
LIVE_SWITCHES = ("expStaleRevisit", "expWinter", "expWetRoads", "expLeafCycle", "expLocalSnow", "expLocalRoadState")
# The low-risk keyed switches Rapolas chose to follow too (2026-12-09, round 37): each re-keys the road tiles (one rebuild)
LOW_RISK_SWITCHES = ("roadSigns", "expDropRails", "expEntranceFlares", "expPriorityStops", "expCliffWalls",
                     "expRailCollide", "expCatenary", "expRailCrossings", "expRailTunnels", "expRailCurves",
                     "expWatertight", "expEuScenery")


def _user_dir(argv):
    for i, a in enumerate(argv):
        if a == "--user-dir" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--user-dir="):
            return a.split("=", 1)[1]
    return os.environ.get("BNE_BEAMNG_USER_DIR") or None


def apply_game_switches(environ=None, argv=None):
    """The page's switches (settings\\beamngEarth.json in the game's user folder) into environ by experimental.apply's
    rules (a variable already set by hand is kept; a dependent switch only with its needed one in effect). Returns the
    ids applied."""
    environ = os.environ if environ is None else environ
    mode = environ.get("VILNIUS_GAME_SWITCHES", "live").strip().lower()
    if mode in ("off", "0", "no", "false"):
        return []
    import experimental
    d = experimental.read_settings(_user_dir(sys.argv if argv is None else argv))
    if mode == "all":
        return experimental.apply(environ, None, d=d)
    ids = []
    for sid, feature_env, needs in experimental.FEATURES:
        if sid not in LIVE_SWITCHES + (LOW_RISK_SWITCHES if mode != "live-only" else ()) or not experimental.value(d, sid):
            continue
        if needs is not None and not experimental.env_value(environ, needs):
            continue
        for k, v in feature_env.items():
            environ.setdefault(k, v)
        if experimental.env_value(environ, sid):
            ids.append(sid)
    return ids


def main():
    target = os.path.join(HERE, "earthd.py")
    # (Lithuania's seasonal motorway limits, navgraph.lt_kmh: set before the server reads its keys; a value already set
    # wins, e.g. BNE_LT_SPEED_SEASON=summer all year to keep the road tiles from rebuilding on 1 November and 1 April)
    os.environ.setdefault("BNE_LT_SPEED_SEASON", lt_speed_season())
    if sys.path[0] != HERE:
        sys.path.insert(0, HERE)        # (as a script start's: the server's modules by name)
    try:                                # (the in-game Experimental page: before any server module reads its switches)
        on = apply_game_switches()
        print(f"vilnius_earthd: game switches applied: {', '.join(on) or 'none'}", file=sys.stderr, flush=True)
    except Exception as e:
        print(f"vilnius_earthd: game switches not read ({type(e).__name__}: {e})", file=sys.stderr, flush=True)
    if os.environ.get("VILNIUS_TREES_FIX", "on").strip().lower() not in ("off", "0", "no", "false"):
        try:
            import pools
            import slotaging
            pools.SlotPool = slotaging.AgedSlotPool
        except Exception as e:          # (the server without the fix rather than no server)
            print(f"vilnius_earthd: trees fix not applied ({type(e).__name__}: {e})", file=sys.stderr, flush=True)
    try:                                # (the road tiles driven, for a "my usual roads" pre-bake: vilniusdriven.py)
        import vilniusdriven
        vilniusdriven.install()
    except Exception as e:
        print(f"vilnius_earthd: driven-tile recorder off ({type(e).__name__}: {e})", file=sys.stderr, flush=True)
    try:                                # (headless fast whole-city pre-cache: vilnius_manager.bat [W] -> [H])
        import vilniusprecache
        if vilniusprecache.install():
            print("vilnius_earthd: headless fast pre-cache on", file=sys.stderr, flush=True)
    except Exception as e:
        print(f"vilnius_earthd: fast pre-cache off ({type(e).__name__}: {e})", file=sys.stderr, flush=True)
    sys.argv[0] = target
    runpy.run_path(target, run_name="__main__")


if __name__ == "__main__":
    main()
