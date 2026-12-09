"""Start the world server (earthd.py) with the Vilnius install's local pool fix, without changing earthd.py or pools.py.

run_vilnius.bat starts this instead of earthd.py, with the same arguments. It swaps pools.SlotPool for
slotaging.AgedSlotPool (the trees' batch is no longer starved by a cold road queue), then runs earthd.py as the main
script, exactly as "python earthd.py ..." would.

Why not edit those two files: the cache keys hold their bytes. pools.py is in the revisit cache's code key
(revisit.source_closure) and earthd.py in the terrain block cache's (blockcache._code_id), so any edit of either makes
the whole city a first visit again. VILNIUS_TREES_FIX=off: earthd.py as it is.
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    target = os.path.join(HERE, "earthd.py")
    if sys.path[0] != HERE:
        sys.path.insert(0, HERE)        # (as a script start's: the server's modules by name)
    if os.environ.get("VILNIUS_TREES_FIX", "on").strip().lower() not in ("off", "0", "no", "false"):
        try:
            import pools
            import slotaging
            pools.SlotPool = slotaging.AgedSlotPool
        except Exception as e:          # (the server without the fix rather than no server)
            print(f"vilnius_earthd: trees fix not applied ({type(e).__name__}: {e})", file=sys.stderr, flush=True)
    sys.argv[0] = target
    runpy.run_path(target, run_name="__main__")


if __name__ == "__main__":
    main()
