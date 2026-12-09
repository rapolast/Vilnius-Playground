"""Big read-only tables shared by all of the server's processes through memory-mapped files (Vilnius data: the tree
inventory, the city's street lines; 2026-12-09, a 16 GB PC).

Every process that asked for such a table read and indexed its source file itself and kept its own copy: the 2.3 M
tree inventory was 129 MB held and ~950 MB while loading, the GRPK widths 139 MB held and ~450 MB while loading, in
each of the 5 processes, and again in every process the memory watchdog replaced. Here the table is built once into
plain .npy files beside its source (<source folder>/.mmcache/<tag>-<key>/) and every process maps them read-only:
the pages are the system's file cache, one copy for all processes, not counted in a process's private memory, and
given back by the system when memory is short.

load(sources, tag, version, build) -> (arrays {name: ndarray}, meta). key: the sources' sizes and times and version,
so a changed source file or layout builds a new folder (the old ones are deleted when no process maps them).
BNE_MMCACHE=off: build() in memory, as before. Any failure to write or map: the same.
"""
import hashlib
import json
import logging
import os
import shutil
import time

import numpy as np

log = logging.getLogger("earthd.mmcache")

ON = os.environ.get("BNE_MMCACHE", "on").strip().lower() not in ("off", "0", "false", "no")
LOCK_STALE_S = 600.0        # a builder's lock file this old: its process died
WAIT_S = 240.0              # another process is building: waited for this long, then built in memory


def src_key(sources, version):
    h = hashlib.sha1(str(version).encode())
    for p in sources:
        try:
            st = os.stat(p)
            h.update(f"{os.path.basename(p)}:{st.st_size}:{st.st_mtime_ns};".encode())
        except OSError:
            h.update(b"-;")
    return h.hexdigest()[:12]


def _read(d):
    with open(os.path.join(d, "meta.json"), encoding="utf-8") as fh:
        doc = json.load(fh)
    arrays = {}
    for name, size in doc["arrays"].items():
        fp = os.path.join(d, name + ".npy")
        if size:    # (np.asarray: a plain ndarray over the mapping, which it keeps alive)
            arrays[name] = np.asarray(np.load(fp, mmap_mode="r", allow_pickle=False))
        else:       # (an empty file cannot be mapped)
            arrays[name] = np.load(fp, allow_pickle=False)
    return arrays, doc["meta"]


def _write(d, arrays, meta):
    tmp = f"{d}.tmp{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    try:
        for name, a in arrays.items():
            np.save(os.path.join(tmp, name + ".npy"), np.ascontiguousarray(a), allow_pickle=False)
        with open(os.path.join(tmp, "meta.json"), "w", encoding="utf-8") as fh:
            json.dump({"arrays": {n: int(np.asarray(a).size) for n, a in arrays.items()}, "meta": meta}, fh)
        os.rename(tmp, d)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _lock(lock, d):
    """True: this process builds. "ready": another one built it meanwhile. False: waited too long."""
    t0 = time.time()
    while True:
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            if os.path.isfile(os.path.join(d, "meta.json")):    # (built and unlocked between this process's two looks)
                os.remove(lock)
                return "ready"
            return True
        except FileExistsError:
            pass
        if os.path.isfile(os.path.join(d, "meta.json")):
            return "ready"
        try:
            if time.time() - os.path.getmtime(lock) > LOCK_STALE_S:
                os.remove(lock)
                continue
        except OSError:
            continue
        if time.time() - t0 > WAIT_S:
            return False
        time.sleep(0.5)


def _prune(base, tag, keep):
    try:
        for fn in os.listdir(base):
            if fn.startswith(tag + "-") and fn != keep and os.path.isdir(os.path.join(base, fn)):
                shutil.rmtree(os.path.join(base, fn), ignore_errors=True)   # (still mapped somewhere: stays)
    except OSError:
        pass


def load(sources, tag, version, build):
    """(arrays, meta) of build() -> ({name: ndarray}, json-able meta), memory-mapped from the shared files."""
    if not ON:
        return build()
    base = os.path.join(os.path.dirname(os.path.abspath(sources[0])), ".mmcache")
    name = f"{tag}-{src_key(sources, version)}"
    d = os.path.join(base, name)
    try:
        if os.path.isfile(os.path.join(d, "meta.json")):
            return _read(d)
    except Exception as ex:
        log.warning("mmcache: %s unreadable (%s: %s), built in memory", d, type(ex).__name__, ex)
        return build()
    lock = d + ".lock"
    try:
        os.makedirs(base, exist_ok=True)
        got = _lock(lock, d)
    except OSError as ex:
        log.warning("mmcache: %s not writable (%s), built in memory", base, ex)
        return build()
    if got is not True:
        if got == "ready":
            try:
                return _read(d)
            except Exception:
                pass
        return build()
    try:
        arrays, meta = build()
        try:
            t = time.time()
            _write(d, arrays, meta)
            log.info("mmcache: %s written (%.0f MB, %.1f s): shared by the server's processes from now on", d,
                     sum(np.asarray(a).nbytes for a in arrays.values()) / 2 ** 20, time.time() - t)
            _prune(base, tag, name)
        except Exception as ex:
            log.warning("mmcache: %s not written (%s: %s), kept in memory", d, type(ex).__name__, ex)
            return arrays, meta
    finally:
        try:
            os.remove(lock)
        except OSError:
            pass
    try:
        del arrays
        return _read(d)
    except Exception as ex:
        log.warning("mmcache: %s unreadable (%s: %s), built in memory", d, type(ex).__name__, ex)
        return build()
