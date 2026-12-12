"""The game's own memory, beside the server's (memwatch's log line; round50_ram_opt, 2026-12-12).

The server's memory watchdog measured only the server. The game (BeamNG.drive.x64) was not measured anywhere, so its
RAM could only be inferred (the PC's 16 GB minus the server minus what was free). This samples the running game's
processes every SAMPLE_S from memwatch's thread and keeps the peaks; memwatch logs one line with them at its summary
cadence:

  memory: the game at 7310 MB private, 6905 MB working set (2 processes; peak 7702 private / 7250 working set; GPU
  dedicated 5120 MB, peak 6012)

Windows: K32GetProcessMemoryInfo (PrivateUsage, WorkingSetSize) of every BeamNG.drive.x64.exe (cpupin.game_pids: the
main process and its CEF helpers), and the GPU's dedicated memory of those processes from the "GPU Process Memory"
performance counters (pdh.dll; left out where they cannot be read). Linux: VmRSS of the game's processes (no GPU).
BNGE_GAMEMEM=off: not sampled, no line. Read-only: nothing here changes what the game or the server do.
"""
import logging
import os
import sys
import threading
import time

log = logging.getLogger("earthd.memwatch")

ON = os.environ.get("BNGE_GAMEMEM", "on").strip().lower() not in ("off", "0", "false", "no")
GPU_ON = os.environ.get("BNGE_GAMEMEM_GPU", "on").strip().lower() not in ("off", "0", "false", "no")
SAMPLE_S = float(os.environ.get("BNGE_GAMEMEM_S", "") or 15.0)
WIN = sys.platform == "win32"

_lock = threading.Lock()
_state = {"last": None, "peak_priv": 0.0, "peak_ws": 0.0, "peak_gpu": None, "t": -1e9, "seen": False}
_pdh = {"q": None, "c": None, "failed": False}


def _win_mem(pid):
    """(private MB, working set MB) of a Windows process, or None."""
    import ctypes
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                           "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                           "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
                                           "PrivateUsage")]
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    k32.K32GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD)
    h = k32.OpenProcess(0x1000 | 0x0010, False, int(pid))      # PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ
    if not h:
        h = k32.OpenProcess(0x1000, False, int(pid))
    if not h:
        return None
    try:
        c = PMC()
        c.cb = ctypes.sizeof(c)
        if not k32.K32GetProcessMemoryInfo(h, ctypes.byref(c), c.cb):
            return None
        return c.PrivateUsage / 2 ** 20, c.WorkingSetSize / 2 ** 20
    finally:
        k32.CloseHandle(h)


def _linux_mem(pid):
    """(RSS MB, RSS MB) of a Linux process (no private-bytes twin there), or None."""
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    mb = int(line.split()[1]) / 1024.0
                    return mb, mb
    except OSError:
        return None
    return None


def _gpu_mb(pids):
    """The GPU's dedicated memory (MB) of pids, summed over the "GPU Process Memory(pid_<pid>_*)\\Dedicated Usage"
    counters; None where they cannot be read (then never asked again this session)."""
    if not (WIN and GPU_ON) or _pdh["failed"] or not pids:
        return None
    try:
        import ctypes
        from ctypes import wintypes
        pdh = ctypes.WinDLL("pdh")
        if _pdh["q"] is None:
            q, c = ctypes.c_void_p(), ctypes.c_void_p()
            if pdh.PdhOpenQueryW(None, None, ctypes.byref(q)) != 0:
                raise OSError("PdhOpenQueryW")
            if pdh.PdhAddEnglishCounterW(q, "\\GPU Process Memory(*)\\Dedicated Usage", None, ctypes.byref(c)) != 0:
                raise OSError("PdhAddEnglishCounterW")
            _pdh["q"], _pdh["c"] = q, c
        q, c = _pdh["q"], _pdh["c"]
        if pdh.PdhCollectQueryData(q) != 0:
            return None

        class VAL(ctypes.Union):
            _fields_ = [("longValue", ctypes.c_long), ("doubleValue", ctypes.c_double),
                        ("largeValue", ctypes.c_longlong)]

        class FMT(ctypes.Structure):
            _fields_ = [("CStatus", wintypes.DWORD), ("u", VAL)]

        class ITEM(ctypes.Structure):
            _fields_ = [("szName", ctypes.c_wchar_p), ("FmtValue", FMT)]

        size, count = wintypes.DWORD(0), wintypes.DWORD(0)
        PDH_FMT_LARGE, PDH_MORE_DATA = 0x400, 0x800007D2
        r = pdh.PdhGetFormattedCounterArrayW(c, PDH_FMT_LARGE, ctypes.byref(size), ctypes.byref(count), None)
        if (r & 0xFFFFFFFF) != PDH_MORE_DATA or not size.value:
            return None
        buf = (ctypes.c_byte * size.value)()
        r = pdh.PdhGetFormattedCounterArrayW(c, PDH_FMT_LARGE, ctypes.byref(size), ctypes.byref(count), buf)
        if r != 0:
            return None
        items = ctypes.cast(buf, ctypes.POINTER(ITEM))
        want = tuple(f"pid_{int(p)}_" for p in pids)
        total = 0
        for i in range(count.value):
            name = items[i].szName or ""
            if name.startswith(want):
                total += int(items[i].FmtValue.u.largeValue)
        return total / 2 ** 20
    except Exception as e:
        _pdh["failed"] = True
        log.debug("gamemem: GPU counters unreadable (%s: %s)", type(e).__name__, e)
        return None


def _pids():
    import cpupin
    return list(cpupin.game_pids())


def sample(now=None, pids_fn=None, mem_fn=None, gpu_fn=None):
    """One sample of the game's processes (at most every SAMPLE_S; now: the clock): their summed private and working
    set MB (and the GPU's dedicated MB) into the state and its peaks. Returns the sample dict, or None (off, not due,
    no game running)."""
    if not ON:
        return None
    now = time.monotonic() if now is None else now
    with _lock:
        if now - _state["t"] < SAMPLE_S:
            return None
        _state["t"] = now
    pids = (pids_fn or _pids)()
    mem_fn = mem_fn or (_win_mem if WIN else _linux_mem)
    priv = ws = 0.0
    n = 0
    for pid in pids:
        got = mem_fn(pid)
        if got:
            priv += got[0]
            ws += got[1]
            n += 1
    if not n:
        with _lock:
            _state["last"] = None
        return None
    gpu = (gpu_fn or _gpu_mb)(pids)
    s = {"priv": priv, "ws": ws, "n": n, "gpu": gpu}
    with _lock:
        _state["last"] = s
        _state["peak_priv"] = max(_state["peak_priv"], priv)
        _state["peak_ws"] = max(_state["peak_ws"], ws)
        if gpu is not None:
            _state["peak_gpu"] = max(_state["peak_gpu"] or 0.0, gpu)
        first = not _state["seen"]
        _state["seen"] = True
    if first:
        log.info("memory: the game found (%d processes, %.0f MB private): its memory goes in the summary line", n, priv)
    return s


def line():
    """memwatch's summary line for the game, or None (nothing sampled / no game running)."""
    with _lock:
        s, pp, pw, pg = _state["last"], _state["peak_priv"], _state["peak_ws"], _state["peak_gpu"]
    if not s:
        return None
    gpu = "" if s["gpu"] is None else f"; GPU dedicated {s['gpu']:.0f} MB, peak {pg or 0:.0f}"
    return (f"memory: the game at {s['priv']:.0f} MB private, {s['ws']:.0f} MB working set ({s['n']} processes; "
            f"peak {pp:.0f} private / {pw:.0f} working set{gpu})")


def status():
    """{gameMB, gameWsMB, gamePeakMB, gameGpuMB} for memwatch.status (empty: no game sampled)."""
    with _lock:
        s, pp, pg = _state["last"], _state["peak_priv"], _state["peak_gpu"]
    if not s:
        return {}
    out = {"gameMB": round(s["priv"]), "gameWsMB": round(s["ws"]), "gamePeakMB": round(pp)}
    if s["gpu"] is not None:
        out["gameGpuMB"] = round(s["gpu"])
        out["gameGpuPeakMB"] = round(pg or 0)
    return out
