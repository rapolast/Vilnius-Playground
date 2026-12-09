"""Live progress board for vilnius_batch_pipeline.py (builder [U] and the other batch bakes), 2026-12-08.

A block at the bottom of the console, redrawn every second, with the log scrolling above it:

  VILNIUS BUILDER  photo facades                                   running 0:42:10
  Chunks  [#############..........................]  123/710  17%   ETA 3:12  done ~18:40
  Photos  [#########..............................]  8.1k/46.6k   12.6 GB   5.4 MB/s
  Facades 2,345 buildings photo-textured so far (57% of the rebaked ones)  failed 0
  PC      disk K: 140 GB free   RAM 9.8/16.0 GB
  [1] 500_-3_4  aplinkkelis_west   Blender: baking walls (1/2)       0:34
  [2] 500_2_7   snipiskes          downloading photos 41/120         0:12
  last    500_1_5 in 1:02: 54/80 buildings photo-textured

Off when stdout is not a console (the plain log lines as before) or with BNE_VILNIUS_PROGRESS=0.
"""
import logging
import os
import shutil
import sys
import threading
import time

BAR_W = 38

# Blender output line prefix -> stage shown on the board
_STAGES = (
    ("[bake] Building LoD2 target", "Blender: building the LoD2 buildings"),
    ("[bake] Target:", "Blender: unwrapping UVs"),
    ("[bake] Loading Vilnius_mesh_2022", "Blender: loading the photo mesh"),
    ("[bake] Source:", "Blender: photo mesh loaded"),
    ("[bake] Pass 0", "Blender: wide fill pass"),
    ("[bake] Pass 1/2", "Blender: baking walls (1/2)"),
    ("[bake] Pass 2/2", "Blender: baking roofs (2/2)"),
    ("[bake] Pass N", "Blender: baking relief (bump map)"),
    ("[bake] Bake finished", "Blender: checking misses"),
    ("[bake] Per-building miss", "cleaning the atlas (inpaint, colour)"),
    ("[postprocess]", "compressing the atlas (DDS)"),
    ("[bake] Exported", "Blender: done"),
    ("[bake] No photomesh coverage", "Blender: no photos here, plain materials"),
)


def _fmt_t(s):
    s = int(max(0, s))
    h, r = divmod(s, 3600)
    m, s = divmod(r, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _fmt_n(n):
    return f"{n / 1000:.1f}k" if n >= 10000 else f"{n:,}"


def _bar(frac, width=BAR_W):
    frac = min(1.0, max(0.0, frac))
    full = int(frac * width)
    part = int((frac * width - full) * 4)
    return "#" * full + ("" if full >= width else ".:+*"[part]) + "." * max(0, width - full - 1)


def _ram_gb():
    if os.name != "nt":
        return None
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        ms = MS()
        ms.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        return (ms.ullTotalPhys - ms.ullAvailPhys) / 2**30, ms.ullTotalPhys / 2**30
    except Exception:  # noqa: BLE001
        return None


class Board:
    def __init__(self, title, total_chunks, disk_path, workers, enabled=None):
        if enabled is None:
            enabled = sys.stdout.isatty() and os.environ.get("BNE_VILNIUS_PROGRESS", "1").strip() != "0"
        self.enabled = enabled
        self.title = title
        self.total = max(1, total_chunks)
        self.disk_path = disk_path
        self.workers = workers
        self.lock = threading.RLock()
        self.t0 = time.time()
        self.done = 0
        self.failed = 0
        self.blds_baked = 0
        self.blds_total = 0
        self.photos_total = 0
        self.photos_done = 0
        self.bytes_dl = 0
        self._dl_hist = []          # (t, bytes so far) for the speed over the last ~30 s
        self.slots = {}             # chunk id -> [slot no, zone, stage, stage t0]
        self.last = ""
        self._drawn = 0
        self._stop = threading.Event()
        self._thread = None
        if enabled:
            if os.name == "nt":
                os.system("")       # switch the console into VT mode (ANSI cursor codes)
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    # --- updates -------------------------------------------------------------------------------------------
    def set_photos_total(self, n):
        with self.lock:
            self.photos_total = n

    def start(self, ch_id, zone):
        with self.lock:
            used = {v[0] for v in self.slots.values()}
            no = next(i for i in range(1, len(used) + 2) if i not in used)
            self.slots[ch_id] = [no, zone, "preparing", time.time()]

    def stage(self, ch_id, text):
        with self.lock:
            s = self.slots.get(ch_id)
            if s and s[2] != text:
                s[2], s[3] = text, time.time()

    def blender_line(self, ch_id, line):
        for prefix, text in _STAGES:
            if line.startswith(prefix):
                self.stage(ch_id, text)
                return

    def downloaded(self, nbytes):
        with self.lock:
            self.photos_done += 1
            self.bytes_dl += nbytes
            now = time.time()
            self._dl_hist.append((now, self.bytes_dl))
            while self._dl_hist and now - self._dl_hist[0][0] > 30:
                self._dl_hist.pop(0)

    def finish(self, ch_id, metrics=None, elapsed=0.0, failed=False):
        with self.lock:
            self.slots.pop(ch_id, None)
            self.done += 1
            if failed:
                self.failed += 1
                self.last = f"{ch_id} FAILED (see the log above; [4] retries failed chunks)"
                return
            m = metrics or {}
            b, t = int(m.get("baked_blds", 0)), int(m.get("total_blds", 0))
            self.blds_baked += b
            self.blds_total += t
            self.last = f"{ch_id} in {_fmt_t(elapsed)}: {b}/{t} buildings photo-textured"

    # --- drawing -------------------------------------------------------------------------------------------
    def _lines(self):
        now = time.time()
        run = now - self.t0
        w = shutil.get_terminal_size((100, 30)).columns - 1
        frac = self.done / self.total
        if self.done:
            eta = run / self.done * (self.total - self.done)
            eta_s = f"ETA {_fmt_t(eta)}  done ~{time.strftime('%H:%M', time.localtime(now + eta))}"
        else:
            eta_s = "ETA after the first chunk"
        out = [f" VILNIUS BUILDER  {self.title}".ljust(max(0, w - 16)) + f"running {_fmt_t(run)}",
               f" Chunks  [{_bar(frac)}] {self.done:>4}/{self.total}  {frac * 100:4.0f}%   {eta_s}"]
        if self.photos_total:
            speed = self.bytes_dl / max(1.0, run) / 1e6          # run average until 5 s of recent history
            if len(self._dl_hist) > 1 and now - self._dl_hist[0][0] >= 5:
                t_a, b_a = self._dl_hist[0]
                speed = (self.bytes_dl - b_a) / max(1.0, now - t_a) / 1e6
            out.append(f" Photos  [{_bar(self.photos_done / max(1, self.photos_total))}] "
                       f"{_fmt_n(self.photos_done)}/{_fmt_n(self.photos_total)}   "
                       f"{self.bytes_dl / 1e9:.1f} GB   {speed:.1f} MB/s")
        pct = f" ({100 * self.blds_baked / self.blds_total:.0f}% of the rebaked ones)" if self.blds_total else ""
        out.append(f" Facades {self.blds_baked:,} buildings photo-textured so far{pct}   failed {self.failed}")
        pc = []
        try:
            pc.append(f"disk {os.path.splitdrive(os.path.abspath(self.disk_path))[0] or '/'} "
                      f"{shutil.disk_usage(self.disk_path).free / 1e9:.0f} GB free")
        except OSError:
            pass
        ram = _ram_gb()
        if ram:
            pc.append(f"RAM {ram[0]:.1f}/{ram[1]:.1f} GB")
        if pc:
            out.append(" PC      " + "   ".join(pc))
        for ch_id, (no, zone, text, t_st) in sorted(self.slots.items(), key=lambda kv: kv[1][0]):
            out.append(f" [{no}] {ch_id:<10} {zone:<20} {text:<42} {_fmt_t(now - t_st)}")
        if self.last:
            out.append(f" last    {self.last}")
        return [ln[:w] for ln in out]

    def _clear(self):
        if self._drawn:
            sys.stdout.write(f"\x1b[{self._drawn}F\x1b[J")
            self._drawn = 0

    def _draw(self):
        lines = self._lines()
        sys.stdout.write("\x1b[2m" + "-" * min(80, shutil.get_terminal_size((100, 30)).columns - 1) + "\x1b[0m\n")
        sys.stdout.write("\n".join(lines) + "\n")
        sys.stdout.flush()
        self._drawn = len(lines) + 1

    def redraw(self):
        if not self.enabled:
            return
        with self.lock:
            self._clear()
            self._draw()

    def print_above(self, text):
        with self.lock:
            self._clear()
            sys.stdout.write(text + "\n")
            self._draw()

    def _loop(self):
        while not self._stop.wait(1.0):
            try:
                self.redraw()
            except Exception:  # noqa: BLE001
                pass

    def close(self):
        if not self.enabled:
            return
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        self.redraw()        # the final board stays on screen


class BoardHandler(logging.Handler):
    """Console log lines printed above the board (the board stays at the bottom)."""

    def __init__(self, board):
        super().__init__()
        self.board = board

    def emit(self, record):
        try:
            self.board.print_above(self.format(record))
        except Exception:  # noqa: BLE001
            self.handleError(record)


class _Null:
    enabled = False

    def __getattr__(self, name):
        return lambda *a, **k: None


NULL = _Null()
