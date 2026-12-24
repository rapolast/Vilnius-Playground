"""One status line for the facade scripts: what is running now, how far, how long it still takes.

  [########..............]  38%  6 of 16  brick, try 2 of 5   left 5:20, ready about 22:47   running 3:10

Redrawn every second in a console window; finished parts stay above it as plain lines. Without a console (a log file)
only those plain lines are written.
"""
import shutil
import sys
import threading
import time

BAR = 22


def clock(s):
    s = int(max(0, s))
    h, m, s = s // 3600, s // 60 % 60, s % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


class Progress:
    """total: how many parts. parallel: parts finish side by side, so their pace is the time so far / parts done."""

    def __init__(self, total, parallel=False, wait_text="time left known after the first one"):
        self.total, self.parallel, self.wait_text = max(1, total), parallel, wait_text
        self.n, self.now, self.took = 0, "", []
        self.t0 = self.t = time.time()
        self.lock, self.live, self.wide = threading.RLock(), sys.stdout.isatty(), 0
        self._stop = threading.Event()
        if self.live:
            threading.Thread(target=self._loop, daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._stop.set()
        with self.lock:
            self._wipe()
            self.live = False

    def _pace(self):
        """Seconds for one part, or None. The middle one of the last parts: the first is often slower (it loads things)."""
        if not self.took:
            return None
        if self.parallel:
            return (self.t - self.t0) / self.n
        k = sorted(self.took[1:][-9:] or self.took)
        return k[len(k) // 2]

    def left(self):
        p = self._pace()
        if p is None:
            return None
        return max(p * (self.total - self.n) - min(time.time() - self.t, p), 0.)

    def line(self):
        p, left = self._pace(), self.left()
        part = min((time.time() - self.t) / p, .95) if p and self.n < self.total else 0
        f = min((self.n + part) / self.total, 1.)
        k = int(f * BAR)
        end = self.wait_text if left is None else f"left {clock(left)}, ready about {time.strftime('%H:%M', time.localtime(time.time() + left))}"
        return (f"[{'#' * k}{'.' * (BAR - k)}] {f * 100:3.0f}%  {min(self.n + 1, self.total)} of {self.total}  {self.now}   "
                f"{end}   running {clock(time.time() - self.t0)}")

    def _wipe(self):
        if self.live and self.wide:
            sys.stdout.write("\r" + " " * self.wide + "\r")
            sys.stdout.flush()
            self.wide = 0

    def draw(self):
        with self.lock:
            if not self.live:
                return
            s = self.line()[:max(20, shutil.get_terminal_size((100, 20)).columns - 1)]
            sys.stdout.write("\r" + s + " " * max(0, self.wide - len(s)))
            sys.stdout.flush()
            self.wide = len(s)

    def _loop(self):
        while not self._stop.wait(1.):
            self.draw()

    def start(self, text):
        """The part that runs from now on."""
        with self.lock:
            self.now = text
            self.draw()

    def note(self, text):
        """A line that stays above the status line."""
        with self.lock:
            self._wipe()
            print("  " + text, flush=True)
            self.draw()

    def done(self, text=None):
        """One part is finished; text: a line about it that stays."""
        with self.lock:
            t = time.time()
            self.took.append(t - self.t)
            self.n, self.t = self.n + 1, t
            if text:
                left = self.left()
                self.note(f"{self.n} of {self.total}  {text}" + (f"   (left {clock(left)})" if not self.live and self.n < self.total else ""))
            else:
                self.draw()

    def fewer(self, k):
        """k of the parts are not needed after all."""
        with self.lock:
            self.total -= k
