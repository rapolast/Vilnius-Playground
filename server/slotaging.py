"""The road tile pool with trees that are not starved (vilnius_earthd.py puts it in place of pools.SlotPool; Vilnius, 2026-12-09).

pools.SlotPool without the v2 scheduler takes a submit_low job only when no normal job waits. On a first visit the road
tiles' queue is never empty while the car moves, so the trees geotiles' batch (Server._veg_geo_job, submit_low_lazy)
was not built at all: a drive from Vinco Kudirkos aikste through Zverynas got no trees tile west of the start for
3 minutes, and all 64 of them the moment the road queue emptied. RespawningPool's own submit_low is "never starved";
this pool's loop was.

Here a lazy low job (the trees' batch: ~1-2 s of work for up to 32 tiles with their cells on disk) that has waited
MAX_WAIT_S is taken before the normal ones, one such job at a time, so the other processes keep building roads.

In a module of its own, on purpose: pools.py is one of the modules the revisit cache's code key is made of
(revisit.source_closure), so a change there makes every place a first visit again. So is earthd.py for the terrain block cache (blockcache._code_id). This file is in neither.
VILNIUS_TREES_MAX_WAIT_S=0 turns it off (the stock order).
"""
import os
import time
import weakref

import pools

try:
    MAX_WAIT_S = max(0.0, float(os.environ.get("VILNIUS_TREES_MAX_WAIT_S", "4")))
except ValueError:
    MAX_WAIT_S = 4.0


class AgedSlotPool(pools.SlotPool):
    def __init__(self, *args, **kwargs):
        # (before the base class starts the loops)
        self._lazy_at = weakref.WeakKeyDictionary()     # a queued lazy low job's future -> when it was queued
        self._aged_running = False                      # (under _queue_cv) one job taken ahead runs now
        self.aged = 0                                   # jobs taken ahead so far
        super().__init__(*args, **kwargs)

    def _submit(self, fn, args, kwargs, make_args, low):
        fut = super()._submit(fn, args, kwargs, make_args, low)
        if self.sched is None and low and make_args is not None:
            self._lazy_at[fut] = time.monotonic()
        return fut

    def _local_loop(self):
        """pools.SlotPool._local_loop, with the aged lazy low job first."""
        while True:
            aged = False
            with self._queue_cv:
                while not (self._queue[0] or self._queue[1]):
                    if self._closing:
                        return
                    self._queue_cv.wait()
                q, at = (self._queue[0] or self._queue[1]), 0
                if self._queue[0] and self._queue[1] and MAX_WAIT_S > 0 and not self._aged_running:
                    now = time.monotonic()
                    for j, it in enumerate(self._queue[1]):
                        t = self._lazy_at.get(it[0])
                        if t is not None and now - t >= MAX_WAIT_S:
                            q, at, aged = self._queue[1], j, True
                            self._aged_running = True
                            self.aged += 1
                            break
                fut, fn, args, kwargs, make_args, where = q[at]
                del q[at]
            try:
                if not fut.set_running_or_notify_cancel():
                    continue                    # (cancelled while it waited)
                try:
                    fut.set_result(self._run(fn, args, kwargs, make_args, where))
                except BaseException as e:      # (the job's own exception, or the slot's: the caller's)
                    fut.set_exception(e)
            finally:
                if aged:
                    with self._queue_cv:
                        self._aged_running = False
