"""gamemem (round50_ram_opt): the game's memory sampled beside the server's, its peaks and the summary line."""
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import gamemem  # noqa: E402


class GameMemTest(unittest.TestCase):
    def setUp(self):
        self.saved = dict(gamemem._state)
        gamemem._state.update(last=None, peak_priv=0.0, peak_ws=0.0, peak_gpu=None, t=-1e9, seen=False)

    def tearDown(self):
        gamemem._state.clear()
        gamemem._state.update(self.saved)

    def test_sample_peaks_and_line(self):
        mem = {10: (6000.0, 5500.0), 11: (300.0, 250.0)}
        s = gamemem.sample(0.0, pids_fn=lambda: [10, 11], mem_fn=mem.get, gpu_fn=lambda p: 4096.0)
        self.assertEqual((s["priv"], s["ws"], s["n"], s["gpu"]), (6300.0, 5750.0, 2, 4096.0))
        self.assertIsNone(gamemem.sample(1.0, pids_fn=lambda: [10], mem_fn=mem.get), "not due yet")
        mem[10] = (5000.0, 4000.0)
        gamemem.sample(100.0, pids_fn=lambda: [10, 11], mem_fn=mem.get, gpu_fn=lambda p: None)
        line = gamemem.line()
        self.assertIn("the game at 5300 MB private, 4250 MB working set (2 processes; peak 6300 private / 5750", line)
        self.assertNotIn("GPU", line, "no GPU reading this sample")
        st = gamemem.status()
        self.assertEqual((st["gameMB"], st["gamePeakMB"]), (5300, 6300))

    def test_no_game_no_line(self):
        self.assertIsNone(gamemem.sample(0.0, pids_fn=lambda: [], mem_fn=lambda p: None))
        self.assertIsNone(gamemem.line())
        self.assertEqual(gamemem.status(), {})

    def test_off(self):
        with mock.patch.object(gamemem, "ON", False):
            self.assertIsNone(gamemem.sample(0.0, pids_fn=lambda: [1], mem_fn=lambda p: (1.0, 1.0)))

    def test_linux_reader_reads_this_process(self):
        if sys.platform == "win32":
            self.skipTest("Linux /proc")
        got = gamemem._linux_mem(os.getpid())
        self.assertTrue(got and got[0] > 1)


if __name__ == "__main__":
    unittest.main()
