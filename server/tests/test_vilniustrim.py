import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import buildings as bld  # noqa: E402
import vilniustrim  # noqa: E402


def rect(x, y, w, d):
    return np.array([[x, y], [x + w, y], [x + w, y + d], [x, y + d]], float)


def styled(style, w, d, attrs):
    s = bld.plan(rect(0, 0, w, d), attrs, 0, 54.7, 25.3)
    s.facade = bld.custom_look(bld.STUCCO, (0.85, 0.80, 0.62))
    s.wall, s.plain, s.shop, s.vstyle = True, False, False, style
    return s


class TrimTest(unittest.TestCase):
    def test_oldtown_trim_around_the_kernels_windows(self):
        s = styled("oldtown", 24, 12, {"class": "apartments", "num_floors": 4, "roof_shape": "gabled", "height": 16,
                                       "roof_height": 4})
        plain = styled(None, 24, 12, {"class": "apartments", "num_floors": 4, "roof_shape": "gabled", "height": 16,
                                      "roof_height": 4})
        n_trim, n_plain = len(bld.build([(s, 0.0, 0.0)])[2]), len(bld.build([(plain, 0.0, 0.0)])[2])
        self.assertGreater(n_trim, n_plain + 500)
        wins = vilniustrim.windows(bld, s, s.ring, s.height - bld.FRIEZE_M)
        self.assertTrue(wins)
        self.assertTrue(all(zf + bld.WIN_H <= s.height - bld.FRIEZE_M for *_x, zf, _f in wins))

    def test_panel_block_has_stairwells_and_balconies(self):
        s = styled("panel", 60, 12, {"class": "apartments", "num_floors": 5, "height": 15, "roof_shape": "flat"})
        P = bld.build([(s, 0.0, 0.0)])[0]
        self.assertGreater(P[:, 2].max(), 15.5)                     # (the stairwell columns rise over the roof)
        self.assertLess(P[:, 1].min(), -0.5)                         # (a wall's balconies stand out of it)

    def test_lite_and_unstyled_draw_nothing(self):
        s = styled("oldtown", 20, 10, {"class": "house", "num_floors": 2, "roof_shape": "gabled"})
        m = bld.Mesh()
        vilniustrim.draw(m, s, s.ring, -3.0, 5.4, 6.0, bld._Looks(s.seed), lite=True)
        self.assertEqual(m.n, 0)
        s.vstyle = None
        vilniustrim.draw(m, s, s.ring, -3.0, 5.4, 6.0, bld._Looks(s.seed))
        self.assertEqual(m.n, 0)


if __name__ == "__main__":
    unittest.main()
