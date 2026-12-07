"""The draft layer launch's plan (``sgl_amd_mono.ergo.gfx950.draft_layer``): every wait points to an earlier stage of
the order every workgroup walks, the roles fit the grid, and the LDS leaves room for one workgroup a CU only."""

import unittest

from sgl_amd_mono.ergo.gfx950 import draft_layer as DL


class TestErgoDraftLayerPlan(unittest.TestCase):
    def test_waits_point_back(self):
        for nb in range(1, DL.MAX_BS + 1):
            edges = DL.check_plan(nb)
            for c, sc, p, sp in edges:
                self.assertLess(
                    DL.STAGES.index(sp), DL.STAGES.index(sc), (nb, c, sc, p, sp)
                )
            # every attention split of a (request, K/V head) feeds each of its 8 heads' combines
            n = sum(1 for e in edges if e[1] == "cmb" and e[3] == "att")
            self.assertEqual(n, nb * DL.NQ * DL.nspl(nb))
            # down waits on every act workgroup
            self.assertEqual(sum(1 for e in edges if e[1] == "down"), DL.GRID * DL.GRID)

    def test_splits_cover_the_window(self):
        for nb in range(1, DL.MAX_BS + 1):
            self.assertGreaterEqual(DL.nspl(nb) * DL.kps(nb), DL.WINDOW)
            self.assertLessEqual(DL.n_att(nb), DL.GRID)

    def test_one_workgroup_a_cu(self):
        for nb in range(1, DL.MAX_BS + 1):
            words = DL._lds_words(nb)
            self.assertLessEqual(words * 4, DL.LDS_BYTES_PER_CU)
            self.assertGreater(2 * words * 4, DL.LDS_BYTES_PER_CU)

    def test_applies(self):
        self.assertTrue(DL.applies(6, 1) and DL.applies(24, 4))
        self.assertFalse(DL.applies(7, 1) or DL.applies(30, 5) or DL.applies(12, 1))


if __name__ == "__main__":
    unittest.main()
