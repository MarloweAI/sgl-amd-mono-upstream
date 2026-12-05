"""Residency of the one-launch SWA segment (``sgl_amd_mono.ergo.gfx950.swa_segment``), per row bucket (7 and 14 rows): every wait
points to an earlier stage that the waiting workgroup does not run itself later, and the grid (one workgroup a CU)
fits the device at once: grid = CU count, and the compiled code object's LDS (with its VGPRs) leaves room for one
workgroup a CU only."""

import os
import re
import subprocess
import sys
import tempfile
import unittest

import torch

from sgl_amd_mono.ergo.gfx950 import swa_segment as S

LDS_PER_CU = 160 * 1024
VGPRS_PER_SIMD = 512  # gfx950: unified VGPR + AGPR file a SIMD lane
SIMDS = 4

_BUILD = r"""
import sys, torch
from sgl_amd_mono.ergo.gfx950 import swa_segment as S
nb = int(sys.argv[1])
with_front = sys.argv[2] == "1"
rows = 7 * nb
dev = torch.device("cuda")
g = torch.Generator(device=dev).manual_seed(0)
x = torch.randn((rows, S.HID), generator=g, device=dev).to(torch.bfloat16)
wqkv = (torch.randn((S.N_QKV, S.HID), generator=g, device=dev) * 0.02).to(torch.bfloat16)
wo = (torch.randn((S.HID, S.O_K), generator=g, device=dev) * 0.02).to(torch.bfloat16)
w = torch.ones(S.HEAD, device=dev)
kc = torch.zeros((4096, S.KV_SIZE), dtype=torch.uint8, device=dev)
vc = torch.zeros((4096, S.KV_SIZE), dtype=torch.uint8, device=dev)
loc = torch.arange(4000, 4000 + rows, device=dev, dtype=torch.int64)
pos = torch.arange(600, 600 + rows, device=dev, dtype=torch.int64)
cs = torch.randn((4096, S.HEAD), device=dev)
kvi = torch.arange(nb * S.WINDOW, device=dev, dtype=torch.int64)
kvp = torch.arange(nb + 1, device=dev, dtype=torch.int32) * S.WINDOW
front = None
if with_front:
    H = S.HID
    front = dict(residual=torch.randn((rows, H), device=dev), branch_norm=torch.ones(H, device=dev),
                 branch_coefficient=torch.ones(H, device=dev), residual_coefficient=torch.ones(H, device=dev),
                 next_norm=torch.ones(H, device=dev), eps=1e-12,
                 gate=(torch.randn((256, H), device=dev) * 0.02).to(torch.bfloat16), bias=torch.zeros(256, device=dev),
                 shared_up=(torch.randn((2048, H), device=dev) * 0.02).to(torch.bfloat16), scale=2.83, num_local=64,
                 ahead=2)
S.ergo_lowb_swa_segment(x, wqkv, wo, w, w, 1e-6, k_cache=kc, v_cache=vc, cache_loc=loc, positions=pos,
                        cos_sin_cache=cs, kv_indices=kvi, kv_indptr=kvp, sm_scale=0.088, ahead=True, front=front)
torch.cuda.synchronize()
"""


def _code_object_resources(nb, front):
    """(LDS bytes, VGPRs a lane) of the (B) build for ``nb`` requests (``front``: run on through the MoE front), from
    its final ISA."""
    with tempfile.TemporaryDirectory() as d:
        env = dict(os.environ, FLYDSL_DUMP_IR="1", FLYDSL_DUMP_DIR=d)
        subprocess.run([sys.executable, "-c", _BUILD, str(nb), str(int(front))], env=env, check=True,
                       capture_output=True)  # fmt: skip
        isa = None
        for root, _, files in os.walk(d):
            for f in files:
                if f.endswith("final_isa.s") and f"_b{nb}_" in root and ("_f2048_" in root) == front:
                    isa = open(os.path.join(root, f)).read()
        assert isa is not None, "no final ISA dumped"
    lds = int(re.search(r"\.amdhsa_group_segment_fixed_size\s+(\d+)", isa).group(1))
    vgpr = int(re.search(r"\.amdhsa_next_free_vgpr\s+(\d+)", isa).group(1))
    return lds, vgpr


class TestErgoLowbSwaSegmentResidency(unittest.TestCase):
    def test_wait_edges_point_back(self):
        order = {S.S_QKV: 0, S.S_KV: 1, S.S_ATT: 2, S.S_O: 3, S.S_N: 4, S.S_F: 5}
        for nb, front in ((1, False), (2, False), (1, True), (2, True)):
            edges = S.check_plan(nb, front)
            self.assertTrue(edges)
            heads = {c for c, _, _ in S.head_ctas(nb)}
            for c, sc, p, sp in edges:
                self.assertLess(order[sp], order[sc], (nb, c, p))
                # an O workgroup runs no head; a head workgroup's only earlier stage is QKV
                if sc == S.S_O:
                    self.assertNotIn(c, heads)
            # every O workgroup waits on every (q head, request); with the front, every norm on every O workgroup
            n_o = S.GRID - len(heads)
            self.assertEqual(sum(1 for e in edges if e[1] == S.S_O and e[3] == S.S_ATT), n_o * S.NQ * nb)
            if front:
                self.assertEqual(sum(1 for e in edges if e[1] == S.S_N), 7 * nb * n_o)

    @unittest.skipUnless(torch.cuda.is_available(), "needs a gfx950 GPU")
    def test_grid_resident_one_workgroup_a_cu(self):
        cus = torch.cuda.get_device_properties(0).multi_processor_count
        self.assertEqual(S.GRID, cus)
        from sglang.kernels.ops.moe import ergo_decode_front_gfx950 as fr

        fronts = (False, True) if hasattr(fr, "front_weights") else (False,)  # the front's stage hooks, where present
        for nb, front in [(nb, f) for f in fronts for nb in (1, 2)]:
            lds, vgpr = _code_object_resources(nb, front)
            waves_a_simd = S.WAVES // SIMDS
            # one workgroup fits a CU (LDS, and VGPRs for its two waves a SIMD) ...
            self.assertLessEqual(lds, LDS_PER_CU, (nb, front))
            self.assertLessEqual(vgpr * waves_a_simd, VGPRS_PER_SIMD, (nb, front))
            # ... and a second does not (by LDS), so the grid of one a CU is the device's resident capacity
            self.assertGreater(2 * lds, LDS_PER_CU, (nb, front))
            print(f"rows {7 * nb}{' + front' if front else ''}: LDS {lds} B, VGPR {vgpr}, grid {S.GRID} = {cus} CUs x 1")


if __name__ == "__main__":
    unittest.main()


_BUILD_GLOBAL = r"""
import sys, torch
from sgl_amd_mono.ergo.gfx950 import global_segment as G
nb = int(sys.argv[1])
ctx = 180000
rows = 7 * nb
dev = torch.device("cuda")
x = torch.randn((rows, G.HID), device=dev).to(torch.bfloat16)
wqkv = (torch.randn((G.N_QKV, G.HID), device=dev) * 0.02).to(torch.bfloat16)
wo = (torch.randn((G.HID, G.O_K), device=dev) * 0.02).to(torch.bfloat16)
w = torch.ones(G.HEAD, device=dev)
slots = nb * ctx + 64
kc = torch.zeros((slots, G.KV_SIZE), dtype=torch.uint8, device=dev)
vc = torch.zeros((slots, G.KV_SIZE), dtype=torch.uint8, device=dev)
loc = torch.arange(nb * ctx, nb * ctx + rows, device=dev, dtype=torch.int64)
kvi = torch.arange(nb * ctx, device=dev, dtype=torch.int64)
kvp = (torch.arange(nb + 1, device=dev) * ctx).to(torch.int32)
G.ergo_lowb_global_segment(x, wqkv, wo, w, w, 1e-6, k_cache=kc, v_cache=vc, cache_loc=loc, kv_indptr=kvp,
                           kv_indices=kvi, sm_scale=0.088)
torch.cuda.synchronize()
"""


class TestErgoLowbGlobalSegmentResidency(unittest.TestCase):
    def test_wait_edges_point_back(self):
        from sgl_amd_mono.ergo.gfx950 import global_segment as G

        order = {G.S_QKV: 0, G.S_HEAD: 1, G.S_S1: 2, G.S_CMB: 3, G.S_O: 4}
        for nb in (1, 2):
            edges = G.check_plan(nb)
            for c, sc, p, sp in edges:
                self.assertLess(order[sp], order[sc], (nb, c, p))
            self.assertEqual(sum(1 for e in edges if e[1] == G.S_O), G.GRID * G.NQ * G.L_EXT * nb)

    @unittest.skipUnless(torch.cuda.is_available(), "needs a gfx950 GPU")
    def test_grid_resident_one_workgroup_a_cu(self):
        from sgl_amd_mono.ergo.gfx950 import global_segment as G

        cus = torch.cuda.get_device_properties(0).multi_processor_count
        self.assertEqual(G.GRID, cus)
        for nb in (1, 2):
            with tempfile.TemporaryDirectory() as d:
                env = dict(os.environ, FLYDSL_DUMP_IR="1", FLYDSL_DUMP_DIR=d)
                subprocess.run([sys.executable, "-c", _BUILD_GLOBAL, str(nb)], env=env, check=True, capture_output=True)
                isa = None
                for root, _, files in os.walk(d):
                    for f in files:
                        if f.endswith("final_isa.s") and "global_seg" in root:
                            isa = open(os.path.join(root, f)).read()
                self.assertIsNotNone(isa)
            lds = int(re.search(r"\.amdhsa_group_segment_fixed_size\s+(\d+)", isa).group(1))
            vgpr = int(re.search(r"\.amdhsa_next_free_vgpr\s+(\d+)", isa).group(1))
            scratch = int(re.search(r"\.amdhsa_private_segment_fixed_size\s+(\d+)", isa).group(1))
            self.assertLessEqual(lds, LDS_PER_CU)
            self.assertGreater(2 * lds, LDS_PER_CU)
            self.assertLessEqual(vgpr * (G.WAVES // SIMDS), VGPRS_PER_SIMD)
            print(f"global rows {7 * nb}: LDS {lds} B, VGPR {vgpr}, scratch {scratch} B, grid {G.GRID} = {cus} CUs x 1")
