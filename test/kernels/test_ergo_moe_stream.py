"""The persistent MoE block launch (``sgl_amd_mono.ergo.gfx950.moe_stream``): its wait edges point back, its grid (one workgroup a
CU) is resident by construction (code object LDS and VGPRs), and at 7 and 14 rows its routed sum and shared partial
match an fp64 evaluation at least as closely as the reference kernels (``ergo_decode_experts`` +
``expert_rmsnorm_route_sum``, the shared slice's ``torch.mm``) and are the same over repeated launches."""

import functools
import os
import re
import subprocess
import sys
import tempfile
import unittest

import torch

from sgl_amd_mono.ergo.gfx950 import moe_stream as M

LDS_PER_CU = 160 * 1024
VGPRS_PER_SIMD = 512
SIMDS = 4

_BUILD = r"""
import sys, torch
sys.path.insert(0, sys.argv[2])
import test_ergo_moe_stream as T
T.run_once(int(sys.argv[1]))
torch.cuda.synchronize()
"""

FP4 = [
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
]


def _sort(ids, rows):
    routes = rows * M.TOP_K
    cap = M.sort_capacity(routes, M.NUM_LOCAL)
    flat = ids.reshape(-1).tolist()
    sids, eids = [], []
    for g in range(M.NUM_LOCAL + 1):
        mem = [r for r, e in enumerate(flat) if e + 1 == g]
        if mem:
            pad = -(-len(mem) // M.BLOCK_M) * M.BLOCK_M
            sids += mem + [routes] * (pad - len(mem))
            eids += [g - 1] * (pad // M.BLOCK_M)
    npost = len(sids)
    sids += [routes] * (cap - len(sids))
    eids += [-1] * (-(-cap // M.BLOCK_M) - len(eids))
    dev = ids.device
    return (torch.tensor(sids, dtype=torch.int32, device=dev), torch.tensor(eids, dtype=torch.int32, device=dev),
            torch.tensor([npost], dtype=torch.int32, device=dev))  # fmt: skip


def _inputs(rows, seed=0):
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(seed)
    H, I, SI, E = M.HID, M.INTER, M.SH_INTER, M.NUM_LOCAL
    w = dict(
        w1=torch.randint(
            0, 256, (E, I, H // 2), generator=g, device=dev, dtype=torch.uint8
        ),
        w1s=torch.randint(
            120, 127, (E, I, H // 32), generator=g, device=dev, dtype=torch.uint8
        ),
        w2=torch.randint(
            0, 256, (E, H, I // 2), generator=g, device=dev, dtype=torch.uint8
        ),
        w2s=torch.randint(
            120, 127, (E, H, I // 32), generator=g, device=dev, dtype=torch.uint8
        ),
        ns=(1.0 + 0.1 * torch.randn((E, H), generator=g, device=dev)).float(),
        sh=(torch.randn((H, SI), generator=g, device=dev) * 0.02).to(torch.bfloat16),
    )
    x = torch.randn((rows, H), generator=g, device=dev).to(torch.bfloat16)
    sh_in = (torch.relu(torch.randn((rows, SI), generator=g, device=dev)) ** 2).to(
        torch.bfloat16
    )
    # every row 8 distinct experts of 256, a few on this rank (0..63), some shared between rows
    gc = torch.Generator().manual_seed(seed)
    ids = torch.stack(
        [torch.randperm(4 * E, generator=gc)[: M.TOP_K] for _ in range(rows)]
    )
    ids[:, 0] = torch.randint(
        0, 4, (rows,), generator=gc
    )  # a few experts every row picks
    ids = torch.where(ids < E, ids, torch.full_like(ids, -1)).to(torch.int32).to(dev)
    wts = (
        torch.softmax(torch.randn((rows, M.TOP_K), generator=gc), dim=-1)
        .float()
        .to(dev)
    )
    return w, x, sh_in, ids, wts, _sort(ids, rows)


def run_once(rows, state=None, inputs=None):
    w, x, sh_in, ids, wts, (sids, eids, npost) = (
        _inputs(rows) if inputs is None else inputs
    )
    return M.ergo_lowb_moe_stream(x, w["w1"], w["w1s"], w["w2"], w["w2s"], w["ns"], w["sh"], sh_in, ids, wts, sids,
                                  eids, npost, 1e-12, state=state)  # fmt: skip


def _ref64(w, x, sh_in, ids, wts):
    dev = x.device
    lut = torch.tensor(FP4, dtype=torch.float64, device=dev)

    def deq(q, s):
        v = torch.stack([lut[(q & 0xF).long()], lut[(q >> 4).long()]], -1).reshape(
            *q.shape[:-1], q.shape[-1] * 2
        )
        return v * torch.pow(2.0, s.double() - 127.0).repeat_interleave(32, -1)

    out = torch.zeros((x.shape[0], M.HID), dtype=torch.float64, device=dev)
    for t in range(x.shape[0]):
        for k in range(M.TOP_K):
            e = int(ids[t, k])
            if e >= 0:
                y = deq(w["w2"][e], w["w2s"][e]) @ (
                    torch.relu(deq(w["w1"][e], w["w1s"][e]) @ x[t].double()) ** 2
                )
                out[t] += (
                    float(wts[t, k])
                    * y
                    / torch.sqrt((y * y).mean() + 1e-12)
                    * w["ns"][e].double()
                )
    return out, sh_in.double() @ w["sh"].double().t()


def _rel(a, b):
    return float((a.double() - b).norm() / b.norm())


def _code_object_resources(rows):
    with tempfile.TemporaryDirectory() as d:
        env = dict(os.environ, FLYDSL_DUMP_IR="1", FLYDSL_DUMP_DIR=d)
        subprocess.run([sys.executable, "-c", _BUILD, str(rows), os.path.dirname(os.path.abspath(__file__))], env=env,
                       check=True, capture_output=True)  # fmt: skip
        isa = None
        for root, _, files in os.walk(d):
            for f in files:
                if (
                    f.endswith("final_isa.s")
                    and f"ergo_lowb_moe_stream_r{rows}_s" in root
                ):
                    isa = open(os.path.join(root, f)).read()
        assert isa is not None, "no final ISA dumped"
    lds = int(re.search(r"\.amdhsa_group_segment_fixed_size\s+(\d+)", isa).group(1))
    vgpr = int(re.search(r"\.amdhsa_next_free_vgpr\s+(\d+)", isa).group(1))
    scratch = int(
        re.search(r"\.amdhsa_private_segment_fixed_size\s+(\d+)", isa).group(1)
    )
    return lds, vgpr, scratch


AR_RANK = (
    1  # the layer-stage test's rank: its quarter 1 of every row is its own buffer's
)


@functools.cache
def _layer_stages_launch(rows):
    """A test launch of the layer launch's MoE stages (``experts``, ``route_sum``) as
    ``ergo_lowb_layer``'s walker runs them, publishing into four local AR buffers standing in for the ranks'."""
    import types

    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import gpu

    from sgl_amd_mono.ergo.gfx950 import ar_stages as st

    @fx.struct
    class Lds:
        buf: fx.Array[fx.Int32, M.lds_words(14), 16]

    @flyc.kernel(
        name=f"ergo_lowb_moe_layer_stages_r{rows}", known_block_size=[M.THREADS, 1, 1]
    )
    def kernel(peers: fx.Int64, epoch: fx.Int64, guard: fx.Int64, x: fx.Int64, w1: fx.Int64, w1s: fx.Int64,
               w2: fx.Int64, w2s: fx.Int64, nscale: fx.Int64, shw: fx.Int64, sh_in: fx.Int64, ids: fx.Int64,
               wts: fx.Int64, sids: fx.Int64, eids: fx.Int64, npost: fx.Int64, scratch: fx.Int64, eps: fx.Float32):  # fmt: skip
        _ = M.SOURCES
        tid, wg = fx.Int32(fx.thread_idx.x), fx.Int32(fx.block_idx.x)
        lds = fx.SharedAllocator().allocate(Lds).peek().buf.ptr
        ar = st.ArStageCtx(peers, epoch, 2, AR_RANK, rows)
        io = M.MoeTailIo(
            x,
            w1,
            w1s,
            w2,
            w2s,
            nscale,
            shw,
            sh_in,
            ids,
            wts,
            sids,
            eids,
            npost,
            scratch,
            eps,
        )
        lc = types.SimpleNamespace(rows=rows, tag=ar.tag, guard=guard, ar=ar, moe=io)
        M.experts(lc, wg, tid, lds)
        gpu.barrier()
        M.route_sum(lc, wg, tid, lds)

    @flyc.jit
    def launch(peers: fx.Int64, epoch: fx.Int64, guard: fx.Int64, x: fx.Int64, w1: fx.Int64, w1s: fx.Int64,
               w2: fx.Int64, w2s: fx.Int64, nscale: fx.Int64, shw: fx.Int64, sh_in: fx.Int64, ids: fx.Int64,
               wts: fx.Int64, sids: fx.Int64, eids: fx.Int64, npost: fx.Int64, scratch: fx.Int64, eps: fx.Float32,
               stream: fx.Stream):  # fmt: skip
        kernel(peers, epoch, guard, x, w1, w1s, w2, w2s, nscale, shw, sh_in, ids, wts, sids, eids, npost, scratch,
               eps).launch(grid=(M.GRID, 1, 1), block=(M.THREADS, 1, 1), stream=stream)  # fmt: skip

    return launch


def _published(bufs, rows):
    """The shared and routed partials this rank pushed, from the four buffers' cells: fp32 [rows, 8192] each."""
    from sgl_amd_mono.ergo.gfx950 import ar_stages as st

    q, mr = st.QUARTER, st.MAX_ROWS
    sh = torch.empty((rows, M.HID), dtype=torch.float32, device=bufs[0].device)
    rt = torch.empty_like(sh)
    for d, b in enumerate(bufs):
        o = st.LAYOUT["moe_cells_shared"] + AR_RANK * mr * q
        sh[:, d * q : (d + 1) * q] = (
            b[o : o + rows * q].view(rows, q).view(torch.float32)
        )
        o = st.LAYOUT["moe_cells_routed"] + AR_RANK * mr * (q // 2)
        w = b[o : o + rows * q // 2].view(rows, q // 2)
        rt[:, d * q : (d + 1) * q] = w.view(
            torch.bfloat16
        ).float()  # little-endian: column 2 i in the low half
    return sh, rt


class TestErgoLowbMoeStream(unittest.TestCase):
    def test_wait_edges_point_back(self):
        edges = M.check_plan()
        order = [n for n, _ in M.STAGES]
        for c, cs, p, ps in edges:
            self.assertLess(order.index(ps), order.index(cs), (c, p))
        self.assertEqual(sum(1 for e in edges if e[1] == "down"), M.GRID * M.GRID)

    @unittest.skipUnless(torch.cuda.is_available(), "needs a gfx950 GPU")
    def test_grid_resident_one_workgroup_a_cu(self):
        cus = torch.cuda.get_device_properties(0).multi_processor_count
        self.assertEqual(M.GRID, cus)
        for rows in (7, 14):
            lds, vgpr, scratch = _code_object_resources(rows)
            self.assertLessEqual(lds, LDS_PER_CU)
            self.assertLessEqual(vgpr * (M.WAVES // SIMDS), VGPRS_PER_SIMD)
            self.assertGreater(2 * lds, LDS_PER_CU)
            print(
                f"rows {rows}: LDS {lds} B, VGPR {vgpr}, scratch {scratch} B, grid {M.GRID} = {cus} CUs x 1"
            )

    @unittest.skipUnless(torch.cuda.is_available(), "needs a gfx950 GPU")
    def test_accuracy_and_repeat(self):
        from sglang.kernels.ops.moe.ergo import expert_rmsnorm_route_sum
        from sglang.kernels.ops.moe.ergo_decode_experts_gfx950 import (
            ergo_decode_experts,
        )

        for rows in (7, 14):
            inp = _inputs(rows, seed=rows)
            w, x, sh_in, ids, wts, (sids, eids, npost) = inp
            st = M.MoeStreamState(x.device)
            out, sh = run_once(rows, state=st, inputs=inp)
            out, sh = out.clone(), sh.clone()
            for _ in range(4):
                o2, s2 = run_once(rows, state=st, inputs=inp)
                self.assertTrue(torch.equal(o2, out) and torch.equal(s2, sh))
            self.assertEqual(st.error_site(), 0)
            r64, s64 = _ref64(w, x, sh_in, ids, wts)
            routes, sumsq = ergo_decode_experts(
                x, w["w1"], w["w2"], w["w1s"], w["w2s"], ids, sids, eids, npost
            )
            ref = expert_rmsnorm_route_sum(
                routes.view(rows, 8, -1),
                sumsq.view(rows, 8, -1),
                ids,
                wts,
                w["ns"],
                1e-12,
            )
            ref_sh = torch.mm(sh_in, w["sh"].t(), out_dtype=torch.float32)
            self.assertLessEqual(_rel(out, r64), _rel(ref, r64))
            self.assertLessEqual(_rel(sh, s64), 1.01 * _rel(ref_sh, s64))
            print(f"rows {rows}: routed rel-L2 vs fp64 {_rel(out, r64):.3e} (reference {_rel(ref, r64):.3e}); "
                  f"shared {_rel(sh, s64):.3e} (reference {_rel(ref_sh, s64):.3e})")  # fmt: skip

    @unittest.skipUnless(torch.cuda.is_available(), "needs a gfx950 GPU")
    def test_layer_stages_publish(self):
        """The layer launch's stages publish the standalone launch's shared slice and its bf16-rounded routed sum
        bit for bit into the all-reduce's cells (the shared weight read in place, as the layer launch does)."""
        import flydsl.expr as fx
        from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
        from sglang.kernels.mono.common.sync import SENT

        from sgl_amd_mono.ergo.gfx950 import ar_stages as st

        for rows in (7, 14):
            inp = _inputs(rows, seed=rows)
            w, x, sh_in, ids, wts, (sids, eids, npost) = inp
            wide = torch.zeros((M.HID, M.HID), dtype=torch.bfloat16, device=x.device)
            wide[:, 2048:4096] = w["sh"]
            shw = wide[:, 2048:4096]
            st0 = M.MoeStreamState(x.device)
            ref, ref_sh = M.ergo_lowb_moe_stream(x, w["w1"], w["w1s"], w["w2"], w["w2s"], w["ns"], shw, sh_in, ids,
                                                 wts, sids, eids, npost, 1e-12, state=st0, routed_bf16=True)  # fmt: skip
            bufs = [
                torch.full((st.LAYOUT.words,), SENT, dtype=torch.int32, device=x.device)
                for _ in range(4)
            ]
            peers = torch.tensor(
                [b.data_ptr() for b in bufs], dtype=torch.int64, device=x.device
            )
            epoch = torch.zeros(1, dtype=torch.int32, device=x.device)
            st1 = M.MoeStreamState(x.device)
            launch = _layer_stages_launch(rows)
            for _ in range(3):
                epoch.add_(1)  # a new step: the stages' flags carry a new tag
                for b in bufs:
                    b.fill_(SENT)
                _run_compiled(launch, peers.data_ptr(), epoch.data_ptr(), st1.addr["guard"], x.data_ptr(),
                              w["w1"].data_ptr(), w["w1s"].data_ptr(), w["w2"].data_ptr(), w["w2s"].data_ptr(),
                              w["ns"].data_ptr(), shw.data_ptr(), sh_in.data_ptr(), ids.data_ptr(), wts.data_ptr(),
                              sids.data_ptr(), eids.data_ptr(), npost.data_ptr(), st1.addr["scratch"], 1e-12,
                              fx.Stream(torch.cuda.current_stream().cuda_stream))  # fmt: skip
                torch.cuda.synchronize()
                sh, rt = _published(bufs, rows)
                self.assertTrue(
                    torch.equal(sh, ref_sh), float((sh - ref_sh).abs().max())
                )
                self.assertTrue(torch.equal(rt, ref), float((rt - ref).abs().max()))
            self.assertEqual(st1.error_site(), 0)
            print(
                f"rows {rows}: layer stages publish the standalone launch's partials bit for bit"
            )


if __name__ == "__main__":
    unittest.main()
