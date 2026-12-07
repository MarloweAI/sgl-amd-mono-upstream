"""The in-launch all-reduce stages (`sgl_amd_mono.ergo.gfx950.ar_stages`) on four gfx950
GPUs: a test launch whose CTAs publish column slices of a partial (a stand-in
producer epilogue), run the reduce and copy the summed rows out (a stand-in
consumer). Every rank's rows equal the rank-order fp32 sum of the four partials
(attention: rounded once to bf16) bit for bit, at 7 to 56 rows, eagerly and
replayed from a graph, with the partials changed between launches. The MoE
all-reduce gathers the normed branch (its consumer's norm runs in the gather), so it
is checked in the layer launches, not here."""

import os
import socket
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD = 4
H = 8192
SLOT = 3
STAMPS = 8  # int64 stamps a CTA
CTAS = 256

pytestmark = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.version.hip
        and torch.cuda.device_count() >= WORLD
        and "gfx95" in torch.cuda.get_device_properties(0).gcnArchName
    ),
    reason="needs 4 gfx950 GPUs",
)


def build(kind: str, rows: int, rank: int, stamped: bool):
    """The test launch: every CTA b publishes columns [32 b, 32 b + 32) of every
    row of this rank's partial, reduces, waits for the summed rows and copies the
    same columns of them out. `stamped`: CTAs record realtime stamps 0-3 (start,
    published, reduced, rows ready; the reduce records 4-5)."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr import const_expr, range_constexpr
    from flydsl.expr.typing import Int64
    from flydsl.expr.typing import T as IR
    from sglang.kernels.mono.common.ops import CM_SYS, rsrc
    from sglang.kernels.mono.common.plan import THREADS, kernel_sources

    from sgl_amd_mono.ergo.gfx950 import ar_stages as st

    attn = kind == "attn"
    # FlyDSL keys a kernel on its own source: the stages' code goes in the key
    keyed = (
        kind,
        rows,
        rank,
        stamped,
        st.ATTN_PARTS,
        st.MOE_PARTS,
        kernel_sources(st.__name__),
    )

    def load(addr, i, n, cm=0):
        return fx.Vector(
            bo.buffer_load(rsrc(addr), i, vec_width=n, dtype=IR.i32, cache_modifier=cm)
        )

    def store(addr, i, words):
        bo.buffer_store(fx.Vector.from_elements(words, fx.Int32), rsrc(addr), i)

    @flyc.kernel(
        name=f"ar_stage_test_{kind}_t{rows}_r{rank}_s{int(stamped)}",
        known_block_size=[THREADS, 1, 1],
    )
    def k(
        peers: Int64,
        epoch: Int64,
        src_a: Int64,
        src_b: Int64,
        out_a: Int64,
        out_b: Int64,
        stamps: Int64,
    ):
        _ = keyed
        stamp_at = None
        if const_expr(stamped):
            stamp_at = stamps
        ctx = st.ArStageCtx(peers, epoch, SLOT, rank, rows, stamp_at)
        st._stamp(ctx, 0)
        bid, tid = fx.Int32(fx.block_idx.x), fx.Int32(fx.thread_idx.x)
        row = tid // 8
        col = bid * 32 + (tid % 8) * 4
        if tid < rows * 8:
            if const_expr(attn):
                w = load(src_a, (row * H + col) // 2, 2)
                st.attn_publish(ctx, row, col, w[0], w[1])
            else:
                s = load(src_a, row * H + col, 4)
                st.moe_publish_shared(
                    ctx, row, col, s[0].bitcast(fx.Float32), s[1].bitcast(fx.Float32)
                )
                st.moe_publish_shared(
                    ctx,
                    row,
                    col + 2,
                    s[2].bitcast(fx.Float32),
                    s[3].bitcast(fx.Float32),
                )
                r = load(src_b, (row * H + col) // 2, 2)
                st.moe_publish_routed(ctx, row, col, r[0], r[1])
        st._stamp(ctx, 1)
        if const_expr(attn):
            st.attn_reduce(ctx)
        else:
            st.moe_reduce(ctx)
        st._stamp(ctx, 2)
        if const_expr(attn):
            for r_ in range_constexpr(rows):
                summed = st.attn_wait_rows(ctx, r_)
        else:
            shared, routed = st.moe_wait_rows(ctx)
        st._stamp(ctx, 3)
        if tid < rows * 8:
            if const_expr(attn):
                w = load(summed, (row * H + col) // 2, 2, CM_SYS)
                store(out_a, (row * H + col) // 2, [w[0], w[1]])
            else:
                s = load(shared, row * H + col, 4, CM_SYS)
                store(out_a, row * H + col, [s[0], s[1], s[2], s[3]])
                r = load(routed, row * H + col, 4, CM_SYS)
                store(out_b, row * H + col, [r[0], r[1], r[2], r[3]])

    @flyc.jit
    def launch(
        peers: Int64,
        epoch: Int64,
        src_a: Int64,
        src_b: Int64,
        out_a: Int64,
        out_b: Int64,
        stamps: Int64,
        stream=fx.Stream(None),
    ):
        _ = keyed
        k(peers, epoch, src_a, src_b, out_a, out_b, stamps).launch(
            grid=(CTAS,), block=(THREADS,), stream=stream
        )

    return launch


class Case:
    """One rank's buffers of one (kind, rows) case."""

    def __init__(self, kind, rows, device):
        self.kind, self.rows = kind, rows
        if kind == "attn":
            self.src_a = torch.empty(rows, H, dtype=torch.bfloat16, device=device)
            self.src_b = torch.empty(1, device=device)
            self.out_a = torch.empty_like(self.src_a)
            self.out_b = torch.empty(1, device=device)
        else:
            self.src_a = torch.empty(rows, H, device=device)  # shared, fp32
            self.src_b = torch.empty(
                rows, H, dtype=torch.bfloat16, device=device
            )  # routed
            self.out_a = torch.empty(rows, H, device=device)
            self.out_b = torch.empty(rows, H, device=device)

    def fill(self, seed, rank):
        g = torch.Generator(device=self.src_a.device).manual_seed(seed * 10 + rank)
        r = lambda: torch.randn(self.rows, H, generator=g, device=self.src_a.device)
        if self.kind == "attn":
            self.src_a.copy_(r().to(torch.bfloat16))
        else:
            self.src_a.copy_(r())
            self.src_b.copy_(r().to(torch.bfloat16))

    def args(self, stages, stamps):
        return [
            stages.peers.data_ptr(),
            stages.epoch.data_ptr(),
            self.src_a.data_ptr(),
            self.src_b.data_ptr(),
            self.out_a.data_ptr(),
            self.out_b.data_ptr(),
            stamps.data_ptr(),
        ]


def _gather(t):
    got = [torch.empty_like(t) for _ in range(WORLD)]
    dist.all_gather(got, t)
    return got


def _rank_order(parts):
    acc = parts[0].float()
    for p in parts[1:]:
        acc = acc + p.float()
    return acc


def check(case):
    """Bit-identity of this rank's rows to the rank-order sums, equality across
    ranks, and the largest error against the fp64 sum (relative to its scale)."""
    if case.kind == "attn":
        parts = _gather(case.src_a)
        got = [
            (
                case.out_a,
                _rank_order(parts).to(torch.bfloat16),
                sum(p.double() for p in parts),
            )
        ]
    else:
        ps, pr = _gather(case.src_a), _gather(case.src_b)
        got = [
            (case.out_a, _rank_order(ps), sum(p.double() for p in ps)),
            (case.out_b, _rank_order(pr), sum(p.double() for p in pr)),
        ]
    ok = all(torch.equal(out, want) for out, want, _ in got)
    err = max(
        ((out.double() - exact).abs().max() / exact.abs().max()).item()
        for out, _, exact in got
    )
    digest = torch.stack([out.double().sum() for out, _, _ in got])
    same = all(torch.equal(digest, d) for d in _gather(digest))
    return ok, same, err


def _worker(rank, port, out_dir):
    from sgl_amd_mono.ergo.gfx950.ar_stages import ArStages

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD
    )
    device = torch.device("cuda", rank)
    stages = ArStages(dist.group.WORLD, rank, device)
    stamps = torch.zeros(CTAS * STAMPS, dtype=torch.int64, device=device)
    errors = []
    for kind in ("attn",):
        for rows in (7, 14, 28, 35, 56):
            case = Case(kind, rows, device)
            launch = build(kind, rows, rank, stamped=False)
            seed = 0
            for _ in range(3):
                seed += 1
                case.fill(seed, rank)
                stages.begin_step()
                launch(*case.args(stages, stamps), stream=torch.cuda.current_stream())
                torch.cuda.synchronize()
                ok, same, err = check(case)
                if not (ok and same and err < 1e-2):
                    errors.append(
                        f"eager {kind} {rows}: bitwise {ok} ranks {same} err {err}"
                    )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                stages.begin_step()
                launch(*case.args(stages, stamps), stream=torch.cuda.current_stream())
            for _ in range(3):
                seed += 1
                case.fill(seed, rank)
                torch.cuda.synchronize()
                dist.barrier()
                graph.replay()
                torch.cuda.synchronize()
                ok, same, err = check(case)
                if not (ok and same and err < 1e-2):
                    errors.append(
                        f"graph {kind} {rows}: bitwise {ok} ranks {same} err {err}"
                    )
            del graph
    dist.barrier()
    with open(os.path.join(out_dir, f"rank{rank}"), "w") as f:
        f.write("\n".join(errors))


def test_stages_sum_in_rank_order_on_every_rank():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with tempfile.TemporaryDirectory() as out_dir:
        mp.spawn(_worker, args=(port, out_dir), nprocs=WORLD, join=True)
        errors = [
            line
            for r in range(WORLD)
            for line in open(os.path.join(out_dir, f"rank{r}")).read().splitlines()
        ]
    assert errors == []


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q"]))
