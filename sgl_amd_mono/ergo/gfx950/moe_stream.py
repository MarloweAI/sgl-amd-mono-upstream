"""The routed experts and the shared expert's down projection of one Ergo MoE layer at 1 to 16 rows on gfx950
(FlyDSL), as stream stages a persistent launch emits: routed up (MXFP4, ReLU^2), the shared slice's down projection
(BF16) in the up -> down hand-off's window, routed down (MXFP4), then each route's RMS norm and the weighted sum of a
row's routes.

Stage contract: two ``@flyc.jit`` stage functions, called in this order by every one of the 256 workgroups (one a
CU, 512 threads, resident together) inside the caller's ``@flyc.kernel``, with a workgroup barrier between them
(the layer launch's walker; ``moe_stream_stage`` runs them so in the standalone test launch):
  ``experts_stage(cfg, io, tag, guard, tid, wg, buf, await_routes, publish_shared, stamp)``
      routed up, the shared down (published), routed down
  ``route_sum_stage(cfg, io, tag, guard, tid, wg, buf, publish_routed, stamp)``
      route norm + weighted sum (published)
  ``cfg``: ``MoeStreamConfig`` (rows, the shared weight's row pitch, the routed sum's rounding; a tuple, the compile
  key); ``io``: ``MoeTailIo``, the layer's device addresses; ``tag``: the launch's tag (Int32, never equal to an
  earlier launch's: the waits test equality); ``guard``: ``ergo_lowb_sync`` guard words
  (deadline, error word); ``buf``: the LDS base (Int32 words, ``moe_stream_lds_words(cfg)`` of them).
  Items a workgroup: workgroup ``wg`` owns output columns ``32 wg .. 32 wg + 31`` of the routed sum and of the
  shared slice, up rows ``16 wg .. + 15`` of every live expert and down rows ``32 wg .. + 31``: equal bytes on every
  CU whatever the routes; and, in the route sum, local route ``wg`` (its rstd). No item queue.
  In (``io``, all device addresses, Int64):
    * from the routing front (``ergo_decode_front`` / its ``front_stage``, unchanged): ``ids`` int32 ``[rows, 8]``
      local expert ids (-1: another rank's), ``wts`` fp32 ``[rows, 8]``, the sort ``sids`` int32 ``[cap]``, ``eids``
      int32 ``[ceil(cap / 16)]``, ``npost`` int32 ``[1]`` (``moe_align_block_size``'s format, ``cap =
      sort_capacity(rows * 8, 64)``), and the shared slice's up output ``sh_in`` bf16 ``[rows, 2048]`` (ReLU^2
      applied);
    * ``x`` bf16 ``[rows, 8192]``, the FFN input rows (the router's input);
    * weights: the rank's MXFP4 experts in the checkpoint layout (``w13_weight`` ``[64, 4096, 4096]`` and its scales
      ``[64, 4096, 256]``, ``w2_weight`` ``[64, 8192, 2048]`` and ``[64, 8192, 128]``), the local experts' output
      norm scales ``nscale`` fp32 ``[64, 8192]``, the shared down slice ``shw`` bf16 ``[8192, 2048]`` with row pitch
      ``cfg.sh_ld`` (8192: the replicated ``shared_down_proj.weight[:, r * 2048:]`` read in place; 2048: a
      contiguous copy);
    * ``scratch``: uncached device memory of ``scratch_offsets(rows)["total"]`` bytes (up rows, tagged
      sums-of-squares and rstd pairs, up-row flags), never reset, not shared with a launch that may still run;
      ``eps``: the RMS norm epsilon.
  Hooks (Python callables, inlined): ``await_routes()``: returns once the front's outputs above are complete and
  visible to every wave of this workgroup (a barrier included; a no-op when the front ran in an earlier launch).
  ``publish_shared(row, col, vals, valid)`` / ``publish_routed(row, col, vals, valid)``: 4 fp32 columns ``col ..
  col + 3`` of ``row`` (``vals`` a v4f32), to be published when ``valid`` (per lane); the routed values are rounded
  once to bf16 when ``cfg.routed_bf16`` (``ar_stages.moe_publish_routed`` takes them as two packed bf16 pairs,
  ``moe_publish_shared`` as two calls of 2 fp32). ``stamp(slot, when=None)``: may do nothing.
  Out: the shared slice's fp32 columns through ``publish_shared`` from ``experts`` (waves 0-1, rows r16 < rows, 4
  columns a lane); the routed sum's columns through ``publish_routed`` (thread (row t < rows, columns 32 wg + 4
  (tid % 8))); rows without a local route publish 0.
  Waits: ``experts``: the routes (``await_routes``), then the up rows of every workgroup (its own up stream's
  flags); ``route_sum``: the owner of a local route, that route's sums-of-squares pairs from every workgroup's
  ``experts``; every workgroup, the rstd pairs of its rows' local routes from their owners' ``route_sum``. All on
  earlier stages (or the same stage's earlier hop) of every workgroup, so a resident grid cannot deadlock.
  LDS: both stages within ``moe_stream_lds_words(cfg)`` words (155 KB at 7 and 14 rows). ``experts`` leaves the
  routes table and the down sums (words ``EIDS`` .. ``MISC + 16``) for ``route_sum``; the caller's other stages must
  not run between them unless they keep that range.
  VGPR: 188 at 14 rows (186 at 7), the stages' peak, in the standalone launch and in a kernel running ``experts``
  alone; 64 more registers held across ``experts`` (a QKV weight slice of 16 steps) fit without a spill, 128 across
  ``route_sum``. No scratch spill.
  Measured (graph of 32 launches, 7 / 14 rows, 11.3 / 18.0 local experts): standalone 79.1-80.6 / 121.0-122.0 us
  with the shared slice read in place.

Work: one workgroup of 8 waves a CU (256), each owning a fixed slice of every projection's output, so every
workgroup streams the same bytes whatever the routes:
  * up: rows 16 g .. 16 g + 15 of every live expert's w1 (4096 x 8192 MXFP4); waves split K (1024 each); the
    rows' x loaded once (16 MFMA columns = the batch's rows, so one x serves every expert): 6 of a wave's 8 chunks in
    registers, the last 2 in its LDS rows (the down stage's B rows region, free during up);
  * down: rows 32 g .. 32 g + 31 of every live expert's w2 (8192 x 4096); waves split K (512 each); the MFMA columns
    are the block's routes, their up rows read from scratch after every workgroup's up stage is done;
  * shared down: rows 32 g .. 32 g + 31 of the slice's down weights (8192 x 2048 bf16); waves split K (256 each).
A block is one live expert's slice of a projection (64 KB a CU, 8 16-byte loads a lane). A wave reads it in groups
of 128 B column runs (a load: 8 rows x 128 B), stages each group through its LDS rows into the MFMA layout, and right
after using a group issues the same group of the next block into the same registers: one block stays in flight,
refilled a group at a time, and the loop-carried registers never move. A group's loads are issued only after its
previous contents are used (an opaque zero derived from the accumulator joins their offsets), so no load in flight is
copied or drained. The down stage's B operand (the up rows of the block's routes) comes as dense loads of two routes
each, only as many as the block has routes, through LDS into the MFMA layout; a block's B loads (both groups') are
issued together, after the block before's last use, so the compiler's wait counts never cover a later block's
weights. The down stage's first group of weights is issued before the wait on the other workgroups' up rows, its B
operand after it. The shared slice's down projection runs in the up -> down hand-off's window.

Per expert and output row group, the 8 waves' fp32 partials meet in LDS and are summed in wave order by wave 0. Up:
rounded to bf16, ReLU^2 on the rounded value, rounded to bf16 (as the reference kernels), stored to scratch. Down:
the fp32 sums stay in LDS (not rounded); each route's sum of squares over this workgroup's 32 columns goes out as a
tagged pair; the route's owner sums its 256 partials (a fixed order) into the route's rstd, a tagged pair; every
workgroup then writes its 32 columns of each row's sum over its routes of w * (y * rstd) * norm_scale, in fp32, in
slot order.

Residency and hand-offs as ``ergo_lowb_swa_segment``: one workgroup a CU (LDS sized to force it), waits only on
earlier stages, scalar-polled boxes for flags, step tags, guarded waits, uncached scratch. ``check_plan`` lists the
wait edges.
"""

import functools
import hashlib
import sys
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, _to_raw
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

# SGLang's Ergo decode experts (no equivalent in this package): their block size, sort capacity and bf16x8 load
from sglang.kernels.ops.moe.ergo_decode_experts_gfx950 import (
    BLOCK_M,
    _bf16x8,
    sort_capacity,
)

from sgl_amd_mono.common.ops import bf16_pair
from sgl_amd_mono.common.plan import kernel_sources
from sgl_amd_mono.ergo.gfx950 import sync as sy
from sgl_amd_mono.ergo.gfx950.ar_stages import moe_publish_routed, moe_publish_shared
from sgl_amd_mono.ergo.gfx950.attn import _i32, _rsrc, _uniform

GRID = 256
WAVES = 8
THREADS = 64 * WAVES
HID = 8192
INTER = 4096
SH_INTER = 2048
TOP_K = 8
NUM_LOCAL = 64
MAX_ROWS = 16
MAX_ROUTES = MAX_ROWS * TOP_K
CAP = sort_capacity(MAX_ROUTES, NUM_LOCAL)
MAX_BLOCKS = -(-CAP // BLOCK_M)
UP_ROWS = INTER // GRID  # 16 up rows a workgroup
DN_ROWS = HID // GRID  # 32 down (and shared down) rows a workgroup
CM_W = 2  # nontemporal: weights are read once a launch
CM_DEV = 0x10  # sc1
CM_COHERENT = 0x11  # sc0 sc1

# box lines a workgroup: the routes word (from workgroup 0), then a word a producer for "up rows stored"
L_ROUTE = 0
LINES = 1  # the standalone launch's routes box: a line a workgroup
UP_LINES = (
    GRID // sy.BOX_WORDS
)  # the stages' up-row flags: a word a producer, 16 lines a workgroup
# wait sites
W_ROUTE, W_UP, W_SQ, W_RS = 1, 2, 3, 4
# aux stamps (s_memrealtime, wave 0) a workgroup
(
    A_START,
    A_ROUTE,
    A_ISSUE,
    A_UP0,
    A_UPEND,
    A_UPFLAG,
    A_DNWAIT,
    A_DN0,
    A_DNEND,
    A_SH0,
    A_SHEND,
    A_SQWAIT,
    A_END,
) = range(13)
A_RSIG = 13  # workgroup 0: the routes' signal (router end)
AUX = 64  # 16 event slots, then the times wave 0 is done with up block b < 24 and down block d < 24 (prof builds)
A_SU = 16

# LDS words
PART = 0  # partials: [parity][wave][row group][64 lanes][4]
PART_WORDS = 2 * WAVES * 2 * 64 * 4
EIDS = PART + PART_WORDS
SIDS = EIDS + MAX_BLOCKS + (-MAX_BLOCKS) % 4
IDS = SIDS + CAP
WTS = IDS + MAX_ROUTES
LR = WTS + MAX_ROUTES  # local routes, compacted
YL = LR + MAX_ROUTES  # down sums [route][32]
RSTD = YL + MAX_ROUTES * DN_ROWS
MISC = RSTD + MAX_ROUTES  # 16 words: n_loc
STG = (
    MISC + 16
)  # a wave's weight staging: up / shared SUs 16 rows x 256 B, down SUs 32 rows x 128 B (+16 B a row)
STG_W = 32 * 36
P_DN = 36  # staged row pitch (words)
BST = STG + WAVES * STG_W  # a wave's B rows (down): the block's routes x 512 B (+16 B)
P_B = 132
LDS_CU_WORDS = 160 * 1024 // 4  # a CU's LDS
# FlyDSL keys a kernel on its own source: the plain helpers' code (this file, the modules it traces) goes in the key
SOURCES = hashlib.sha256(b"".join(open(f, "rb").read() for f in (
    __file__, sy.__file__, sys.modules[_i32.__module__].__file__, sys.modules[sort_capacity.__module__].__file__,
)) + kernel_sources("sgl_amd_mono.ergo.gfx950.ar_stages").encode()).hexdigest()[:16]  # fmt: skip


X_LDS = 2  # the up stage's last x chunks (of 8) a wave keeps in LDS, not registers (at BST: the down stage's later)
XL_WORDS = WAVES * X_LDS * 4 * 64 * 4


def lds_words(rows):
    """LDS words of a build: past half a CU's LDS, so a CU holds one workgroup."""
    w = max(
        BST + max(WAVES * (2 * -(-rows // 2)) * P_B, XL_WORDS) + 16,
        LDS_CU_WORDS // 2 + 1024,
    )
    assert w <= LDS_CU_WORDS, (rows, w)
    return w


# the standalone launch's hops (the route word, then experts_stage's and route_sum_stage's), in a workgroup's order;
# an owner holds local route wg (at most MAX_ROUTES of them)
STAGES = (
    ("route", ()),
    ("up", ("route",)),
    ("shared", ()),
    ("down", ("up",)),
    ("rstd", ("down",)),
    ("sum", ("rstd",)),
)


def supported(num_local: int, hidden: int, top_k: int, shared_width: int) -> bool:
    """Whether a layer of these shapes runs on this launch (one workgroup a CU on 256 CUs)."""
    if (num_local, hidden, top_k, shared_width) != (NUM_LOCAL, HID, TOP_K, SH_INTER):
        return False
    return (
        torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
        == GRID
    )


def wait_edges():
    """Every wait: (consumer workgroup, stage, producer workgroup, stage)."""
    edges = [(c, "up", 0, "route") for c in range(GRID)]
    edges += [(c, "down", p, "up") for c in range(GRID) for p in range(GRID)]
    edges += [(c, "rstd", p, "down") for c in range(MAX_ROUTES) for p in range(GRID)]
    edges += [(c, "sum", o, "rstd") for c in range(GRID) for o in range(MAX_ROUTES)]
    return edges


def check_plan():
    """Waits only point to earlier stages (as ``layer.Plan.check``); each edge's producer runs its stage and the waiter
    does not run that stage after the wait. Returns the edges."""
    order = [n for n, _ in STAGES]
    for i, (name, waits) in enumerate(STAGES):
        for w in waits:
            assert order.index(w) < i, f"stage {name} waits on {w}, which runs later"
    runs = {
        c: ["up", "shared", "down"] + (["rstd"] if c < MAX_ROUTES else []) + ["sum"]
        for c in range(GRID)
    }
    runs[0].insert(0, "route")
    edges = wait_edges()
    for c, cs, p, ps in edges:
        assert cs in runs[c] and ps in runs[p], (c, cs, p, ps)
        assert ps in dict(STAGES)[cs] and order.index(ps) < order.index(cs), (
            c,
            cs,
            p,
            ps,
        )
        if ps in runs[c]:
            assert runs[c].index(ps) < runs[c].index(cs), (c, cs, p, ps)
    return edges


def _asm_i64(text):
    return fx.Int64(
        llvm.InlineAsmOp(
            ir.IntegerType.get_signless(64), [], text, "=s", has_side_effects=True
        ).res
    )


def _f32(v):
    return fx.Float32(v)


def _mfma(a, b, acc):
    return fx.Vector(
        rocdl.mfma_f32_16x16x32_bf16(
            T.f32x4, [_to_raw(a), _to_raw(b), _to_raw(acc), 0, 0, 0]
        )
    )


def _zero_after(v):
    """0, as a value LLVM cannot see through that depends on ``v`` (an fp32 vector): an address offset plus this
    is issued only once ``v`` is computed, so the loads that reuse an SU's registers stay after its last use (IR
    passes otherwise sink the SU's arithmetic below the next loads, and the loop-carried registers get copied, which
    waits for loads in flight)."""
    return fx.Int32(llvm.InlineAsmOp(ir.IntegerType.get_signless(32), [_to_raw(v)], "v_mov_b32 $0, 0", "=v,v",
                                     has_side_effects=True).res)  # fmt: skip


def _scale(word, byte):
    """UE8M0 byte ``byte`` (per lane) of ``word`` as an fp32 power of two."""
    return (((word >> (byte * 8)) & 0xFF) << 23).bitcast(fx.Float32)


class MoeStreamConfig(NamedTuple):
    """Build parameters of the stages (a tuple, so FlyDSL's compile cache keys on it)."""

    rows: int  # 1..16
    sh_ld: int = SH_INTER  # the shared down weight's row pitch (elements): 2048 contiguous, 8192 a replicated view
    routed_bf16: bool = (
        True  # the routed sum rounded once to bf16 before it is published
    )
    b_cm: int = CM_DEV  # cache policy of the down stage's up-row loads
    # the routes table is in LDS when ``await_routes`` returns (the caller routed in this workgroup): ``IDS``,
    # ``WTS``, ``SIDS``, ``EIDS`` as the loads below fill them and the padded count at ``MISC + 1``
    routes_lds: bool = False


def scratch_offsets(rows):
    """Byte offsets in the stages' uncached scratch: the up rows, the tagged sums-of-squares pairs (a route's from
    every workgroup), the tagged rstd pairs (a route's from its owner), the up flags."""
    routes = rows * TOP_K
    up = 0
    sq = up + -(-routes * INTER * 2 // 256) * 256
    rs = sq + -(-routes * GRID * 8 // 256) * 256
    upbox = rs + -(-routes * 8 // 256) * 256
    return dict(
        up=up, sq=sq, rs=rs, upbox=upbox, total=upbox + GRID * UP_LINES * sy.BOX_LINE
    )


def moe_stream_lds_words(cfg):
    return lds_words(cfg.rows)


class MoeTailIo(NamedTuple):
    """The stages' inputs (device addresses, Int64, and the norm epsilon): one MoE layer's tensors as the contract
    at the top of the file lists them."""

    x: object  # bf16 [rows, 8192], the FFN input rows
    w1: object
    w1s: object
    w2: object
    w2s: object
    nscale: object  # fp32 [64, 8192]
    shw: object  # bf16 [8192, 2048], row pitch cfg.sh_ld
    sh_in: object  # bf16 [rows, 2048], the shared up rows (ReLU^2)
    ids: object
    wts: object
    sids: object
    eids: object
    npost: object
    scratch: object  # scratch_offsets(rows)["total"] bytes, uncached, never reset
    eps: object


def _geom(tid):
    """(lane, wave, gq, r16, lr, lc): MFMA lane group / row, a load's row (8 a wave) / 16 B column."""
    lane = tid % 64
    return lane, _uniform(tid // 64), lane // 16, lane % 16, lane // 8, lane % 8


def _staged(buf, tid, ws, n_oct):
    """``n_oct`` loads of 8 rows x 128 B through this wave's LDS rows: lane (r16, gq) gets 16 B piece gq of 64 B
    chunk c of row 16 (c // 2) + r16, as c (c < 2 n_oct / 2)."""
    lane, wave, gq, r16, lr, lc = _geom(tid)
    stg = buf + (STG + wave * STG_W)
    for i in range_constexpr(n_oct):
        fx.ptr_store(fx.Vector(ws[i]), stg + (8 * i + lr) * P_DN + 4 * lc)
    out = []
    for c in range_constexpr(n_oct):
        out.append(fx.Vector(fx.ptr_load(stg + (16 * (c // 2) + r16) * P_DN + 16 * (c % 2) + 4 * gq,
                                         result_type=fx.Vector.make_type(4, fx.Int32))))  # fmt: skip
    return out


def _put_partials(buf, tid, par, accs):
    lane, wave = tid % 64, _uniform(tid // 64)
    for j in range_constexpr(len(accs)):
        fx.ptr_store(
            accs[j].bitcast(fx.Int32),
            buf + (PART + (((par * WAVES + wave) * 2 + j) * 64 + lane) * 4),
        )


def _sum_partials(buf, par, j, idx):
    tot = None
    for w_ in range_constexpr(WAVES):
        p = fx.Vector(fx.ptr_load(buf + (PART + (((par * WAVES + w_) * 2 + j) * 64 + idx) * 4),
                                  result_type=fx.Vector.make_type(4, fx.Int32))).bitcast(fx.Float32)  # fmt: skip
        tot = p if tot is None else tot + p
    return tot


def _load_routes(cfg, io, tid, buf, routes, cap, n_blocks):
    """The front's routes table from device memory into LDS (``IDS``, ``WTS``, ``SIDS``, ``EIDS``); returns the
    padded count."""
    r_eid = _rsrc(io.eids, n_blocks * 4)
    r_sid = _rsrc(io.sids, cap * 4)
    r_ids = _rsrc(io.ids, routes * 4)
    r_wts = _rsrc(io.wts, routes * 4)
    r_np = _rsrc(io.npost, 4)
    tb = []
    for j in range_constexpr(-(-cap // THREADS)):
        i = tid + j * THREADS
        tb.append(
            (
                SIDS + i,
                i < _i32(cap),
                _i32(
                    bo.buffer_load(
                        r_sid,
                        i,
                        vec_width=1,
                        dtype=T.i32,
                        mask=i < _i32(cap),
                        cache_modifier=CM_DEV,
                    )
                ),
            )
        )
    tb.append(
        (
            EIDS + tid,
            tid < _i32(n_blocks),
            _i32(
                bo.buffer_load(
                    r_eid,
                    tid,
                    vec_width=1,
                    dtype=T.i32,
                    mask=tid < _i32(n_blocks),
                    cache_modifier=CM_DEV,
                )
            ),
        )
    )
    tb.append(
        (
            IDS + tid,
            tid < _i32(routes),
            _i32(
                bo.buffer_load(
                    r_ids,
                    tid,
                    vec_width=1,
                    dtype=T.i32,
                    mask=tid < _i32(routes),
                    cache_modifier=CM_DEV,
                )
            ),
        )
    )
    tb.append(
        (
            WTS + tid,
            tid < _i32(routes),
            _i32(
                bo.buffer_load(
                    r_wts,
                    tid,
                    vec_width=1,
                    dtype=T.i32,
                    mask=tid < _i32(routes),
                    cache_modifier=CM_DEV,
                )
            ),
        )
    )
    npv = _uniform(
        bo.buffer_load(r_np, _i32(0), vec_width=1, dtype=T.i32, cache_modifier=CM_DEV)
    )
    for at, ok, v in tb:
        buf[ok.select(at, _i32(MISC + 8))] = v
    return npv


@flyc.jit
def experts_stage(
    cfg, io, tag, guard, tid, wg, buf, await_routes, publish_shared, stamp
):
    """Stage ``experts``: the routes table into LDS, the routed up stream, the up -> down hand-off, the routed down
    stream; leaves the routes table and the down sums (``EIDS`` .. ``MISC``) in LDS and the sums-of-squares pairs in
    scratch for ``route_sum_stage``."""
    rows, b_cm = cfg.rows, cfg.b_cm
    routes = rows * TOP_K
    cap = sort_capacity(routes, NUM_LOCAL)
    n_blocks = -(-cap // BLOCK_M)
    e_regs = -(-n_blocks // 64)
    nbi = -(-rows // 2)  # dense B loads a group: two routes each
    nb_max = rows
    off = scratch_offsets(rows)
    up_rows = io.scratch + off["up"]
    sq = io.scratch + off["sq"]
    upbox = io.scratch + off["upbox"]
    w1, w1s, w2, w2s = io.w1, io.w1s, io.w2, io.w2s
    lane, wave, gq, r16, lr, lc = _geom(tid)
    zero4 = fx.full(4, 0.0, fx.Float32)

    # the batch's rows of x in registers: lane (column r16, group gq), wave w, chunk c (128 K), step s:
    # x[r16][4096 (c // 4) + 512 w + 128 (c % 4) + 32 gq + 8 s ..+ 8]. x is the router's own input (complete
    # before the routes are): loaded before the routes wait.
    # The last X_LDS chunks go to this wave's LDS rows (read back as MFMA operands), the others stay in registers.
    r_x = _rsrc(io.x, rows * HID * 2)
    xl = buf + (BST + wave * (X_LDS * 4 * 64 * 4) + lane * 4)
    xv = []
    x_lds = []

    for c in range_constexpr(8):
        got = [fx.Vector(bo.buffer_load(r_x, r16 * (HID // 2) + 2048 * (c // 4) + 256 * wave + 64 * (c % 4)
                                        + 16 * gq + 4 * s, vec_width=4, dtype=T.i32, mask=r16 < _i32(rows)))
               for s in range(4)]  # fmt: skip
        if fx.const_expr(c < 8 - X_LDS):
            xv.append([v.bitcast(fx.BFloat16) for v in got])
        else:
            x_lds.append(got)

    def x_op(xc, st):
        if fx.const_expr(xc < 8 - X_LDS):
            return xv[xc][st]
        v = fx.ptr_load(
            xl + ((xc - (8 - X_LDS)) * 4 + st) * 256,
            result_type=fx.Vector.make_type(4, fx.Int32),
        )
        return fx.Vector(v).bitcast(fx.BFloat16)

    stamp(A_START)
    await_routes()
    stamp(A_ROUTE)
    # the sort and the routes into LDS
    if fx.const_expr(cfg.routes_lds):
        npv = _uniform(buf[MISC + 1])
    else:
        npv = _load_routes(cfg, io, tid, buf, routes, cap, n_blocks)
    gpu.barrier()
    # live blocks: below npost, past the leading blocks of other ranks' routes (expert -1)
    nblk = npv // BLOCK_M
    neg = _i32(0)
    for r in range_constexpr(e_regs):
        bi = lane + 64 * r
        e_r = buf[EIDS + fx.min(bi, _i32(n_blocks - 1))]
        neg = neg + _i32(
            fx.ctpop(
                fx.Int64(rocdl.ballot(T.i64, _to_raw((bi < nblk) & (e_r < _i32(0)))))
            )
        )
    n_live = _uniform(nblk - neg)
    # local routes, compacted in route order (wave 0)
    if wave == _i32(0):
        base = _i32(0)
        lt = (fx.Int64(1) << fx.Int64(lane)) - fx.Int64(1)
        for r in range_constexpr(-(-routes // 64)):
            ri = lane + 64 * r
            loc = (ri < _i32(routes)) & (
                buf[IDS + fx.min(ri, _i32(routes - 1))] >= _i32(0)
            )
            bal = fx.Int64(rocdl.ballot(T.i64, _to_raw(loc)))
            pos = base + _i32(fx.ctpop(bal & lt))
            buf[loc.select(LR + pos, _i32(MISC + 8))] = ri
            base = base + _i32(fx.ctpop(bal))
        buf[MISC] = base
    gpu.barrier()

    # ================= stream units =================
    # A block is one live expert's slice of a projection; a wave reads it in groups of 128 B column runs (8
    # rows x 128 B a load), stages each group through its LDS rows into the MFMA layout and, right after using a
    # group, issues the same group of the next block into the same registers: one block (64 KB a CU) stays in
    # flight, refilled at the grain of a group, and the loop-carried registers never move.
    r_up = _rsrc(up_rows, routes * INTER * 2)

    def blk_expert(b):
        return fx.Int64(fx.Int32(_uniform(buf[EIDS + fx.min(neg + fx.max(fx.min(b, n_live - 1), _i32(0)),
                                                          _i32(n_blocks - 1))])))  # fmt: skip

    def ld(r, off, n, mask, cm=0):
        return _to_raw(
            fx.Vector(
                bo.buffer_load(
                    r, off, vec_width=n, dtype=T.i32, mask=mask, cache_modifier=cm
                )
            )
        )

    def up_group(b, k, dep=None):
        """Up block b (live while b < n_live), group k (0..3): the scales of chunks 2 k, 2 k + 1 (v2), then rows
        0-7 and 8-15 of the wave's 128 B run 128 (k % 2) + 256 w + 2048 (k // 2) (K 4096 (k // 2) + 512 w +
        256 (k % 2) ..+ 256)."""
        z = _i32(0) if dep is None else _zero_after(dep)
        live = b < n_live
        e = blk_expert(b)
        r_w = _rsrc(w1 + e * (INTER * HID // 2), INTER * HID // 2)
        r_s = _rsrc(w1s + e * (INTER * HID // 32), INTER * HID // 32)
        out = [
            ld(
                r_s,
                (UP_ROWS * wg + r16) * (HID // 128)
                + 32 * (k // 2)
                + 4 * wave
                + 2 * (k % 2)
                + z,
                2,
                live,
            )
        ]
        for h in range_constexpr(2):
            out.append(ld(r_w, (UP_ROWS * wg + 8 * h + lr) * (HID // 8) + 512 * (k // 2) + 64 * wave
                          + 32 * (k % 2) + 4 * lc + z, 4, live, CM_W))  # fmt: skip
        return out

    def dn_group(d, k, dep=None):
        """Down block d, group k (0, 1)'s weights: the scales of chunks 2 k, 2 k + 1 of row groups 0 and 1 (v2
        each), rows 8 i .. 8 i + 7 (i < 4) of the wave's 128 B run 256 w + 128 k (K 512 w + 256 k ..+ 256). Its B
        operand (``dn_b``) is issued apart."""
        z = _i32(0) if dep is None else _zero_after(dep)
        live = d < n_live
        e = blk_expert(d)
        r_w = _rsrc(w2 + e * (HID * INTER // 2), HID * INTER // 2)
        r_s = _rsrc(w2s + e * (HID * INTER // 32), HID * INTER // 32)
        out = [ld(r_s, (DN_ROWS * wg + 16 * j + r16) * (INTER // 128) + 4 * wave + 2 * k + z, 2, live)
               for j in range(2)]  # fmt: skip
        for i in range_constexpr(4):
            out.append(ld(r_w, (DN_ROWS * wg + 8 * i + lr) * (INTER // 8) + 64 * wave + 32 * k + 4 * lc + z, 4,
                          live, CM_W))  # fmt: skip
        return out

    def dn_b(d, k, z=None):
        """Down block d's B operand for group k, dense: load i (issued while 2 i < the block's routes, a uniform
        branch) holds routes 2 i and 2 i + 1 (lanes 0-31, 32-63) x the 512 B of the up row at K 512 w + 256 k
        ..+ 256; then the route count."""
        live = d < n_live
        blk = fx.min(neg + fx.max(fx.min(d, n_live - 1), _i32(0)), _i32(n_blocks - 1))
        n_r = _i32(0)
        for j in range_constexpr(rows):  # a block holds at most one route a row
            n_r = n_r + (buf[SIDS + blk * BLOCK_M + j] < _i32(routes)).select(
                _i32(1), _i32(0)
            )
        n_r = live.select(_uniform(n_r), _i32(0))
        z = _i32(0) if z is None else z
        outs = []
        for i in range_constexpr(nbi):
            sid = buf[SIDS + blk * BLOCK_M + 2 * i + lane // 32]
            ok = sid < _i32(routes)
            v = _to_raw(fx.full(4, 0, fx.Int32))
            if _i32(2 * i) < n_r:
                v = ld(r_up, ok.select(sid, _i32(0)) * (INTER // 2) + 256 * wave + 128 * k + 4 * (lane % 32) + z, 4,
                       ok, b_cm)  # fmt: skip
            outs.append(v)
        return outs + [_to_raw(n_r)]

    bst = buf + (
        BST + wave * (2 * nbi * P_B)
    )  # this wave's B rows: a route's 512 B of a group a row

    def staged(ws, n_oct):
        return _staged(buf, tid, ws, n_oct)

    def up_use(g, k, acc):
        """Group k of an up block into acc (chunks 2 k, 2 k + 1; x chunk 4 (k // 2) + 2 (k % 2) + cl)."""
        sv = fx.Vector(g[0])
        wv = staged(g[1:3], 2)
        for cl in range_constexpr(2):
            scale = _scale(fx.Int32(sv[cl]), gq)
            xc = 4 * (k // 2) + 2 * (k % 2) + cl
            for st in range_constexpr(4):
                acc = _mfma(_bf16x8(fx.Int32(wv[cl][st]), scale), x_op(xc, st), acc)
        return acc

    def dn_use(g, acc):
        """A down group into acc[j] (row groups j; chunks 2 k + cl)."""
        wv = staged(g[2:6], 4)
        n_r = fx.Int32(g[6 + nbi])
        for i in range_constexpr(nbi):
            if _i32(2 * i) < n_r:
                fx.ptr_store(
                    fx.Vector(g[6 + i]),
                    bst + (2 * i + lane // 32) * P_B + 4 * (lane % 32),
                )
        bv = [fx.Vector(fx.ptr_load(bst + fx.min(r16, _i32(nb_max - 1)) * P_B + 64 * cl + 16 * gq + 4 * st,
                                    result_type=fx.Vector.make_type(4, fx.Int32)))
              for cl in range(2) for st in range(4)]  # fmt: skip
        for cl in range_constexpr(2):
            for j in range_constexpr(2):
                scale = _scale(fx.Int32(fx.Vector(g[j])[cl]), gq)
                for st in range_constexpr(4):
                    acc[j] = _mfma(_bf16x8(fx.Int32(wv[2 * j + cl][st]), scale), bv[4 * cl + st].bitcast(fx.BFloat16),
                                   acc[j])  # fmt: skip
        return acc

    def put_partials(par, accs):
        _put_partials(buf, tid, par, accs)

    def sum_partials(par, j, idx):
        return _sum_partials(buf, par, j, idx)

    def block_sid(b):
        sid = buf[SIDS + fx.min(neg + b, _i32(n_blocks - 1)) * BLOCK_M + r16]
        return sid, sid < _i32(routes)

    def flat(groups):
        out = []
        for g in groups:
            out += g
        return out

    def split(st_, sizes):
        out, o = [], 0
        for n_ in sizes:
            out.append(list(st_[o : o + n_]))
            o += n_
        return out

    # ================= stage: up =================
    ring = [up_group(_i32(0), k) for k in range(4)]
    stamp(A_ISSUE)
    # the LDS chunks of x once block 0 is in flight: their stores wait for x's loads, not for the block's (a caller
    # routing in this workgroup does so while x is in flight)
    for c_ in range_constexpr(X_LDS):
        for s_ in range_constexpr(4):
            fx.ptr_store(x_lds[c_][s_], xl + (c_ * 4 + s_) * 256)
    rocdl.sched_barrier(0)
    sizes = [3] * 4
    init = flat(ring)
    res = init
    for it, st_ in range(_i32(0), n_live, _i32(1), init=init):
        b = fx.Int32(it)
        ring = split(st_, sizes)
        acc = zero4
        for k in range_constexpr(4):
            acc = up_use(ring[k], k, acc)
            rocdl.sched_barrier(0)
            ring[k] = up_group(b + 1, k, acc)
            rocdl.sched_barrier(0)
        par = b % 2
        put_partials(par, [acc])
        gpu.barrier()
        if wave == _i32(0):
            sid, ok = block_sid(b)
            t = ok.select(sid // TOP_K, _i32(0))
            tot = sum_partials(par, 0, t + 16 * gq)
            vals = []
            for i in range_constexpr(4):
                v = _f32(_f32(tot[i]).to(fx.BFloat16))
                rl = fx.max(v, _f32(0.0))
                vals.append(rl * rl)
            packed = (
                fx.Vector.from_elements(vals, fx.Float32)
                .to(fx.BFloat16)
                .bitcast(fx.Int32)
            )
            bo.buffer_store(packed, r_up, ok.select(sid, _i32(0)) * (INTER // 2) + (UP_ROWS * wg + 4 * gq) // 2,
                            mask=ok, cache_modifier=CM_COHERENT)  # fmt: skip
        stamp(A_UP0, b == _i32(0))
        stamp(A_SU + fx.min(b, _i32(23)), b < _i32(24))
        res = yield flat(ring)
    stamp(A_UPEND)
    # the down stage's first group (weights and scales: input independent), before the wait on the up rows
    dring = [dn_group(_i32(0), 0)]
    if wave == _i32(0):
        # wave 0 stored every up row of this workgroup: done once only the loads issued after them are in flight
        rocdl.s_waitcnt(vmcnt=6)
        sy.signal(upbox, UP_LINES, GRID, wg, tag, lane)
    stamp(A_UPFLAG)
    # the shared slice's down projection in the up -> down hand-off's window: its rows come from the front
    sh_ring, shb = _shared_issue(cfg, io, tid, wg)
    gpu.barrier()  # wave 0 is done with the up stage's partials
    _shared_down(cfg, tid, wg, buf, sh_ring, shb, publish_shared, stamp)
    # every workgroup's up rows: 16 lines (a word a producer), two lines a wave
    sy.await_box(
        upbox,
        UP_LINES,
        wg,
        [(2 * wave + i, 0, sy.BOX_WORDS) for i in range(2)],
        tag,
        guard,
        W_UP,
    )
    gpu.barrier()
    stamp(A_DNWAIT)

    # ================= stage: down =================
    # block 0's B operand (the up rows, complete now), both groups', then group 1's weights: the loop's own order
    b0 = dn_b(_i32(0), 0)
    b1 = dn_b(_i32(0), 1)
    rocdl.sched_barrier(0)
    dring = [dring[0] + b0, dn_group(_i32(0), 1) + b1]
    rocdl.sched_barrier(0)
    dsizes = [6 + nbi + 1] * 2
    init = flat(dring)
    res = init
    for it, st_ in range(_i32(0), n_live, _i32(1), init=init):
        d = fx.Int32(it)
        dring = split(st_, dsizes)
        # Issue order: group 0's weights of block d + 1 after group 0's use; after group 1's use, both groups' B
        # loads of block d + 1, then group 1's weights. A block's B loads are as many as it has routes (a uniform
        # branch), so the compiler's wait counts assume none: the extra wait that leaves falls on the same block's
        # other B loads (issued together), never on a later block's weights still in flight.
        acc = [zero4, zero4]
        acc = dn_use(dring[0], acc)
        rocdl.sched_barrier(0)
        w0 = dn_group(d + 1, 0, acc[1])
        rocdl.sched_barrier(0)
        acc = dn_use(dring[1], acc)
        rocdl.sched_barrier(0)
        zb = _zero_after(acc[1])
        b0 = dn_b(d + 1, 0, zb)
        b1 = dn_b(d + 1, 1, zb)
        rocdl.sched_barrier(0)
        w1 = dn_group(d + 1, 1, acc[1])
        rocdl.sched_barrier(0)
        dring = [w0 + b0, w1 + b1]
        par = d % 2
        put_partials(par, acc)
        gpu.barrier()
        if wave == _i32(0):
            sid, ok = block_sid(d)
            y = [sum_partials(par, j, lane) for j in range(2)]
            sq_ = None
            for j in range_constexpr(2):
                fx.ptr_store(y[j].bitcast(fx.Int32),
                             buf + ok.select(YL + sid * DN_ROWS + 16 * j + 4 * gq, _i32(MISC + 4)))  # fmt: skip
                yy = [_f32(y[j][i]) for i in range(4)]
                sj = (yy[0] * yy[0] + yy[1] * yy[1]) + (yy[2] * yy[2] + yy[3] * yy[3])
                sq_ = sj if sq_ is None else sq_ + sj
            sq_ = sq_ + sq_.shuffle_xor(_i32(16), _i32(64))
            sq_ = sq_ + sq_.shuffle_xor(_i32(32), _i32(64))
            pair = fx.Vector.from_elements([sq_.bitcast(fx.Int32), tag], fx.Int32)
            bo.buffer_store(pair, _rsrc(sq, routes * GRID * 8), (ok.select(sid, _i32(0)) * GRID + wg) * 2,
                            mask=ok & (gq == _i32(0)), cache_modifier=CM_DEV)  # fmt: skip
        stamp(A_DN0, d == _i32(0))
        stamp(A_SU + 24 + fx.min(d, _i32(23)), d < _i32(24))
        res = yield flat(dring)
    stamp(A_DNEND)


def _shared_issue(cfg, io, tid, wg):
    """The shared slice's down weights and rows a wave reads, issued: rows 32 wg .. + 31 x the wave's 512 B run
    512 w (K 256 w ..+ 256) in 4 groups of 128 B (load i of group k: rows 8 i .. 8 i + 7), and the shared rows' B
    operand (MFMA step st: K 256 w + 32 st)."""
    rows, sh_ld = cfg.rows, cfg.sh_ld
    lane, wave, gq, r16, lr, lc = _geom(tid)
    r_shw = _rsrc(io.shw, ((HID - 1) * sh_ld + SH_INTER) * 2)
    r_shi = _rsrc(io.sh_in, rows * SH_INTER * 2)
    ring = [[_to_raw(fx.Vector(bo.buffer_load(
        r_shw, (DN_ROWS * wg + 8 * i + lr) * (sh_ld // 2) + 128 * wave + 32 * k + 4 * lc, vec_width=4,
        dtype=T.i32, cache_modifier=CM_W))) for i in range(4)] for k in range(4)]  # fmt: skip
    shb = [fx.Vector(bo.buffer_load(r_shi, r16 * (SH_INTER // 2) + 128 * wave + 16 * st + 4 * gq, vec_width=4,
                                    dtype=T.i32, mask=r16 < _i32(rows))).bitcast(fx.BFloat16)
           for st in range(8)]  # fmt: skip
    rocdl.sched_barrier(0)
    return ring, shb


@flyc.jit
def _shared_down(cfg, tid, wg, buf, ring, shb, publish_shared, stamp):
    """This workgroup's 32 columns of the shared slice's down projection from ``_shared_issue``'s loads, the waves'
    sums published by waves 0-1 (4 columns a lane). LDS: ``PART`` (parity 0) and ``STG``."""
    rows = cfg.rows
    lane, wave, gq, r16, lr, lc = _geom(tid)
    zero4 = fx.full(4, 0.0, fx.Float32)
    acc = [zero4, zero4]
    for k in range_constexpr(4):
        wv = _staged(buf, tid, ring[k], 4)
        for j in range_constexpr(2):
            for cl in range_constexpr(2):
                acc[j] = _mfma(
                    wv[2 * j + cl].bitcast(fx.BFloat16), shb[2 * k + cl], acc[j]
                )
        if fx.const_expr(k == 0):
            stamp(A_SH0)
    _put_partials(buf, tid, 0, acc)
    gpu.barrier()
    if wave < _i32(2):
        tot = _sum_partials(buf, 0, wave, lane)
        publish_shared(r16, DN_ROWS * wg + 16 * wave + 4 * gq, tot, r16 < _i32(rows))
    stamp(A_SHEND)


@flyc.jit
def route_sum_stage(cfg, io, tag, guard, tid, wg, buf, publish_routed, stamp):
    """Stage ``route_sum``: each route's RMS norm and the weighted sum over a row's routes of this workgroup's 32
    columns, published a thread (row t < rows, columns 32 wg + 4 (tid % 8) ..). Two hops: workgroup rho owns local
    route rho (rho < the local routes' count): it waits for that route's sums of squares from every workgroup's
    ``experts_stage``, sums them (each wave 64 in a fixed tree, then waves 0-3 in order) and stores the route's rstd
    as a tagged pair; then every workgroup waits for the rstd pairs of the local routes it sums. Reads the routes
    table and down sums ``experts_stage`` left in LDS."""
    rows = cfg.rows
    routes = rows * TOP_K
    off = scratch_offsets(rows)
    sq, rs = io.scratch + off["sq"], io.scratch + off["rs"]
    eps = io.eps
    lane, wave = tid % 64, _uniform(tid // 64)
    # thread (row t, columns 32 wg + 4 c4 ..+ 3): its 8 routes' norm scales, before the waits
    t = tid // (DN_ROWS // 4)
    c4 = tid % (DN_ROWS // 4)
    r_ns = _rsrc(io.nscale, NUM_LOCAL * HID * 4)
    nsr = []
    for k in range_constexpr(TOP_K):
        rt = fx.min(t, _i32(rows - 1)) * TOP_K + k
        e = buf[IDS + rt]
        nsr.append(
            fx.Vector(
                bo.buffer_load(
                    r_ns,
                    fx.max(e, _i32(0)) * HID + DN_ROWS * wg + 4 * c4,
                    vec_width=4,
                    dtype=T.i32,
                    mask=(e >= _i32(0)) & (t < _i32(rows)),
                )
            ).bitcast(fx.Float32)
        )
    n_loc = fx.Int32(_uniform(buf[MISC]))
    r_rs = _rsrc(rs, routes * 8)
    # hop 1, the owner: waves 0-3, a producer workgroup a lane
    if (wg < n_loc) & (wave < _i32(4)):
        sid = buf[LR + wg]
        r_sq = _rsrc(sq, routes * GRID * 8)

        def load_sq():
            return fx.Vector(bo.buffer_load(r_sq, (sid * GRID + tid) * 2, vec_width=2, dtype=T.i32,
                                            cache_modifier=CM_DEV))  # fmt: skip

        def sq_pending(v):
            return fx.Int64(
                rocdl.ballot(T.i64, _to_raw(fx.Int32(v[1]) != tag))
            ) != fx.Int64(0)

        v = sy.spin(load_sq, sq_pending, guard, W_SQ, sy.G_DEADLINE)
        tot = fx.Int32(v[0]).bitcast(fx.Float32)
        for o in (1, 2, 4, 8, 16, 32):
            tot = tot + tot.shuffle_xor(_i32(o), _i32(64))
        buf[(lane == _i32(0)).select(PART + wave, _i32(MISC + 4))] = tot.bitcast(
            fx.Int32
        )
    gpu.barrier()
    if (wg < n_loc) & (tid == _i32(0)):
        sid = buf[LR + wg]
        tot = buf[PART].bitcast(fx.Float32)
        for w_ in range_constexpr(1, 4):
            tot = tot + buf[PART + w_].bitcast(fx.Float32)
        rstd = _f32(1.0) / _f32(
            rocdl.sqrt(T.f32, _to_raw(fx.fma(tot, _f32(1.0 / HID), eps)))
        )
        pair = fx.Vector.from_elements([rstd.bitcast(fx.Int32), tag], fx.Int32)
        bo.buffer_store(pair, r_rs, sid * 2, cache_modifier=CM_DEV)
    stamp(A_SQWAIT)
    # hop 2: thread rt < routes, a local route's rstd into LDS
    if wave < _i32(-(-routes // 64)):
        rt = fx.min(tid, _i32(routes - 1))
        loc = (tid < _i32(routes)) & (buf[IDS + rt] >= _i32(0))

        def load_rs():
            return fx.Vector(bo.buffer_load(r_rs, rt * 2, vec_width=2, dtype=T.i32, mask=loc,
                                            cache_modifier=CM_DEV))  # fmt: skip

        def rs_pending(v):
            return fx.Int64(
                rocdl.ballot(T.i64, _to_raw(loc & (fx.Int32(v[1]) != tag)))
            ) != fx.Int64(0)

        v = sy.spin(load_rs, rs_pending, guard, W_RS, sy.G_DEADLINE)
        buf[loc.select(RSTD + rt, _i32(MISC + 4))] = fx.Int32(v[0])
    gpu.barrier()
    total = fx.full(4, 0.0, fx.Float32)
    for k in range_constexpr(TOP_K):
        rt = fx.min(t, _i32(rows - 1)) * TOP_K + k
        loc = buf[IDS + rt] >= _i32(0)
        y = fx.Vector(
            fx.ptr_load(
                buf + (YL + rt * DN_ROWS + 4 * c4),
                result_type=fx.Vector.make_type(4, fx.Int32),
            )
        )
        y = y.bitcast(fx.Float32)
        rsd = buf[RSTD + rt].bitcast(fx.Float32)
        w = buf[WTS + rt].bitcast(fx.Float32)
        term = ((y * rsd) * nsr[k]) * w
        total = total + loc.select(term, fx.full(4, 0.0, fx.Float32))
    if fx.const_expr(cfg.routed_bf16):
        total = total.to(fx.BFloat16).to(
            fx.Float32
        )  # one rounding, where the all-reduce takes a bf16-valued sum
    publish_routed(t, DN_ROWS * wg + 4 * c4, total, t < _i32(rows))
    stamp(A_END)


@flyc.jit
def moe_stream_stage(
    cfg,
    io,
    tag,
    guard,
    tid,
    wg,
    buf,
    await_routes,
    publish_routed,
    publish_shared,
    stamp,
):
    """The two stages in the layer launch's order (``experts``, ``route_sum``), with the workgroup barrier the
    launch's walker puts between stages."""
    experts_stage(
        cfg, io, tag, guard, tid, wg, buf, await_routes, publish_shared, stamp
    )
    gpu.barrier()
    route_sum_stage(cfg, io, tag, guard, tid, wg, buf, publish_routed, stamp)


@functools.cache
def _build(cfg: MoeStreamConfig, prof: bool):
    """The standalone test launch of the stages: workgroup 0 releases the routes (after ``delay`` ticks), the stages
    run, the routed sum and the shared slice are stored to ``out`` / ``sh_out``, workgroup 0 advances the step."""
    rows = cfg.rows
    cus = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count
    assert cus == GRID, (
        f"the grid is one workgroup a CU: {GRID} CUs expected, the device has {cus}"
    )
    check_plan()
    name = (f"ergo_lowb_moe_stream_r{rows}_s{cfg.sh_ld}{'_rb' if cfg.routed_bf16 else ''}"
            f"_b{cfg.b_cm}{'_prof' if prof else ''}")  # fmt: skip

    @fx.struct
    class Lds:
        buf: fx.Array[fx.Int32, lds_words(rows), 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        x: fx.Int64, w1: fx.Int64, w1s: fx.Int64, w2: fx.Int64, w2s: fx.Int64, nscale: fx.Int64, shw: fx.Int64,
        sh_in: fx.Int64, ids: fx.Int64, wts: fx.Int64, sids: fx.Int64, eids: fx.Int64, npost: fx.Int64,
        out: fx.Int64, sh_out: fx.Int64, scratch: fx.Int64, guard: fx.Int64, box: fx.Int64, aux: fx.Int64,
        layer: fx.Int32, lps: fx.Int32, eps: fx.Float32, delay: fx.Int32,
    ):  # fmt: skip
        _ = SOURCES
        tid = _i32(fx.thread_idx.x)
        wg = _i32(fx.block_idx.x)
        lane = tid % 64
        wave = _uniform(tid // 64)
        smem = fx.SharedAllocator().allocate(Lds).peek()
        buf = smem.buf.ptr
        r_aux = _rsrc(aux, GRID * AUX * 8)

        def stamp(slot, when=None):
            if fx.const_expr(prof):
                t = _asm_i64("s_memrealtime $0\ns_waitcnt lgkmcnt(0)")
                m = (wave == _i32(0)) & (lane == _i32(0))
                bo.buffer_store(
                    t, r_aux, wg * AUX + slot, mask=m if when is None else m & when
                )

        step = _uniform(sy.sloads([(guard, 1)])[0])
        tag = step * lps + layer + 1
        limit0 = (layer == _i32(0)).select(_i32(sy.G_ENTRY), _i32(sy.G_DEADLINE))

        def await_routes():
            # workgroup 0 stands for the router: it signals every workgroup's routes word
            if wg == _i32(0):
                if wave == _i32(0):
                    t0 = sy.clock()
                    now = t0
                    while fx.Int32(now - t0) < delay:
                        rocdl.s_sleep(1)
                        now = sy.clock()
                    stamp(A_RSIG)
                    sy.signal(box, LINES, GRID, L_ROUTE * sy.BOX_WORDS, tag, lane)
            if wave == _i32(0):
                sy.await_box(
                    box, LINES, wg, [(L_ROUTE, 0, 1)], tag, guard, W_ROUTE, limit0
                )
            gpu.barrier()

        r_out = _rsrc(out, rows * HID * 4)
        r_sho = _rsrc(sh_out, rows * HID * 4)

        def publish_routed(row, col, vals, valid):
            bo.buffer_store(vals.bitcast(fx.Int32), r_out, row * HID + col, mask=valid)

        def publish_shared(row, col, vals, valid):
            bo.buffer_store(vals.bitcast(fx.Int32), r_sho, row * HID + col, mask=valid)

        io = MoeTailIo(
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
        moe_stream_stage(
            cfg,
            io,
            tag,
            guard,
            tid,
            wg,
            buf,
            await_routes,
            publish_routed,
            publish_shared,
            stamp,
        )
        # the next launch's tag: every workgroup read this one's before workgroup 0 got here (its sums-of-squares
        # wait needed every workgroup's down partials), so workgroup 0 advances the step after the last layer
        if (wg == _i32(0)) & (layer == lps - 1):
            bo.buffer_store(step + 1, _rsrc(guard, sy.GUARD_WORDS * 4), _i32(sy.G_STEP), mask=tid == _i32(0),
                            cache_modifier=CM_DEV)  # fmt: skip

    @flyc.jit
    def launch(
        x: fx.Int64, w1: fx.Int64, w1s: fx.Int64, w2: fx.Int64, w2s: fx.Int64, nscale: fx.Int64, shw: fx.Int64,
        sh_in: fx.Int64, ids: fx.Int64, wts: fx.Int64, sids: fx.Int64, eids: fx.Int64, npost: fx.Int64,
        out: fx.Int64, sh_out: fx.Int64, scratch: fx.Int64, guard: fx.Int64, box: fx.Int64, aux: fx.Int64,
        layer: fx.Int32, lps: fx.Int32, eps: fx.Float32, delay: fx.Int32, stream: fx.Stream,
    ):  # fmt: skip
        kernel(x, w1, w1s, w2, w2s, nscale, shw, sh_in, ids, wts, sids, eids, npost, out, sh_out, scratch, guard, box,
               aux, layer, lps, eps, delay).launch(grid=(GRID, 1, 1), block=(THREADS, 1, 1), stream=stream)  # fmt: skip

    return launch


class _DeviceBytes:
    def __init__(self, ptr, nbytes):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


def _view(ptr, nbytes, dtype, device):
    return torch.as_tensor(_DeviceBytes(ptr, nbytes), device=device).view(dtype)


class MoeStreamState:
    """The standalone launch's uncached scratch: guard words, the routes box and the stages' scratch (sized for
    16 rows). ``launches_per_step``: launches between two step advances (tags ``step * lps + layer + 1``)."""

    def __init__(
        self, device, launches_per_step=1, deadline_s=2.0, entry_deadline_s=20.0
    ):
        self.lps = launches_per_step
        sizes = dict(guard=sy.GUARD_WORDS * 4, box=GRID * LINES * sy.BOX_LINE,
                     scratch=scratch_offsets(MAX_ROWS)["total"])  # fmt: skip
        total = sum(-(-v // 256) * 256 for v in sizes.values())
        base = sy.alloc_uncached(total)
        self.addr = {}
        off = 0
        for k, v in sizes.items():
            self.addr[k] = base + off
            off += -(-v // 256) * 256
        self.guard_t = _view(self.addr["guard"], sizes["guard"], torch.int32, device)
        self.guard_t[sy.G_DEADLINE] = sy.deadline_units(deadline_s)
        self.guard_t[sy.G_ENTRY] = sy.deadline_units(entry_deadline_s)

    def error_site(self):
        return int(self.guard_t[sy.G_ERROR].item())


_DEFAULT = {}


def default_state(device):
    key = str(device)
    if key not in _DEFAULT:
        _DEFAULT[key] = MoeStreamState(device)
    return _DEFAULT[key]


def ergo_lowb_moe_stream(
    x, w1, w1_scale, w2, w2_scale, norm_scale, shared_down, shared_in, ids, weights, sorted_ids, expert_ids,
    num_post, eps, *, out=None, shared_out=None, b_cm=CM_DEV, delay_ticks=0, aux=None, state=None, routed_bf16=False,
    layer=0,
):  # fmt: skip
    """The standalone test launch: (routed sum, shared partial), fp32 ``[rows, 8192]`` each, of ``rows`` <= 16 rows.

    ``w1`` / ``w2`` the rank's MXFP4 experts (``[64, 4096, 4096]`` / ``[64, 8192, 2048]`` uint8, scales
    ``[64, 4096, 256]`` / ``[64, 8192, 128]``); ``norm_scale`` fp32 ``[64, 8192]`` (the local experts' output norm
    scales); ``shared_down`` bf16 ``[8192, 2048]``, unit column stride (this rank's columns of the shared down
    projection, a view of the replicated weight or a contiguous copy); ``shared_in`` bf16 ``[rows, 2048]``; ``ids``
    int32 ``[rows, 8]`` local expert ids (-1: another rank's), ``weights`` fp32 ``[rows, 8]``; the sort as
    ``moe_align_block_size``'s (int32). ``delay_ticks``: workgroup 0 releases the routes this many 10 ns ticks after
    its start (a router that ends later than the launch starts). The launch after ``layer == state.lps - 1`` runs on
    the next step's tags (advanced on the device)."""
    rows = x.shape[0]
    dev = x.device
    assert (
        1 <= rows <= MAX_ROWS
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.shape[1] == HID
    )
    assert w1.shape == (NUM_LOCAL, INTER, HID // 2) and w2.shape == (
        NUM_LOCAL,
        HID,
        INTER // 2,
    )
    assert w1_scale.shape == (NUM_LOCAL, INTER, HID // 32) and w2_scale.shape == (
        NUM_LOCAL,
        HID,
        INTER // 32,
    )
    assert all(
        t.is_contiguous() for t in (w1, w2, w1_scale, w2_scale, norm_scale, shared_in)
    )
    assert shared_down.stride(1) == 1 and shared_down.stride(0) % 8 == 0
    assert norm_scale.shape == (NUM_LOCAL, HID) and norm_scale.dtype == torch.float32
    assert shared_down.shape == (HID, SH_INTER) and shared_in.shape == (rows, SH_INTER)
    assert (
        ids.shape == (rows, TOP_K)
        and ids.dtype == torch.int32
        and weights.dtype == torch.float32
    )
    cap = sort_capacity(rows * TOP_K, NUM_LOCAL)
    assert sorted_ids.numel() == cap and expert_ids.numel() == -(-cap // BLOCK_M)
    st = default_state(dev) if state is None else state
    assert 0 <= layer < st.lps
    out = (
        torch.empty((rows, HID), dtype=torch.float32, device=dev)
        if out is None
        else out
    )
    shared_out = (
        torch.empty((rows, HID), dtype=torch.float32, device=dev)
        if shared_out is None
        else shared_out
    )
    cfg = MoeStreamConfig(rows, shared_down.stride(0), bool(routed_bf16), b_cm)
    launch = _build(cfg, aux is not None)
    a = st.addr
    _run_compiled(
        launch, x.data_ptr(), w1.data_ptr(), w1_scale.data_ptr(), w2.data_ptr(), w2_scale.data_ptr(),
        norm_scale.data_ptr(), shared_down.data_ptr(), shared_in.data_ptr(), ids.data_ptr(), weights.data_ptr(),
        sorted_ids.data_ptr(), expert_ids.data_ptr(), num_post.data_ptr(), out.data_ptr(), shared_out.data_ptr(),
        a["scratch"], a["guard"], a["box"], 0 if aux is None else aux.data_ptr(), layer, st.lps, float(eps),
        int(delay_ticks), fx.Stream(torch.cuda.current_stream(dev).cuda_stream),
    )  # fmt: skip
    return out, shared_out


# ---------------------------------------------------------------- the layer launch's stages

LAYER_SH_LD = HID  # the layer launch reads the replicated shared down weight in place


@flyc.jit
def _ar_publish_shared(ar, row, col, vals, valid):
    if valid:
        moe_publish_shared(ar, row, col, vals[0], vals[1])
        moe_publish_shared(ar, row, col + 2, vals[2], vals[3])


@flyc.jit
def _ar_publish_routed(ar, row, col, vals, valid):
    if valid:
        moe_publish_routed(
            ar, row, col, bf16_pair(vals[0], vals[1]), bf16_pair(vals[2], vals[3])
        )


def _no_wait():
    pass


def _no_stamp(slot, when=None):
    pass


def _layer_cfg(lc):
    return MoeStreamConfig(lc.rows, LAYER_SH_LD, True)


def experts(lc, wg, tid, lds):
    """``layer``'s stage ``experts`` (layer L-1's routed experts and shared down, at the start of launch
    L): reads ``lc.rows`` (static), ``lc.tag``, ``lc.guard`` (``sync`` guard words), ``lc.moe`` (a
    ``MoeTailIo`` of layer L-1: its weights, the parity buffers ``ffn_in`` / ``routes`` / ``sh_up`` launch L-1 wrote,
    this rank's MoE stage scratch, eps) and ``lc.ar``; the shared slice goes to the MoE all-reduce's shared cells
    (``ar_stages.moe_publish_shared``). The routes are complete at the kernel boundary, so nothing is awaited."""
    experts_stage(
        _layer_cfg(lc),
        lc.moe,
        lc.tag,
        lc.guard,
        tid,
        wg,
        lds,
        _no_wait,
        lambda row, col, vals, valid: _ar_publish_shared(lc.ar, row, col, vals, valid),
        _no_stamp,
    )


def route_sum(lc, wg, tid, lds):
    """Stage ``route_sum``: layer L-1's route norms and weighted sum, rounded once to bf16, into the all-reduce's
    routed cells (``moe_publish_routed``)."""
    route_sum_stage(
        _layer_cfg(lc),
        lc.moe,
        lc.tag,
        lc.guard,
        tid,
        wg,
        lds,
        lambda row, col, vals, valid: _ar_publish_routed(lc.ar, row, col, vals, valid),
        _no_stamp,
    )
