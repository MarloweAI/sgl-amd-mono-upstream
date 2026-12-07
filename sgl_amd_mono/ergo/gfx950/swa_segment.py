"""The sliding-window attention segment of a verify layer for 1 or 2 requests of 7 rows on gfx950 (FlyDSL), in one
launch: QKV projection -> per-head q/k RMS norm, RoPE and FP8 K/V store -> window attention -> O projection.

q, k, v, the FP8 K/V cache rows and O's arithmetic are the same as ``splitk_gemm`` +
``fused_qk_rmsnorm_rope_kv_from_qkv`` + ``splitk_gemm`` on ROCm (the QKV partials are ``ergo_lowb_attn``'s chains; O
is one MFMA chain over its 2048 K a 16-column tile). The window attention (window 511, causal) is not bitwise to
``verify_shared_kv_fwd`` and is more accurate against fp64 (at the bf16 floor: bf16-precision q and P):
  * the rail splits into 64-key tiles, one a wave;
  * q is two E4M3 operands (q_hi + q_lo, about bf16's precision) where the prefix kernel has one;
  * P = 2^(s - m + 8) as two E4M3 operands, P_hi + P_lo (about bf16's precision) against the cache's E4M3 V, and a
    split's row sum is an MFMA over the same P_hi + P_lo as its numerator;
  * the draft keys' scores and P stay fp32, and the combine scales every part to the row's largest score and divides
    once.

Work, one workgroup of 8 waves a CU (256), every workgroup walking the stages in order:
  1. QKV: workgroup (K chunk, 5 column tiles), one chain a wave (waves 1-5), the K/V heads' tiles first; each
     workgroup publishes its partials.
  2. K/V heads (4 workgroups): norm, RoPE, bf16 rows and the FP8 cache store; each publishes its rows.
  3. q heads, one workgroup a (head, request): the request's q rows, then the window attention, one split a wave
     (waves 1-7), merged with the draft keys (the K/V heads' rows) in LDS; publishes the head's rows of the request.
  4. O: the other workgroups take 2 or 3 of the 512 column tiles, each tile's chain in two halves on two waves (the
     first half's sum passed through LDS), after every (head, request)'s rows.

Residency, by construction (no runtime check, no fallback, no cooperative launch): the grid is the CU count (256,
read once at build) and the LDS (``LDS_BYTES``, more than half a CU's 160 KB) leaves room for one workgroup a CU, so
every workgroup is resident at once; every wait is on a stage that runs earlier in every workgroup's order (QKV <
K/V heads < q heads < O), and no workgroup waits on a stage it runs later itself. ``wait_edges`` lists every wait
edge; the unit test checks both from the compiled code object.

Hand-offs (``ergo_lowb_sync``): the producer stores its payload, drains it (``vmcnt(0)``), a barrier, then one wave
stores the launch's tag into the producer's word of every workgroup's box line; wave 0 of a consumer polls its own
lines with scalar loads (they never queue behind the workgroup's issued weight loads) under a guarded deadline,
then every wave loads the payload. Tags (``step * launches_per_step + layer + 1``) only grow: nothing is reset
between launches or graph replays. Scratch (partials, rows, boxes) is uncached device memory. ``ahead`` issues each
stage's input-independent loads (QKV weights, the first window tile, O's weights) before its wait; without it they
follow the wait.
"""

import functools
import struct
import types

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.tensor_shim import (
    _preload_compiled,
    _run_compiled,
    _to_raw,
)
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as _rocdl
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

# SGLang's Ergo MoE routing front (no equivalent in this package): its stages run inside these launches
from sglang.kernels.ops.moe import ergo_decode_front_gfx950 as fr

from sgl_amd_mono.ergo.gfx950 import sync as sy
from sgl_amd_mono.ergo.gfx950.attn import _bf16, _i32, _rsrc, _uniform

TILE = 16
HEAD = 128
NQ, NKV = 16, 2
HEADS = NQ + 2 * NKV
N_QKV = HEADS * HEAD  # 2560
HID = 8192
Q_SIZE, KV_SIZE = NQ * HEAD, NKV * HEAD
SPLITS = 8  # QKV K chunks
WAVES = 8
THREADS = 64 * WAVES
QKV_WAVES = 5  # QKV chains a workgroup
GROUPS = N_QKV // TILE // QKV_WAVES  # 32 tile groups a K chunk
GRID = GROUPS * SPLITS  # 256
L_EXT = 7  # draft rows a request
MAX_BS = 8  # requests: 1-2 (one 16-row MFMA tile), 3-8 (the wide layout: two to four row tiles)
RT = 4 * 16  # rows of the QKV partials (up to four 16-row tiles)
WINDOW = 511
ATT_SPLITS = (
    8  # splits of a window rail of up to 512 keys: keys 64 w .. 64 w + 63 on wave w
)
P_BIAS = 8.0  # a split's P = 2^(s - m + 8) <= 256 < 448 (E4M3's max), so small probabilities keep E4M3 precision
FP8_ONES = 0x38383838  # four E4M3 1.0s: the row sum's MFMA operand
BLOCK_N = 64
RAIL_MAX = BLOCK_N * ATT_SPLITS  # 512 keys: a window sub-pool's rail at most
O_TILES = HID // TILE  # 512
O_K = Q_SIZE  # 2048
O_HALF = O_K // 2
AWAIT_LINES = 5  # box lines one scalar poll loads at most (16 SGPRs a line)
O_GROUP = 2  # row tiles of attention rows O holds in LDS at a time (its row tiles run in groups of these)
DEPTH = 16
STAGE_BUFS = 4
WROW = 36
XROW = HID // SPLITS // 2 + 4  # 516 dwords
AROW = O_K // 2 + 4  # 1028 dwords: a row of the attention output in LDS
VROW = 36  # dwords of a staged 128 B V row (padded)
VBASE = 3 * TILE * HEAD  # staged V tiles, one a wave, after the q/k/v rows
COMB = VBASE + ATT_SPLITS * BLOCK_N * VROW  # split outputs, then lses
ESUM = (
    COMB + ATT_SPLITS * L_EXT * HEAD + 128
)  # the splits' softmax sums, after their lses (the head's one request)
IDX = ESUM + 128  # the windows' cache rows (int64)
JUNK = IDX + RAIL_MAX * 2 + 4  # 64 dwords for stores of dead rows
LDS_WORDS = JUNK + 64
CM_STREAM = 3
CM_COHERENT = 0x11
CM_DEVICE = 0x10
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
LDS_BYTES_PER_CU = 160 * 1024
# box lines a workgroup: the QKV workgroups' words (256), the K/V heads' (4), the (head, request)s' (a line a
# request: up to 8), x (one), the O workgroups' (256), the norm rows' (up to 56: 4 lines), the out-norm rows' (4)
L_QKV, L_KV, L_ATT, L_X, L_O, L_N, L_XR, L_M = 0, 16, 17, 25, 26, 42, 46, 50
LINES = 66  # L_M: a word a workgroup, 16 lines (the MoE stages' published columns, to the norm workgroups)
# wait sites (the guard's error word)
W_X, W_KV_QKV, W_Q_QKV, W_Q_KV, W_O, W_N_O, W_F_N, W_O_KV, W_XR, W_M = (
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
)
# stamp stages (mkprof)
(
    S_QKV,
    S_KV,
    S_ATT,
    S_O,
    S_N,
    S_F,
    S_T,
    S_E,
    S_SD,
    S_RS,
    S_F0,
    S_F1,
    S_SORT,
    S_ROUTE,
    S_SEL,
) = range(1, 16)
FRONT_THREADS = THREADS  # the MoE front's items run on the whole workgroup
FRONT_PRE = 4  # the launch's own front: K splits (of 8) a head workgroup issues before its block norm, the rest after it
X_COPIES = 1  # copies of the block norm's FFN input rows: workgroup w's front reads copy w % X_COPIES
X_STRIDE = MAX_BS * L_EXT * HID * 2  # bytes between copies
HEAD_FRONT = False  # whole shared items: the head workgroups take front items too (one item a workgroup)
WARM_FRONT = False  # whole shared items: an O workgroup pulls its front items' weights into the caches while it waits
WARM_BATCH = (
    8  # 16-byte warm loads a lane issues before it folds them (registers: 4 a load)
)
D_X = 0


def row_tiles(nb):
    """16-row MFMA tiles of nb requests' rows: 1 up to 2 requests, 2 to 4 (the wide layout) at 3-8."""
    return -(-nb * L_EXT // TILE)


def stage_bufs(nb):
    """QKV's staging buffers a chain wave: 4, or 1 at four row tiles (the x rows take the LDS; a wave's LDS ops run in
    order, so one buffer serves a step pair after the last)."""
    return STAGE_BUFS if row_tiles(nb) <= 3 else 1


def heads_sum(nb):
    """Whether a head workgroup is one of the attention all-reduce's summing workgroups (workgroups 0 .. 2 rows - 1,
    ``ar_stages.attn_reduce``): past 5 requests the q heads' K chunks reach them."""
    return min(c for c, _, _ in head_ctas(nb)) < 2 * nb * L_EXT


def o_rounds(nb):
    """Rounds of O tiles: an O workgroup takes 3 tiles a round (waves 1-6, two K halves each), so past 5 requests
    (fewer than 171 O workgroups) a second round's weights load once the first round's chains are done."""
    return -(-O_TILES // (3 * (GRID - len(head_ctas(nb)))))


def row_lines(line, n):
    """Box specs of n words (a word a row) from line ``line`` on, 16 a line."""
    return [
        (line + i, 0, min(sy.BOX_WORDS, n - sy.BOX_WORDS * i))
        for i in range(-(-n // sy.BOX_WORDS))
    ]


def _logical_head(j):
    """Global head of logical head j: the 2 K and 2 V heads first, then the q heads."""
    return j + NQ if j < 2 * NKV else j - 2 * NKV


def _groups(j):
    """Tile groups (first, last) holding logical head j's 8 tiles."""
    return (8 * j) // QKV_WAVES, (8 * j + 7) // QKV_WAVES


def head_ctas(nb):
    """[(workgroup, logical head, request)] of the K/V heads, then the q heads' (head, request)s: the workgroup with
    the head's last tile in K chunk 7 (request 0) or 6 (request 1)."""
    out = [((SPLITS - 1) * GROUPS + _groups(j)[1], j, 0) for j in range(2 * NKV)]
    for b in range(nb):
        out += [
            ((SPLITS - 1 - b) * GROUPS + _groups(j)[1], j, b)
            for j in range(2 * NKV, HEADS)
        ]
    return out


# the stages every workgroup walks in order, and the stages each waits on (``layer.Plan.check``'s rule: a wait only
# points to its own stage or an earlier one)
STAGES = (("qkv", ()), ("kv_head", ("qkv",)), ("q_head", ("qkv", "kv_head")), ("o", ("kv_head", "q_head")),
          ("norm", ("o",)), ("front", ("norm",)))  # fmt: skip
STAGE_OF = {
    S_QKV: "qkv",
    S_KV: "kv_head",
    S_ATT: "q_head",
    S_O: "o",
    S_N: "norm",
    S_F: "front",
}


def o_ctas(nb):
    heads = {c for c, _, _ in head_ctas(nb)}
    return [c for c in range(GRID) if c not in heads]


def norm_ctas(nb):
    """The workgroup of each row's block norm: the head workgroups, in order."""
    return [c for c, _, _ in head_ctas(nb)][: nb * L_EXT]


def wait_edges(nb, front=False):
    """Every wait of the launch: (consumer workgroup, its stage, producer workgroup, its stage)."""
    heads = head_ctas(nb)
    edges = []
    for c, j, _ in heads:
        lo, hi = _groups(j)
        stage = S_KV if j < 2 * NKV else S_ATT
        edges += [
            (c, stage, s * GROUPS + g, S_QKV)
            for s in range(SPLITS)
            for g in range(lo, hi + 1)
        ]
        if j >= 2 * NKV:
            edges += [(c, S_ATT, kc, S_KV) for kc, kj, _ in heads if kj < 2 * NKV]
    for c in o_ctas(nb):
        edges += [(c, S_O, hc, S_ATT) for hc, j, _ in heads if j >= 2 * NKV]
    if front:
        for c in o_ctas(nb):
            edges += [(c, S_O, kc, S_KV) for kc, kj, _ in heads if kj < 2 * NKV]
        for c in norm_ctas(nb):
            edges += [(c, S_N, oc, S_O) for oc in o_ctas(nb)]
        for c in o_ctas(nb):
            edges += [(c, S_F, nc, S_N) for nc in norm_ctas(nb)]
    return edges


def check_plan(nb, front=False):
    """Waits only point backwards in stage order, every wait edge is one of its stage's declared waits, its producer
    runs that stage, and no workgroup waits on a stage it runs itself; returns the edges."""
    order = [n for n, _ in STAGES]
    seen = set()
    for name, waits in STAGES:
        for w in waits:
            assert w in seen or w == name, (
                f"stage {name} waits on {w}, which runs later"
            )
        seen.add(name)
    heads = head_ctas(nb)
    assert len({c for c, _, _ in heads}) == len(heads)
    runs = {c: ["qkv"] for c in range(GRID)}
    for c, j, _ in heads:
        runs[c].append("kv_head" if j < 2 * NKV else "q_head")
    for c in o_ctas(nb):
        runs[c].append("o")
        if front:
            runs[c].append("front")
    if front:
        for c in norm_ctas(nb):
            runs[c].append("norm")
    edges = wait_edges(nb, front)
    for c, sc, p, sp in edges:
        cs, ps = STAGE_OF[sc], STAGE_OF[sp]
        assert cs in runs[c] and ps in runs[p], (c, cs, p, ps)
        assert ps in dict(STAGES)[cs] and order.index(ps) < order.index(cs), (
            c,
            cs,
            p,
            ps,
        )
        assert ps not in runs[c] or ps == "qkv", (c, cs, p, ps)
    return edges


def _f32(v):
    return fx.Float32(v)


def _shfl(v, src):
    return fx.Float32(fx.shuffle_idx(v, src, _i32(64)))


def _dpp(v, ctrl, row_mask=0xF):
    """v from the DPP-selected lane (0 where the source is out of its row)."""
    return fx.Float32(
        rocdl.update_dpp(
            T.f32,
            _to_raw(fx.Float32(0.0)),
            _to_raw(fx.Float32(v)),
            ctrl,
            row_mask,
            0xF,
            True,
        )
    )


def _dpp_i(v, ctrl):
    return fx.Int32(
        rocdl.update_dpp(
            T.i32, _to_raw(_i32(0)), _to_raw(fx.Int32(v)), ctrl, 0xF, 0xF, True
        )
    )


QP_XOR1, QP_XOR2, QP_XOR3 = (
    0xB1,
    0x4E,
    0x1B,
)  # quad_perm [1,0,3,2], [2,3,0,1], [3,2,1,0]
ROW_SHR = 0x110  # + n


def _sum_sq_dpp(a):
    """The Triton AMD reduction of a * a over 64 lanes (DPP row_shr 8, 4, 2, 1 with an fma first; rows (0 + 1) +
    (2 + 3))."""
    s = fx.fma(a, a, _dpp(a * a, ROW_SHR + 8))
    for n in (4, 2, 1):
        s = _dpp(s, ROW_SHR + n) + s
    r = [
        fx.Int32(
            rocdl.readlane(T.i32, _to_raw(s.bitcast(fx.Int32)), 16 * i + 15)
        ).bitcast(fx.Float32)
        for i in range(4)
    ]
    return (r[0] + r[1]) + (r[2] + r[3])


def _bf16_pair(v):
    """Lanes 2j, 2j + 1's values as bf16 in one dword, valid in lane 2j."""
    p = _dpp(v, QP_XOR1)
    return (
        fx.Vector.from_elements([v, p], fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)[0]
    )


def _fp8_quad(v):
    """Lanes 4j .. 4j + 3's values as E4M3 (satfinite) bytes of one dword, valid in lane 4j."""
    v = (v > fx.Float32(448.0)).select(fx.Float32(448.0), v)
    v = (v < fx.Float32(-448.0)).select(fx.Float32(-448.0), v)
    lo = rocdl.cvt_pk_fp8_f32(
        T.i32, _to_raw(v), _to_raw(_dpp(v, QP_XOR1)), _to_raw(_i32(0)), False
    )
    return fx.Int32(
        rocdl.cvt_pk_fp8_f32(
            T.i32, _to_raw(_dpp(v, QP_XOR2)), _to_raw(_dpp(v, QP_XOR3)), lo, True
        )
    )


_PAIR = None


def _swap(a, b, width):
    """v_permlane{16,32}_swap of a (vdst) and b (vsrc): the new (a, b)."""
    i32 = ir.IntegerType.get_signless(32)
    st = ir.Type.parse("!llvm.struct<(i32, i32)>")
    op = rocdl.permlane32_swap if width == 32 else rocdl.permlane16_swap
    r = op(
        st,
        _to_raw(fx.Float32(a).bitcast(fx.Int32)),
        _to_raw(fx.Float32(b).bitcast(fx.Int32)),
        False,
        False,
    )
    lo = llvm.ExtractValueOp(i32, r, [0]).result
    hi = llvm.ExtractValueOp(i32, r, [1]).result
    return fx.Int32(lo).bitcast(fx.Float32), fx.Int32(hi).bitcast(fx.Float32)


def _f32_bits(u):
    return struct.unpack("<f", struct.pack("<I", u))[0]


LN2_HI, LN2_LO, LN2_F32 = (
    _f32_bits(0x3F317217),
    _f32_bits(0x3377D1CF),
    _f32_bits(0x3F317218),
)
LOG_SCALE_FIX = _f32_bits(0x41B17218)  # 32 ln 2
LOG2E_F32 = _f32_bits(0x3FB8AA3B)


def _log_e(x):
    """LLVM's precise AMDGPU f32 log: v_log_f32 of x (scaled by 2^32 below the normal range) times ln 2 as a
    hi/lo pair with FMAs."""
    small = x < fx.Float32(_f32_bits(0x00800000))
    xs = small.select(x * fx.Float32(4294967296.0), x)
    y = fx.Float32(rocdl.log(T.f32, _to_raw(xs)))
    r = y * fx.Float32(LN2_HI)
    t = fx.fma(y, fx.Float32(LN2_HI), fx.Float32(0.0) - r)
    t = fx.fma(y, fx.Float32(LN2_LO), t)
    r2 = fx.fma(y, fx.Float32(LN2_HI), t)
    res = (y.bitcast(fx.Int32) & _i32(0x7FFFFFFF) < _i32(0x7F800000)).select(r2, y)
    return res - small.select(fx.Float32(LOG_SCALE_FIX), fx.Float32(0.0))


def _exp_e(x):
    """LLVM's precise AMDGPU f32 exp: v_exp_f32(fma(x, log2 e, off)) scaled by 2^-off, off = 64 below -126."""
    small = x * fx.Float32(LOG2E_F32) < fx.Float32(-126.0)
    e = fx.Float32(
        rocdl.exp2(
            T.f32,
            _to_raw(
                fx.fma(
                    x,
                    fx.Float32(LOG2E_F32),
                    small.select(fx.Float32(64.0), fx.Float32(0.0)),
                )
            ),
        )
    )
    return small.select(e * fx.Float32(5.421010862427522e-20), e)


def _merge(o_p, wp, o_d, wd, d):
    """The verify combine's final merge (o_p wp + o_d wd) / (wp + wd) for column d, contracted as its compiled code
    does: fma(o_d, wd, o_p wp) at columns d % 4 in (0, 3), fma(o_p, wp, o_d wd) at d % 4 in (1, 2)."""
    c = d % 4
    draft_fma = (c == _i32(0)) | (c == _i32(3))
    return draft_fma.select(fx.fma(o_d, wd, o_p * wp), fx.fma(o_p, wp, o_d * wd)) / (
        wp + wd
    )


def _e4m3_hi(x):
    """x rounded to E4M3's 3 mantissa bits (to nearest even), 0 below 2^-6 in magnitude, clamped to +-448: exact in
    E4M3, so x - hi is the low part of a two-operand split."""
    xb = x.bitcast(fx.Int32)
    hi = ((xb + _i32(0x7FFFF) + ((xb >> 20) & 1)) & _i32(-0x100000)).bitcast(fx.Float32)
    small = (x < fx.Float32(2.0**-6)) & (x > fx.Float32(-(2.0**-6)))
    return small.select(
        fx.Float32(0.0), fx.max(fx.min(hi, fx.Float32(448.0)), fx.Float32(-448.0))
    )


def _tree_sum(xs):
    """A fixed pairwise sum: the halves' sums added."""
    if len(xs) == 1:
        return xs[0]
    h = len(xs) // 2
    return _tree_sum(xs[:h]) + _tree_sum(xs[h:])


def _opaque_zero():
    """0 the compiler cannot see through (a side-effecting s_mov_b32): offsets with it keep a load in its loop."""
    return fx.Int32(llvm.InlineAsmOp(ir.IntegerType.get_signless(32), [], "s_mov_b32 $0, 0", "=s",
                                     has_side_effects=True).res)  # fmt: skip


def _opaque_f32(v):
    """v through an opaque move: a product stays rounded on its own (no FMA with the add that follows)."""
    return fx.Float32(llvm.InlineAsmOp(ir.F32Type.get(), [_to_raw(fx.Float32(v))], "v_mov_b32 $0, $1", "=v,v",
                                       has_side_effects=True).res)  # fmt: skip


def _rsq(v):
    """v_rsq_f32 (Triton's tl.rsqrt)."""
    return fx.Float32(
        llvm.InlineAsmOp(
            ir.F32Type.get(), [_to_raw(fx.Float32(v))], "v_rsq_f32 $0, $1", "=v,v"
        ).res
    )


def _row_tree(p):
    """Triton's AMD warp sum (a 16-wave block's): DPP row_shr 8, 4, 2, 1 adds in each row of 16 lanes, then rows
    (0 + 1) + (2 + 3)."""
    s = fx.Float32(p)
    for n in (8, 4, 2, 1):
        s = _dpp(s, ROW_SHR + n) + s
    r = [
        fx.Int32(
            rocdl.readlane(T.i32, _to_raw(s.bitcast(fx.Int32)), 16 * i + 15)
        ).bitcast(fx.Float32)
        for i in range(4)
    ]
    return (r[0] + r[1]) + (r[2] + r[3])


def _sq8(e):
    """A Triton thread's sum of squares of its 8 values (two runs of 4: e[0:4], e[4:8]), in its packed order."""
    return (fx.fma(e[0], e[0], e[2] * e[2]) + fx.fma(e[4], e[4], e[6] * e[6])) + (
        fx.fma(e[1], e[1], e[3] * e[3]) + fx.fma(e[5], e[5], e[7] * e[7])
    )


def _acquire():
    """Invalidate this CU's vector caches (``buffer_inv sc0 sc1``): plain loads after it see stores another
    workgroup released at device scope."""
    return fx.Int32(
        llvm.InlineAsmOp(
            ir.IntegerType.get_signless(32),
            [],
            "buffer_inv sc0 sc1\ns_mov_b32 $0, 0",
            "=s",
            has_side_effects=True,
        ).res
    )


def _asm_i64(text):
    return fx.Int64(
        llvm.InlineAsmOp(
            ir.IntegerType.get_signless(64), [], text, "=s", has_side_effects=True
        ).res
    )


def _lowb_front(front):
    """Whether the launch runs its own front (one unit a workgroup, ``layer.front_lowb_*``) instead of the routing
    front's FrontStage items."""
    return len(front) > 5 and bool(front[5])


def _check_colocated(gate, shared_up):
    """The launch's own front reads the gate through the shared-up slice's buffer descriptor."""
    d = gate.data_ptr() - shared_up.data_ptr()
    assert (
        gate.is_contiguous()
        and gate.shape[1] == HID
        and 0 <= d
        and d % 16 == 0
        and d + gate.numel() * 2 < 2**31
    ), (
        "lowb's front: the gate must sit after the shared-up slice (ergo_lowb_run.colocate_front_weights)"
    )


def _xch_words(nb):
    """Words of the wide layout's K-split exchange at nb requests (``layer.xch_bytes``)."""
    from sgl_amd_mono.ergo.gfx950 import layer as LY

    return LY.xch_bytes(nb) // 4


def _sh_whole(front):
    """Whether the front's shared items are whole (each one 16-column tile over every K split)."""
    return len(front) > 4 and bool(front[4])


def _front_cfg(front, nb=2):
    """The front's config: the row bucket of up to 2 requests (16), or of the wide layout's 3-8. The launch's own
    front holds one weight slot a wave: 8 K splits at every bucket."""
    scale, sh_n, num_local = front[:3]
    bucket = fr._bucket(max(2, nb) * L_EXT, num_local)
    splits = WAVES if _lowb_front(front) else fr._splits(bucket)
    return fr.FrontConfig(bucket, fr.NUM_EXPERTS, HID, fr.TOP_K, num_local, scale, False, splits, sh_n,
                          FRONT_THREADS, True, _sh_whole(front) and bucket <= fr.TILE)  # fmt: skip


def front_items(front, nb):
    """(items a K split, O workgroups a K split, levels: items an O workgroup runs at most) of the MoE front. The
    items of a K split (its 16 router tiles, then its shared column tiles) go to the same O workgroups, so a workgroup
    loads its input operand once for all its items."""
    cfg = _front_cfg(front, nb)
    if _sh_whole(front):
        n_items = cfg.splits * (cfg.num_experts // fr.TILE) + cfg.sh_n // fr.TILE
        if HEAD_FRONT:
            # one item a workgroup, workgroup w takes item w (the head workgroups after their heads and norms)
            assert n_items == GRID, (n_items, GRID)
            return n_items, len(o_ctas(nb)), 1
        # O workgroup r takes items r, r + n_o, ... in the front's own numbering
        n_o = len(o_ctas(nb))
        return n_items, n_o, -(-n_items // n_o)
    per_split = cfg.num_experts // fr.TILE + cfg.sh_n // fr.TILE
    cps = len(o_ctas(nb)) // cfg.splits
    return per_split, cps, -(-per_split // cps)


def front_item(front, ks, u):
    """The front's item number of item u of K split ks (router tiles first)."""
    cfg = _front_cfg(front)
    e_tiles = cfg.num_experts // fr.TILE
    return (u < e_tiles).select(
        ks * e_tiles + u,
        cfg.splits * e_tiles + ks * (cfg.sh_n // fr.TILE) + u - e_tiles,
    )


@functools.cache
def _build(
    pos64: bool,
    loc64: bool,
    ahead: bool,
    prof: str,
    nb: int,
    front=None,
    tail=False,
    moe=False,
    ar=False,
    qkv_depth=DEPTH,
    qkv_at="route_sum",
):
    """``nb`` requests (1 or 2) of 7 rows; ``prof``: "none" (no stamp code), "off" (mkprof Profiler disabled: must
    equal "none"), "on". ``front``: None, or (routed scale, shared slice width, local experts, items issued ahead):
    the launch goes on past O to the block norm (O + residual; the all-reduce stubbed) and the MoE front's items.
    ``tail``: the launch starts with the layer before's MoE out-norm (its summed shared and routed rows given: the
    all-reduce stubbed): the norm workgroups write the attention's input rows and the residual the block norm reads,
    and the QKV stage waits for their rows.
    ``moe`` (with ``tail``): the launch starts with the layer before's MoE stages (``moe_stream``'s ``experts``, with the shared
    down, and ``route_sum``), publishing the shared and routed sums into the out-norm's inputs (the all-reduce stubbed: one
    GPU), every workgroup then signals the norm workgroups.
    ``ar`` (with ``front``): the all-reduces are the in-launch stages of ``sgl_amd_mono.ergo.gfx950.ar_stages`` (TP4):
    the MoE stages publish into the MoE all-reduce's cells and the out-norm reads the summed rows; O publishes into
    the attention all-reduce's cells and the block norm reads the summed rows.
    ``qkv_depth``: the QKV weight steps a chain wave issues before its x wait (of 32; 4 VGPRs a step), the rest
    ``qkv_depth`` steps ahead of their MFMA."""
    ks = HID // SPLITS
    steps = ks // 32
    nrt = row_tiles(nb)
    x_total = nrt * TILE * (ks // 8)
    x_pieces = x_total // THREADS
    # O's attention rows (a 16-row tile each) and its K halves' slots; QKV's x rows and weight staging
    lds_words = max(
        LDS_WORDS,
        min(nrt, O_GROUP) * TILE * AROW + 3 * nrt * 256,
        nrt * TILE * XROW + QKV_WAVES * stage_bufs(nb) * TILE * WROW,
    )
    if ar:
        assert front is not None, "the attention all-reduce's rows feed the block norm"
        from sgl_amd_mono.common.plan import kernel_sources
        from sgl_amd_mono.ergo.gfx950 import ar_stages as ars

        ar_src = kernel_sources(
            "sgl_amd_mono.ergo.gfx950.ar_stages"
        )  # the AR stages' source keys this kernel's build
    from sgl_amd_mono.common.plan import kernel_sources as _ks
    from sgl_amd_mono.ergo.gfx950 import layer as LY

    ly_src = _ks(
        "sgl_amd_mono.ergo.gfx950.layer"
    )  # the shared stages' source keys this kernel's build
    if moe:
        from sgl_amd_mono.ergo.gfx950 import moe_stream as em

        assert tail, "the MoE stages publish into the out-norm's inputs"
        if (
            nb <= 2
        ):  # the in-launch MoE stages (moe_stream); the wide layout runs the experts after the launch
            lds_words = max(lds_words, em.lds_words(nb * L_EXT))
    assert lds_words * 4 * 2 > LDS_BYTES_PER_CU, (
        "one workgroup a CU: the grid's residency rests on it"
    )
    cus = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count
    assert cus == GRID, (
        f"the grid is one workgroup a CU: {GRID} CUs expected, the device has {cus}"
    )
    heads = head_ctas(nb)
    check_plan(nb, front is not None)
    n_o = GRID - len(heads)  # the O workgroups
    n_or = o_rounds(nb)
    sbufs = stage_bufs(nb)
    fcfg = None if front is None else _front_cfg(front, nb)
    assert nb <= 2 or front is None or _lowb_front(front), (
        "the wide layout runs lowb's front"
    )
    per_split, cps, levels = (0, 1, 0) if front is None else front_items(front, nb)
    f_ahead = 0 if front is None else min(front[3], levels)
    lowb_front = front is not None and _lowb_front(front)
    if lowb_front:
        f_ahead = 0
    if fcfg is not None:
        # the routing front's items (and the wide layout's routing and sort), and the launch's own front unit: every K part's partials of
        # a row tile, then each split's sum
        lds_words = max(
            lds_words,
            fr.front_lds_words(fcfg),
            fr.front_lds_words(fcfg._replace(splits=1)),
            fcfg.splits * fcfg.k_parts * 64 * 4 + (fcfg.splits + 1) * 64 * 4,
        )
        assert lds_words * 4 <= LDS_BYTES_PER_CU
    fsuf = "" if front is None else f"_f{fcfg.sh_n}_{f_ahead}"
    assert not tail or front is not None, "the out-norm's residual feeds the block norm"
    name = (
        f"ergo_lowb_swa_seg_p{int(pos64)}{int(loc64)}_a{int(ahead)}_b{nb}{fsuf}{'_t' if tail else ''}"
        f"{'_m' if moe else ''}{'l' if moe == 'logits' else ''}{'_ar' if ar else ''}_q{qkv_depth}{'' if qkv_at == 'route_sum' else '_' + qkv_at}_{prof}"
    )
    if prof != "none":
        import mkprof_flydsl as mk  # noqa: F401  (toolkit measure/profiler on sys.path)

    @fx.struct
    class Lds:
        buf: fx.Array[fx.Int32, lds_words, 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        x: fx.Int64,
        wqkv: fx.Int64,
        part: fx.Int64,
        guard: fx.Int64,
        box: fx.Int64,
        q_out: fx.Int64,
        k_out: fx.Int64,
        v_out: fx.Int64,
        k_cache: fx.Int64,
        v_cache: fx.Int64,
        qn_w: fx.Int64,
        kn_w: fx.Int64,
        cos_sin: fx.Int64,
        positions: fx.Int64,
        cache_loc: fx.Int64,
        kv_indices: fx.Int64,
        kv_indptr: fx.Int64,
        xw: fx.Int64,
        att: fx.Int64,
        wo: fx.Int64,
        o_out: fx.Int64,
        prof_buf: fx.Int64,
        aux: fx.Int64,
        residual: fx.Int64,
        bn_w: fx.Int64,
        bc_w: fx.Int64,
        rc_w: fx.Int64,
        nn_w: fx.Int64,
        res_out: fx.Int64,
        x_next: fx.Int64,
        gate: fx.Int64,
        gbias: fx.Int64,
        f_part: fx.Int64,
        f_counter: fx.Int64,
        ids_out: fx.Int64,
        w_out: fx.Int64,
        sids: fx.Int64,
        eids: fx.Int64,
        npost: fx.Int64,
        sh_w: fx.Int64,
        sh_part: fx.Int64,
        sh_counter: fx.Int64,
        sh_out: fx.Int64,
        t_sh: fx.Int64,
        t_rt: fx.Int64,
        t_res: fx.Int64,
        t_sn: fx.Int64,
        t_bn: fx.Int64,
        t_bc: fx.Int64,
        t_rc: fx.Int64,
        t_nn: fx.Int64,
        m_x: fx.Int64,
        m_w1: fx.Int64,
        m_w1s: fx.Int64,
        m_w2: fx.Int64,
        m_w2s: fx.Int64,
        m_ns: fx.Int64,
        m_shw: fx.Int64,
        m_shin: fx.Int64,
        m_ids: fx.Int64,
        m_wts: fx.Int64,
        m_sids: fx.Int64,
        m_eids: fx.Int64,
        m_npost: fx.Int64,
        m_scratch: fx.Int64,
        m_lg: fx.Int64,
        m_gb: fx.Int64,
        m_eps: fx.Float32,
        ar_peers: fx.Int64,
        ar_epoch: fx.Int64,
        ar_slot: fx.Int32,
        ar_rank: fx.Int32,
        cap: fx.Int32,
        first_local: fx.Int32,
        neps: fx.Float32,
        rows: fx.Int32,
        bs: fx.Int32,
        layer: fx.Int32,
        lps: fx.Int32,
        sm_scale: fx.Float32,
        eps: fx.Float32,
    ):
        tid = _i32(fx.thread_idx.x)
        wg = _i32(fx.block_idx.x)
        lane = tid % 64
        wave = _uniform(tid // 64)
        grp = lane // 16
        r16 = lane % 16
        alloc = fx.SharedAllocator()
        smem = alloc.allocate(Lds).peek()
        buf = smem.buf.ptr

        def lds_st(i, v):
            buf[i] = v

        pf = None
        if fx.const_expr(prof != "none"):
            pf = mk.Profiler(prof_buf, enabled=(prof == "on"), allocator=alloc)
        r_aux = _rsrc(aux, GRID * 8 * 8)

        def aux_stamp(slot, w):
            if fx.const_expr(prof == "on"):
                t = _asm_i64("s_memrealtime $0\ns_waitcnt lgkmcnt(0)")
                bo.buffer_store(
                    t, r_aux, wg * 8 + slot, mask=(wave == _i32(w)) & (lane == _i32(0))
                )

        def stamp(kind, stage, dep=63):
            if fx.const_expr(prof != "none"):
                getattr(pf, kind)(stage, dep) if kind.startswith("wait") else getattr(
                    pf, kind
                )(stage)

        arc = None
        if fx.const_expr(ar):
            _ = ar_src
            arc = ars.ArStageCtx(ar_peers, ar_epoch, ar_slot, ar_rank, nb * L_EXT)
        # the launch's tag: the host adds 1 to the step word once a step (after its last launch)
        step = _uniform(sy.sloads([(guard, 1)])[0])
        tag = step * lps + layer + 1

        def head_cta(i):
            """Workgroup of head_ctas(nb)[i] (i < 4 + 16 nb), computed in-lane."""
            q = i - 2 * NKV
            j = (i < 2 * NKV).select(i, 2 * NKV + q % NQ)
            b_ = (i < 2 * NKV).select(_i32(0), q // NQ)
            return (SPLITS - 1 - b_) * GROUPS + (8 * j + 7) // QKV_WAVES

        def publish(word, heads_only=0, first=0):
            """Every wave's stores drained, a barrier, then wave 0 signals word ``word`` of every workgroup's box
            (``heads_only`` > 0: of the first ``heads_only`` head workgroups' boxes only)."""
            rocdl.s_waitcnt(0)
            gpu.barrier()
            if wave == _i32(0):
                if fx.const_expr(first > 0):
                    # of workgroups 0 .. first - 1 only
                    r_bx = _rsrc(box, GRID * LINES * sy.BOX_LINE)
                    for h_ in range_constexpr(-(-first // 64)):
                        c = lane + 64 * h_
                        bo.buffer_store(tag, r_bx, (c * LINES + word // sy.BOX_WORDS) * (sy.BOX_LINE // 4)
                                        + word % sy.BOX_WORDS, mask=c < _i32(first), cache_modifier=sy.CM_DEV)  # fmt: skip
                elif fx.const_expr(heads_only):
                    r_bx = _rsrc(box, GRID * LINES * sy.BOX_LINE)
                    for h_ in range_constexpr(
                        -(-heads_only // 64)
                    ):  # 68 head workgroups at 4 requests
                        i_ = lane + 64 * h_
                        c = head_cta(i_)
                        bo.buffer_store(tag, r_bx, (c * LINES + word // sy.BOX_WORDS) * (sy.BOX_LINE // 4)
                                        + word % sy.BOX_WORDS, mask=i_ < _i32(heads_only), cache_modifier=sy.CM_DEV)  # fmt: skip
                else:
                    sy.signal(box, LINES, GRID, word, tag, lane)

        def await_lines(words, site, expect=None, limit=sy.G_DEADLINE):
            """Wave 0 waits for this workgroup's box ``words`` = [(line, first word, count)]."""
            sy.await_box(
                box,
                LINES,
                wg,
                words,
                tag if expect is None else expect,
                guard,
                site,
                limit,
            )

        def moe_stages():
            """Returns the QKV weights' issue handle when ``qkv_at`` places the issue inside the MoE stages
            (``"route_sum"``: before the route sum), else None.
            The layer before's MoE stages (``moe_stream``), every workgroup: their shared and routed columns go to the
            out-norm's inputs (one GPU: the all-reduce stubbed), then this workgroup's word to the norm workgroups."""
            _ = em.SOURCES  # the stages' source keys this kernel's build
            io = em.MoeTailIo(m_x, m_w1, m_w1s, m_w2, m_w2s, m_ns, m_shw, m_shin, m_ids, m_wts, m_sids, m_eids,
                              m_npost, m_scratch, m_eps)  # fmt: skip
            mcfg = em.MoeStreamConfig(
                nb * L_EXT, em.LAYER_SH_LD, True, routes_lds=moe == "logits"
            )
            r_tsh = _rsrc(t_sh, rows * HID * 4)
            r_trt = _rsrc(t_rt, rows * HID * 4)

            def pub(r_dst):
                def f(row, col, vals, valid):
                    v4 = fx.Vector.from_elements(
                        [fx.Float32(v_) for v_ in vals], fx.Float32
                    ).bitcast(fx.Int32)
                    bo.buffer_store(
                        v4,
                        r_dst,
                        row * HID + col,
                        mask=valid,
                        cache_modifier=CM_COHERENT,
                    )

                return f

            if fx.const_expr(ar):
                pub_sh = lambda row, col, vals, valid: em._ar_publish_shared(
                    arc, row, col, vals, valid
                )  # noqa: E731
                pub_rt = lambda row, col, vals, valid: em._ar_publish_routed(
                    arc, row, col, vals, valid
                )  # noqa: E731
            else:
                pub_sh, pub_rt = pub(r_tsh), pub(r_trt)
            stamp("stage_begin", S_E)
            if fx.const_expr(moe == "logits"):
                # the layer before's routes, from its router logits, by this workgroup into the stage's LDS
                rc = LY.RouteCfg(nb * L_EXT, float(front[0]), em.NUM_LOCAL)
                first = ar_rank * _i32(em.NUM_LOCAL) if ar else _i32(0)
                loaded = LY.routes_issue(
                    rc, tid, m_lg, m_gb
                )  # before the stage's x loads
                rocdl.sched_barrier(0)

                def routes():
                    stamp("stage_begin", S_ROUTE)
                    LY.routes_lds(
                        rc,
                        tid,
                        wg,
                        buf,
                        loaded,
                        first,
                        (m_ids, m_wts, m_sids, m_eids, m_npost),
                        stamp,
                        S_SEL,
                    )
                    stamp("stage_end", S_ROUTE)
            else:
                routes = em._no_wait
            em.experts_stage(
                mcfg, io, tag, guard, tid, wg, buf, routes, pub_sh, em._no_stamp
            )
            stamp("stage_end", S_E)
            gpu.barrier()
            early = None
            if fx.const_expr(qkv_at == "route_sum"):
                early = qkv_issue()
            stamp("stage_begin", S_RS)
            em.route_sum_stage(mcfg, io, tag, guard, tid, wg, buf, pub_rt, em._no_stamp)
            LY.moe_reduce(lc, wg, tid, buf)
            stamp("stage_end", S_RS)
            return early

        # the launch's context for the layer module's shared stages
        lv = LY.LV(
            nb=nb,
            ar=ar,
            moe=bool(moe),
            norm_ctas=tuple(norm_ctas(nb)),
            o_set=tuple(o_ctas(nb)),
            lines=LINES,
            junk=JUNK,
            ids=LY.Ids(
                L_O=L_O,
                L_N=L_N,
                L_XR=L_XR,
                L_M=L_M,
                W_N_O=W_N_O,
                W_M=W_M,
                W_XR=W_XR,
                W_F_N=W_F_N,
                S_O=S_O,
                S_N=S_N,
                S_T=S_T,
                S_RS=S_RS,
                S_F0=S_F0,
                S_F1=S_F1,
                S_ROUTE=S_ROUTE,
                S_SORT=S_SORT,
            ),
            rows=rows,
            tag=tag,
            guard=guard,
            box=box,
            wg=wg,
            tid=tid,
            lane=lane,
            wave=wave,
            eps=neps,
            layer=layer,
            attn_par=(layer // _i32(4)) % _i32(2),
            t_sh=t_sh,
            t_rt=t_rt,
            t_res=t_res,
            t_sn=t_sn,
            t_bn=t_bn,
            t_bc=t_bc,
            t_rc=t_rc,
            t_nn=t_nn,
            x=x,
            residual=residual,
            o_out=o_out,
            res_out=res_out,
            x_next=x_next,
            bn_w=bn_w,
            bc_w=bc_w,
            rc_w=rc_w,
            nn_w=nn_w,
            x_copies=X_COPIES if lowb_front else 1,
            x_stride=X_STRIDE,
        )
        lc = LY.LaunchCtx(
            v=lv, ar_ctx=arc, lds=buf, fcfg=fcfg, stamp=stamp, publish=publish,
            await_lines=lambda words, site, limit=None: await_lines(
                words, site, limit=sy.G_DEADLINE if limit is None else limit),
            front=types.SimpleNamespace(gate=gate, gbias=gbias, f_part=f_part, f_counter=f_counter, ids_out=ids_out,
                                        w_out=w_out, sids=sids, eids=eids, npost=npost, sh_w=sh_w, sh_part=sh_part,
                                        sh_counter=sh_counter, sh_out=sh_out, cap=cap, first_local=first_local),
        )  # fmt: skip
        _ = ly_src

        # ================= stage 1: QKV partials =================
        s = wg // GROUPS
        tg = wg % GROUPS
        ltile = (
            tg * QKV_WAVES + wave - 1
        )  # logical tile (waves 1-5): K/V heads' 32 tiles first
        wtile = (ltile < 2 * NKV * 8).select(ltile + NQ * 8, ltile - 2 * NKV * 8)
        qkv_wave = (wave >= _i32(1)) & (wave <= _i32(QKV_WAVES))  # wave 0 polls
        r_x = _rsrc(x, rows * (HID * 2))
        r_w = _rsrc(wqkv, N_QKV * HID * 2)
        r_p = _rsrc(part, SPLITS * RT * N_QKV * 4)
        w_off = (wtile * TILE + lane % 8) * (HID // 2) + s * (ks // 2) + (lane // 8) * 4

        def w_load(i):
            return fx.Vector(
                bo.buffer_load(
                    r_w, w_off + (i % 2) * 8 * (HID // 2) + (i // 2) * 32, vec_width=4, dtype=T.i32, mask=qkv_wave,
                    cache_modifier=CM_STREAM,
                )
            )  # fmt: skip

        def qkv_issue():
            """The QKV weights' first ``qkv_depth`` steps a chain wave, issued and not consumed: the handle
            ``qkv_run`` takes. Chain waves only: the poller issues nothing (masked loads would still queue ahead of
            its poll). Any earlier point of the launch may call it; the registers stay live until ``qkv_run``."""
            stamp("stage_begin", S_QKV)
            pre = [fx.full(4, 0, fx.Int32) for _ in range(qkv_depth)]
            if qkv_wave:
                pre = [w_load(i) for i in range(qkv_depth)]
            return [fx.Vector(v) for v in pre]

        def qkv_run(issued):
            """QKV after its input: x's rows of this K chunk into LDS, the chain waves' MFMAs over the issued steps
            (the rest loaded ``qkv_depth`` steps ahead), the partials stored and published to the head workgroups."""
            xv = []
            for j in range_constexpr(x_pieces):
                p = tid + j * THREADS
                row = p // (ks // 8)
                xv.append(
                    fx.Vector(
                        bo.buffer_load(r_x, row * (HID // 2) + s * (ks // 2) + (p % (ks // 8)) * 4, vec_width=4,
                                       dtype=T.i32, mask=row < rows, cache_modifier=CM_DEVICE if tail else 0)
                    )
                )  # fmt: skip
            for j in range_constexpr(x_pieces):
                p = tid + j * THREADS
                fx.ptr_store(
                    xv[j], buf + ((p // (ks // 8)) * XROW + (p % (ks // 8)) * 4)
                )
            gpu.barrier()
            if qkv_wave:
                ring = list(issued) + [None] * (steps - qkv_depth)
                stage = buf + nrt * TILE * XROW
                accs = [fx.full(4, 0.0, fx.Float32) for _ in range(nrt)]
                for i in range_constexpr(steps):
                    if fx.const_expr(i + qkv_depth < steps):
                        ring[i + qkv_depth] = w_load(i + qkv_depth)
                    # a step pair's 16 rows x 64 K through LDS into the MFMA layout (whole 128 B lines a row)
                    sb = stage + (
                        (
                            ((wave + QKV_WAVES - 1) % QKV_WAVES) * sbufs
                            + (i // 2) % sbufs
                        )
                        * (TILE * WROW)
                    )
                    if fx.const_expr(i % 2 == 0):
                        for u in range_constexpr(2):
                            fx.ptr_store(
                                ring[i + u],
                                sb + ((8 * u + lane % 8) * WROW + (lane // 8) * 4),
                            )
                        rocdl.sched_barrier(0x7F)
                    wi = fx.Vector(
                        fx.ptr_load(
                            sb + (r16 * WROW + (i % 2) * 16 + grp * 4),
                            result_type=fx.Vector.make_type(4, fx.Int32),
                        )
                    )
                    for rt in range_constexpr(nrt):
                        xi = fx.Vector(fx.ptr_load(buf + ((rt * TILE + r16) * XROW + i * 16 + grp * 4),
                                                   result_type=fx.Vector.make_type(4, fx.Int32)))  # fmt: skip
                        accs[rt] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(
                                T.f32x4,
                                [
                                    _to_raw(wi.bitcast(fx.BFloat16)),
                                    _to_raw(xi.bitcast(fx.BFloat16)),
                                    _to_raw(accs[rt]),
                                    0,
                                    0,
                                    0,
                                ],
                            )
                        )
                for rt in range_constexpr(nrt):
                    bo.buffer_store(accs[rt].bitcast(fx.Int32), r_p,
                                    (s * RT + rt * TILE + r16) * N_QKV + wtile * TILE + grp * 4,
                                    mask=rt * TILE + r16 < rows, cache_modifier=CM_COHERENT)  # fmt: skip
            publish(
                L_QKV * sy.BOX_WORDS + wg, heads_only=len(heads)
            )  # only head workgroups wait on QKV words
            stamp("stage_end", S_QKV)

        # a q head's request (q head workgroups only) and its window split on this wave: wave w folds keys
        # 64 w .. 64 w + 63 of the request's window rail (up to 512 keys; past the rail's end the split is empty)
        is_q = _i32(0)
        breq = _i32(0)
        for c, j, b_ in heads:
            hit = wg == _i32(c)
            is_q = (hit & (_i32(j) >= _i32(2 * NKV))).select(_i32(1), is_q)
            breq = hit.select(_i32(b_), breq)
        r_kvi = _rsrc(kv_indices, 1 << 31)
        r_kvp = _rsrc(kv_indptr, (MAX_BS + 1) * 4)
        kvp = [
            _i32(
                bo.buffer_load(r_kvp, _i32(b), vec_width=1, dtype=T.i32, is_scalar=True)
            )
            for b in range(nb + 1)
        ]
        w_base = kvp[0]
        w_seq = kvp[1] - kvp[0]
        for b_ in range_constexpr(1, nb):
            w_base = (breq == _i32(b_)).select(kvp[b_], w_base)
            w_seq = (breq == _i32(b_)).select(kvp[b_ + 1] - kvp[b_], w_seq)
        sp_start = _i32(BLOCK_N) * wave
        sp_end = fx.max(fx.min(sp_start + BLOCK_N, w_seq), sp_start)
        sp_last = fx.max(fx.min(sp_end - 1, w_seq - 1), _i32(0))

        def split_keys():
            """This wave's split's keys as window_tile reads them: K's 4 blocks (lane key 16 blk + r16), then V's 4
            (lane key 16 u + lane // 4), each clamped to the split's last key."""
            ks_ = [sp_start + blk * 16 + r16 for blk in range(4)] + [
                sp_start + u * 16 + lane // 4 for u in range(4)
            ]
            return [(n < sp_last).select(n, sp_last) for n in ks_]

        issued = None
        if fx.const_expr(moe and nb > 2):
            # the wide layout: layer L-1's route sum and shared down (the routed experts ran after the last launch)
            wt = LY.WideTail(m_x, m_w1, m_w1s, m_w2, m_w2s, m_ns, m_shw, m_eps)
            LY.wide_tail(
                lc,
                wg,
                tid,
                buf,
                wt,
                LY.wide_tail_issue(lv, wt, em.LAYER_SH_LD),
                stamp,
                S_RS,
                S_SD,
            )
            gpu.barrier()
        elif fx.const_expr(moe):
            issued = moe_stages()
            gpu.barrier()
        if fx.const_expr(tail):
            # before the QKV weights' issue: the norm workgroups' row loads queue behind nothing
            LY.out_norm(lc, wg, tid, buf)
        if fx.const_expr(ahead and (qkv_at == "wait" or not moe or nb > 2)):
            issued = qkv_issue()
        stamp("wait_begin", S_QKV, D_X)
        if fx.const_expr(tail):
            # x: the out-norm's rows, this launch
            LY.x_wait(
                lc,
                limit=(layer == _i32(0)).select(_i32(sy.G_ENTRY), _i32(sy.G_DEADLINE)),
            )
        else:
            # x: written by the launch before (its tag); the step's first launch waits under the entry deadline
            if wave == _i32(0):
                sy.await_words(
                    [(xw + fx.Int64(wg * sy.BOX_LINE), 1, 1)],
                    tag - 1,
                    guard,
                    W_X,
                    (layer == _i32(0)).select(_i32(sy.G_ENTRY), _i32(sy.G_DEADLINE)),
                )
        gpu.barrier()
        stamp("wait_end", S_QKV, D_X)
        if fx.const_expr(not ahead):
            issued = qkv_issue()
        qkv_run(issued)

        # ================= roles =================
        is_cons = _i32(0)
        lhead = _i32(0)
        breq = _i32(0)  # a q head's request
        for c, j, b_ in heads:
            hit = wg == _i32(c)
            is_cons = hit.select(_i32(1), is_cons)
            lhead = hit.select(_i32(j), lhead)
            breq = hit.select(_i32(b_), breq)
        below = _i32(0)
        for c, _, _ in heads:
            below = below + (wg > _i32(c)).select(_i32(1), _i32(0))
        rank = wg - below  # among the O workgroups
        o_i = (wave - 1) // 2  # this wave's O tile slot and K half
        o_half = (wave - 1) % 2

        def o_tile_of(r):
            """This wave's O tile in round r (tile slots 3 r .. 3 r + 2 of the workgroup)."""
            return rank + (o_i + 3 * r) * n_o if r else rank + o_i * n_o

        def o_wave_of(r):
            return (
                (is_cons == _i32(0))
                & (wave >= _i32(1))
                & (wave <= _i32(6))
                & (o_tile_of(r) < O_TILES)
            )

        o_tile = o_tile_of(0)
        o_wave = o_wave_of(0)
        r_wo = _rsrc(wo, HID * O_K * 2)

        def o_load(i, r=0):
            otile = o_tile if r == 0 else o_tile_of(r)
            wo_off = (
                (otile * TILE + r16) * (O_K // 2) + o_half * (O_HALF // 2) + grp * 4
            )
            return fx.Vector(bo.buffer_load(r_wo, wo_off + i * 16, vec_width=4, dtype=T.i32,
                                            mask=o_wave if r == 0 else o_wave_of(r),
                                            cache_modifier=CM_STREAM))  # fmt: skip

        ov = [None] * (O_HALF // 32)
        if fx.const_expr(ahead):
            stamp("stage_begin", S_O)
            for i in range_constexpr(O_HALF // 32):
                ov[i] = o_load(i)

        lane16 = lane % 16
        r_pos = _rsrc(positions, rows * (8 if pos64 else 4))
        r_loc = _rsrc(cache_loc, rows * (8 if loc64 else 4))
        r_kc = _rsrc(k_cache, 1 << 30)
        r_vc = _rsrc(v_cache, 1 << 30)
        inv_k = _f32(1.0)  # unit scales: the backend's unit_kv_scale
        even = lane % 2 == _i32(0)

        def partial_words(h, t):
            """The 16 fp32 partial words of row t of global head h: column lane, then lane + 64, chunk order."""
            ok = t < rows
            return [fx.Int32(bo.buffer_load(r_p, (c * RT + t) * N_QKV + h * HEAD + lane + 64 * hf, vec_width=1,
                                            dtype=T.i32, mask=ok, cache_modifier=CM_DEVICE))
                    for hf in range(2) for c in range(SPLITS)]  # fmt: skip

        def head_sum(words):
            """The chunk sums in order, rounded to bf16: (column lane, column lane + 64)."""
            out = []
            for hf in range_constexpr(2):
                tot = words[hf * SPLITS].bitcast(fx.Float32)
                for c in range_constexpr(1, SPLITS):
                    tot = tot + words[hf * SPLITS + c].bitcast(fx.Float32)
                out.append(_bf16(tot))
            return out

        def norm_weights(is_k, live=None):
            r_nw = _rsrc(is_k.select(kn_w, qn_w), HEAD * 4)
            return [
                _f32(
                    bo.buffer_load(
                        r_nw, lane + 64 * hf, vec_width=1, dtype=T.f32, mask=live
                    )
                )
                for hf in range(2)
            ]

        def rope_table(t):
            """cos, sin of this lane's pairs (column lane, lane + 64) at row t's position."""
            pos = fx.Int64(
                _i32(
                    bo.buffer_load(
                        r_pos, t * (2 if pos64 else 1), vec_width=1, is_scalar=True
                    )
                )
            )
            r_cs = _rsrc(cos_sin + pos * (HEAD * 4), HEAD * 4)
            pair = lane // 2
            return [_f32(bo.buffer_load(r_cs, pair + off, vec_width=1, dtype=T.f32, mask=t < rows))
                    for off in (0, HEAD // 2, 32, 32 + HEAD // 2)]  # fmt: skip

        def norm_rope(a, b, wts, cs):
            """L3.1's per-head RMS norm and RoPE (the Triton kernel's bf16 roundings)."""
            total = _sum_sq_dpp(a) + _sum_sq_dpp(b)
            rms = _f32(rocdl.sqrt(T.f32, _to_raw(fx.fma(total, _f32(1.0 / HEAD), eps))))
            outs = []
            for hf in range_constexpr(2):
                nv = _bf16((a if hf == 0 else b) / rms * wts[hf])
                cos = _bf16(cs[2 * hf])
                sin = _bf16(cs[2 * hf + 1])
                other = _dpp(nv, QP_XOR1)
                xe = even.select(nv, other)
                yo = even.select(other, nv)
                outs.append(
                    even.select(
                        _bf16(_bf16(xe * cos) - _bf16(yo * sin)),
                        _bf16(_bf16(yo * cos) + _bf16(xe * sin)),
                    )
                )
            return outs

        def wait_groups(groups_lo, n_groups, site):
            """Wave 0 waits for the QKV words of (K chunk, group) for groups groups_lo .. + n_groups (<= 3, within one
            line) of every chunk: a 4-word scalar load a chunk."""
            if wave == _i32(0):
                specs = []
                for c in range_constexpr(SPLITS):
                    line = L_QKV + 2 * c + groups_lo // sy.BOX_WORDS
                    at = (
                        sy.line_addr(box, LINES, wg, line)
                        + fx.Int64(groups_lo % sy.BOX_WORDS) * 4
                    )
                    specs.append((at, 4, n_groups))
                sy.await_words(specs, tag, guard, site)
            gpu.barrier()

        if is_cons != _i32(0):
            h = _i32(0)
            for j in range_constexpr(HEADS):
                h = (lhead == _i32(j)).select(_i32(_logical_head(j)), h)
            g_lo = (lhead * 8) // QKV_WAVES
            n_g = (lhead * 8 + 7) // QKV_WAVES - g_lo + 1
            kvh = h // 8  # a q head's K/V head
            if lhead < _i32(2 * NKV):
                # ---------- a K or V head: rows, cache store, bf16 out ----------
                is_k = h < _i32(NQ + NKV)
                ts = [wave + j * WAVES for j in range(-(-max(2, nb) * L_EXT // WAVES))]

                def prep():
                    wts = norm_weights(_i32(1) == _i32(1))
                    cs = [rope_table(t) for t in ts]
                    locs = [fx.Int64(_i32(bo.buffer_load(r_loc, t * (2 if loc64 else 1), vec_width=1, is_scalar=True)))
                            for t in ts]  # fmt: skip
                    return wts, cs, locs

                if fx.const_expr(ahead):
                    wts, cs, locs = prep()
                stamp("wait_begin", S_KV, S_QKV)
                wait_groups(g_lo, n_g, W_KV_QKV)
                stamp("wait_end", S_KV, S_QKV)
                if fx.const_expr(not ahead):
                    wts, cs, locs = prep()
                words = [partial_words(h, t) for t in ts]
                for j in range_constexpr(len(ts)):
                    t = ts[j]
                    ok = t < rows
                    a, b = head_sum(words[j])
                    roped = norm_rope(a, b, wts, cs[j])
                    kh = h - NQ
                    vh = h - NQ - NKV
                    for hf in range_constexpr(2):
                        val = is_k.select(roped[hf], (a if hf == 0 else b))
                        col = is_k.select(kh, vh) * HEAD + lane + 64 * hf
                        dst = is_k.select(k_out, v_out)
                        bo.buffer_store(
                            _bf16_pair(val),
                            _rsrc(dst, rows * KV_SIZE * 2),
                            (t * KV_SIZE + col) // 2,
                            mask=ok & even,
                            cache_modifier=CM_COHERENT,
                        )  # read by the q heads' workgroups
                        cache = is_k.select(k_cache, v_cache)
                        bo.buffer_store(_fp8_quad(val * inv_k), _rsrc(cache, 1 << 30), (locs[j] * KV_SIZE + col) // 4,
                                        mask=ok & (lane % 4 == _i32(0)))  # fmt: skip
                publish(L_KV * sy.BOX_WORDS + lhead)
                stamp("stage_end", S_KV)
            else:
                # ---------- a q head's request breq: q, window attention, draft keys ----------
                att_wave = (
                    wave == wave
                )  # every wave runs a split (wave 0 also waits for and loads the draft keys)
                row_wave = wave >= _i32(1)  # q rows: waves 1-7
                sp = wave  # this wave's split
                # q row of waves 1-7: breq's row wave - 1 (wave 0 waits; its row is row 15, never read; K and V rows
                # come from their heads' workgroups)
                items = [
                    (row_wave.select(breq * L_EXT + wave - 1, _i32(RT - 1)), _i32(0))
                ]

                def window_tile(b):
                    """Request b's split sp, one tile: its cache rows, then K as 4 blocks of 16 keys (lane: key r16, dims
                    32 grp .. +31) and V rows (lane: keys 16 u + lane // 4, 32 B piece lane % 4)."""
                    live = att_wave & (b < bs)
                    locs = [fx.Vector(bo.buffer_load(r_kvi, (w_base + fx.max(fx.min(n, w_seq - 1), _i32(0))) * 2, vec_width=2,
                                                     dtype=T.i32, mask=live)).bitcast(fx.Int64)[0] for n in split_keys()]  # fmt: skip
                    kb = []
                    for blk in range_constexpr(4):
                        base = locs[blk] * KV_SIZE + kvh * HEAD + grp * 32
                        kb.append([fx.Vector(bo.buffer_load(r_kc, (base + 16 * u) // 4, vec_width=4, dtype=T.i32, mask=live))
                                   for u in range(2)])  # fmt: skip
                    vb = []
                    for u in range_constexpr(4):
                        for half in range_constexpr(2):
                            vb.append(fx.Vector(bo.buffer_load(r_vc, (locs[4 + u] * KV_SIZE + kvh * HEAD + (lane % 4) * 32 + 16 * half) // 4,
                                                               vec_width=4, dtype=T.i32, mask=live)))  # fmt: skip
                    return kb, vb

                def prep():
                    wts = [norm_weights(_i32(0) == _i32(1), att_wave)]
                    cs = [rope_table(t) for t, _ in items]
                    return wts, cs

                first = None
                if fx.const_expr(ahead):
                    # every wave: wave 0's polls are scalar loads, which queue behind none of these
                    stamp("stage_begin", S_ATT)
                    aux_stamp(0, 1)
                    first = (
                        [[fx.full(4, 0, fx.Int32) for _ in range(2)] for _ in range(4)],
                        [fx.full(4, 0, fx.Int32) for _ in range(8)],
                    )
                    if att_wave:
                        first = window_tile(breq)
                    wts, cs = prep()
                stamp("wait_begin", S_ATT, S_QKV)
                wait_groups(g_lo, n_g, W_Q_QKV)
                stamp("wait_end", S_ATT, S_QKV)
                aux_stamp(2, 1)
                if fx.const_expr(not ahead):
                    wts, cs = prep()
                # every row item's partials at once, then the rows: q (out), K normed/rotated, V; into LDS as fp32
                words = []
                for t, which in items:
                    words.append(partial_words(h, t))
                for i in range_constexpr(len(items)):
                    t, which = items[i]
                    ok = t < rows
                    a, b = head_sum(words[i])
                    aux_stamp(7, 1)
                    roped = norm_rope(a, b, wts[0], cs[i])
                    t_loc = row_wave.select(
                        wave - 1, _i32(TILE - 1)
                    )  # LDS rows are the request's own (wave 0: dead)
                    for hf in range_constexpr(2):
                        lds_st(
                            t_loc * HEAD + lane + 64 * hf, roped[hf].bitcast(fx.Int32)
                        )
                        bo.buffer_store(_bf16_pair(roped[hf]), _rsrc(q_out, rows * Q_SIZE * 2),
                                        (t * Q_SIZE + h * HEAD + lane + 64 * hf) // 2, mask=ok & even)  # fmt: skip
                gpu.barrier()
                aux_stamp(3, 1)
                # ----- the prefix splits: wave sp + 1 runs split sp of each request; out and lse into LDS -----
                vbase = (
                    VBASE + sp * BLOCK_N * VROW
                )  # this wave's staged V tile, key-major (rows of VROW dwords)
                comb = COMB  # [request][split][row 7][128] fp32, then lse [request][split][row 7]
                lse_at = comb + ATT_SPLITS * L_EXT * HEAD
                qk_scale = (sm_scale * _f32(1.0)) * _f32(LOG2E)
                ninf = _f32(float("-inf"))

                def q_operand(b):
                    """q rows of request b as the scores' B operands: lane (row r16, grp) holds dims 32 grp .. + 31 as two
                    E4M3 words, q_hi (q rounded to 3 mantissa bits, 0 below 2^-6, so exact in E4M3) and q_lo =
                    16 (q - q_hi), scaled back by 2^-4 in its MFMA (as the global stage: about bf16's precision)."""
                    qrow = r16  # the request's own LDS rows
                    qok = r16 < L_EXT
                    qh, ql = [], []
                    for wd in range_constexpr(8):
                        his, los = [], []
                        for e in range_constexpr(4):
                            x_ = qok.select(
                                buf[qrow * HEAD + grp * 32 + wd * 4 + e].bitcast(
                                    fx.Float32
                                ),
                                _f32(0.0),
                            )
                            hi = _e4m3_hi(x_)
                            his.append(hi)
                            los.append((x_ - hi) * _f32(16.0))
                        for src, dst in ((his, qh), (los, ql)):
                            lo = rocdl.cvt_pk_fp8_f32(
                                T.i32,
                                _to_raw(src[0]),
                                _to_raw(src[1]),
                                _to_raw(_i32(0)),
                                False,
                            )
                            dst.append(
                                fx.Int32(
                                    rocdl.cvt_pk_fp8_f32(
                                        T.i32,
                                        _to_raw(src[2]),
                                        _to_raw(src[3]),
                                        lo,
                                        True,
                                    )
                                )
                            )
                    return fx.Vector.from_elements(
                        qh, fx.Int32
                    ), fx.Vector.from_elements(ql, fx.Int32)

                def fold(b, kb, vb, qops):
                    """The split's one 64-key tile: scores against q_hi + q_lo (E4M3 MFMAs), P = 2^(s - m + 8) as E4M3,
                    PV and the row sum as MFMAs over the same P. Returns the split's row max m (log2 units), row sum
                    and unnormalised output, both scaled by 2^(8 - m)."""
                    q_hi, q_lo = qops
                    split_start = sp_start
                    split_end = sp_end
                    for u in range_constexpr(8):
                        fx.ptr_store(
                            vb[u],
                            buf
                            + (
                                vbase
                                + ((u // 2) * 16 + lane // 4) * VROW
                                + (lane % 4) * 8
                                + (u % 2) * 4
                            ),
                        )
                    qk = []
                    for blk in range_constexpr(4):
                        kf = fx.Vector.from_elements(
                            [
                                fx.Int32(kb[blk][u][e])
                                for u in range(2)
                                for e in range(4)
                            ],
                            fx.Int32,
                        )
                        sc = fx.Vector(rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                            T.f32x4, [_to_raw(kf), _to_raw(q_hi), _to_raw(fx.full(4, 0.0, fx.Float32)), 0, 0, 0,
                                      _to_raw(_i32(0)), 0, _to_raw(_i32(0))]))  # fmt: skip
                        sc = fx.Vector(rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                            T.f32x4, [_to_raw(kf), _to_raw(q_lo), _to_raw(sc), 0, 0, 0, _to_raw(_i32(127)), 0,
                                      _to_raw(_i32(127 - 4))]))  # fmt: skip
                        for c in range_constexpr(4):
                            n = split_start + blk * 16 + grp * 4 + c
                            v = _f32(sc[c]) * qk_scale
                            v = (n < split_end).select(v, ninf)
                            # row l sees window key n iff seq + l <= n + 511 (the window over the pre-windowed list)
                            qk.append((n >= w_seq + r16 - WINDOW).select(v, ninf))
                    m = qk[0]
                    for e in range_constexpr(1, 16):
                        m = fx.max(m, qk[e])
                    m = fx.max(m, _f32(m.shuffle_xor(_i32(16), _i32(64))))
                    m = fx.max(m, _f32(m.shuffle_xor(_i32(32), _i32(64))))
                    bias = _f32(P_BIAS) - (m == ninf).select(
                        _f32(0.0), m
                    )  # a row with no key in the split: P = 0
                    p = [_f32(rocdl.exp2(T.f32, _to_raw(v + bias))) for v in qk]
                    acc = [fx.full(4, 0.0, fx.Float32) for _ in range(HEAD // 16)]
                    lsum = fx.full(4, 0.0, fx.Float32)
                    ones = fx.Vector.from_elements(
                        [_i32(FP8_ONES)] * 2, fx.Int32
                    ).bitcast(fx.Int64)[0]
                    for kk in range_constexpr(2):
                        # P as the A operand: lane (row r16, grp) takes keys 32 kk + 8 grp + j, which sit in lanes (r16,
                        # 2 (grp % 2)) and (r16, 2 (grp % 2) + 1) of block 2 kk + grp // 2: a 32-lane then a 16-lane swap
                        pv = [None] * 8
                        for c in range_constexpr(4):
                            a_, b_ = _swap(
                                p[(2 * kk) * 4 + c], p[(2 * kk + 1) * 4 + c], 32
                            )
                            a_, b_ = _swap(a_, b_, 16)
                            pv[c] = a_
                            pv[4 + c] = b_
                        # P as two E4M3 operands, P_hi (P rounded to 3 mantissa bits, 0 below 2^-6) and P_lo = P - P_hi:
                        # about bf16's precision, against the cache's E4M3 V exactly
                        his, los = [], []
                        for x_ in pv:
                            hi = _e4m3_hi(x_)
                            his.append(hi)
                            los.append(x_ - hi)
                        pas = []
                        for src in (his, los):
                            pw = []
                            for e in range_constexpr(2):
                                lo = rocdl.cvt_pk_fp8_f32(
                                    T.i32,
                                    _to_raw(src[4 * e]),
                                    _to_raw(src[4 * e + 1]),
                                    _to_raw(_i32(0)),
                                    False,
                                )
                                pw.append(
                                    fx.Int32(
                                        rocdl.cvt_pk_fp8_f32(
                                            T.i32,
                                            _to_raw(src[4 * e + 2]),
                                            _to_raw(src[4 * e + 3]),
                                            lo,
                                            True,
                                        )
                                    )
                                )
                            pas.append(
                                fx.Vector.from_elements(pw, fx.Int32).bitcast(fx.Int64)[
                                    0
                                ]
                            )
                        key = (
                            kk * 32 + grp * 8 + r16 // 2
                        )  # tr8 row r16 // 2 of this lane group: key 32 kk + 8 grp + row
                        for dblk in range_constexpr(HEAD // 16):
                            raw = _rocdl.ds_read_tr8_b64(
                                T.vec(2, T.i32),
                                fx.to_llvm_ptr(
                                    buf
                                    + (vbase + key * VROW + dblk * 4 + (r16 % 2) * 2)
                                ),
                            ).result
                            vbop = fx.Vector(raw).bitcast(fx.Int64)[0]
                            for pa in pas:
                                acc[dblk] = fx.Vector(rocdl.mfma_f32_16x16x32_fp8_fp8(
                                    T.f32x4, [_to_raw(pa), _to_raw(vbop), _to_raw(acc[dblk]), 0, 0, 0]))  # fmt: skip
                        for pa in pas:
                            lsum = fx.Vector(
                                rocdl.mfma_f32_16x16x32_fp8_fp8(
                                    T.f32x4,
                                    [
                                        _to_raw(pa),
                                        _to_raw(ones),
                                        _to_raw(lsum),
                                        0,
                                        0,
                                        0,
                                    ],
                                )
                            )
                    return m, lsum, acc

                def unit(b, tile0, nxt):
                    """Split sp of request b (its one tile) from the tile's loads, then ``nxt``; its row max, row sum
                    and unnormalised output into LDS for the combine."""
                    live_b = att_wave & (b < bs)
                    qops = q_operand(b)
                    m, lsum, acc = fold(b, tile0[0], tile0[1], qops)
                    aux_stamp(6, 1)
                    following = nxt() if nxt is not None else None
                    for dblk in range_constexpr(HEAD // 16):
                        for c in range_constexpr(4):
                            row = grp * 4 + c
                            at = comb + (sp * L_EXT + row) * HEAD + dblk * 16 + r16
                            lds_st(
                                (live_b & (row < _i32(L_EXT))).select(
                                    at, _i32(JUNK) + lane
                                ),
                                acc[dblk][c].bitcast(fx.Int32),
                            )
                    for c in range_constexpr(4):
                        row = grp * 4 + c
                        ls_ok = live_b & (row < _i32(L_EXT)) & (r16 == _i32(0))
                        lds_st(ls_ok.select(_i32(ESUM) + sp * L_EXT + row, _i32(JUNK) + lane),
                               _f32(lsum[c]).bitcast(fx.Int32))  # fmt: skip
                    m_ok = live_b & (r16 < _i32(L_EXT)) & (grp == _i32(0))
                    lds_st(
                        m_ok.select(lse_at + sp * L_EXT + r16, _i32(JUNK) + lane),
                        m.bitcast(fx.Int32),
                    )
                    return following

                if att_wave:
                    t0 = first if fx.const_expr(ahead) else window_tile(breq)
                    unit(breq, t0, None)
                    aux_stamp(4, 1)
                if wave == _i32(0):
                    # after its own split: the draft keys, K and V rows of this K/V head, published by their heads'
                    # workgroups well before the splits end (waiting first held every split behind it)
                    await_lines([(L_KV, 0, 2 * NKV)], W_Q_KV)
                    for which in range_constexpr(1, 3):
                        r_src = _rsrc(
                            k_out if which == 1 else v_out, rows * KV_SIZE * 2
                        )
                        for j in range_constexpr(TILE * HEAD // 4 // 64):
                            q4 = lane + 64 * j
                            tl = q4 // (
                                HEAD // 4
                            )  # the request's row tl (LDS row), batch row breq * 7 + tl
                            t = breq * L_EXT + tl
                            d4 = (q4 % (HEAD // 4)) * 4
                            vv = fx.Vector(bo.buffer_load(r_src, (t * KV_SIZE + kvh * HEAD + d4) // 2, vec_width=2,
                                                          dtype=T.i32, mask=(tl < _i32(L_EXT)) & (t < rows),
                                                          cache_modifier=CM_DEVICE)).bitcast(fx.BFloat16)  # fmt: skip
                            for e in range_constexpr(4):
                                lds_st(
                                    (which * TILE + tl) * HEAD + d4 + e,
                                    fx.Float32(vv[e]).bitcast(fx.Int32),
                                )
                gpu.barrier()
                aux_stamp(5, 1)
                # ----- combine: row (request breq, draft l) on wave l; lanes take dims lane and lane + 64 -----
                # every split's (m, row sum, output) scaled by 2^(m_split - M - 8) and the draft keys' fp32 P by
                # 2^(s - M), M the row's largest score (log2 units); one division
                r_att = _rsrc(att, rows * Q_SIZE * 2)
                cb = breq
                cl = wave
                if wave < _i32(L_EXT):
                    t = cb * L_EXT + cl
                    ms = [
                        buf[lse_at + sj * L_EXT + cl].bitcast(fx.Float32)
                        for sj in range(ATT_SPLITS)
                    ]
                    ls = [
                        buf[ESUM + sj * L_EXT + cl].bitcast(fx.Float32)
                        for sj in range(ATT_SPLITS)
                    ]
                    # draft scores: lane l of each 32-lane half takes dims 4 l .. 4 l + 3 of draft key 2 m + half,
                    # summed over the half by a butterfly; in log2 units as the splits'
                    l32 = lane % 32
                    qv = [
                        buf[(0 * TILE + cl) * HEAD + l32 * 4 + e].bitcast(fx.Float32)
                        for e in range(4)
                    ]
                    qkd = []
                    for m_ in range_constexpr(4):
                        jd = 2 * m_ + lane // 32
                        kv4 = [
                            buf[(1 * TILE + jd) * HEAD + l32 * 4 + e].bitcast(
                                fx.Float32
                            )
                            for e in range(4)
                        ]
                        sd = fx.fma(qv[0], kv4[0], qv[2] * kv4[2]) + fx.fma(
                            qv[1], kv4[1], qv[3] * kv4[3]
                        )
                        for off in (16, 8, 4, 2, 1):
                            sd = sd + _f32(sd.shuffle_xor(_i32(off), _i32(64)))
                        sd = sd * qk_scale
                        for hf2 in range_constexpr(2):
                            if fx.const_expr(2 * m_ + hf2 < L_EXT):
                                v = fx.Int32(
                                    rocdl.readlane(
                                        T.i32, _to_raw(sd.bitcast(fx.Int32)), 32 * hf2
                                    )
                                ).bitcast(fx.Float32)
                                qkd.append((_i32(2 * m_ + hf2) <= cl).select(v, ninf))
                    cand = qkd + ms
                    mx = cand[0]  # draft key 0 is every row's: M is finite
                    for i_ in range_constexpr(1, L_EXT + ATT_SPLITS):
                        mx = fx.max(mx, cand[i_])
                    al = [
                        _f32(rocdl.exp2(T.f32, _to_raw(v - mx - _f32(P_BIAS))))
                        for v in ms
                    ]
                    pd = [_f32(rocdl.exp2(T.f32, _to_raw(v - mx))) for v in qkd]

                    den = _tree_sum([al[sj] * ls[sj] for sj in range(ATT_SPLITS)] + pd)
                    for hf in range_constexpr(2):
                        d = lane + 64 * hf
                        num = _tree_sum([al[sj] * buf[comb + (sj * L_EXT + cl) * HEAD + d].bitcast(fx.Float32)
                                    for sj in range(ATT_SPLITS)]
                                   + [pd[jd] * buf[(2 * TILE + jd) * HEAD + d].bitcast(fx.Float32)
                                      for jd in range(L_EXT)])  # fmt: skip
                        bo.buffer_store(_bf16_pair(num / den), r_att, (t * Q_SIZE + h * HEAD + d) // 2, mask=even,
                                        cache_modifier=CM_COHERENT)  # fmt: skip
                aux_stamp(1, 1)
                publish(L_ATT * sy.BOX_WORDS + h * nb + breq)
                stamp("stage_end", S_ATT)
            if fx.const_expr(ar and heads_sum(nb)):
                # past 5 requests some head workgroups are the attention all-reduce's summing workgroups (2 a row,
                # from workgroup 0): they sum their rows here, before their block norm waits for the summed rows
                if wg < _i32(ars.ATTN_PARTS * nb * L_EXT):
                    LY.attn_reduce(lc, wg, tid, buf)
            if fx.const_expr(lowb_front):
                # the first FRONT_PRE K splits of this workgroup's front unit weights before its norm (they land
                # before the norm's release drains them), the rest after it
                h_fw = LY.front_lowb_issue(lc, sh_w, range(FRONT_PRE))
            if fx.const_expr(front is not None):
                LY.block_norm(lc, wg, tid, buf)
            if fx.const_expr(lowb_front):
                h_fw = h_fw + LY.front_lowb_issue(
                    lc, sh_w, range(FRONT_PRE, fcfg.splits)
                )
                stamp("wait_begin", S_F, S_N)
                LY.front_wait(lc, acquire=False)
                stamp("wait_end", S_F, S_N)
                stamp("stage_begin", S_F)
                LY.front_lowb_run(lc, h_fw)
                stamp("stage_end", S_F)
            if fx.const_expr(
                front is not None and fcfg.sh_whole and HEAD_FRONT and not lowb_front
            ):
                # this workgroup's front item (item wg), after its head (and norm) work
                hw = fr.front_weights(fcfg, wg, tid, gate, sh_w, rows, _i32(HID))
                stamp("wait_begin", S_F, S_N)
                LY.front_wait(lc)
                stamp("wait_end", S_F, S_N)
                stamp("stage_begin", S_F)
                e_tiles = fcfg.num_experts // fr.TILE
                h_ks = fx.Int32(fx.min(wg, _i32(fcfg.splits * e_tiles - 1)) // e_tiles)
                LY.front_item(lc, wg, hw, fr.front_x(fcfg, h_ks, tid, x_next, rows))
                stamp("stage_end", S_F)
        else:
            # ================= stage 3: O =================
            ovl = list(ov)
            fw = [None] * levels
            # the front's items of this O workgroup: K split f_ks, its items f_j, f_j + cps, ...
            f_ks = rank // cps
            f_j = rank % cps

            def f_u(i):
                return f_j + i * cps

            def f_live(i):
                if fx.const_expr(fcfg is not None and fcfg.sh_whole):
                    if fx.const_expr(HEAD_FRONT):
                        return wg == wg
                    return rank + i * cps < _i32(per_split)
                return (f_ks < _i32(fcfg.splits)) & (f_u(i) < _i32(per_split))

            def f_item(i):
                if fx.const_expr(fcfg is not None and fcfg.sh_whole):
                    if fx.const_expr(HEAD_FRONT):
                        return wg
                    return fx.Int32(fx.min(rank + i * cps, _i32(per_split - 1)))
                return front_item(
                    front,
                    fx.Int32(fx.min(f_ks, _i32(fcfg.splits - 1))),
                    fx.Int32(fx.min(f_u(i), _i32(per_split - 1))),
                )

            def warm_front():
                """This workgroup's front items' weights, read once by waves 1-7 (wave 0 polls) and discarded, so
                the items' own loads find them in L2 / MALL: a router item's 16 gate rows over its K split, a whole
                shared item's 16 shared-up rows over all K."""
                e_tiles = fcfg.num_experts // fr.TILE
                e_items = fcfg.splits * e_tiles
                kspan = HID // fcfg.splits
                r_g = _rsrc(gate, fcfg.num_experts * HID * 2)
                r_s = _rsrc(sh_w, fcfg.sh_n * HID * 2)
                me = (wave - 1) * 64 + lane
                acc = _i32(0)
                if wave >= _i32(1):
                    for i in range_constexpr(levels):
                        it = f_item(i)
                        live = f_live(i)
                        is_sh = it >= _i32(e_items)
                        # router: rows 16 (it % e_tiles) .., columns kspan (it // e_tiles) ..; shared: rows 16 (it -
                        # e_items) .., every column
                        row0 = is_sh.select(
                            (it - e_items) * fr.TILE, (it % e_tiles) * fr.TILE
                        )
                        col0 = is_sh.select(_i32(0), (it // e_tiles) * kspan)
                        per_row = is_sh.select(
                            _i32(HID // 8), _i32(kspan // 8)
                        )  # 16-byte pieces a row
                        total = per_row * fr.TILE
                        n_pass = -(-(fr.TILE * HID // 8) // (7 * 64))
                        for b0 in range_constexpr(0, n_pass, WARM_BATCH):
                            vs = []
                            for k in range_constexpr(b0, min(b0 + WARM_BATCH, n_pass)):
                                u = me + k * (7 * 64)
                                ok = live & (u < total)
                                at = (
                                    (row0 + u // per_row) * HID
                                    + col0
                                    + (u % per_row) * 8
                                ) // 2
                                vg = bo.buffer_load(
                                    r_g,
                                    at,
                                    vec_width=4,
                                    dtype=T.i32,
                                    mask=ok & (is_sh == (wg != wg)),
                                )
                                vsh = bo.buffer_load(
                                    r_s, at, vec_width=4, dtype=T.i32, mask=ok & is_sh
                                )
                                vs.append(
                                    fx.Int32(fx.Vector(vg)[0])
                                    ^ fx.Int32(fx.Vector(vsh)[0])
                                )
                            for v_ in vs:
                                acc = acc ^ v_
                    # never true (an opaque zero): the loads' results are used, so none is dropped
                    lds_st(
                        (_opaque_zero() != _i32(0)).select(
                            _i32(JUNK) + lane, _i32(JUNK) + lane
                        ),
                        acc,
                    )

            def f_split(i):
                """The K split of item i's input operand (a router item's; a whole shared item loads its own)."""
                e_items = fcfg.splits * (fcfg.num_experts // fr.TILE)
                return fx.Int32(
                    fx.min(f_item(i), _i32(e_items - 1))
                    // (fcfg.num_experts // fr.TILE)
                )

            if fx.const_expr(front is not None and f_ahead > 0):
                # the MoE front's first items' weights, issued into the attention window once the K/V heads are done
                # (the q heads have read their partials by then: the issue does not queue ahead of those reads)
                if wave == _i32(0):
                    await_lines([(L_KV, 0, 2 * NKV)], W_O_KV)
                gpu.barrier()
                for i in range_constexpr(f_ahead):
                    fw[i] = fr.front_weights(
                        fcfg, f_item(i), tid, gate, sh_w, rows, _i32(HID)
                    )
            if fx.const_expr(front is not None and fcfg.sh_whole and WARM_FRONT):
                warm_front()
            stamp("wait_begin", S_O, S_ATT)
            if wave == _i32(0):
                # every (q head, request)'s word: a line of 16 a request, at most AWAIT_LINES lines a poll (a poll's
                # words are scalar registers)
                for i0 in range_constexpr(0, nb, AWAIT_LINES):
                    await_lines(
                        [
                            (L_ATT + i, 0, sy.BOX_WORDS)
                            for i in range(i0, min(nb, i0 + AWAIT_LINES))
                        ],
                        W_O,
                    )
            gpu.barrier()
            stamp("wait_end", S_O, S_ATT)
            if fx.const_expr(not ahead):
                stamp("stage_begin", S_O)
                for i in range_constexpr(O_HALF // 32):
                    ovl[i] = o_load(i)
            # the attention rows into LDS, [16 a row tile][1028] dwords of bf16 pairs, ``O_GROUP`` row tiles at a time
            # (the weights stay in registers across the groups)
            r_att = _rsrc(att, rows * Q_SIZE * 2)
            og = min(nrt, O_GROUP)

            def slot(rt):
                return buf + (og * TILE * AROW + (o_i * nrt + rt) * 256)

            def chain(acc, half, rt):
                lr = rt % og  # the row tile's place in its group's LDS rows
                for i in range_constexpr(O_HALF // 32):
                    bi = fx.Vector(fx.ptr_load(buf + ((lr * TILE + r16) * AROW + half * (O_HALF // 2) + i * 16 + grp * 4),
                                               result_type=fx.Vector.make_type(4, fx.Int32)))  # fmt: skip
                    acc = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(
                        T.f32x4, [_to_raw(ovl[i].bitcast(fx.BFloat16)), _to_raw(bi.bitcast(fx.BFloat16)), _to_raw(acc),
                                  0, 0, 0]))  # fmt: skip
                return acc

            for orr in range_constexpr(n_or):
                otile, ow = (
                    (o_tile, o_wave) if orr == 0 else (o_tile_of(orr), o_wave_of(orr))
                )
                if fx.const_expr(orr > 0):
                    # the next round's weights once the last round's chains are done (a compiler memory barrier: the
                    # loads may not rise above it, so the two rounds' weights are never live at once)
                    llvm.InlineAsmOp(None, [], "", "~{memory}", has_side_effects=True)
                    for i in range_constexpr(O_HALF // 32):
                        ovl[i] = o_load(i, orr)
                for g0 in range_constexpr(0, nrt, og):
                    g1 = min(nrt, g0 + og)
                    # (a group's rows overwrite the previous group's only after every chain read them: the slot barrier
                    # below)
                    for j in range_constexpr((g1 - g0) * TILE * (O_K // 8) // THREADS):
                        p = tid + j * THREADS
                        lrow = p // (O_K // 8)
                        row = g0 * TILE + lrow
                        q16 = p % (O_K // 8)
                        d = fx.Vector(bo.buffer_load(r_att, row * (O_K // 2) + q16 * 4, vec_width=4, dtype=T.i32,
                                                     mask=row < rows, cache_modifier=CM_DEVICE))  # fmt: skip
                        fx.ptr_store(d, buf + (lrow * AROW + q16 * 4))
                    gpu.barrier()

                    # the tile's two K halves run at once on their two waves (each row tile in turn); the second adds the
                    # first's sum (fp32)
                    acc_h = [fx.full(4, 0.0, fx.Float32) for _ in range(g1 - g0)]
                    if ow:
                        for rt in range_constexpr(g0, g1):
                            acc_h[rt - g0] = chain(
                                fx.full(4, 0.0, fx.Float32), o_half, rt
                            )
                    if ow & (o_half == _i32(0)):
                        for rt in range_constexpr(g0, g1):
                            fx.ptr_store(
                                acc_h[rt - g0].bitcast(fx.Int32), slot(rt) + lane * 4
                            )
                    gpu.barrier()
                    if fx.const_expr(g0 == 0):
                        aux_stamp(2, 1)
                    if ow & (o_half == _i32(1)):
                        for rt in range_constexpr(g0, g1):
                            acc0 = fx.Vector(
                                fx.ptr_load(
                                    slot(rt) + lane * 4,
                                    result_type=fx.Vector.make_type(4, fx.Int32),
                                )
                            ).bitcast(fx.Float32)
                            acc1 = [
                                _f32(acc0[c]) + _f32(acc_h[rt - g0][c])
                                for c in range(4)
                            ]
                            packed = (
                                fx.Vector.from_elements(acc1, fx.Float32)
                                .to(fx.BFloat16)
                                .bitcast(fx.Int32)
                            )
                            orow = rt * TILE + r16
                            if fx.const_expr(front is not None):
                                LY.attn_publish(
                                    lc,
                                    orow,
                                    otile * TILE + grp * 4,
                                    fx.Int32(packed[0]),
                                    fx.Int32(packed[1]),
                                )
                            else:
                                bo.buffer_store(packed, _rsrc(o_out, rows * HID * 2), (orow * HID + otile * TILE + grp * 4) // 2,
                                                mask=orow < rows)  # fmt: skip
            stamp("stage_end", S_O)
            if fx.const_expr(lowb_front):
                # O's columns out first (its release drains every load in flight), then this workgroup's front unit
                # weights, in flight during the all-reduce and the norms
                LY.attn_reduce(lc, wg, tid, buf)
                o_fw = LY.front_lowb_issue(lc, sh_w)
                stamp("wait_begin", S_F, S_N)
                LY.front_wait(lc, acquire=False)
                stamp("wait_end", S_F, S_N)
                stamp("stage_begin", S_F)
                LY.front_lowb_run(lc, o_fw)
                stamp("stage_end", S_F)
            if fx.const_expr(front is not None and not lowb_front):
                # the O columns to the attention all-reduce, then the rest of the front's weights before the norms' wait
                LY.attn_reduce(lc, wg, tid, buf)
                # a level's weights issued f_ahead levels before it runs (registers)
                for i in range_constexpr(f_ahead, min(2 * f_ahead, levels)):
                    fw[i] = fr.front_weights(
                        fcfg, f_item(i), tid, gate, sh_w, rows, _i32(HID)
                    )
                stamp("wait_begin", S_F, S_N)
                LY.front_wait(lc)
                stamp("wait_end", S_F, S_N)
                stamp("stage_begin", S_F)
                # the K split's input operand, once for all the workgroup's items
                f_x = (
                    None if fcfg.sh_whole else fr.front_x(fcfg, f_ks, tid, x_next, rows)
                )
                for i in range_constexpr(levels):
                    if fx.const_expr(i + 2 * f_ahead < levels):
                        nxt = i + 2 * f_ahead
                        fw[nxt] = fr.front_weights(
                            fcfg, f_item(nxt), tid, gate, sh_w, rows, _i32(HID)
                        )
                    if f_live(i):
                        is_rt = f_item(i) < _i32(
                            fcfg.splits * (fcfg.num_experts // fr.TILE)
                        )
                        if is_rt:
                            stamp("stage_begin", S_F0)
                        else:
                            stamp("stage_begin", S_F1)

                        def sorted_mark():
                            stamp("stage_begin", S_SORT)
                            stamp("stage_end", S_SORT)

                        LY.front_item(lc, f_item(i), fw[i],
                                      fr.front_x(fcfg, f_split(i), tid, x_next, rows) if fcfg.sh_whole else f_x,
                                      on_sorted=sorted_mark if prof != "none" else None)  # fmt: skip
                        if is_rt:
                            stamp("stage_end", S_F0)
                        else:
                            stamp("stage_end", S_F1)
                    gpu.barrier()
                stamp("stage_end", S_F)
        # the next launch's input row, "published" by this one (the layer before, in a model): this workgroup's own x
        # word, after its stores
        rocdl.s_waitcnt(0)
        gpu.barrier()
        bo.buffer_store(
            tag,
            _rsrc(xw, GRID * sy.BOX_LINE),
            wg * (sy.BOX_LINE // 4),
            mask=tid == _i32(0),
            cache_modifier=sy.CM_DEV,
        )
        if fx.const_expr(prof != "none"):
            pf.finish()

    @flyc.jit
    def launch(
        x: fx.Int64, wqkv: fx.Int64, part: fx.Int64, guard: fx.Int64, box: fx.Int64, q_out: fx.Int64,
        k_out: fx.Int64, v_out: fx.Int64, k_cache: fx.Int64, v_cache: fx.Int64, qn_w: fx.Int64, kn_w: fx.Int64,
        cos_sin: fx.Int64, positions: fx.Int64, cache_loc: fx.Int64, kv_indices: fx.Int64, kv_indptr: fx.Int64,
        xw: fx.Int64, att: fx.Int64,
        wo: fx.Int64, o_out: fx.Int64, prof_buf: fx.Int64, aux: fx.Int64, residual: fx.Int64, bn_w: fx.Int64,
        bc_w: fx.Int64, rc_w: fx.Int64, nn_w: fx.Int64, res_out: fx.Int64, x_next: fx.Int64, gate: fx.Int64,
        gbias: fx.Int64, f_part: fx.Int64, f_counter: fx.Int64, ids_out: fx.Int64, w_out: fx.Int64, sids: fx.Int64,
        eids: fx.Int64, npost: fx.Int64, sh_w: fx.Int64, sh_part: fx.Int64, sh_counter: fx.Int64, sh_out: fx.Int64,
        t_sh: fx.Int64, t_rt: fx.Int64, t_res: fx.Int64, t_sn: fx.Int64, t_bn: fx.Int64, t_bc: fx.Int64, t_rc: fx.Int64,
        t_nn: fx.Int64, m_x: fx.Int64, m_w1: fx.Int64, m_w1s: fx.Int64, m_w2: fx.Int64, m_w2s: fx.Int64, m_ns: fx.Int64,
        m_shw: fx.Int64, m_shin: fx.Int64, m_ids: fx.Int64, m_wts: fx.Int64, m_sids: fx.Int64, m_eids: fx.Int64,
        m_npost: fx.Int64, m_scratch: fx.Int64, m_lg: fx.Int64, m_gb: fx.Int64, m_eps: fx.Float32, ar_peers: fx.Int64, ar_epoch: fx.Int64,
        ar_slot: fx.Int32, ar_rank: fx.Int32, cap: fx.Int32, first_local: fx.Int32, neps: fx.Float32, rows: fx.Int32, bs: fx.Int32, layer: fx.Int32, lps: fx.Int32,
        sm_scale: fx.Float32, eps: fx.Float32, stream: fx.Stream,
    ):  # fmt: skip
        kernel(
            x, wqkv, part, guard, box, q_out, k_out, v_out, k_cache, v_cache, qn_w, kn_w, cos_sin, positions,
            cache_loc, kv_indices, kv_indptr, xw, att, wo, o_out, prof_buf, aux, residual, bn_w, bc_w, rc_w, nn_w, res_out, x_next,
            gate, gbias, f_part, f_counter, ids_out, w_out, sids, eids, npost, sh_w, sh_part, sh_counter, sh_out, t_sh,
            t_rt, t_res, t_sn, t_bn, t_bc, t_rc, t_nn, m_x, m_w1, m_w1s, m_w2, m_w2s, m_ns, m_shw, m_shin, m_ids, m_wts,
            m_sids, m_eids, m_npost, m_scratch, m_lg, m_gb, m_eps, ar_peers, ar_epoch, ar_slot, ar_rank, cap, first_local, neps, rows, bs, layer, lps, sm_scale, eps,
        ).launch(grid=(GRID, 1, 1), block=(THREADS, 1, 1), stream=stream)  # fmt: skip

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


class SegState:
    """One sequence of launches' scratch, in uncached memory: the guard words (the step, the deadlines, the error
    word), the QKV partials, the attention rows and the box lines. ``launches_per_step``: launches between two step
    advances (layers of a step); a launch passes its ``layer`` (0 .. launches_per_step - 1). Tags only grow within a
    state, so states are never shared between sequences with other step counts."""

    def __init__(
        self, device, launches_per_step=1, deadline_s=2.0, entry_deadline_s=20.0
    ):
        self.lps = launches_per_step
        self.device = device
        n_guard = sy.GUARD_WORDS * 4
        n_part = SPLITS * RT * N_QKV * 4
        n_att = MAX_BS * L_EXT * Q_SIZE * 2
        n_box = GRID * LINES * sy.BOX_LINE
        n_x = (
            MAX_BS * L_EXT * HID * 2 * X_COPIES
        )  # the FFN input row, in X_COPIES copies
        n_xw = GRID * sy.BOX_LINE
        base = sy.alloc_uncached(
            n_guard + n_part + n_att + n_box + n_x + n_xw + 4 * 256
        )
        self.guard = base
        self.part = base + 256
        self.att = self.part + n_part
        self.box = self.att + n_att
        # the FFN input rows in cached memory: every front workgroup reads them all (from L2 / MALL), after an acquire
        # (the norm workgroups store them write-through)
        self._x_next_buf = torch.zeros(n_x, dtype=torch.uint8, device=device)
        self.x_next = self._x_next_buf.data_ptr()
        self.x_next_t = (
            self._x_next_buf[: n_x // X_COPIES]
            .view(torch.bfloat16)
            .view(MAX_BS * L_EXT, HID)
        )
        # each workgroup's x word (the launch before's tag), shared with the global segment's launches
        self.xw = self.box + n_box + n_x
        self.front_bufs = {}
        self.guard_t = _view(self.guard, n_guard, torch.int32, device)
        self.guard_t[sy.G_DEADLINE] = sy.deadline_units(deadline_s)
        self.guard_t[sy.G_ENTRY] = sy.deadline_units(entry_deadline_s)
        self.att_t = _view(self.att, n_att, torch.bfloat16, device).view(
            MAX_BS * L_EXT, Q_SIZE
        )

    def error_site(self):
        return int(self.guard_t[sy.G_ERROR].item())


_DEFAULT = {}


def _default_state(device):
    key = str(device)
    if key not in _DEFAULT:
        _DEFAULT[key] = SegState(device)
    return _DEFAULT[key]


def ergo_lowb_swa_segment(
    x, wqkv, wo, q_weight, k_weight, eps, *, k_cache, v_cache, cache_loc, positions, cos_sin_cache, kv_indptr,
    kv_indices, sm_scale, ahead=True, prof="none", prof_buf=None, aux=None, state=None, layer=0, front=None, tail=None,
    moe=None, ar=None, qkv_depth=DEPTH, qkv_at="route_sum",
):  # fmt: skip
    """q, k, v (bf16), the attention output [T, 2048] and the O projection [T, 8192] of 1 or 2 requests of 7 rows
    (T = 7 bs), K/V stored as E4M3 at the cache rows ``cache_loc``; ``kv_indices``: each request's 511 window keys'
    cache rows (int64): request b's are ``kv_indices[kv_indptr[b]:kv_indptr[b + 1]]`` (int32 indptr, up to 511 a
    request, read on the device, so a captured graph serves any lengths). ``state``: the launch sequence's ``SegState`` (default: one launch a step); ``layer``: this
    launch's place in its step. The attention output is a view of the state's scratch (valid until its next
    launch).

    ``front``: go on past O through the block norm and the MoE front, a dict of ``residual`` (fp32 [T, 8192]; the O
    output stands for the all-reduced branch), ``branch_norm``, ``branch_coefficient``, ``residual_coefficient``,
    ``next_norm`` (fp32 [8192]), ``eps``, ``gate`` (bf16 [256, 8192]), ``bias`` (fp32 [256]), ``shared_up`` (bf16
    [width, 8192], unit column stride), ``scale`` (routed scaling), ``num_local``, ``ahead`` (front items an O
    workgroup issues into the attention window) and ``first_local`` (this rank's first expert; default 0). Then also
    returns a dict of the new residual, the FFN input row, the routes (ids, weights, sorted ids, expert ids, padded
    count) and the shared slice's ReLU² up rows; with ``front["lowb"]`` (the launch's own front, reading ``gate`` through
    ``shared_up``'s descriptor: the gate sits after it, ``ergo_lowb_run.colocate_front_weights``) the router logits (fp32 [T, 256]) in place of the routes, which the next launch's MoE
    stages route from.

    ``tail`` (with ``front``): the launch starts with the layer before's MoE out-norm, a dict of ``shared`` and
    ``routed`` (fp32 [T, 8192], the all-reduced sums), ``residual`` (fp32 [T, 8192], the stream before it),
    ``shared_norm``, ``branch_norm``, ``branch_coefficient``, ``residual_coefficient`` and ``next_norm`` (fp32
    [8192]; ``next_norm`` is this layer's attention norm). Then ``x`` is written (the attention's input rows) and
    ``front["residual"]`` too (the stream after the out-norm, which the block norm reads).

    ``moe`` (with ``tail``): the layer before's MoE stages run first and write ``tail["shared"]`` and
    ``tail["routed"]`` (one GPU: the all-reduce stubbed), a dict of ``ergo_lowb_moe_stream``'s inputs: ``x`` (that
    layer's FFN input), ``w1``, ``w1_scale``, ``w2``, ``w2_scale``, ``norm_scale``, ``shared_down`` (bf16 [8192, 2048]
    at row pitch 8192: a view of the replicated weight), ``shared_in``, ``ids``, ``weights``, ``sorted_ids``,
    ``expert_ids``, ``num_post``, ``scratch`` (its uncached scratch's address) and ``eps``. With that layer's router
    ``logits`` (fp32 [T, 256]; the launch's own front's output) and ``bias`` (fp32 [256]) the routes come from them, every
    workgroup routing for itself, and ``ids`` .. ``num_post`` are outputs (workgroup 0's routes). At 21 / 28 rows (the
    wide layout) the routed experts ran before the launch on the graph path's expert kernel (``ergo_decode_experts``), and ``moe`` holds its outputs:
    ``routes`` (bf16 [rows * 8, 8192]), ``sumsq`` (fp32 [rows * 8, 512]), ``ids`` (local, -1 elsewhere) and
    ``weights`` ([rows, 8]), ``norm_scale``, ``shared_mid`` (the front's shared-up rows, bf16 [rows, 2048]),
    ``shared_down`` and ``eps``.

    ``ar`` (with ``front``, TP4): the all-reduces run in the launch on ``ar_stages`` (the attention's, and with
    ``moe`` the MoE's), a dict of ``peers`` and ``epoch`` (an ``ArStages``' tensors), ``slot`` (this launch's slot in
    its step), ``rank`` and ``sync`` (called once the launch is built, before it runs: a barrier of the ranks' host
    processes, so no rank's launch waits on a peer that is still building its own); ``tail["shared"]`` /
    ``tail["routed"]`` and the O output are then not written (the sums live in the stages' rows).

    ``qkv_depth``: the QKV weight steps (of 32) each chain wave issues before the x wait; 32 issues the whole slice
    there (128 VGPRs a lane), so no weight load follows the x wait. ``qkv_at``: where those steps are issued,
    ``"route_sum"`` before the MoE stages' route sum (without the MoE stages: at the x wait) or ``"wait"`` at the x
    wait."""
    rows = x.shape[0]
    bs = kv_indptr.numel() - 1
    assert (
        rows == bs * L_EXT
        and 1 <= bs <= MAX_BS
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
    )
    assert (
        wqkv.shape == (N_QKV, HID)
        and wo.shape == (HID, O_K)
        and wqkv.is_contiguous()
        and wo.is_contiguous()
    )
    assert (
        k_cache.shape[1] == KV_SIZE
        and k_cache.stride(0) == KV_SIZE
        and v_cache.stride(0) == KV_SIZE
    )
    assert kv_indices.dtype == torch.int64 and kv_indptr.dtype == torch.int32
    dev = x.device
    st = _default_state(dev) if state is None else state
    assert 0 <= layer < st.lps
    q = torch.empty((rows, Q_SIZE), dtype=torch.bfloat16, device=dev)
    k = torch.empty((rows, KV_SIZE), dtype=torch.bfloat16, device=dev)
    v = torch.empty((rows, KV_SIZE), dtype=torch.bfloat16, device=dev)
    o = torch.empty((rows, HID), dtype=torch.bfloat16, device=dev)
    fkey, fargs, fouts = None, [0] * 20 + [0, 0, 0.0], None
    targs = [0] * 8
    if tail is not None:
        assert front is not None
        for kk in ("shared", "routed", "residual"):
            assert (
                tail[kk].dtype == torch.float32
                and tail[kk].shape == (rows, HID)
                and tail[kk].is_contiguous()
            )
        for kk in (
            "shared_norm",
            "branch_norm",
            "branch_coefficient",
            "residual_coefficient",
            "next_norm",
        ):
            assert (
                tail[kk].dtype == torch.float32
                and tail[kk].shape == (HID,)
                and tail[kk].is_contiguous()
            )
        targs = [tail[kk].data_ptr() for kk in ("shared", "routed", "residual", "shared_norm", "branch_norm",
                                               "branch_coefficient", "residual_coefficient", "next_norm")]  # fmt: skip
    if front is not None:
        assert ahead, "the front's issue-ahead rides on the segment's"
        sh_w = front["shared_up"]
        sh_n = sh_w.shape[0]
        assert sh_w.shape[1] == HID and sh_w.stride(1) == 1 and sh_w.stride(0) == HID
        fkey = (
            float(front["scale"]),
            sh_n,
            int(front["num_local"]),
            int(front["ahead"]),
            bool(front.get("sh_whole", False)),
            bool(front.get("lowb", False)),
        )
        cfg = _front_cfg(fkey, bs)
        bkey = fkey[:3] + (cfg.bucket,)
        if bkey not in st.front_bufs:
            st.front_bufs[bkey] = dict(
                part=torch.empty(
                    (1, cfg.splits, fr.TILE, fr.NUM_EXPERTS),
                    dtype=torch.float32,
                    device=dev,
                ),
                counter=torch.zeros((fr.COUNTER_WORDS,), dtype=torch.int32, device=dev),
                # (the launch's own front in the wide layout: the K-split pairs' tagged half sums, ``layer.xch_bytes``)
                sh_part=torch.zeros(
                    (
                        max(
                            cfg.splits * fr.TILE * sh_n,
                            _xch_words(MAX_BS) if bs > 2 else 0,
                        ),
                    ),
                    dtype=torch.float32,
                    device=dev,
                ),
                sh_counter=torch.zeros(
                    (sh_n // fr.TILE,), dtype=torch.int32, device=dev
                ),
            )
        fb = st.front_bufs[bkey]
        cap = fr.sort_capacity(rows * fr.TOP_K, cfg.num_local)
        lowb_front = _lowb_front(fkey)
        if lowb_front:
            _check_colocated(front["gate"], sh_w)
        fouts = dict(
            residual=torch.empty((rows, HID), dtype=torch.float32, device=dev),
            ids=torch.empty((rows, fr.TOP_K), dtype=torch.int32, device=dev),
            weights=torch.empty((rows, fr.TOP_K), dtype=torch.float32, device=dev),
            sorted_ids=torch.empty((cap,), dtype=torch.int32, device=dev),
            expert_ids=torch.empty(
                (-(-cap // fr.BLOCK),), dtype=torch.int32, device=dev
            ),
            num_post=torch.empty((1,), dtype=torch.int32, device=dev),
            shared=torch.empty((rows, sh_n), dtype=torch.bfloat16, device=dev),
        )
        # the launch's own front publishes the router logits; up to 2 requests the next launch routes from them, in the wide
        # layout the launch's last unit also routes and sorts (the experts run after the launch)
        routed_here = not lowb_front or bs > 2
        if lowb_front and bs > 2:
            # the wide layout's tagged routing buffer (zeroed once: the tags only grow); the logits are its even words
            from sgl_amd_mono.ergo.gfx950 import layer as LY

            if "routes" not in fb:
                fb["routes"] = torch.zeros(
                    (LY.route_words(MAX_BS * L_EXT),), dtype=torch.float32, device=dev
                )
            fouts["logits"] = fb["routes"][: rows * fr.NUM_EXPERTS * 2].view(
                rows, fr.NUM_EXPERTS, 2
            )[..., 0]
        elif lowb_front:
            # whole row tiles: the routing front's _route_tile reads a tile's 16 rows
            fouts["logits"] = torch.empty(
                (-(-rows // fr.TILE) * fr.TILE, fr.NUM_EXPERTS),
                dtype=torch.float32,
                device=dev,
            )[:rows]
            if not routed_here:
                for kk in ("ids", "weights", "sorted_ids", "expert_ids", "num_post"):
                    del fouts[kk]
        res = front["residual"]
        assert (
            res.dtype == torch.float32
            and res.shape == (rows, HID)
            and res.is_contiguous()
        )
        for kk in (
            "branch_norm",
            "branch_coefficient",
            "residual_coefficient",
            "next_norm",
        ):
            assert (
                front[kk].dtype == torch.float32
                and front[kk].shape == (HID,)
                and front[kk].is_contiguous()
            )
        fargs = [
            res.data_ptr(), front["branch_norm"].data_ptr(), front["branch_coefficient"].data_ptr(),
            front["residual_coefficient"].data_ptr(), front["next_norm"].data_ptr(), fouts["residual"].data_ptr(),
            st.x_next, front["gate"].data_ptr(), front["bias"].data_ptr(),
            (fouts["logits"] if lowb_front else fb["part"]).data_ptr(), fb["counter"].data_ptr(),
            *[fouts[kk].data_ptr() if routed_here else 0 for kk in ("ids", "weights", "sorted_ids", "expert_ids",
                                                                     "num_post")],
            sh_w.data_ptr(), fb["sh_part"].data_ptr(),
            fb["sh_counter"].data_ptr(), fouts["shared"].data_ptr(), cap,
            int(front.get("first_local", 0)), float(front["eps"]),
        ]  # fmt: skip
    margs = [0] * 16 + [0.0]
    if moe is not None and bs > 2:
        # the wide layout's MoE tail: the experts kernel's route rows and sums of squares, the routes, the experts'
        # norm scales, the front's shared-up rows and the shared down weight (row pitch 8192: the replicated view)
        assert (
            tail is not None
            and moe["shared_down"].stride(0) == HID
            and moe["shared_down"].stride(1) == 1
        )
        margs = (
            [
                moe[kk].data_ptr()
                for kk in (
                    "routes",
                    "sumsq",
                    "ids",
                    "weights",
                    "norm_scale",
                    "shared_mid",
                    "shared_down",
                )
            ]
            + [0] * 9
            + [float(moe["eps"])]
        )
    elif moe is not None:
        assert tail is not None
        assert moe["shared_down"].stride(0) == HID and moe["shared_down"].stride(1) == 1
        margs = [
            moe[kk].data_ptr()
            for kk in (
                "x",
                "w1",
                "w1_scale",
                "w2",
                "w2_scale",
                "norm_scale",
                "shared_down",
                "shared_in",
                "ids",
                "weights",
                "sorted_ids",
                "expert_ids",
                "num_post",
            )
        ]
        lg = (
            [moe[kk].data_ptr() for kk in ("logits", "bias")]
            if moe.get("logits") is not None
            else [0, 0]
        )
        margs += [int(moe["scratch"]), *lg, float(moe["eps"])]
    aargs = [0, 0, 0, 0]
    if ar is not None:
        assert front is not None
        aargs = [
            ar["peers"].data_ptr(),
            ar["epoch"].data_ptr(),
            int(ar["slot"]),
            int(ar["rank"]),
        ]
    launch = _build(
        positions.dtype == torch.int64,
        cache_loc.dtype == torch.int64,
        ahead,
        prof,
        bs,
        fkey,
        tail is not None,
        None
        if moe is None
        else "logits"
        if moe.get("logits") is not None
        else "routes",
        ar is not None,
        qkv_depth,
        qkv_at,
    )
    args = (
        x.data_ptr(), wqkv.data_ptr(), st.part, st.guard, st.box, q.data_ptr(), k.data_ptr(), v.data_ptr(),
        k_cache.data_ptr(), v_cache.data_ptr(), q_weight.data_ptr(), k_weight.data_ptr(), cos_sin_cache.data_ptr(),
        positions.data_ptr(), cache_loc.data_ptr(), kv_indices.data_ptr(), kv_indptr.data_ptr(), st.xw, st.att,
        wo.data_ptr(), o.data_ptr(),
        0 if prof_buf is None else prof_buf.data_ptr(), 0 if aux is None else aux.data_ptr(), *fargs[:20], *targs,
        *margs, *aargs, *fargs[20:], rows, bs, layer,
        st.lps, float(sm_scale), float(eps), fx.Stream(torch.cuda.current_stream(dev).cuda_stream),
    )  # fmt: skip
    if ar is not None:
        # the kernel built (compiled, not launched) before the ranks' sync: the first call's build would
        # otherwise run after it, and a peer's waits on this launch carry deadlines
        _preload_compiled(launch, *args)
        ar["sync"]()
    _run_compiled(launch, *args)
    if layer == st.lps - 1:
        st.guard_t[sy.G_STEP : sy.G_STEP + 1].add_(
            1
        )  # the step's last launch: a captured add in a graph
    if front is not None:
        fouts["x"] = st.x_next_t[:rows]
        return q, k, v, st.att_t[:rows], o, fouts
    return q, k, v, st.att_t[:rows], o
