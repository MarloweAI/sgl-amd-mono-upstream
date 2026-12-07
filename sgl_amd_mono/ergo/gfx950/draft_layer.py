# SPDX-License-Identifier: Apache-2.0
"""One dense draft decoder layer (Qwen3-style, ``DFlashDecoderLayer`` with ``DFlashAttention`` / ``DFlashMLP``) of 1 to 4
requests of 6 rows on gfx950 at attention TP 4 (16 q heads and 2 K/V heads of 128 a rank, hidden 8192, MLP 4096 a
rank, bf16 weights and a bf16 draft KV pool), as one persistent launch (FlyDSL):

  input add + RMSNorm -> QKV -> per-head q/k RMSNorm + neox RoPE, K/V into the cache -> causal window attention over
  the cached keys and the block's own keys -> O -> post-attention add + RMSNorm -> gate/up -> SiLU * up -> down.

The layer's contract is the module's: inputs the hidden rows ``h`` and the residual ``r`` (``r`` absent on the first
layer: the residual is ``h``), outputs the MLP rows and the residual after the attention (bf16 each). On one GPU
standing in for a TP 4 rank both all-reduces pass this rank's partial through (the single-GPU tests' stub).

Attention semantics (the draft path's ``rel_verify_attention`` with a zero-extent bias, causal, window W = 8191):
row i of a request whose window rail holds P cached keys (rail index n, oldest first) sees rail keys with
P + i - n <= W, then the block's keys j <= i; scores q.k * sm_scale, softmax over all of them. The block's K/V are
stored into the cache at the write rows first (they are not read back from it here).

Numerics (not bitwise to the separate kernels; deterministic, and each step at least as accurate against fp64):
  * the input and post-attention norms are folded into the GEMMs: x * w (bf16) is the MFMA operand and the row's
    1/rms (from fp32 sums of squares of h + r, of the 8 K chunks in order) scales the reduced output;
  * the QKV operand x * w is bf16 hi + lo (about fp32's precision); h + r (and + O) stay fp32 up to the outputs;
    q/k are normed and rotated from the fp32 projection; the cache gets bf16 K/V rows;
  * attention: q as bf16 hi + lo against the cache's bf16 K, fp32 scores, base-2 softmax per split of the rail, P as
    bf16 hi + lo against bf16 V (fp32 accumulation); the block's own keys from fp32 q / K / V (fp32 scores and P);
    the splits and the block's keys merged once per row;
  * gate/up stay fp32 into SiLU * up, rounded to bf16 once.

Work, one workgroup of 8 waves a CU (256), every workgroup walking the stages in order (``STAGES``):
  1. qkv: workgroup (K chunk s, 5 column tiles, one a wave) as ``swa_segment``'s QKV, the chunk's weights issued at
     the start straight into the MFMA layout; it also forms its chunk of x = h + r (hi + lo in LDS) and its rows' sums
     of squares (every workgroup of a chunk the same ones).
  2. head: 4 K/V head workgroups (every row) and one a (q head, request), as ``swa_segment``'s: the rows' 1/rms,
     q/k norm and RoPE; K/V into the cache and scratch rows, q into scratch rows.
  3. att: workgroup (request, K/V head, split): the split's cached keys (K row-major, V transposed in LDS), one q head
     a wave; the split's row max, row sum and unnormalised output into scratch.
  4. cmb: workgroup (request, q head), one row a wave: the splits and the block's keys merged, the attention row out.
  5. o: every workgroup, 2 column tiles, a tile's 2048 K in quarters on 4 waves (weights issued before the wait: a
     combine workgroup's before its combine).
  6. gu: workgroup (K chunk s, 128 gate and the matching 128 up columns): x2 = (h + r) + O, the residual output, the
     sums of squares, and the gate/up partials of chunk s.
  7. act: workgroup c: intermediate columns 16 c .. + 15 from the 8 chunks' partials, SiLU(gate) * up.
  8. down: every workgroup, 2 column tiles over the 4096 K in eighths on the 8 waves, summed in LDS (weights issued
     before act's wait by the waves past act's rows, after act's signal by the others).

Residency, by construction (no runtime check, no fallback, no cooperative launch): the grid is the CU count (256) and
the LDS (more than half a CU's 160 KB) leaves room for one workgroup a CU; every wait is on a stage earlier in the
stage order than the waiting one (``check_plan``). Hand-offs are ``sync``'s: payload stores drained, a barrier, one
wave stores the launch's tag into the producer's word of every workgroup's box line; wave 0 of a consumer polls its
lines with scalar loads under a guarded deadline. Tags (``step * launches_per_step + layer + 1``) only grow.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, _to_raw
from flydsl._mlir.dialects import llvm
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from sglang.kernels.mono.common.plan import kernel_sources

from sgl_amd_mono.ergo.gfx950 import sync as sy
from sgl_amd_mono.ergo.gfx950.attn import _bf16, _i32, _rsrc, _uniform
from sgl_amd_mono.ergo.gfx950.swa_segment import (  # fmt: skip
    _asm_i64,
    _bf16_pair,
    _f32,
    _groups,
    _logical_head,
    _sum_sq_dpp,
    _swap,
    head_ctas,
)

SOURCES = kernel_sources(__name__)

TILE = 16
HEAD = 128
NQ, NKV = 16, 2
GQ = NQ // NKV  # q heads a K/V head
HEADS = NQ + 2 * NKV
N_QKV = HEADS * HEAD  # 2560
HID = 8192
Q_SIZE, KV_SIZE = NQ * HEAD, NKV * HEAD
INTER = 4096  # MLP columns a rank
N_GU = 2 * INTER  # gate rows, then up rows
SPLITS = 8  # K chunks of the split-K GEMMs (QKV, gate/up)
KS = HID // SPLITS  # 1024
WAVES = 8
THREADS = 64 * WAVES
QKV_WAVES = 5
GROUPS = N_QKV // TILE // QKV_WAVES  # 32
GRID = GROUPS * SPLITS  # 256
L_DRAFT = 6  # rows a request (the draft block)
MAX_BS = 4
RT = 2 * TILE  # rows of the partials (up to two 16-row tiles)
WINDOW = (
    8191  # a row sees cached keys at most this far back (rel_verify_attention's WINDOW)
)
KEYS = 8192  # rail keys the splits of a (request, K/V head) cover
O_K = Q_SIZE
DEPTH = 32  # QKV weight steps a chain wave issues ahead (the whole slice)
GU_DEPTH = 12  # gate/up weight steps (of each of the wave's two tiles) in flight
GU_PRE = 4  # of them, issued before gate/up's O wait
XROW = KS // 2 + 4  # dwords of an x row (1024 bf16) in LDS
KROW = HEAD // 2 + 4  # dwords of a staged K row
CM_STREAM = 3
CM_COHERENT = 0x11
CM_DEVICE = 0x10
LOG2E = 1.4426950408889634
LDS_BYTES_PER_CU = 160 * 1024
BF16_ONES = 0x3F803F80
AUX = 32  # stamp slots a workgroup
# box lines a workgroup: QKV words (256), K/V heads (4), q heads (16 a request), attention splits (256), combines
# (16 a request), O (256), gate/up (256), act (256)
L_QKV, L_KV, L_Q, L_ATT, L_CMB, L_O, L_GU, L_ACT = 0, 16, 17, 21, 37, 41, 57, 73
LINES = 89
# wait sites (the guard's error word)
W_KV_QKV, W_Q_QKV, W_ATT, W_CMB, W_O, W_GU, W_ACT, W_DOWN = 1, 2, 3, 4, 5, 6, 7, 8
STAGES = ("qkv", "head", "att", "cmb", "o", "gu", "act", "down")


def row_tiles(nb):
    return -(-nb * L_DRAFT // TILE)


def nspl(nb):
    """Splits a (request, K/V head)."""
    return 64 if nb <= 2 else 32


def kps(nb):
    """Rail keys a split."""
    return KEYS // nspl(nb)


def n_att(nb):
    return nb * NKV * nspl(nb)


def att_item(a, nb):
    """(request, K/V head, split) of attention workgroup a."""
    ns = nspl(nb)
    return a // (NKV * ns), (a // ns) % NKV, a % ns


def cmb_cta(b, h):
    """The (request, q head)'s combine workgroup: in K chunks 0-3, which hold no head workgroup."""
    return 2 * (b * NQ + h) + 1


def wait_edges(nb):
    """Every wait: (consumer workgroup, its stage, producer workgroup, its stage)."""
    edges = []
    heads = head_ctas(nb)
    for c, j, b in heads:
        lo, hi = _groups(j)
        edges += [
            (c, "head", s * GROUPS + g, "qkv")
            for s in range(SPLITS)
            for g in range(lo, hi + 1)
        ]
    q_of = {(b, _logical_head(j)): c for c, j, b in heads if j >= 2 * NKV}
    kv_ctas = [c for c, j, _ in heads if j < 2 * NKV]
    for a in range(n_att(nb)):
        b, g, _ = att_item(a, nb)
        edges += [(a, "att", q_of[(b, h)], "head") for h in range(g * GQ, (g + 1) * GQ)]
    for b in range(nb):
        for h in range(NQ):
            c = cmb_cta(b, h)
            g = h // GQ
            edges += [
                (c, "cmb", a, "att")
                for a in range(n_att(nb))
                if att_item(a, nb)[:2] == (b, g)
            ]
            edges += [(c, "cmb", k, "head") for k in kv_ctas] + [
                (c, "cmb", q_of[(b, h)], "head")
            ]
    cmbs = [cmb_cta(b, h) for b in range(nb) for h in range(NQ)]
    for w in range(GRID):
        edges += [(w, "o", c, "cmb") for c in cmbs]
        s = w // GROUPS
        edges += [(w, "gu", 64 * (s % 4) + j, "o") for j in range(64)]
        edges += [(w, "act", s2 * GROUPS + w // 8, "gu") for s2 in range(SPLITS)]
        edges += [(w, "down", p, "act") for p in range(GRID)]
    return edges


def check_plan(nb):
    """Every wait points to a stage earlier in the order every workgroup walks, its producer runs that stage, and the
    roles fit the grid; returns the edges."""
    assert 1 <= nb <= MAX_BS
    heads = head_ctas(nb)
    head_set = {c for c, _, _ in heads}
    assert len(head_set) == len(heads)
    cmbs = [cmb_cta(b, h) for b in range(nb) for h in range(NQ)]
    assert len(set(cmbs)) == len(cmbs) and not set(cmbs) & head_set and max(cmbs) < GRID
    assert (
        n_att(nb) <= GRID
        and nspl(nb) * kps(nb) == KEYS
        and kps(nb) % 64 == 0
        and nspl(nb) <= 64
    )
    runs = {w: {"qkv", "o", "gu", "act", "down"} for w in range(GRID)}
    for c in head_set:
        runs[c].add("head")
    for a in range(n_att(nb)):
        runs[a].add("att")
    for c in cmbs:
        runs[c].add("cmb")
    edges = wait_edges(nb)
    for c, sc, p, sp in edges:
        assert sc in runs[c] and sp in runs[p], (c, sc, p, sp)
        assert STAGES.index(sp) < STAGES.index(sc), (c, sc, p, sp)
    return edges


def _lds_words(nb):
    """LDS words: the x rows (QKV: hi and lo; gate/up) and the row sums, or the attention's K rows and
    transposed V, or O's / down's sums; at least enough that a second workgroup does not fit a CU."""
    nrt = row_tiles(nb)
    kp = kps(nb)
    x_words = 2 * nrt * TILE * XROW + 64
    att_words = kp * KROW + HEAD * (kp // 2 + 4)
    sums = max(WAVES * 256, 2 * nrt * WAVES * 256)
    words = max(x_words, att_words, sums, LDS_BYTES_PER_CU // 8 + 1024)
    assert words * 4 <= LDS_BYTES_PER_CU - 2048 and 2 * words * 4 > LDS_BYTES_PER_CU
    return words


@functools.cache
def _build(
    nb: int,
    pos64: bool,
    loc64: bool,
    idx64: bool,
    first: bool,
    stamps: bool,
    ar: bool = False,
):
    """``nb`` requests of 6 rows; int64 (or int32) positions / cache write rows / rail indices; ``first``: no residual
    input (the residual is h); ``stamps``: realtime stamps a stage into ``aux``; ``ar``: TP 4 on 4 ranks, O's and
    down's all-reduces in the launch (``ar_stages``' attention stages, one buffer each); without it the partials pass
    through (one GPU standing in for a rank)."""
    nrt = row_tiles(nb)
    NS = nspl(nb)
    KP = kps(nb)
    NA = n_att(nb)
    VTROW = KP // 2 + 4  # dwords of a transposed V row (2 keys a dword)
    steps = KS // 32
    x_pieces = nrt * TILE * (KS // 8) // THREADS
    lds_words = _lds_words(nb)
    heads = head_ctas(nb)
    check_plan(nb)
    cus = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count
    assert cus == GRID, (
        f"the grid is one workgroup a CU: {GRID} CUs expected, the device has {cus}"
    )
    XLO = nrt * TILE * XROW  # QKV's x rows' low parts, after the high parts
    SSQ = 2 * XLO  # the row sums' wave partials
    ATT_V = KP * KROW
    name = (
        f"ergo_draft_layer_b{nb}_p{int(pos64)}{int(loc64)}{int(idx64)}{'_first' if first else ''}"
        f"{'_st' if stamps else ''}{'_ar' if ar else ''}"
    )
    if ar:
        from sglang.kernels.mono.common.ops import CM_SYS, ballot

        from sgl_amd_mono.ergo.gfx950 import ar_stages as ars

        ar_src = kernel_sources(
            "sgl_amd_mono.ergo.gfx950.ar_stages"
        )  # the AR stages' source keys this build
        assert nb * L_DRAFT <= ars.MAX_ROWS

    @fx.struct
    class Lds:
        buf: fx.Array[fx.Int32, lds_words, 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        h_in: fx.Int64,
        r_in: fx.Int64,
        w_in: fx.Int64,
        wqkv: fx.Int64,
        qn_w: fx.Int64,
        kn_w: fx.Int64,
        cos_sin: fx.Int64,
        positions: fx.Int64,
        k_cache: fx.Int64,
        v_cache: fx.Int64,
        cache_loc: fx.Int64,
        kv_indptr: fx.Int64,
        kv_indices: fx.Int64,
        wo: fx.Int64,
        w_post: fx.Int64,
        w_gu: fx.Int64,
        w_down: fx.Int64,
        h_out: fx.Int64,
        res_out: fx.Int64,
        part: fx.Int64,
        ssq: fx.Int64,
        q_s: fx.Int64,
        k_s: fx.Int64,
        v_s: fx.Int64,
        a_part: fx.Int64,
        a_ml: fx.Int64,
        att: fx.Int64,
        o_s: fx.Int64,
        ssq2: fx.Int64,
        gu_part: fx.Int64,
        act: fx.Int64,
        box: fx.Int64,
        guard: fx.Int64,
        aux: fx.Int64,
        ar_o: fx.Int64,
        ar_d: fx.Int64,
        ar_epoch: fx.Int64,
        ar_rank: fx.Int32,
        rows: fx.Int32,
        layer: fx.Int32,
        lps: fx.Int32,
        sm_scale: fx.Float32,
        eps: fx.Float32,
    ):
        _ = SOURCES
        tid = _i32(fx.thread_idx.x)
        wg = _i32(fx.block_idx.x)
        lane = tid % 64
        wave = _uniform(tid // 64)
        grp = lane // 16
        r16 = lane % 16
        even = lane % 2 == _i32(0)
        alloc = fx.SharedAllocator()
        smem = alloc.allocate(Lds).peek()
        buf = smem.buf.ptr

        def lds_st(i, v):
            buf[i] = v

        ninf = _f32(float("-inf"))
        qk_scale = sm_scale * _f32(LOG2E)
        r_aux = _rsrc(aux, GRID * AUX * 8)

        def stamp(slot):
            if fx.const_expr(stamps):
                t = _asm_i64("s_memrealtime $0\ns_waitcnt lgkmcnt(0)")
                bo.buffer_store(t, r_aux, wg * AUX + slot, mask=tid == _i32(0))

        stamp(0)
        arc_o = arc_d = None
        if fx.const_expr(ar):
            _ = ar_src
            arc_o = ars.ArStageCtx(ar_o, ar_epoch, layer, ar_rank, nb * L_DRAFT)
            arc_d = ars.ArStageCtx(ar_d, ar_epoch, layer, ar_rank, nb * L_DRAFT)
        step = _uniform(sy.sloads([(guard, 1)])[0])
        tag = step * lps + layer + 1

        def publish(word):
            """Every wave's stores drained, a barrier, then wave 0 signals word ``word`` of every workgroup's box."""
            rocdl.s_waitcnt(0)
            gpu.barrier()
            if wave == _i32(0):
                sy.signal(box, LINES, GRID, word, tag, lane)

        def bar_lds():
            """A workgroup barrier that waits for LDS only (gpu.barrier also waits for every wave's vector memory
            ops, so weights a wave issued ahead would hold the others)."""
            llvm.InlineAsmOp(
                None,
                [],
                "s_waitcnt lgkmcnt(0)\n s_barrier",
                "~{memory}",
                has_side_effects=True,
            )

        def line_at(line):
            return sy.line_addr(box, LINES, wg, line)

        def wait_specs(specs, site, lds_only=False):
            """Wave 0 waits (guarded) for ``specs`` = [(address, n, count)] of this workgroup's box; then a barrier
            (``lds_only``: one that does not wait for the waves' loads in flight)."""
            if wave == _i32(0):
                sy.await_words(specs, tag, guard, site)
            if fx.const_expr(lds_only):
                bar_lds()
            if fx.const_expr(not lds_only):
                gpu.barrier()

        def wave_sum(v):
            """The sum over the wave's 64 lanes (a butterfly: every lane the same bits)."""
            for off in (32, 16, 8, 4, 2, 1):
                v = v + _f32(v.shuffle_xor(_i32(off), _i32(64)))
            return v

        def wave_max(v):
            for off in (32, 16, 8, 4, 2, 1):
                v = fx.max(v, _f32(v.shuffle_xor(_i32(off), _i32(64))))
            return v

        def bf16x8(vec4):
            """A 16 B load's 8 bf16 values as fp32."""
            bv = fx.Vector(vec4).bitcast(fx.BFloat16)
            return [_f32(bv[e]) for e in range(8)]

        def bf16x2(word):
            """A dword's two bf16 values as fp32."""
            bv = fx.Vector.from_elements([fx.Int32(word)], fx.Int32).bitcast(
                fx.BFloat16
            )
            return _f32(bv[0]), _f32(bv[1])

        def sq8(u):
            return ((u[0] * u[0] + u[1] * u[1]) + (u[2] * u[2] + u[3] * u[3])) + (
                (u[4] * u[4] + u[5] * u[5]) + (u[6] * u[6] + u[7] * u[7])
            )

        def x_load(s_, w_norm):
            """The loads of this workgroup's K chunk ``s_`` of h (and r) and of the norm weights (issued, not used)."""
            col8 = tid % (KS // 8)
            r_h = _rsrc(h_in, rows * HID * 2)
            r_r = _rsrc(r_in, rows * HID * 2)
            wv = fx.Vector(
                bo.buffer_load(
                    _rsrc(w_norm, HID * 2),
                    (s_ * KS + col8 * 8) // 2,
                    vec_width=4,
                    dtype=T.i32,
                )
            )
            hs, rs = [], []
            for j in range_constexpr(x_pieces):
                row = tid // (KS // 8) + (THREADS // (KS // 8)) * j
                at = (row * HID + s_ * KS + col8 * 8) // 2
                hs.append(
                    fx.Vector(
                        bo.buffer_load(
                            r_h, at, vec_width=4, dtype=T.i32, mask=row < rows
                        )
                    )
                )
                if fx.const_expr(not first):
                    rs.append(
                        fx.Vector(
                            bo.buffer_load(
                                r_r, at, vec_width=4, dtype=T.i32, mask=row < rows
                            )
                        )
                    )
            return wv, hs, rs

        def x_chunk(s_, loaded, extra, res_dst, res_live, sums_dst, lo=False):
            """This workgroup's K chunk ``s_`` of the rows' x = h + r (+ ``extra[j]``, piece j's 8 values) from
            ``x_load``'s loads into LDS as bf16(x * w_norm) (x row r at r * XROW; with ``lo`` also the rest, x * w_norm
            - its bf16, as bf16 at XLO + r * XROW), bf16(x) into ``res_dst`` (or None; where ``res_live``), and every
            row's sum of squares of x over the chunk (fp32, fixed order) into ``sums_dst`` + 4 (32 wg + row)."""
            col8 = tid % (KS // 8)
            wv = bf16x8(loaded[0])
            parts = []
            for j in range_constexpr(x_pieces):
                row = tid // (KS // 8) + (THREADS // (KS // 8)) * j
                ok = row < rows
                at = (row * HID + s_ * KS + col8 * 8) // 2
                u = bf16x8(loaded[1][j])
                if fx.const_expr(not first):
                    rv = bf16x8(loaded[2][j])
                    u = [u[e] + rv[e] for e in range(8)]
                if fx.const_expr(extra is not None):
                    xv = bf16x8(extra[j])
                    u = [u[e] + xv[e] for e in range(8)]
                parts.append(sq8(u))
                xs = [u[e] * wv[e] for e in range(8)]
                xw = fx.Vector.from_elements(xs, fx.Float32).to(fx.BFloat16)
                fx.ptr_store(xw.bitcast(fx.Int32), buf + (row * XROW + col8 * 4))
                if fx.const_expr(lo):
                    xl = fx.Vector.from_elements(
                        [xs[e] - _bf16(xs[e]) for e in range(8)], fx.Float32
                    ).to(fx.BFloat16)
                    fx.ptr_store(
                        xl.bitcast(fx.Int32), buf + (XLO + row * XROW + col8 * 4)
                    )
                if fx.const_expr(res_dst is not None):
                    xr = (
                        fx.Vector.from_elements(u, fx.Float32)
                        .to(fx.BFloat16)
                        .bitcast(fx.Int32)
                    )
                    bo.buffer_store(
                        xr, _rsrc(res_dst, rows * HID * 2), at, mask=ok & res_live
                    )
            # a row's 128 pieces sit on waves 2 (row % 4) and + 1: a wave sum each, the two added
            for j in range_constexpr(x_pieces):
                tot = wave_sum(parts[j])
                if lane == _i32(0):
                    lds_st(SSQ + wave * 8 + j, tot.bitcast(fx.Int32))
            bar_lds()
            if tid < _i32(nrt * TILE):
                rr = tid % 4
                jj = tid // 4
                tot = buf[SSQ + (2 * rr) * 8 + jj].bitcast(fx.Float32) + buf[
                    SSQ + (2 * rr + 1) * 8 + jj
                ].bitcast(fx.Float32)
                bo.buffer_store(
                    tot.bitcast(fx.Int32), _rsrc(sums_dst, GRID * RT * 4), wg * RT + tid
                )
            bar_lds()

        # ================= stage 1: QKV partials (and the input norm's sums) =================
        s = wg // GROUPS
        tg = wg % GROUPS
        ltile = (
            tg * QKV_WAVES + wave - 1
        )  # logical tile (waves 1-5): K/V heads' 32 tiles first
        wtile = (ltile < 2 * NKV * 8).select(ltile + NQ * 8, ltile - 2 * NKV * 8)
        qkv_wave = (wave >= _i32(1)) & (wave <= _i32(QKV_WAVES))
        r_w = _rsrc(wqkv, N_QKV * HID * 2)
        r_p = _rsrc(part, SPLITS * RT * N_QKV * 4)
        w_off = (wtile * TILE + r16) * (HID // 2) + s * (KS // 2) + grp * 4

        def w_load(i):
            """Step i's A operand straight from memory: tile row r16, K 32 i + 8 grp .. + 7 of the chunk."""
            return fx.Vector(bo.buffer_load(r_w, w_off + i * 16, vec_width=4, dtype=T.i32, mask=qkv_wave,
                                            cache_modifier=CM_STREAM))  # fmt: skip

        xl_in = x_load(s, w_in)  # before the weights: they would queue behind them
        issued = [fx.full(4, 0, fx.Int32) for _ in range(DEPTH)]
        if qkv_wave:
            issued = [w_load(i) for i in range(DEPTH)]
        x_chunk(s, xl_in, None, None, None, ssq, lo=True)
        if qkv_wave:
            ring = [fx.Vector(v) for v in issued] + [None] * (steps - DEPTH)
            accs = [fx.full(4, 0.0, fx.Float32) for _ in range(nrt)]
            for i in range_constexpr(steps):
                if fx.const_expr(i + DEPTH < steps):
                    ring[i + DEPTH] = w_load(i + DEPTH)
                wi = ring[i].bitcast(fx.BFloat16)
                for rt in range_constexpr(nrt):
                    for xb in range_constexpr(
                        2
                    ):  # x's bf16 high part, then its low part
                        xi = fx.Vector(fx.ptr_load(buf + (xb * XLO + (rt * TILE + r16) * XROW + i * 16 + grp * 4),
                                                   result_type=fx.Vector.make_type(4, fx.Int32)))  # fmt: skip
                        accs[rt] = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(
                            T.f32x4, [_to_raw(wi), _to_raw(xi.bitcast(fx.BFloat16)), _to_raw(accs[rt]), 0, 0, 0]))  # fmt: skip
            for rt in range_constexpr(nrt):
                bo.buffer_store(accs[rt].bitcast(fx.Int32), r_p,
                                (s * RT + rt * TILE + r16) * N_QKV + wtile * TILE + grp * 4,
                                mask=rt * TILE + r16 < rows, cache_modifier=CM_COHERENT)  # fmt: skip
        publish(L_QKV * sy.BOX_WORDS + wg)
        stamp(1)

        # ================= stage 2: heads =================
        is_head = _i32(0)
        lhead = _i32(0)
        hreq = _i32(0)
        for c, j, b_ in heads:
            hit = wg == _i32(c)
            is_head = hit.select(_i32(1), is_head)
            lhead = hit.select(_i32(j), lhead)
            hreq = hit.select(_i32(b_), hreq)
        r_pos = _rsrc(positions, rows * (8 if pos64 else 4))
        r_loc = _rsrc(cache_loc, rows * (8 if loc64 else 4))

        def partial_words(h, t):
            """The 16 fp32 partial words of row t of global head h: column lane, then lane + 64, chunk order."""
            ok = t < rows
            return [fx.Int32(bo.buffer_load(r_p, (c * RT + t) * N_QKV + h * HEAD + lane + 64 * hf, vec_width=1,
                                            dtype=T.i32, mask=ok, cache_modifier=CM_DEVICE))
                    for hf in range(2) for c in range(SPLITS)]  # fmt: skip

        def head_sum(words, rstd):
            """The chunk sums in order, times the row's 1 / rms (fp32): (column lane, column lane + 64)."""
            out = []
            for hf in range_constexpr(2):
                tot = words[hf * SPLITS].bitcast(fx.Float32)
                for c in range_constexpr(1, SPLITS):
                    tot = tot + words[hf * SPLITS + c].bitcast(fx.Float32)
                out.append(tot * rstd)
            return out

        def rope_pre(nw, t):
            """What norm_rope needs besides the projection (loaded before the QKV wait): the norm weights of columns
            lane and lane + 64, and cos / sin at row t's position."""
            r_nw = _rsrc(nw, HEAD * 2)
            w0a, w0b = bf16x2(bo.buffer_load(r_nw, lane // 2, vec_width=1, dtype=T.i32))
            w1a, w1b = bf16x2(
                bo.buffer_load(r_nw, HEAD // 4 + lane // 2, vec_width=1, dtype=T.i32)
            )
            pos = fx.Int64(
                _i32(
                    bo.buffer_load(
                        r_pos, t * (2 if pos64 else 1), vec_width=1, is_scalar=True
                    )
                )
            )
            r_cs = _rsrc(cos_sin + pos * (HEAD * 4), HEAD * 4)
            cos = _f32(bo.buffer_load(r_cs, lane, vec_width=1, dtype=T.f32))
            sin = _f32(bo.buffer_load(r_cs, HEAD // 2 + lane, vec_width=1, dtype=T.f32))
            return even.select(w0a, w0b), even.select(w1a, w1b), cos, sin

        def norm_rope(a, b, pre):
            """Per-head RMSNorm and neox RoPE (``rope_pre``'s inputs), fp32: (column lane, lane + 64)."""
            wa, wb, cos, sin = pre
            total = _sum_sq_dpp(a) + _sum_sq_dpp(b)
            inv = _f32(1.0) / _f32(
                rocdl.sqrt(T.f32, _to_raw(fx.fma(total, _f32(1.0 / HEAD), eps)))
            )
            n1 = a * inv * wa
            n2 = b * inv * wb
            return n1 * cos - n2 * sin, n2 * cos + n1 * sin

        def row_sums(sums, producer, row):
            """Row ``row``'s 8 chunk sums of squares (chunk c's in producer ``producer(c)``'s slot), loaded."""
            r_s = _rsrc(sums, GRID * RT * 4)
            return [_f32(bo.buffer_load(r_s, producer(c) * RT + row, vec_width=1, dtype=T.f32, cache_modifier=CM_DEVICE))
                    for c in range(SPLITS)]  # fmt: skip

        def rstd_from(vals):
            tot = vals[0]
            for c in range_constexpr(1, SPLITS):
                tot = tot + vals[c]
            return _f32(1.0) / _f32(
                rocdl.sqrt(T.f32, _to_raw(fx.fma(tot, _f32(1.0 / HID), eps)))
            )

        def wait_groups(groups_lo, n_groups, site):
            """Wave 0 waits for the QKV words of (K chunk, group) for groups groups_lo .. + n_groups of every chunk."""
            specs = []
            for c in range_constexpr(SPLITS):
                line = L_QKV + 2 * c + groups_lo // sy.BOX_WORDS
                specs.append(
                    (
                        line_at(line) + fx.Int64(groups_lo % sy.BOX_WORDS) * 4,
                        4,
                        n_groups,
                    )
                )
            wait_specs(specs, site)

        if is_head != _i32(0):
            h = _i32(0)
            for j in range_constexpr(HEADS):
                h = (lhead == _i32(j)).select(_i32(_logical_head(j)), h)
            g_lo = (lhead * 8) // QKV_WAVES
            n_g = (lhead * 8 + 7) // QKV_WAVES - g_lo + 1

            def producer(c):
                return c * GROUPS + g_lo

            if lhead < _i32(2 * NKV):
                # ---------- a K or V head: every row's K (normed, rotated) or V into the cache and scratch ----------
                is_k = h < _i32(NQ + NKV)
                kvh = is_k.select(h - NQ, h - NQ - NKV)
                ts = [wave + WAVES * i for i in range(-(-nb * L_DRAFT // WAVES))]
                tts = [fx.min(t, rows - 1) for t in ts]
                pres = [rope_pre(kn_w, tt) for tt in tts]
                locs = [fx.Int64(_i32(bo.buffer_load(r_loc, tt * (2 if loc64 else 1), vec_width=1, is_scalar=True)))
                        for tt in tts]  # fmt: skip
                wait_groups(g_lo, n_g, W_KV_QKV)
                words = [partial_words(h, t) for t in ts]
                sums = [row_sums(ssq, producer, tt) for tt in tts]
                for i in range_constexpr(len(ts)):
                    t = ts[i]
                    ok = t < rows
                    a, b = head_sum(words[i], rstd_from(sums[i]))
                    ka, kb = norm_rope(a, b, pres[i])
                    va = is_k.select(ka, a)
                    vb = is_k.select(kb, b)
                    for hf in range_constexpr(2):
                        val = va if hf == 0 else vb
                        col = kvh * HEAD + lane + 64 * hf
                        r_c = _rsrc(
                            is_k.select(k_cache, v_cache)
                            + locs[i] * fx.Int64(KV_SIZE * 2),
                            KV_SIZE * 2,
                        )
                        bo.buffer_store(_bf16_pair(val), r_c, col // 2, mask=ok & even)
                        r_d = _rsrc(
                            is_k.select(k_s, v_s), MAX_BS * L_DRAFT * KV_SIZE * 4
                        )
                        bo.buffer_store(
                            val.bitcast(fx.Int32), r_d, t * KV_SIZE + col, mask=ok
                        )
                publish(L_KV * sy.BOX_WORDS + lhead)
            else:
                # ---------- a q head's request hreq: its rows' q (normed, rotated) into scratch (waves 1-6) ----------
                t = hreq * L_DRAFT + fx.max(wave - 1, _i32(0))
                pre = rope_pre(qn_w, t)
                wait_groups(g_lo, n_g, W_Q_QKV)
                if (wave >= _i32(1)) & (wave <= _i32(L_DRAFT)):
                    words = partial_words(h, t)
                    sums = row_sums(ssq, producer, t)
                    a, b = head_sum(words, rstd_from(sums))
                    qa, qb = norm_rope(a, b, pre)
                    r_q = _rsrc(q_s, MAX_BS * L_DRAFT * Q_SIZE * 4)
                    for hf in range_constexpr(2):
                        bo.buffer_store(
                            (qa if hf == 0 else qb).bitcast(fx.Int32),
                            r_q,
                            t * Q_SIZE + h * HEAD + lane + 64 * hf,
                        )
                publish(L_Q * sy.BOX_WORDS + hreq * NQ + h)
        stamp(2)

        # ================= stage 3: split attention over the cached keys =================
        r_kvp = _rsrc(kv_indptr, (MAX_BS + 1) * 4)
        kvp = [
            _i32(
                bo.buffer_load(r_kvp, _i32(b), vec_width=1, dtype=T.i32, is_scalar=True)
            )
            for b in range(nb + 1)
        ]
        is_att = wg < _i32(NA)
        b_a = fx.min(wg // (NKV * NS), _i32(nb - 1))
        g_a = (wg // NS) % NKV
        sp_a = wg % NS
        base = kvp[0]
        prefix = kvp[1] - kvp[0]
        for b_ in range_constexpr(1, nb):
            base = (b_a == _i32(b_)).select(kvp[b_], base)
            prefix = (b_a == _i32(b_)).select(kvp[b_ + 1] - kvp[b_], prefix)
        lo = fx.max(prefix - WINDOW, _i32(0))
        s0 = lo + sp_a * KP
        if is_att:
            r_kvi = _rsrc(kv_indices, 1 << 31)
            r_kc = _rsrc(k_cache, 1 << 31)
            r_vc = _rsrc(v_cache, 1 << 31)

            def key_row(n):
                """The cache row of rail key n (0 past the rail), and whether it is in the rail."""
                ok = n < prefix
                if fx.const_expr(idx64):
                    v = fx.Vector(
                        bo.buffer_load(
                            r_kvi, (base + n) * 2, vec_width=2, dtype=T.i32, mask=ok
                        )
                    )
                    return v.bitcast(fx.Int64)[0], ok
                return fx.Int64(
                    _i32(
                        bo.buffer_load(
                            r_kvi, base + n, vec_width=1, dtype=T.i32, mask=ok
                        )
                    )
                ), ok

            # K: piece (key p // 16, 8 dims p % 16); V: piece (key pair p % (KP / 2), 8 dims p // (KP / 2))
            kl, vl = [], []
            for i in range_constexpr(KP // 32):
                p = tid + THREADS * i
                kr, ok = key_row(s0 + p // 16)
                kl.append(fx.Vector(bo.buffer_load(r_kc, fx.Int32((kr * KV_SIZE) // 2) + g_a * (HEAD // 2) + (p % 16) * 4,
                                                   vec_width=4, dtype=T.i32, mask=ok)))  # fmt: skip
            for i in range_constexpr(KP // 64):
                p = tid + THREADS * i
                m = p % (KP // 2)
                e = p // (KP // 2)
                for u in range_constexpr(2):
                    vr, ok = key_row(s0 + 2 * m + u)
                    vl.append(fx.Vector(bo.buffer_load(r_vc, fx.Int32((vr * KV_SIZE) // 2) + g_a * (HEAD // 2) + e * 4,
                                                       vec_width=4, dtype=T.i32, mask=ok)))  # fmt: skip
            for i in range_constexpr(KP // 32):
                p = tid + THREADS * i
                fx.ptr_store(kl[i], buf + ((p // 16) * KROW + (p % 16) * 4))
            for i in range_constexpr(KP // 64):
                p = tid + THREADS * i
                m = p % (KP // 2)
                e = p // (KP // 2)
                v0, v1 = vl[2 * i], vl[2 * i + 1]
                for d in range_constexpr(8):
                    w0 = fx.Int32(v0[d // 2])
                    w1 = fx.Int32(v1[d // 2])
                    if fx.const_expr(d % 2 == 0):
                        word = (w0 & _i32(0xFFFF)) | (w1 << 16)
                    else:
                        word = ((w0 >> 16) & _i32(0xFFFF)) | (w1 & _i32(-0x10000))
                    lds_st(ATT_V + (8 * e + d) * VTROW + m, word)
            gpu.barrier()
            stamp(3)
            # the request's q rows of this K/V head's 8 q heads
            wait_specs([(line_at(L_Q + b_a) + fx.Int64(g_a * GQ) * 4, GQ, GQ)], W_ATT)
            stamp(4)
            hq = g_a * GQ + wave  # this wave's q head
            r_q = _rsrc(q_s, MAX_BS * L_DRAFT * Q_SIZE * 4)
            qb = []  # per K step: q's bf16 high part, then its low part (fp32 q, about fp32's precision together)
            for ks_ in range_constexpr(HEAD // 32):
                qf = []
                for hv in range_constexpr(2):
                    v4 = fx.Vector(bo.buffer_load(r_q, (b_a * L_DRAFT + r16) * Q_SIZE + hq * HEAD + ks_ * 32 + grp * 8 + 4 * hv,
                                                  vec_width=4, dtype=T.i32, mask=r16 < _i32(L_DRAFT),
                                                  cache_modifier=CM_DEVICE)).bitcast(fx.Float32)  # fmt: skip
                    qf += [_f32(v4[e]) for e in range(4)]
                qhi = [_bf16(x_) for x_ in qf]
                qb.append(
                    (
                        fx.Vector.from_elements(qhi, fx.Float32).to(fx.BFloat16),
                        fx.Vector.from_elements(
                            [qf[e] - qhi[e] for e in range(8)], fx.Float32
                        ).to(fx.BFloat16),
                    )
                )
            stamp(15)
            sc = []
            for blk in range_constexpr(KP // 16):
                acc = fx.full(4, 0.0, fx.Float32)
                for ks_ in range_constexpr(HEAD // 32):
                    ka = fx.Vector(fx.ptr_load(buf + ((blk * TILE + r16) * KROW + ks_ * 16 + grp * 4),
                                               result_type=fx.Vector.make_type(4, fx.Int32))).bitcast(fx.BFloat16)  # fmt: skip
                    for qop in qb[ks_]:
                        acc = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(
                            T.f32x4, [_to_raw(ka), _to_raw(qop), _to_raw(acc), 0, 0, 0]))  # fmt: skip
                for c in range_constexpr(4):
                    n = s0 + blk * TILE + grp * 4 + c
                    vis = (n < prefix) & (n + WINDOW >= prefix + r16)
                    sc.append(vis.select(_f32(acc[c]) * qk_scale, ninf))
            mx = sc[0]
            for e in range_constexpr(1, len(sc)):
                mx = fx.max(mx, sc[e])
            mx = fx.max(mx, _f32(mx.shuffle_xor(_i32(16), _i32(64))))
            mx = fx.max(mx, _f32(mx.shuffle_xor(_i32(32), _i32(64))))
            bias = (mx == ninf).select(
                _f32(0.0), _f32(0.0) - mx
            )  # a row with no key in the split: P = 0
            pr = [_f32(rocdl.exp2(T.f32, _to_raw(v + bias))) for v in sc]
            stamp(16)
            acc_o = [fx.full(4, 0.0, fx.Float32) for _ in range(HEAD // 16)]
            lsum = fx.full(4, 0.0, fx.Float32)
            ones = fx.Vector.from_elements([_i32(BF16_ONES)] * 4, fx.Int32).bitcast(
                fx.BFloat16
            )
            for kk in range_constexpr(KP // 32):
                # P as the A operand: lane (row r16, grp) takes keys 32 kk + 8 grp + j (a 32-lane then a 16-lane swap)
                pv = [None] * 8
                for c in range_constexpr(4):
                    a_, b_ = _swap(pr[(2 * kk) * 4 + c], pr[(2 * kk + 1) * 4 + c], 32)
                    a_, b_ = _swap(a_, b_, 16)
                    pv[c] = a_
                    pv[4 + c] = b_
                his = [_bf16(x_) for x_ in pv]
                p_hi = fx.Vector.from_elements(his, fx.Float32).to(fx.BFloat16)
                p_lo = fx.Vector.from_elements(
                    [pv[e] - his[e] for e in range(8)], fx.Float32
                ).to(fx.BFloat16)
                for dblk in range_constexpr(HEAD // 16):
                    vb = fx.Vector(fx.ptr_load(buf + (ATT_V + (dblk * TILE + r16) * VTROW + kk * 16 + grp * 4),
                                               result_type=fx.Vector.make_type(4, fx.Int32))).bitcast(fx.BFloat16)  # fmt: skip
                    for pa in (p_hi, p_lo):
                        acc_o[dblk] = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(
                            T.f32x4, [_to_raw(pa), _to_raw(vb), _to_raw(acc_o[dblk]), 0, 0, 0]))  # fmt: skip
                for pa in (p_hi, p_lo):
                    lsum = fx.Vector(
                        rocdl.mfma_f32_16x16x32_bf16(
                            T.f32x4,
                            [_to_raw(pa), _to_raw(ones), _to_raw(lsum), 0, 0, 0],
                        )
                    )
            stamp(17)
            r_ap = _rsrc(a_part, MAX_BS * NQ * 64 * 8 * HEAD * 4)
            r_ml = _rsrc(a_ml, MAX_BS * NQ * 64 * 8 * 2 * 4)
            obase = ((b_a * NQ + hq) * NS + sp_a) * 8
            for dblk in range_constexpr(HEAD // 16):
                for c in range_constexpr(4):
                    row = grp * 4 + c
                    bo.buffer_store(_f32(acc_o[dblk][c]).bitcast(fx.Int32), r_ap, (obase + row) * HEAD + dblk * 16 + r16,
                                    mask=row < _i32(L_DRAFT))  # fmt: skip
            bo.buffer_store(
                mx.bitcast(fx.Int32),
                r_ml,
                (obase + r16) * 2,
                mask=(r16 < _i32(L_DRAFT)) & (grp == _i32(0)),
            )
            for c in range_constexpr(4):
                row = grp * 4 + c
                bo.buffer_store(_f32(lsum[c]).bitcast(fx.Int32), r_ml, (obase + row) * 2 + 1,
                                mask=(row < _i32(L_DRAFT)) & (r16 == _i32(0)))  # fmt: skip
            publish(L_ATT * sy.BOX_WORDS + wg)
        stamp(5)

        # O's weights (stage 5): wave (tile o_i = w // 4, K quarter o_q = w % 4), in registers before O's wait; a
        # combine workgroup issues them before its combine's wait, the others after their last stage before O
        o_i = wave // 4
        o_q = wave % 4
        o_tile = wg + GRID * o_i
        r_wo = _rsrc(wo, HID * O_K * 2)

        def o_issue():
            return [fx.Vector(bo.buffer_load(r_wo, (o_tile * TILE + r16) * (O_K // 2) + o_q * (O_K // 8) + i * 16 + grp * 4,
                                             vec_width=4, dtype=T.i32, cache_modifier=CM_STREAM))
                    for i in range(O_K // 4 // 32)]  # fmt: skip

        ov = [fx.full(4, 0, fx.Int32) for _ in range(O_K // 4 // 32)]

        # ================= stage 4: merge (request, q head), one row a wave =================
        # a combine workgroup issues O's weights before its wait (they land during its splits' last ones)
        is_cmb = _i32(0)
        cb = _i32(0)
        ch = _i32(0)
        for b_ in range(nb):
            for h_ in range(NQ):
                hit = wg == _i32(cmb_cta(b_, h_))
                is_cmb = hit.select(_i32(1), is_cmb)
                cb = hit.select(_i32(b_), cb)
                ch = hit.select(_i32(h_), ch)
        if is_cmb != _i32(0):
            ov = o_issue()
            cg = ch // GQ
            a0 = (
                cb * NKV + cg
            ) * NS  # the (request, K/V head)'s first split workgroup (a multiple of 16)
            specs = [
                (line_at(L_ATT + a0 // sy.BOX_WORDS + i), sy.BOX_WORDS, sy.BOX_WORDS)
                for i in range(NS // 16)
            ]
            specs += [
                (line_at(L_KV), 4, 2 * NKV),
                (line_at(L_Q + cb) + fx.Int64(ch) * 4, 1, 1),
            ]
            wait_specs(specs, W_CMB, lds_only=True)
            if wave < _i32(L_DRAFT):
                i_ = wave
                t = cb * L_DRAFT + i_
                r_q = _rsrc(q_s, MAX_BS * L_DRAFT * Q_SIZE * 4)
                r_k = _rsrc(k_s, MAX_BS * L_DRAFT * KV_SIZE * 4)
                r_v = _rsrc(v_s, MAX_BS * L_DRAFT * KV_SIZE * 4)

                def f32x2(rsrc, at):
                    v2 = fx.Vector(
                        bo.buffer_load(
                            rsrc, at, vec_width=2, dtype=T.i32, cache_modifier=CM_DEVICE
                        )
                    ).bitcast(fx.Float32)
                    return _f32(v2[0]), _f32(v2[1])

                r_ap = _rsrc(a_part, MAX_BS * NQ * 64 * 8 * HEAD * 4)
                r_ml = _rsrc(a_ml, MAX_BS * NQ * 64 * 8 * 2 * 4)
                # lane l: dims 2 l, 2 l + 1
                q0, q1 = f32x2(r_q, t * Q_SIZE + ch * HEAD + 2 * lane)
                sd, vd = [], []
                for jd in range_constexpr(L_DRAFT):
                    tj = cb * L_DRAFT + jd
                    k0, k1 = f32x2(r_k, tj * KV_SIZE + cg * HEAD + 2 * lane)
                    vd.append(f32x2(r_v, tj * KV_SIZE + cg * HEAD + 2 * lane))
                    dot = wave_sum(fx.fma(q0, k0, q1 * k1))
                    sd.append((_i32(jd) <= i_).select(dot * qk_scale, ninf))
                mbase = ((cb * NQ + ch) * NS) * 8
                live = lane < _i32(NS)
                ms = _f32(bo.buffer_load(r_ml, ((mbase + lane * 8) + i_) * 2, vec_width=1, dtype=T.f32, mask=live,
                                         cache_modifier=CM_DEVICE))  # fmt: skip
                ls = _f32(bo.buffer_load(r_ml, ((mbase + lane * 8) + i_) * 2 + 1, vec_width=1, dtype=T.f32, mask=live,
                                         cache_modifier=CM_DEVICE))  # fmt: skip
                ms = live.select(ms, ninf)
                mx = wave_max(ms)
                for jd in range_constexpr(L_DRAFT):
                    mx = fx.max(mx, sd[jd])  # draft key 0 is every row's: finite
                al = _f32(rocdl.exp2(T.f32, _to_raw(ms - mx)))
                al = live.select(al, _f32(0.0))
                den = wave_sum(al * live.select(ls, _f32(0.0)))
                pd = [
                    _f32(rocdl.exp2(T.f32, _to_raw(sd[jd] - mx)))
                    for jd in range(L_DRAFT)
                ]
                for jd in range_constexpr(L_DRAFT):
                    den = den + pd[jd]
                num0 = _f32(0.0)
                num1 = _f32(0.0)
                for c0 in range_constexpr(
                    0, NS, NS // 2
                ):  # the splits' rows in two rounds of loads
                    vals = [fx.Vector(bo.buffer_load(r_ap, (mbase + (c0 + k) * 8 + i_) * HEAD + 2 * lane, vec_width=2,
                                                     dtype=T.i32, cache_modifier=CM_DEVICE)).bitcast(fx.Float32)
                            for k in range(NS // 2)]  # fmt: skip
                    for k in range_constexpr(NS // 2):
                        w_ = fx.Int32(
                            rocdl.readlane(T.i32, _to_raw(al.bitcast(fx.Int32)), c0 + k)
                        ).bitcast(fx.Float32)
                        num0 = fx.fma(w_, _f32(vals[k][0]), num0)
                        num1 = fx.fma(w_, _f32(vals[k][1]), num1)
                for jd in range_constexpr(L_DRAFT):
                    num0 = fx.fma(pd[jd], vd[jd][0], num0)
                    num1 = fx.fma(pd[jd], vd[jd][1], num1)
                outv = (
                    fx.Vector.from_elements([num0 / den, num1 / den], fx.Float32)
                    .to(fx.BFloat16)
                    .bitcast(fx.Int32)
                )
                bo.buffer_store(fx.Int32(outv[0]), _rsrc(att, MAX_BS * L_DRAFT * Q_SIZE * 2), (t * Q_SIZE + ch * HEAD) // 2 + lane,
                                cache_modifier=CM_COHERENT)  # fmt: skip
            publish(L_CMB * sy.BOX_WORDS + cb * NQ + ch)
        stamp(6)

        # ================= stage 5: O =================
        # wave (tile o_i = w // 4, K quarter o_q = w % 4): weights in registers before the wait, the attention rows
        # straight from memory as the B operand, the quarters summed in LDS
        if is_cmb == _i32(0):
            ov = o_issue()
        wait_specs(
            [(line_at(L_CMB + b_), sy.BOX_WORDS, sy.BOX_WORDS) for b_ in range(nb)], W_O
        )
        stamp(7)
        r_att = _rsrc(att, MAX_BS * L_DRAFT * Q_SIZE * 2)
        r_os = _rsrc(o_s, MAX_BS * L_DRAFT * HID * 2)
        bqs = [[fx.Vector(bo.buffer_load(r_att, ((rt * TILE + r16) * O_K + o_q * (O_K // 4) + i * 32 + grp * 8) // 2,
                                         vec_width=4, dtype=T.i32, mask=rt * TILE + r16 < rows, cache_modifier=CM_DEVICE))
                for i in range(O_K // 4 // 32)] for rt in range(nrt)]  # fmt: skip
        for rt in range_constexpr(nrt):
            ok_r = rt * TILE + r16 < rows
            bq = bqs[rt]
            acc = fx.full(4, 0.0, fx.Float32)
            for i in range_constexpr(O_K // 4 // 32):
                acc = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(
                    T.f32x4, [_to_raw(ov[i].bitcast(fx.BFloat16)), _to_raw(bq[i].bitcast(fx.BFloat16)), _to_raw(acc),
                              0, 0, 0]))  # fmt: skip
            fx.ptr_store(acc.bitcast(fx.Int32), buf + (wave * 256 + lane * 4))
            gpu.barrier()
            if o_q == _i32(0):
                qs = [fx.Vector(fx.ptr_load(buf + ((o_i * 4 + u) * 256 + lane * 4),
                                            result_type=fx.Vector.make_type(4, fx.Int32))).bitcast(fx.Float32)
                      for u in range(4)]  # fmt: skip
                tot = [
                    (_f32(qs[0][c]) + _f32(qs[1][c]))
                    + (_f32(qs[2][c]) + _f32(qs[3][c]))
                    for c in range(4)
                ]
                packed = (
                    fx.Vector.from_elements(tot, fx.Float32)
                    .to(fx.BFloat16)
                    .bitcast(fx.Int32)
                )
                if fx.const_expr(ar):
                    if ok_r:
                        ars.attn_publish(arc_o, rt * TILE + r16, o_tile * TILE + grp * 4, fx.Int32(packed[0]),
                                         fx.Int32(packed[1]))  # fmt: skip
                if fx.const_expr(not ar):
                    bo.buffer_store(packed, r_os, ((rt * TILE + r16) * HID + o_tile * TILE + grp * 4) // 2, mask=ok_r,
                                    cache_modifier=CM_COHERENT)  # fmt: skip
            gpu.barrier()
        if fx.const_expr(ar):
            # the rank-order sum of the ranks' O columns (CTAs [0, 2 rows) sum this rank's quarter)
            ars.attn_reduce(arc_o)
        if fx.const_expr(not ar):
            publish(L_O * sy.BOX_WORDS + wg)
        stamp(8)

        # ================= stage 6: post-attention norm and gate/up partials =================
        s2 = wg // GROUPS
        cgu = wg % GROUPS
        gtile = [
            cgu * 8 + wave,
            INTER // TILE + cgu * 8 + wave,
        ]  # the wave's gate tile and the matching up tile
        r_gu = _rsrc(w_gu, N_GU * HID * 2)
        r_gp = _rsrc(gu_part, SPLITS * RT * N_GU * 4)

        def gu_load(u, i):
            return fx.Vector(bo.buffer_load(r_gu, (gtile[u] * TILE + r16) * (HID // 2) + s2 * (KS // 2) + i * 16 + grp * 4,
                                            vec_width=4, dtype=T.i32, cache_modifier=CM_STREAM))  # fmt: skip

        xl_post = x_load(
            s2, w_post
        )  # h, r: inputs of the launch, loaded ahead of the weights
        gring = [[None] * steps for _ in range(2)]
        for i in range_constexpr(
            GU_PRE
        ):  # a few steps before the O wait (more would queue the O loads behind them)
            for u in range_constexpr(2):
                gring[u][i] = gu_load(u, i)
        # the chunk's O columns: O tiles 64 s2 .. + 63 (workgroups 64 (s2 % 4) .. + 63)
        r_oin = r_os
        o_cm = CM_DEVICE
        if fx.const_expr(ar):
            # the chunk's summed columns: quarter s2 // 2, its half s2 % 2 (one summing CTA's) of every row
            r_ob = _rsrc(
                ars._addr(arc_o.own, "attn_box"),
                ars.WORLD * ars.MAX_ROWS * ars.MAX_PARTS * 4,
            )
            live_r = lane < rows
            word_r = ((s2 // 2) * ars.MAX_ROWS + lane) * ars.MAX_PARTS + s2 % 2

            def ob_load():
                return fx.Int32(bo.buffer_load(r_ob, live_r.select(word_r, _i32(0)), vec_width=1, dtype=T.i32,
                                               cache_modifier=CM_SYS))  # fmt: skip

            def ob_pending(v):
                return ballot((v != arc_o.tag) & live_r) != fx.Int64(0)

            if wave == _i32(0):
                sy.spin(ob_load, ob_pending, guard, W_GU, sy.G_DEADLINE)
            bar_lds()
            r_oin = _rsrc(ars._addr(arc_o.own, "attn_rows"), ars.MAX_ROWS * HID * 2)
            o_cm = CM_SYS
        if fx.const_expr(not ar):
            wait_specs(
                [
                    (line_at(L_O + 4 * (s2 % 4) + i), sy.BOX_WORDS, sy.BOX_WORDS)
                    for i in range(4)
                ],
                W_GU,
                lds_only=True,
            )
        stamp(9)
        col8_ = tid % (KS // 8)
        o_cols = [fx.Vector(bo.buffer_load(r_oin, ((tid // (KS // 8) + (THREADS // (KS // 8)) * j) * HID + s2 * KS
                                                   + col8_ * 8) // 2, vec_width=4, dtype=T.i32,
                                           mask=tid // (KS // 8) + (THREADS // (KS // 8)) * j < rows,
                                           cache_modifier=o_cm)) for j in range(x_pieces)]  # fmt: skip
        for i in range_constexpr(GU_PRE, GU_DEPTH):
            for u in range_constexpr(2):
                gring[u][i] = gu_load(u, i)
        # the residual output: the chunk's first workgroup's (every workgroup of the chunk forms the same rows)
        x_chunk(s2, xl_post, o_cols, res_out, cgu == _i32(0), ssq2)
        gaccs = [[fx.full(4, 0.0, fx.Float32) for _ in range(nrt)] for _ in range(2)]
        for i in range_constexpr(steps):
            for u in range_constexpr(2):
                if fx.const_expr(i + GU_DEPTH < steps):
                    gring[u][i + GU_DEPTH] = gu_load(u, i + GU_DEPTH)
            for rt in range_constexpr(nrt):
                xi = fx.Vector(fx.ptr_load(buf + ((rt * TILE + r16) * XROW + i * 16 + grp * 4),
                                           result_type=fx.Vector.make_type(4, fx.Int32)))  # fmt: skip
                for u in range_constexpr(2):
                    gaccs[u][rt] = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(
                        T.f32x4, [_to_raw(gring[u][i].bitcast(fx.BFloat16)), _to_raw(xi.bitcast(fx.BFloat16)),
                                  _to_raw(gaccs[u][rt]), 0, 0, 0]))  # fmt: skip
        for u in range_constexpr(2):
            for rt in range_constexpr(nrt):
                bo.buffer_store(gaccs[u][rt].bitcast(fx.Int32), r_gp,
                                (s2 * RT + rt * TILE + r16) * N_GU + gtile[u] * TILE + grp * 4,
                                mask=rt * TILE + r16 < rows, cache_modifier=CM_COHERENT)  # fmt: skip
        publish(L_GU * sy.BOX_WORDS + wg)
        stamp(10)

        # down's weights (this workgroup's 2 column tiles, the wave's K eighth) in registers: the waves past the act
        # rows issue theirs before the act wait, the act waves after the act's publish (their loads queue behind none)
        act_waves = -(-nb * L_DRAFT * TILE // 64)
        r_wd = _rsrc(w_down, HID * INTER * 2)

        DSTEPS = INTER // WAVES // 32

        def down_issue():
            """Tile oi's step i at index oi * DSTEPS + i."""
            return [fx.Vector(bo.buffer_load(r_wd, ((wg + GRID * oi) * TILE + r16) * (INTER // 2) + wave * (INTER // 16)
                                             + i * 16 + grp * 4, vec_width=4, dtype=T.i32, cache_modifier=CM_STREAM))
                    for oi in range(2) for i in range(DSTEPS)]  # fmt: skip

        dw = [fx.full(4, 0, fx.Int32) for _ in range(2 * DSTEPS)]
        if wave >= _i32(act_waves):
            dw = down_issue()

        # ================= stage 7: SiLU(gate) * up, intermediate columns 16 wg .. + 15 =================
        cg2 = wg // 8
        specs = []
        for s_ in range_constexpr(SPLITS):
            wd = s_ * GROUPS + cg2
            specs.append(
                (
                    line_at(L_GU + wd // sy.BOX_WORDS)
                    + fx.Int64(wd % sy.BOX_WORDS) * 4,
                    1,
                    1,
                )
            )
        wait_specs(specs, W_ACT, lds_only=True)
        stamp(11)
        if tid < rows * TILE:
            row = tid // TILE
            jc = wg * TILE + tid % TILE
            rstd2 = rstd_from(row_sums(ssq2, lambda c: c * GROUPS + cg2, row))
            gsum = _f32(0.0)
            usum = _f32(0.0)
            for s_ in range_constexpr(SPLITS):
                at = (s_ * RT + row) * N_GU + jc
                gv = _f32(
                    bo.buffer_load(
                        r_gp, at, vec_width=1, dtype=T.f32, cache_modifier=CM_DEVICE
                    )
                )
                uv = _f32(
                    bo.buffer_load(
                        r_gp,
                        at + INTER,
                        vec_width=1,
                        dtype=T.f32,
                        cache_modifier=CM_DEVICE,
                    )
                )
                gsum = gv if s_ == 0 else gsum + gv
                usum = uv if s_ == 0 else usum + uv
            gx = gsum * rstd2
            ux = usum * rstd2
            sig = _f32(1.0) + _f32(rocdl.exp2(T.f32, _to_raw(gx * _f32(-LOG2E))))
            av = gx / sig * ux
            bo.buffer_store(_bf16_pair(av), _rsrc(act, MAX_BS * L_DRAFT * INTER * 2), (row * INTER + jc) // 2,
                            mask=even)  # fmt: skip
        # the act waves' stores drained (the others hold down's weights in flight), then the signal
        if wave < _i32(act_waves):
            rocdl.s_waitcnt(0)
        bar_lds()
        if wave == _i32(0):
            sy.signal(box, LINES, GRID, L_ACT * sy.BOX_WORDS + wg, tag, lane)
        if wave < _i32(act_waves):
            dw = down_issue()
        stamp(12)

        # ================= stage 8: down (every act workgroup's columns) =================
        if wave == _i32(0):
            sy.await_lines_vec(box, LINES, wg, L_ACT, 16, tag, guard, W_DOWN, lane)
        gpu.barrier()
        stamp(13)
        r_act = _rsrc(act, MAX_BS * L_DRAFT * INTER * 2)
        DN = 0
        for rt in range_constexpr(nrt):
            ok_r = rt * TILE + r16 < rows
            bq = [fx.Vector(bo.buffer_load(r_act, ((rt * TILE + r16) * INTER + wave * (INTER // WAVES) + i * 32 + grp * 8) // 2,
                                           vec_width=4, dtype=T.i32, mask=ok_r, cache_modifier=CM_DEVICE))
                  for i in range(INTER // WAVES // 32)]  # fmt: skip
            for oi in range_constexpr(2):
                acc = fx.full(4, 0.0, fx.Float32)
                for i in range_constexpr(INTER // WAVES // 32):
                    acc = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(
                        T.f32x4, [_to_raw(dw[oi * DSTEPS + i].bitcast(fx.BFloat16)), _to_raw(bq[i].bitcast(fx.BFloat16)),
                                  _to_raw(acc), 0, 0, 0]))  # fmt: skip
                fx.ptr_store(
                    acc.bitcast(fx.Int32),
                    buf + (DN + ((oi * nrt + rt) * WAVES + wave) * 256 + lane * 4),
                )
        gpu.barrier()
        if wave < _i32(2 * nrt):
            oi = wave // nrt
            rt_ = wave % nrt
            ws = [fx.Vector(fx.ptr_load(buf + (DN + ((oi * nrt + rt_) * WAVES + u) * 256 + lane * 4),
                                        result_type=fx.Vector.make_type(4, fx.Int32))).bitcast(fx.Float32)
                  for u in range(WAVES)]  # fmt: skip
            tot = [
                ((_f32(ws[0][c]) + _f32(ws[1][c])) + (_f32(ws[2][c]) + _f32(ws[3][c])))
                + (
                    (_f32(ws[4][c]) + _f32(ws[5][c]))
                    + (_f32(ws[6][c]) + _f32(ws[7][c]))
                )
                for c in range(4)
            ]
            packed = (
                fx.Vector.from_elements(tot, fx.Float32)
                .to(fx.BFloat16)
                .bitcast(fx.Int32)
            )
            row = rt_ * TILE + r16
            if fx.const_expr(ar):
                if row < rows:
                    ars.attn_publish(arc_d, row, (wg + GRID * oi) * TILE + grp * 4, fx.Int32(packed[0]),
                                     fx.Int32(packed[1]))  # fmt: skip
            if fx.const_expr(not ar):
                bo.buffer_store(packed, _rsrc(h_out, rows * HID * 2), (row * HID + (wg + GRID * oi) * TILE + grp * 4) // 2,
                                mask=row < rows)  # fmt: skip
        if fx.const_expr(ar):
            # the rank-order sum of the ranks' down columns into every rank's rows (the layer's output); the
            # launch ends once this rank holds every row
            gpu.barrier()
            ars.attn_reduce(arc_d)
            if wg == _i32(0):
                for r_ in range_constexpr(nb * L_DRAFT):
                    ars.attn_wait_rows(arc_d, r_)
        stamp(14)

    @flyc.jit
    def launch(
        h_in: fx.Int64, r_in: fx.Int64, w_in: fx.Int64, wqkv: fx.Int64, qn_w: fx.Int64, kn_w: fx.Int64,
        cos_sin: fx.Int64, positions: fx.Int64, k_cache: fx.Int64, v_cache: fx.Int64, cache_loc: fx.Int64,
        kv_indptr: fx.Int64, kv_indices: fx.Int64, wo: fx.Int64, w_post: fx.Int64, w_gu: fx.Int64, w_down: fx.Int64,
        h_out: fx.Int64, res_out: fx.Int64, part: fx.Int64, ssq: fx.Int64, q_s: fx.Int64, k_s: fx.Int64, v_s: fx.Int64,
        a_part: fx.Int64, a_ml: fx.Int64, att: fx.Int64, o_s: fx.Int64, ssq2: fx.Int64, gu_part: fx.Int64,
        act: fx.Int64, box: fx.Int64, guard: fx.Int64, aux: fx.Int64, ar_o: fx.Int64, ar_d: fx.Int64,
        ar_epoch: fx.Int64, ar_rank: fx.Int32, rows: fx.Int32, layer: fx.Int32,
        lps: fx.Int32, sm_scale: fx.Float32, eps: fx.Float32, stream: fx.Stream,
    ):  # fmt: skip
        kernel(
            h_in, r_in, w_in, wqkv, qn_w, kn_w, cos_sin, positions, k_cache, v_cache, cache_loc, kv_indptr, kv_indices,
            wo, w_post, w_gu, w_down, h_out, res_out, part, ssq, q_s, k_s, v_s, a_part, a_ml, att, o_s, ssq2, gu_part,
            act, box, guard, aux, ar_o, ar_d, ar_epoch, ar_rank, rows, layer, lps, sm_scale, eps,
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


class DraftState:
    """One draft step's launches' scratch (uncached): the guard words, the GEMM partials and row sums, the q/k/v,
    attention split, attention and O rows, the act rows and the box lines. ``launches_per_step``: launches between
    two step advances (the draft's layers); a launch passes its ``layer``. Tags only grow within a state, so one
    state serves one sequence of launches (one row count)."""

    SIZES = dict(
        guard=256,
        part=SPLITS * RT * N_QKV * 4,
        ssq=GRID * RT * 4,
        q_s=MAX_BS * L_DRAFT * Q_SIZE * 4,
        k_s=MAX_BS * L_DRAFT * KV_SIZE * 4,
        v_s=MAX_BS * L_DRAFT * KV_SIZE * 4,
        a_part=MAX_BS * NQ * 64 * 8 * HEAD * 4,
        a_ml=MAX_BS * NQ * 64 * 8 * 2 * 4,
        att=MAX_BS * L_DRAFT * Q_SIZE * 2,
        o_s=MAX_BS * L_DRAFT * HID * 2,
        ssq2=GRID * RT * 4,
        gu_part=SPLITS * RT * N_GU * 4,
        act=MAX_BS * L_DRAFT * INTER * 2,
        box=GRID * LINES * sy.BOX_LINE,
    )

    def __init__(
        self, device, launches_per_step=1, deadline_s=2.0, entry_deadline_s=20.0
    ):
        self.lps = launches_per_step
        self.device = device
        total = sum(-(-n // 256) * 256 for n in self.SIZES.values())
        base = sy.alloc_uncached(total)
        self.addr = {}
        at = base
        for k, n in self.SIZES.items():
            self.addr[k] = at
            at += -(-n // 256) * 256
        self.guard_t = _view(self.addr["guard"], 256, torch.int32, device)
        self.guard_t[sy.G_DEADLINE] = sy.deadline_units(deadline_s)
        self.guard_t[sy.G_ENTRY] = sy.deadline_units(entry_deadline_s)

    def view(self, key, dtype, shape):
        n = 1
        for d in shape:
            n *= d
        return _view(
            self.addr[key],
            n * torch.tensor([], dtype=dtype).element_size(),
            dtype,
            self.device,
        ).view(shape)

    def error_site(self):
        return int(self.guard_t[sy.G_ERROR].item())


class DraftAr:
    """The draft launches' all-reduce buffers on one rank of the TP group (built over its CPU group, on every rank
    together): O's, and down's two, alternating by layer parity (a layer's output rows stay in its buffer until the
    layer after next writes it); one epoch for all of them, advanced once a draft step."""

    def __init__(self, cpu_group, rank, device):
        from sgl_amd_mono.ergo.gfx950.ar_stages import LAYOUT, ArStages

        self.rank = rank
        self.o = ArStages(cpu_group, rank, device)
        self.down = [
            ArStages(cpu_group, rank, device),
            ArStages(cpu_group, rank, device),
        ]
        self.epoch = self.o.epoch
        self._rows_off = LAYOUT["attn_rows"] * 4
        self.device = device

    def down_rows(self, layer, rows):
        """Layer ``layer``'s output rows: bf16 [rows, 8192], a view of its down buffer's summed rows on this rank."""
        st = self.down[layer % 2]
        base = int(st.buffer.bytes.data_ptr()) + self._rows_off
        return _view(base, rows * HID * 2, torch.bfloat16, self.device).view(rows, HID)


def applies(rows: int, bs: int) -> bool:
    """Whether the launch takes a draft block of ``bs`` requests in ``rows`` rows."""
    return 1 <= bs <= MAX_BS and rows == bs * L_DRAFT


def ergo_draft_layer(
    h, r, w_in, wqkv, q_weight, k_weight, cos_sin_cache, positions, *, k_cache, v_cache, cache_loc, kv_indptr,
    kv_indices, wo, w_post, w_gate_up, w_down, eps, sm_scale, state, layer=0, aux=None, ar=None,
):  # fmt: skip
    """The draft layer's outputs (``h_out``: the MLP rows, ``res_out``: the residual after the attention; bf16
    [rows, 8192] each) for ``bs`` = ``kv_indptr.numel() - 1`` requests of 6 rows: ``h`` the hidden rows, ``r`` the
    residual (None on the first layer), ``w_in`` / ``w_post`` the input and post-attention RMSNorm weights,
    ``wqkv`` [2560, 8192], ``wo`` [8192, 2048], ``w_gate_up`` [8192, 8192] (gate rows, then up), ``w_down`` [8192,
    4096], q/k norm weights [128] (every norm's eps ``eps``), ``cos_sin_cache`` (fp32 [positions, 128]: cos, then
    sin), the block's ``positions``; ``k_cache`` / ``v_cache`` the layer's bf16 pool rows [slots, 256], ``cache_loc``
    the block's write rows, ``kv_indptr`` (int32) / ``kv_indices`` each request's window rail. ``state``: the step's
    ``DraftState``; ``layer``: this launch's place in its step (the last one advances the step). ``aux``: int64
    [256, 32] realtime stamps a stage (a timing build). ``ar``: a ``DraftAr`` (TP 4 on 4 ranks): O's and down's
    all-reduces run in the launch and ``h_out`` is a view of the summed rows (valid until the layer after next)."""
    rows = h.shape[0]
    bs = kv_indptr.numel() - 1
    assert applies(rows, bs), (rows, bs)
    assert h.dtype == torch.bfloat16 and h.is_contiguous() and h.shape[1] == HID
    assert r is None or (
        r.dtype == torch.bfloat16 and r.is_contiguous() and r.shape == h.shape
    )
    assert (
        wqkv.shape == (N_QKV, HID)
        and wo.shape == (HID, O_K)
        and w_gate_up.shape == (N_GU, HID)
    )
    assert w_down.shape == (HID, INTER)
    for w in (wqkv, wo, w_gate_up, w_down, w_in, w_post, q_weight, k_weight):
        assert w.dtype == torch.bfloat16 and w.is_contiguous()
    assert (
        cos_sin_cache.dtype == torch.float32
        and cos_sin_cache.shape[1] == HEAD
        and cos_sin_cache.is_contiguous()
    )
    for c in (k_cache, v_cache):
        assert (
            c.dtype == torch.bfloat16
            and c.stride(0) == KV_SIZE
            and c.numel() * 2 <= (1 << 31)
        )
    assert kv_indptr.dtype == torch.int32 and kv_indices.dtype in (
        torch.int32,
        torch.int64,
    )
    dev = h.device
    st = state
    assert 0 <= layer < st.lps
    res_out = torch.empty_like(h)
    if ar is None:
        h_out = torch.empty_like(h)
        aargs = [0, 0, 0, 0]
    else:
        h_out = ar.down_rows(layer, rows)
        aargs = [
            ar.o.peers.data_ptr(),
            ar.down[layer % 2].peers.data_ptr(),
            ar.epoch.data_ptr(),
            ar.rank,
        ]
    launch = _build(bs, positions.dtype == torch.int64, cache_loc.dtype == torch.int64,
                    kv_indices.dtype == torch.int64, r is None, aux is not None, ar is not None)  # fmt: skip
    a = st.addr
    _run_compiled(
        launch, h.data_ptr(), 0 if r is None else r.data_ptr(), w_in.data_ptr(), wqkv.data_ptr(),
        q_weight.data_ptr(), k_weight.data_ptr(), cos_sin_cache.data_ptr(), positions.data_ptr(), k_cache.data_ptr(),
        v_cache.data_ptr(), cache_loc.data_ptr(), kv_indptr.data_ptr(), kv_indices.data_ptr(), wo.data_ptr(),
        w_post.data_ptr(), w_gate_up.data_ptr(), w_down.data_ptr(), h_out.data_ptr(), res_out.data_ptr(), a["part"],
        a["ssq"], a["q_s"], a["k_s"], a["v_s"], a["a_part"], a["a_ml"], a["att"], a["o_s"], a["ssq2"], a["gu_part"],
        a["act"], a["box"], a["guard"], 0 if aux is None else aux.data_ptr(), *aargs, rows, layer, st.lps, float(sm_scale),
        float(eps), fx.Stream(torch.cuda.current_stream(dev).cuda_stream),
    )  # fmt: skip
    if layer == st.lps - 1:
        st.guard_t[sy.G_STEP : sy.G_STEP + 1].add_(
            1
        )  # the step's last launch: a captured add in a graph
        if ar is not None:
            ar.epoch.add_(1)
    return h_out, res_out
