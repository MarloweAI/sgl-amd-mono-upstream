# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/kernels/moe.py
"""Run routing, the shared and routed experts, and the TP reduction of one V4.1 layer."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from sgl_amd_mono.common.mx import (
    FP4,
    FP8,
    FP8_MAX,
    UNIT_SCALE,
    clamp_fp8,
    code_ceil,
    fp4_tile_load,
    mfma_scaled,
    rcp_pow2,
    scale_index,
)
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_NT,
    CM_SYS,
    ballot,
    bf16_round,
    bf_hi,
    bf_lo,
    butterfly,
    div_rn,
    fp8_pack4,
    fresh,
    hw_exp2,
    hw_rcp,
    lane_gather,
    lanes_below,
    popcount,
    row_sum,
    rsrc,
    sum_partials,
    uniform,
    xshfl,
)
from sgl_amd_mono.common.plan import (
    BLOCKS,
    THREADS,
    WAVES,
    first_task,
    pair_layout,
)
from sgl_amd_mono.common.stamps import stamp
from sgl_amd_mono.common.sync import (
    FLAG_STRIDE,
    POLL_MAX,
    _spin,
    preg,
    publish,
    sreg,
)
from sgl_amd_mono.deepseek_v41.gfx950.stages import moe_plan as mplan
from sgl_amd_mono.deepseek_v41.gfx950.stages import seam
from sgl_amd_mono.deepseek_v41.gfx950.stages.dims import UG_PART

# FlyDSL keys a build by the source of same-directory functions it names: import helpers by name
from sgl_amd_mono.deepseek_v41.gfx950.stages.gemv import (
    ROWS,
    TILE,
    _fp8_step_load,
    _fp8_step_mfma,
    _gemv_steps,
    gemv_fp8_loads,
    gemv_fp8_mfmas,
    ld_f32,
    lds_at,
    lds_row,
    lds_tail,
    plus,
    poll_copy,
    tile_rows,
    token_tiles,
)
from sgl_amd_mono.deepseek_v41.gfx950.stages.moe_shape import (
    MASK_WORDS,
    MoeBuild,
    route_shape,
)
from sgl_amd_mono.deepseek_v41.gfx950.stages.router import PARTS as ROUTER_PARTS
from sgl_amd_mono.deepseek_v41.gfx950.stages.router import (
    router_tile_mfma,
    router_weight_loads,
    router_x_loads,
)
from sgl_amd_mono.deepseek_v41.gfx950.stages.seam import CELL_VALUES, HIDDEN
from sgl_amd_mono.deepseek_v41.gfx950.token_par import peer_offsets

# a pick tile is a token tile's MFMA N: ``gather_x8r`` fills one from the other
assert mplan.TILE == TILE
SCALE = 1.5
LIMIT = 10.0  # swiglu_limit
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
DOWN_TASKS = HIDDEN // ROWS
# (task, slot) scale blocks a down wave holds a round: at 4 the wave spills
DOWN_R_MAX = 2
# a down slot's K steps on this many independent MFMA accumulators
DOWN_CHAINS = 2
# a down slot of this many K steps or more spills unpipelined (TP2: 9 steps); below it (TP4: 5) the pipeline only adds latency
PIPE_MIN_STEPS = 8
# routed intermediate K steps up to which down round 0's weights fit beside the shared
# down's (``down_round0_early``): TP4 and up
DOWN_EARLY_STEPS = 5
# the tile down's units: (group of DOWN_GROUP row tiles, pick tile), one MID load for the group's
# MFMAs; the groups' units dealt over the CTAs in ranges, CTA b summing row tile b (and b + BLOCKS
# below DOWN_TASKS - BLOCKS), its range in proportion to DOWN_SHARE[tp] (two tiles, one)
DOWN_GROUP = 8
DOWN_GROUPS = DOWN_TASKS // DOWN_GROUP
DOWN_SHARE = {4: (7, 8)}
# routed weight bytes a CU keeps in flight across the tile down's units, and a unit's K
# chunk: two chunks' weights, scales and MID in registers beside the group's chains
DOWN_INFLIGHT = 64 * 1024
DOWN_CHUNK = 1
# a reduce task's columns: 32 keeps each thread's poll to 1-2 passes
RED_COLS = 32
RED_TASKS = HIDDEN // RED_COLS
# CTA b polls route copy b % ROUTE_COPIES, so CTAs do not serialize on one region
ROUTE_COPIES = 8
X8_WORDS = HIDDEN // 4
TAGS = 256  # the ug queue's / down count's slots, a word each: ``c["tag"]`` picks one

XQ0 = 0
DOWN0 = 0
RED0 = 0


# the MoE stages' kernel arguments, in launch order
ARGS = (
    "x",
    "gate_w",
    "bias",
    "w13",
    "w13_s",
    "w2",
    "w2_s",
    "sgu",
    "sgu_s",
    "sw2",
    "sw2_s",
    "out",
)


def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, int]]:
    rs = route_shape(key)
    tokens, experts, topk = key.tokens, rs.experts, rs.topk
    d = rs.dims
    pairs = {
        # the routed experts' and the shared expert's MXFP8 x: their amax floors differ
        "x8r": tokens * X8_WORDS // 2,
        "x8rs": tokens * HIDDEN // 32 // 2,
        "x8": tokens * X8_WORDS // 2,
        "x8s": tokens * HIDDEN // 32 // 2,
        # a token's four MXFP8 regions written (plain words): ``stage_xq``
        "x8rdy": tokens * FLAG_STRIDE,
        "logit": tokens * experts * ROUTER_PARTS,
        "route": ROUTE_COPIES * tokens * 2 * topk,
        "smid": tokens * d.sh_inter,
        # SMID quantize_fp8'd (``smid_quant``): the down stage's MXFP8 rows
        "smq": tokens * d.sh_inter // 4,
        "smc": tokens * d.sh_inter // 32,
        # a pick a row, in the slot order (``RouteShape.order0``)
        "mid": rs.picks * d.mid_words,
        "mids": rs.picks * d.inter // 32,
        # an ug task's done flag (``stage_ug``)
        "ugf": (rs.max_tiles if rs.multi else rs.max_u) * rs.ug_parts,
        # the ug task queue: tagged words, counting up from the step's clear
        "ugq": TAGS // 2,
        # the down stage's arrival count, a word a tag (``take_down_rank``)
        "dq": TAGS // 2,
    }
    if rs.row_moe:
        # the per-row MoE's silu x up: a pick's real intermediate as tagged bf16 pairs
        pairs["midb"] = rs.picks * d.inter_real // 2
        if not row_sw_lds(rs):
            # the shared down's sums of every row as tagged bf16 pairs (``row_down_shared_split``)
            pairs["sdx"] = tokens * HIDDEN // 2
    if rs.tile_down:
        # every row tile's routed contributions, a tagged f32 pair a (pick, row)
        # (``stage_down_groups``)
        pairs["dxc"] = DOWN_TASKS * rs.picks * ROWS
    return pair_layout(pairs.items())


def region_pair(src, t, s, col):
    return (src * s + t) * (HIDDEN // 2) + col // 2


# ---------------------------------------------------------------- xq
@flyc.jit
def stage_xq(c, t):
    """Quantize token t's x into X8R and X8, a group of 32 a thread."""
    tid = c["tid"]
    a = c["args"]
    # thread g < 160 owns the 32 values of group g; the rest mirror thread 159
    g = fx.min(tid, HIDDEN // 32 - 1)
    mine = tid < HIDDEN // 32
    # 32 bf16 as four 16-byte loads: a load an element leaves the stage issue bound
    words = [
        fx.Vector(
            bo.buffer_load(
                rsrc(a["x"]),
                (t * HIDDEN + g * 32) // 2 + 4 * q,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        for q in range(4)
    ]
    v = [(bf_lo if i % 2 == 0 else bf_hi)(words[i // 8][i % 8 // 2]) for i in range(32)]
    amax0 = abs(v[0])
    for y in v[1:]:
        amax0 = fx.max(amax0, abs(y))
    # routed experts: amax floored 1e-10; shared expert: vLLM's mxfp8_e4m3_quantize
    if mine:
        put_mxfp8_group(c, "x8r", "x8rs", t, g, v, fx.max(amax0, fx.Float32(1e-10)))
        put_mxfp8_group_vllm(c, "x8", "x8s", t, g, v, amax0)


def put_mxfp8_group(c, words_mb, codes_mb, t, g, v, amax):
    """Store token t's group g of 32 values as MXFP8 into ``words_mb`` / ``codes_mb``."""
    code = code_ceil(amax * fx.Float32(1.0 / FP8_MAX))
    inv = rcp_pow2(code)
    words = []
    for w4 in range_constexpr(4):
        ws = [
            fp8_pack4(*[clamp_fp8(v[8 * w4 + 4 * h + i] * inv) for i in range(4)])
            for h in range(2)
        ]
        words.append(ws)
    for h in range_constexpr(2):
        st_dev(
            fx.Vector.from_elements(words[2 * h] + words[2 * h + 1], fx.Int32),
            c[words_mb],
            t * X8_WORDS + g * 8 + 4 * h,
        )
    st_dev(code, c[codes_mb], t * (HIDDEN // 32) + g)


FLT_MIN = 1.1754943508222875e-38


def vllm_mx_code(amax):
    """vLLM's ``mxfp8_e4m3_quantize`` scale code: ceil power of two of RN(max(amax, FLT_MIN) / 448)."""
    a = fx.max(amax, fx.Float32(FLT_MIN))
    q = div_rn(a, fx.Float32(FP8_MAX), fx.Float32(1.0 / FP8_MAX))
    bits = q.bitcast(fx.Int32)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).select(
        fx.Int32(1), fx.Int32(0)
    )
    return fx.min(fx.max(e, fx.Int32(0)), fx.Int32(254))


def put_mxfp8_group_vllm(c, words_mb, codes_mb, t, g, v, amax):
    """``put_mxfp8_group`` with vLLM's scale rule (``vllm_mx_code``)."""
    code = vllm_mx_code(amax)
    inv = ((254 - code) << 23).bitcast(fx.Float32)
    words = []
    for w4 in range_constexpr(4):
        ws = [
            fp8_pack4(*[clamp_fp8(v[8 * w4 + 4 * h + i] * inv) for i in range(4)])
            for h in range(2)
        ]
        words.append(ws)
    for h in range_constexpr(2):
        st_dev(
            fx.Vector.from_elements(words[2 * h] + words[2 * h + 1], fx.Int32),
            c[words_mb],
            t * X8_WORDS + g * 8 + 4 * h,
        )
    st_dev(code, c[codes_mb], t * (HIDDEN // 32) + g)


# ---------------------------------------------------------------- router
def router_weights(c, task):
    """The router task's gate rows, loaded (``stage_router`` takes them early)."""
    per_group = c["rs"].experts // ROWS * ROUTER_PARTS
    tile, part = task % per_group // ROUTER_PARTS, task % ROUTER_PARTS
    return router_weight_loads(
        c["args"]["gate_w"], tile, part, c["lane"], c["wave"], CM_NT
    )


@flyc.jit
def stage_router(c, task, wvs):
    """Router task: K part ``part`` of gate rows 16 ``tile`` .. times the group's tokens -> f32 sum
    (``wvs``: its gate rows, ``router_weights``, issued before x's wait)."""
    s, tid, red, lane, wave = c["S"], c["tid"], c["red"], c["lane"], c["wave"]
    a = c["args"]
    experts = c["rs"].experts
    groups, per = c["rs"].router_groups
    per_group = experts // ROWS * ROUTER_PARTS
    tile, part = task % per_group // ROUTER_PARTS, task % ROUTER_PARTS
    g0 = 0 if groups == 1 else task // per_group * per
    # the group's token tiles: (first token, tokens), tokens traced past one group
    tiles = [
        (
            plus(g0, j0),
            min(TILE, s - j0)
            if groups == 1
            else fx.min(fx.Int32(min(TILE, per - j0)), s - plus(g0, j0)),
        )
        for j0 in range(0, per, TILE)
    ]
    xs = [router_x_loads(a["x"], part, n, lane, wave, CM_DEV, t0) for t0, n in tiles]
    for (t0, n), xvs in zip(tiles, xs):
        router_tile_mfma(wvs, xvs, lane, wave, red)
        gpu.barrier()
        if tid < ROWS * n:
            r = tid % ROWS
            tl = tid // ROWS
            v = row_sum(red, r, tl)
            c["put"](
                c["logit"],
                (plus(t0, tl) * experts + tile * ROWS + r) * ROUTER_PARTS + part,
                v,
            )
        gpu.barrier()


# ---------------------------------------------------------------- route
def _score(x):
    """sqrt(log2(1 + exp2(x log2e)) ln2), x itself past 20 (topk_gating)."""
    sp = (x > fx.Float32(20.0)).select(
        x,
        fx.Float32(
            rocdl.log(
                T.f32, (fx.Float32(1.0) + hw_exp2(x * fx.Float32(LOG2E))).ir_value()
            )
        )
        * fx.Float32(LN2),
    )
    return fmath.sqrt(sp)


def route_topk(c, t, on_slot=None):
    """vLLM's topk_hash_softplus_sqrt for token t on one wave (f32 logits): lane k < topk's
    expert id and unscaled weight, in top-k order, and the weights' scale. ``on_slot(k, id)``:
    called as slot k's expert is found."""
    lane = c["lane"]
    experts, topk = c["rs"].experts, c["rs"].topk
    a = c["args"]
    ept = experts // 64
    # the bias in flight before the logits' wait
    bias = [ld_f32(a["bias"], lane + 64 * i) for i in range(ept)]
    # each logit's router part sums, added in part order (vLLM's gate: f32 out)
    assert ROUTER_PARTS == 4
    got = c["poll"](
        [
            (c["logit"], (t * experts + lane + 64 * i) * ROUTER_PARTS + h, 2)
            for i in range(ept)
            for h in (0, 2)
        ]
    )
    logits = []
    for i in range_constexpr(ept):
        parts = got[2 * i] + got[2 * i + 1]
        tot = fx.Float32(0.0)
        for p in range_constexpr(ROUTER_PARTS):
            tot = tot + parts[p].bitcast(fx.Float32)
        logits.append(tot)
    vals, orig, idxs = [], [], []
    for i in range_constexpr(ept):
        e = lane + 64 * i
        sc = _score(logits[i])
        # aiter's NaN guards: a NaN score weighs 0 and never wins
        orig.append(fx.isnan(sc).select(fx.Float32(0.0), sc))
        vals.append(fx.max(sc + bias[i], fx.Float32(float("-inf"))))
        idxs.append(e)
    for p, q in c["rs"].sort_net:
        sw = vals[p] < vals[q]
        vals[p], vals[q] = sw.select(vals[q], vals[p]), sw.select(vals[p], vals[q])
        orig[p], orig[q] = sw.select(orig[q], orig[p]), sw.select(orig[p], orig[q])
        idxs[p], idxs[q] = sw.select(idxs[q], idxs[p]), sw.select(idxs[p], idxs[q])
    cursor = fx.Int32(0)
    total = fx.Float32(0.0)
    my_w, my_id = fx.Float32(0.0), fx.Int32(0)
    for k in range_constexpr(topk):
        cv, ci, co = fx.Float32(float("-inf")), fx.Int32(0), fx.Float32(0.0)
        for i in range_constexpr(ept):
            at = cursor == i
            cv, ci, co = (
                at.select(vals[i], cv),
                at.select(idxs[i], ci),
                at.select(orig[i], co),
            )
        best = butterfly(cv, (32, 16, 8, 4, 2, 1), fx.max)
        ball = ballot(cv == best)
        win = (ball == fx.Int64(0)).select(fx.Int32(0), fx.Int32(fmath.cttz(ball)))
        win_id = fx.Int32(rocdl.readlane(T.i32, ci, win))
        won = (cursor < ept) & (ci == win_id)
        mine_o = won.select(co, fx.Float32(0.0))
        w = fx.Int32(
            rocdl.readlane(T.i32, mine_o.bitcast(fx.Int32), win_id & 63)
        ).bitcast(fx.Float32)
        if on_slot is not None:
            on_slot(k, win_id)
        cursor = cursor + won.select(1, 0)
        total = total + w
        my_w = (lane == k).select(w, my_w)
        my_id = (lane == k).select(win_id, my_id)
    scale = fx.Float32(SCALE) / fx.max(total, fx.Float32(1e-20))
    return my_id, my_w, scale


@flyc.jit
def stage_route(c, t):
    """Token t's top-k (``route_topk``) on wave 0 into every route copy."""
    lane, wave = c["lane"], c["wave"]
    topk = c["rs"].topk
    if wave == 0:
        my_id, my_w, scale = route_topk(c, t)
        if lane < topk:
            for r in range_constexpr(ROUTE_COPIES):
                at = (r * c["S"] + t) * 2 * topk + lane
                c["put"](c["route"], at, my_id)
                c["put"](c["route"], at + topk, my_w * scale)
    gpu.barrier()


@flyc.jit
def load_route(c, tab):
    """Load every token's (ids, weights) into LDS ``tab`` and build the union U and its pick order."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    rs = c["rs"]
    topk, max_u, experts = rs.topk, rs.max_u, rs.experts
    n = s * topk
    assert s <= 32 * MASK_WORDS
    # a thread's route words in one poll batch
    idxs = [plus(pas, tid) for pas in range(0, 2 * n, THREADS)]
    copy_at = c["bid"] % ROUTE_COPIES * (2 * n)
    got = c["poll"]([(c["route"], copy_at + fx.min(idx, 2 * n - 1), 1) for idx in idxs])
    for i in range_constexpr(len(idxs)):
        if idxs[i] < 2 * n:
            fx.ptr_store(got[i][0], tab + idxs[i])
    for pas in range_constexpr(0, MASK_WORDS * experts, THREADS):
        idx = plus(pas, tid)
        if idx < MASK_WORDS * experts:
            fx.ptr_store(fx.Int32(0), tab + (rs.mask0 + idx))
    gpu.barrier()
    if tid < n:
        t = tid // topk
        eid = fx.ptr_load(tab + (t * 2 * topk + tid % topk))
        fx.llvm.atomic_or(
            tab + (rs.mask0 + eid * MASK_WORDS + t // 32),
            fx.Int32(1) << (t % 32),
            syncscope="workgroup",
        )
    gpu.barrier()
    base = 2 * n
    # 64 experts a wave: each chunk's counts and prefixes, then the totals of the chunks below
    chunks = experts // 64
    assert chunks <= WAVES
    sums = c["red"]
    e = lane + 64 * fx.min(wave, chunks - 1)
    count = fx.Int32(0)
    for w in range_constexpr(MASK_WORDS):
        word = fx.ptr_load(tab + (rs.mask0 + e * MASK_WORDS + w))
        count = count + popcount(word)
    ball = ballot(count != 0)
    # this chunk's inclusive prefixes, lanes ascending: picks, and pick tiles
    incl = lane_prefix(count, lane)
    tiles = mplan.pick_tiles(count)
    tincl = lane_prefix(tiles, lane) if rs.multi else tiles
    totals = [popcount(ball), lane_gather(incl, 63), lane_gather(tincl, 63)]
    if (wave < chunks) & (lane == 0):
        for k in range_constexpr(3):
            fx.ptr_store(totals[k].bitcast(fx.Float32), sums + (wave * 3 + k))
    gpu.barrier()
    below_c = [fx.Int32(0), fx.Int32(0), fx.Int32(0)]
    for j in range_constexpr(chunks - 1):
        for k in range_constexpr(3):
            v = fx.ptr_load(sums + (j * 3 + k)).bitcast(fx.Int32)
            below_c[k] = below_c[k] + (j < wave).select(v, fx.Int32(0))
    n_u, first, tile0 = below_c
    slot = n_u + lanes_below(ball, lane)
    # e afresh: hoisted, its address would hold a VGPR across the prefix sums and spill
    e_at = fresh(e)
    if wave < chunks:
        fx.ptr_store(slot, tab + (rs.expert_slot0 + e_at))
        if count != 0:
            fx.ptr_store(e, tab + (base + 1 + slot))
            fx.ptr_store(first + incl - count, tab + (rs.first0 + slot))
        if const_expr(rs.multi):
            # the slot's pick tiles: their first index, and each one's slot
            tf = tile0 + tincl - tiles
            if count != 0:
                fx.ptr_store(tf, tab + (rs.tile_first0 + slot))
            for j in range_constexpr(rs.slot_tiles):
                if j < tiles:
                    fx.ptr_store(slot, tab + (rs.tile_slot0 + tf + j))
    if (wave == chunks - 1) & (lane == 0):
        n_all = n_u + totals[0]
        fx.ptr_store(n_all, tab + base)
        fx.ptr_store(fx.Int32(n), tab + (rs.first0 + n_all))
        if const_expr(rs.multi):
            fx.ptr_store(tile0 + totals[2], tab + (rs.tile_first0 + n_all))
    gpu.barrier()
    if tid < n:
        t = tid // topk
        eid = fx.ptr_load(tab + (t * 2 * topk + tid % topk))
        slot = fx.ptr_load(tab + (rs.expert_slot0 + eid))
        fx.ptr_store(slot, tab + (base + 1 + max_u + tid))
        # the tokens below t that picked this expert: the picks before tid in it
        rank = fx.Int32(0)
        for w in range_constexpr(MASK_WORDS):
            word = fx.ptr_load(tab + (rs.mask0 + eid * MASK_WORDS + w))
            lo = t - 32 * w
            keep = (lo >= 32).select(
                fx.Int32(-1),
                (lo > 0).select((fx.Int32(1) << fx.max(lo, 0)) - 1, fx.Int32(0)),
            )
            rank = rank + popcount(word & keep)
        pos = fx.ptr_load(tab + (rs.first0 + slot)) + rank
        fx.ptr_store(tid, tab + (rs.order0 + pos))
    gpu.barrier()


def lane_prefix(v, lane):
    """The wave's inclusive prefix sum of v, lanes ascending."""
    incl = v
    for d in (1, 2, 4, 8, 16, 32):
        moved = lane_gather(incl, fx.max(lane - d, 0))
        incl = incl + (lane >= d).select(moved, fx.Int32(0))
    return incl


# ---------------------------------------------------------------- shared ug
def _silu_mul(g, u):
    """vLLM's silu_and_mul_with_clamp: gate min limit, up clamped, silu rounded to bf16."""
    g = bf16_round(fx.min(g, fx.Float32(LIMIT)))
    u = fx.max(fx.min(u, fx.Float32(LIMIT)), fx.Float32(-LIMIT))
    act = bf16_round(g / (fx.Float32(1.0) + fmath.exp(-g)))
    return act * u


@flyc.jit
def stage_shared(c, task, gops, uops, t0, n):
    """Shared expert gate / up rows 16 task .. for tokens t0 .. t0 + n -> silu x up -> SMID
    (``gops``, ``uops``: the gate's and the up's weight loads, both in flight from the start)."""
    tid, red, d = c["tid"], c["red"], c["d"]
    a = c["args"]
    rows = None if isinstance(n, int) else n
    gemv_fp8_mfmas(c, HIDDEN, c["xl"], c["xsl"], red, gops, rows=rows)
    gpu.barrier()
    gate = fx.Float32(0.0)
    if tid < ROWS * n:
        gate = row_sum(red, tid % ROWS, tid // ROWS)
    gpu.barrier()
    gemv_fp8_mfmas(c, HIDDEN, c["xl"], c["xsl"], red, uops, rows=rows)
    gpu.barrier()
    if tid < ROWS * n:
        r = tid % ROWS
        t = plus(t0, tid // ROWS)
        up = row_sum(red, r, tid // ROWS)
        v = fx.Float32(_silu_mul(bf16_round(gate), bf16_round(up)).to(fx.BFloat16))
        c["put"](c["smid"], t * d.sh_inter + task * ROWS + r, v)
        fx.ptr_store(v, c["pair"] + tid)
    gpu.barrier()
    if task % 2 == 1:
        smid_quant(c, task, t0, n)
    gpu.barrier()


def shared_loads(c, unit, per, i=0, gate=True, up=True):
    """Shared unit ``unit``'s task i's gate and up weight loads (``gemv_fp8_loads``; ``shared_line_loads``
    for a unit of several tasks), or the one of them ``gate`` / ``up`` keep: task ``unit`` at ``per`` 1
    (one token tile: the unit's own task, its index taken for each), else task ``unit * per + i``."""
    a, tasks = c["args"], c["d"].shared_tasks
    ops = []
    for half, want in ((0, gate), (tasks, up)):
        if const_expr(want):
            rg = unit % tasks if const_expr(per == 1) else unit * per + i
            row = rg if const_expr(half == 0) else half + rg
            if const_expr(per == 1):
                ops.append(
                    gemv_fp8_loads(c, a["sgu"], a["sgu_s"], HIDDEN, row, row_major=True)
                )
            else:
                ops.append(shared_line_loads(c, a["sgu"], a["sgu_s"], HIDDEN, row))
    return ops if len(ops) > 1 else ops[0]


def shared_line_loads(c, w, ws, k, rg):
    """``gemv_fp8_loads``' row-major operands of rows 16 ``rg`` .., as two loads a K step that each read
    whole 128-byte lines: lane 16 j + p of the first takes row p % 8's 16-byte chunk j (p < 8) or
    j + 4 (p >= 8), the second the same of row 8 + p % 8. ``gemv_fp8_loads`` reads each line as two
    halves in two loads, and streams slower. ``line_operands`` moves the chunks to the MFMA lanes."""
    lane = c["lane"]
    r_w, r_ws = rsrc(w), rsrc(ws)
    j, p, kg = lane // 16, lane % 16, k // 32
    assert k % 128 == 0
    out = []
    for st, live in _gemv_steps(c, k, None):
        assert live is None
        at = (rg * 16 + p % 8) * (k // 4) + st * 32 + (j + p // 8 * 4) * 4
        lines = [
            fx.Vector(
                bo.buffer_load(
                    r_w,
                    at + h * 8 * (k // 4),
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_NT,
                )
            )
            for h in range(2)
        ]
        wsi = (rg // 2) * kg + fx.min(st * 4 + j, kg - 1)
        word = fx.Int32(bo.buffer_load(r_ws, wsi // 4, vec_width=1, dtype=T.i32))
        out.append((lines[0], lines[1], (word >> (wsi % 4 * 8)) & 0xFF))
    return out


def line_operands(c, ops):
    """``shared_line_loads``' K steps as ``_fp8_step_load``'s (lo, hi, scale): lane 16 j + p (row p) has
    chunk j of row p (p < 8: the first load's; p >= 8: the second's from lane p - 8) and chunk j + 4
    (p < 8: the first's from lane p + 8; p >= 8: the second's), one lane swap (``xshfl`` 8) a word."""
    low = c["lane"] % 16 < 8
    out = []
    for a, b, sa in ops:
        lo, hi = [], []
        for e in range_constexpr(4):
            t = xshfl(low.select(b[e], a[e]), 8)
            lo.append(low.select(a[e], t))
            hi.append(low.select(t, b[e]))
        out.append(
            (
                fx.Vector.from_elements(lo, fx.Int32),
                fx.Vector.from_elements(hi, fx.Int32),
                sa,
            )
        )
    return out


@flyc.jit
def stage_shared_unit(c, unit, per, gops, uops):
    """``stage_shared`` of a unit's ``per`` tasks one after the other, on one token tile (TP4's per-row
    MoE): the next task's gate weights go out past this task's gate MFMAs and its up weights past the
    up MFMAs, so the CTA's weight stream does not stop between tasks."""
    s, tid, red, d = c["S"], c["tid"], c["red"], c["d"]
    assert per % 2 == 0  # a unit's tasks pair into SMQ's groups
    for i in range_constexpr(per):
        task = unit * per + i
        more = i + 1 < per
        gemv_fp8_mfmas(c, HIDDEN, c["xl"], c["xsl"], red, line_operands(c, gops))
        gpu.barrier()
        if const_expr(more):
            gops = shared_loads(c, unit, per, i + 1, up=False)
        gate = fx.Float32(0.0)
        if tid < ROWS * s:
            gate = row_sum(red, tid % ROWS, tid // ROWS)
        gpu.barrier()
        gemv_fp8_mfmas(c, HIDDEN, c["xl"], c["xsl"], red, line_operands(c, uops))
        gpu.barrier()
        if const_expr(more):
            uops = shared_loads(c, unit, per, i + 1, gate=False)
        if tid < ROWS * s:
            r = tid % ROWS
            t = tid // ROWS
            up = row_sum(red, r, t)
            v = fx.Float32(_silu_mul(bf16_round(gate), bf16_round(up)).to(fx.BFloat16))
            c["put"](c["smid"], t * d.sh_inter + task * ROWS + r, v)
            fx.ptr_store(v, c["pair"] + tid)
        gpu.barrier()
        if const_expr(i % 2 == 1):
            smid_quant(c, task, 0, s)
        gpu.barrier()


@flyc.jit
def smid_quant(c, task, t0, n):
    """Quantize odd shared task ``task``'s group of 32 columns (quantize_fp8) into SMQ / SMC."""
    tid, sh = c["tid"], c["d"].sh_inter
    assert c["d"].shared_tasks % 2 == 0  # tasks pair into groups
    if tid < n:
        t = plus(t0, tid)
        got = c["poll"](
            [(c["smid"], t * sh + (task - 1) * ROWS + r, 1) for r in range(ROWS)]
        )
        vals = [got[r][0].bitcast(fx.Float32) for r in range(ROWS)] + [
            fx.ptr_load(c["pair"] + (tid * ROWS + r)) for r in range(ROWS)
        ]
        amax = abs(vals[0])
        for y in vals[1:]:
            amax = fx.max(amax, abs(y))
        # vLLM's down_proj input quant (mxfp8_e4m3_quantize)
        code = vllm_mx_code(amax)
        inv = ((254 - code) << 23).bitcast(fx.Float32)
        g = task // 2
        for w in range_constexpr(8):
            word = fp8_pack4(*[clamp_fp8(vals[4 * w + i] * inv) for i in range(4)])
            c["put_words"](c["smq"], t * (sh // 4) + g * 8 + w, [word])
        c["put_words"](c["smc"], t * (sh // 32) + g, [code])


# ---------------------------------------------------------------- routed ug
@flyc.jit
def gemv_fp4_pair(c, w, ws, e, n_rows, k, rg0, ks, xl, xsl, scale_cols, col):
    """Run tiles rg0 and rg0 + 1 of expert e's MXFP4 weight against 16 MXFP8 rows over K slice ``ks``."""
    lane, wave = c["lane"], c["wave"]
    sl = c["wsl"] + wave * wsl_words(c["d"])
    slices = c["rs"].ug_k_slices
    rounds = ug_rounds(k, ks, slices)
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
    # rounds whose loads are in flight past the one computing; TP8's ug tasks outnumber
    # the CTAs, so the CTAs that run two stream each at what loads they keep in flight
    ahead = slices if c["d"].tp >= 8 else slices // 2
    ops = [
        fp4_pair_loads(c, w, ws, e, n_rows, k, rg0, scale_cols, *rounds[q])
        for q in range(min(ahead, len(rounds)))
    ]
    for r in range_constexpr(len(rounds)):
        sc0, st0, n, sc_steps = rounds[r]
        sv, avs = ops[r]
        fx.ptr_store(sv, sl + lane * (sc_steps // 2))
        sas = [
            [
                lds_u8(
                    sl,
                    scale_index(
                        t * 16 + lane % 16, (st0 + i) * 4 + lane // 16, scale_cols
                    )
                    - 128 * sc0,
                )
                for i in range(n)
            ]
            for t in range(2)
        ]
        accs = fp4_pair_mfma(c, k, xl, xsl, st0, n, avs, sas, accs, col)
        if const_expr(r + ahead < len(rounds)):
            ops.append(
                fp4_pair_loads(
                    c, w, ws, e, n_rows, k, rg0, scale_cols, *rounds[r + ahead]
                )
            )
    return fx.Vector.from_elements(
        [accs[t][q] for t in range(2) for q in range(4)], fx.Float32
    )


def ug_rounds(k, ks, slices):
    """Return K slice ``ks``'s rounds (first scale step loaded, first step, steps, scale steps loaded).

    Halves: the 8-step scale blocks 2 r + ks, an odd last block split 4 + 4. Quarters: steps
    8 i + 2 ks and + 1 of each block i, a round loading only their scales (the shuffled
    layout keeps 2 steps' together).
    """
    blocks = k // 128 // 8
    if slices == 4:
        return [(fx.Int32(8 * i) + ks * 2,) * 2 + (2, 2) for i in range(blocks)]
    assert slices == 2
    rounds = [
        (fx.Int32(16 * r) + ks * 8, fx.Int32(16 * r) + ks * 8, 8, 8)
        for r in range(blocks // 2)
    ]
    if blocks % 2:
        last = (blocks - 1) * 8
        rounds.append((fx.Int32(last), fx.Int32(last) + ks * 4, 4, 8))
    return rounds


def fp4_pair_loads(c, w, ws, e, n_rows, k, rg0, scale_cols, sc0, st0, n, sc_steps):
    """Issue a round's loads for ``gemv_fp4_pair``: scales and both tiles' weight operands."""
    lane = c["lane"]
    block = (e * n_rows + rg0 * 16) // 32 * (scale_cols * 8)
    words = sc_steps // 2
    sv = bo.buffer_load(
        rsrc(ws),
        block + 32 * sc0 + lane * words,
        vec_width=words,
        dtype=T.i32,
        cache_modifier=CM_NT,
    )
    sv = fx.Vector(sv) if words > 1 else fx.Int32(sv)
    return sv, [fp4_tile_weights(c, w, e, n_rows, k, rg0 + t, st0, n) for t in range(2)]


def scale_block_loads(c, ws, first_row, scale_cols):
    """Issue the 16-byte loads of the 32-row E8M0 block holding ``first_row``."""
    lane = c["lane"]
    words = scale_cols * 8
    block = first_row // 32 * words
    return [
        fx.Vector(
            bo.buffer_load(
                rsrc(ws),
                block + fx.min(256 * i + lane * 4, words - 4),
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_NT,
            )
        )
        for i in range((words + 255) // 256)
    ]


def down_scale_words(d) -> int:
    """Return a down tile's scale block words in LDS."""
    return down_lds_words(d.down_scale_cols * 8)


def wsl_words(d) -> int:
    """Return a wave's LDS scale words."""
    return max(256, DOWN_R_MAX * down_scale_words(d))


def scale_block_store(c, svs, sl):
    """Store ``scale_block_loads``' words into this wave's LDS block ``sl``."""
    lane = c["lane"]
    for i in range_constexpr(len(svs)):
        fx.ptr_store(svs[i], sl + (256 * i + lane * 4))


def lds_scales(sl, local_row, lane, st0, blk, scale_cols):
    """Read K steps st0 .. st0 + blk's scale bytes of this lane's row from LDS."""
    out, word = [], None
    for i in range(blk):
        idx = scale_index(local_row, (st0 + i) * 4 + lane // 16, scale_cols)
        if (st0 + i) % 2 == 0 or word is None:
            word = fx.ptr_load(sl + idx // 4)
        out.append((word >> (idx % 4 * 8)) & 0xFF)
    return out


def lds_u8(ptr, i):
    return (fx.ptr_load(ptr + i // 4) >> (i % 4 * 8)) & 0xFF


def fp4_tile_weights(c, w, e, n_rows, k, rg, st0, blk, k_real=None):
    """Issue the weight loads of expert e's tile rg, K steps st0 .. st0 + blk."""
    lane = c["lane"]
    base = e * n_rows * (k // 2) // 4  # dwords: expert e
    out = []
    for i in range_constexpr(blk):
        past = k_real is not None and ((st0 + i) * 128 + 96) >= k_real
        if const_expr(past):
            real = (st0 + i) * 128 + lane // 16 * 32 < k_real
            at = real.select(lane * 4, lane % 16 * 4)
        else:
            at = lane * 4
        v = fp4_tile_load(rsrc(w), base, rg, k, st0 + i, at)
        if const_expr(past):
            v = real.select(v, fx.Vector.filled(4, 0, fx.Int32))
        out.append(v)
    return out


def fp4_pair_mfma(c, k, xl, xsl, st0, n, avs, sas, accs, col):
    """Chain ``accs`` (two tiles) through ``n`` K steps against the MXFP8 rows in LDS."""
    lane = c["lane"]
    x_row = lds_row(k // 4)
    s_row = lds_row(k // 32)
    j = lane // 16
    accs = list(accs)
    for i in range_constexpr(n):
        bv = fp8_operand(
            [
                fx.ptr_load(
                    xl + (col * x_row + (st0 + i) * 32 + 16 * h + j * 4),
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
                for h in range(2)
            ]
        )
        sb = fx.ptr_load(xsl + (col * s_row + (st0 + i) * 4 + j))
        for t in range_constexpr(2):
            accs[t] = mfma_scaled(avs[t][i], bv, accs[t], sas[t][i], sb, FP4, FP8)
    return accs


def fp8_operand(halves):
    """Pack a lane's MXFP8 MFMA operand of a K step from its two 16-byte halves."""
    return fx.Vector.from_elements(
        [h[d] for h in halves for d in range(4)],
        fx.Int32,
    )


def down_lds_words(n):
    """Return a down wave's LDS block of n words."""
    return -(-n // 256) * 256


def st_dev(v, region, i):
    """Store v at word i of scratch ``region`` at device scope."""
    bo.buffer_store(v, rsrc(region.value), i, cache_modifier=CM_DEV)


@flyc.jit
def take_ug_task(c):
    """Take this CTA's next ug task from the launch queue."""
    if c["tid"] == 0:
        at = c["ugq"].value + fx.Int64(c["tag"] * 4)
        ptr = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), at)
        task = fx.llvm.atomic_add(ptr, fx.Int32(1), syncscope="agent")
        fx.ptr_store(task, c["tab"] + c["rs"].queue0)
    gpu.barrier()
    return fx.ptr_load(c["tab"] + c["rs"].queue0)


@flyc.jit
def stage_ug(c, task):
    """Run one ug task for a single token tile: GEMV, silu x up, MXFP8 requant into MID."""
    s, tid, lane, tab = c["S"], c["tid"], c["lane"], c["tab"]
    rs = c["rs"]
    ug_parts = rs.ug_parts
    u = task // ug_parts
    if u < c["rs"].n_union(tab, s):
        e = c["rs"].union_expert(tab, s, u)
        # the slot's picks, a column each (a column past them repeats the last)
        first = c["rs"].slot_first(tab, u)
        count = c["rs"].slot_first(tab, u + 1) - first
        pick = c["rs"].pick_at(tab, first + fx.min(lane % 16, count - 1))
        ug_pass(c, e, task % ug_parts * rs.ug_groups, first, count, pick // rs.topk)
        publish(c["put"], c["ugf"], task, 1, tid == 0)
    gpu.barrier()


def ug_wave_pair(c, part0):
    """Return this wave's share of an ug task: (group, gate tile, K slice, in real width)."""
    wave, slices = c["wave"], c["rs"].ug_k_slices
    p = wave // (2 * slices)
    b = (part0 + p) * 2 + wave % 2
    return p, 2 * b, wave // 2 % slices, part0 + p < c["d"].inter_real // UG_PART


def ug_red_slot(rs, p, bb, ks, t):
    """Return RED's 64-lane slot of an ug task's partial."""
    return ((p * 2 + bb) * rs.ug_k_slices + ks) * 2 + t


def pairwise_sum(vs):
    """Sum ``vs`` as a balanced tree, neighbours first: (v0 + v1) + (v2 + v3)."""
    while len(vs) > 1:
        vs = [vs[i] + vs[i + 1] for i in range(0, len(vs), 2)]
    return vs[0]


def ug_tile_task(c, task):
    """Return ug task ``task``'s expert, first group, first pick and pick count."""
    tab, rs, s = c["tab"], c["rs"], c["S"]
    ug_parts = rs.ug_parts
    tile = task // ug_parts
    u = rs.tile_slot(tab, tile)
    first = mplan.tile_pick0(rs.slot_first(tab, u), tile, rs.tile_first(tab, u))
    count = rs.slot_first(tab, u + 1) - first
    return rs.union_expert(tab, s, u), task % ug_parts * rs.ug_groups, first, count


@flyc.jit
def stage_ug_tile(c, task, total, placed=BLOCKS):
    """Run ug task ``task`` of ``total`` for one pick tile, then the next queued task
    (tasks past the ``placed`` first round's come from the queue)."""
    tid, lane = c["tid"], c["lane"]
    e, part0, first, count = ug_tile_task(c, task)
    gather_x8r(c, first, count)
    ug_pass(c, e, part0, first, count, fx.min(lane % 16, count - 1))
    nxt = (total > placed).select(take_ug_task(c) + placed, total)
    # the epilogue's MID stores done before the flag
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if tid == 0:
        c["put"](c["ugf"], task, 1)
    return nxt


@flyc.jit
def ug_pass(c, e, part0, first, count, col):
    """Run an ug task's GEMV and epilogue for the slot's picks first .. first + min(count, 16)."""
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    a, d, rs = c["args"], c["d"], c["rs"]
    p, rg0, ks, real = ug_wave_pair(c, part0)
    # a group in the padding has zero weights: skip its GEMV, still write its zero MID
    acc = fx.Vector.filled(8, 0.0, fx.Float32)
    if real:
        acc = gemv_fp4_pair(
            c,
            a["w13"],
            a["w13_s"],
            e,
            2 * d.inter,
            HIDDEN,
            rg0,
            ks,
            c["xl"],
            c["xsl"],
            HIDDEN // 32,
            col,
        )
    for t in range_constexpr(2):
        slot = ug_red_slot(rs, p, wave % 2, ks, t)
        fx.ptr_store(
            fx.Vector.from_elements([acc[4 * t + q] for q in range(4)], fx.Float32),
            red + (slot * 64 + lane) * 4,
        )
    gpu.barrier()
    # thread (p, j, i): group p, pick j, intermediate column 32 part + i
    cols = rs.tile_picks
    for pas in range_constexpr(0, rs.ug_groups * cols * UG_PART, THREADS):
        ug_epilogue(c, part0, pas + tid, first, count)


@flyc.jit
def load_x8_rows(c, words_mb, codes_mb, xl, xsl, token_of, live, ahead=False):
    """Wait on each token's X8RDY, then load its MXFP8 row into LDS. ``ahead``: every
    load issued before the first store (a row past ``live`` reads the last row's), so the
    loads overlap instead of a round trip each."""
    tid = c["tid"]
    if tid < TILE:
        c["poll"]([(c["x8rdy"], token_of(fx.min(tid, live - 1)) * FLAG_STRIDE, 1)])
    gpu.barrier()
    if const_expr(ahead):
        parts = ((words_mb, X8_WORDS, xl), (codes_mb, HIDDEN // 32, xsl))
        got = []
        for mb, width, dst in parts:
            quads = width // 4
            for i in range_constexpr(-(-TILE * quads // THREADS)):
                q = tid + THREADS * i
                row = fx.min(q // quads, live - 1)
                v = fx.Vector(
                    bo.buffer_load(
                        rsrc(c[mb].value),
                        token_of(row) * width + q % quads * 4,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
                got.append((q, quads, width, dst, v))
        for q, quads, width, dst, v in got:
            row = q // quads
            if (q < TILE * quads) & (row < live):
                fx.ptr_store(v, dst + (row * lds_row(width) + q % quads * 4))
    else:
        for mb, width, dst in ((words_mb, X8_WORDS, xl), (codes_mb, HIDDEN // 32, xsl)):
            quads = width // 4
            for i in range_constexpr(-(-TILE * quads // THREADS)):
                q = tid + THREADS * i
                row = q // quads
                if (q < TILE * quads) & (row < live):
                    v = fx.Vector(
                        bo.buffer_load(
                            rsrc(c[mb].value),
                            token_of(row) * width + q % quads * 4,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CM_DEV,
                        )
                    )
                    fx.ptr_store(v, dst + (row * lds_row(width) + q % quads * 4))
    gpu.barrier()


def gather_x8r(c, first, count):
    """Load the X8R rows of the slot's picks first .. first + min(count, 16) into LDS."""
    tab, topk = c["tab"], c["rs"].topk

    def token(j):
        return c["rs"].pick_at(tab, first + fx.min(j, count - 1)) // topk

    load_x8_rows(c, "x8r", "x8rs", c["x8rl"], c["x8rsl"], token, fx.min(count, TILE))


@flyc.jit
def ug_epilogue(c, part0, idx, first, count):
    """Quantize thread ``idx``'s silu x up value into MID, its group's scale code into MIDS."""
    lane, red, d, rs = c["lane"], c["red"], c["d"], c["rs"]
    cols = rs.tile_picks
    if idx < rs.ug_groups * cols * UG_PART:
        p = idx // (cols * UG_PART)
        part = part0 + p
        t = idx % (cols * UG_PART) // UG_PART
        i = idx % UG_PART
        tile = i // 16
        r = i % 16
        at = (16 * (r // 4) + t) * 4 + r % 4
        g, up = [
            pairwise_sum(
                [
                    fx.ptr_load(red + ug_red_slot(rs, p, tile, ks, t) * 64 * 4 + at)
                    for ks in range(rs.ug_k_slices)
                ]
            )
            for t in range(2)
        ]
        gc = fx.min(g, fx.Float32(LIMIT))
        uc = fx.max(fx.min(up, fx.Float32(LIMIT)), fx.Float32(-LIMIT))
        sig = hw_rcp(fx.Float32(1.0) + hw_exp2(gc * fx.Float32(-LOG2E)))
        # stage-2 input quant (fused_mx_quant_moe_sort): amax floored 1e-10, ceil code, RNE
        v = bf16_round(gc * sig * uc)
        amax = fx.max(butterfly(abs(v), (1, 2, 4, 8, 16), fx.max), fx.Float32(1e-10))
        code = code_ceil(amax * fx.Float32(1.0 / FP8_MAX))
        q8 = clamp_fp8(v * rcp_pow2(code))
        nb = [
            lane_gather(q8.bitcast(fx.Int32), fx.min(lane + q, 63)).bitcast(fx.Float32)
            for q in range(1, 4)
        ]
        # 4 threads' bytes -> one word
        word = fp8_pack4(q8, *nb)
        row = first + t
        if (i % 4 == 0) & (t < count):
            st_dev(word, c["mid"], row * d.mid_words + part * 8 + i // 4)
        if (i == 0) & (t < count):
            st_dev(code, c["mids"], mid_code_index(d, row, part))


# ---------------------------------------------------------------- down
@flyc.jit
def stage_down(c, tasks):
    """Run the CTA's down tasks: routed experts of U, the shared expert, their sum pushed to every rank."""
    s, tab, d = c["S"], c["tab"], c["d"]
    nu = c["rs"].n_union(tab, s)
    # slots of U a round: the loads of a round stay the same
    slots = DOWN_R_MAX // len(tasks)
    per_round = WAVES * slots
    rounds = (nu + per_round - 1) // per_round
    # the shared expert's down projection first, its input ready long before the routed
    # results: its weights, then its rows into LDS, then (where both fit in registers)
    # round 0's flags and weights, in flight through its MFMAs
    early = down_round0_early(d)
    shops = down_shared_loads(c, tasks)
    r0 = None
    for t0, nn in token_tiles(s):
        load_smid_tile(c, t0, nn, d.sh_inter // 32)
        if const_expr(early and r0 is None):
            r0 = down_round_loads(c, tasks, 0, slots, nu)
        down_shared_tile(c, tasks, shops, t0, nn)
    if const_expr(early):
        down_round(c, tasks, 0, slots, nu, r0)
    # past the shared down, in the rounds' loop: the compiler hoists no round's loads above it
    for rnd in range(1 if early else 0, rounds, 1):
        down_round(c, tasks, rnd, slots, nu, down_round_loads(c, tasks, rnd, slots, nu))
    gpu.barrier()
    for t0, nn in token_tiles(s):
        for j in range_constexpr(len(tasks)):
            down_combine(c, tasks[j], j, t0, nn)


def down_round0_early(d) -> bool:
    """Whether down round 0's weights go out under the shared down's MFMAs: where they fit
    in registers beside the shared down's, a routed intermediate of at most
    ``DOWN_EARLY_STEPS`` K steps."""
    return d.inter // 128 <= DOWN_EARLY_STEPS


def down_round_loads(c, tasks, rnd, slots, nu):
    """Issue down round ``rnd``'s ug flags' first loads, then its weights: (flags, first
    loads, scales, weights)."""
    wave = c["wave"]
    us = [wave + WAVES * (slots * rnd + i) for i in range(slots)]
    ucs = [fx.min(u, nu - 1) for u in us]
    # wait only on this round's slots' ug tasks; their flags' first loads go out ahead of
    # the round's weights (loads return in issue order: behind them, a flag set long
    # before would wait for every weight)
    flags = [(c["ugf"], f, 1) for f in down_ug_flags(c, ucs)]
    first = c["poll_issue"](flags)
    svs, avs, es = down_weights(
        c, tasks, rnd, slots, nu, weights=c["d"].inter // 128 < PIPE_MIN_STEPS
    )
    return flags, first, svs, avs, es


@flyc.jit
def down_round(c, tasks, rnd, slots, nu, loads):
    """Run down round ``rnd`` on ``down_round_loads``' loads once its ug flags are set."""
    s, wave, tab, d = c["S"], c["wave"], c["tab"], c["d"]
    n = len(tasks)
    sl = c["wsl"] + wave * wsl_words(d)
    sw = down_scale_words(d)
    flags, first, svs, avs, es = loads
    us = [wave + WAVES * (slots * rnd + i) for i in range(slots)]
    ucs = [fx.min(u, nu - 1) for u in us]
    firsts = [c["rs"].slot_first(tab, u) for u in ucs]
    c["poll_wait"](flags, first)
    counts = [c["rs"].slot_first(tab, u + 1) - f for u, f in zip(ucs, firsts)]
    mids = [mid_operands(c, f, k) for f, k in zip(firsts, counts)]
    for q in range_constexpr(len(svs)):
        scale_block_store(c, svs[q], sl + q * sw)
    for i in range_constexpr(slots):
        for j in range_constexpr(n):
            if const_expr(d.inter // 128 >= PIPE_MIN_STEPS):
                wptr = fx.recast_iter(fx.Int32, c["red"]) + c["wave"] * 512
                down_mfma_pipelined(
                    c,
                    j,
                    tasks[j],
                    sl + (j * slots + i) * sw,
                    mids[i],
                    firsts[i],
                    counts[i],
                    es[j * slots + i],
                    us[i] < nu,
                    wptr,
                )
            else:
                down_mfma(
                    c,
                    j,
                    tasks[j],
                    sl + (j * slots + i) * sw,
                    mids[i],
                    firsts[i],
                    counts[i],
                    avs[j * slots + i],
                    us[i] < nu,
                )
        # a slot of more than 16 picks: its next pick tile's rows
        if const_expr(s > TILE):
            for j0 in range_constexpr(TILE, s, TILE):
                if j0 < counts[i]:
                    more = mid_operands(c, firsts[i] + j0, counts[i] - j0)
                    for j in range_constexpr(n):
                        if const_expr(d.inter // 128 >= PIPE_MIN_STEPS):
                            wptr = fx.recast_iter(fx.Int32, c["red"]) + c["wave"] * 512
                            down_mfma_pipelined(
                                c,
                                j,
                                tasks[j],
                                sl + (j * slots + i) * sw,
                                more,
                                firsts[i] + j0,
                                counts[i] - j0,
                                es[j * slots + i],
                                us[i] < nu,
                                wptr,
                            )
                        else:
                            down_mfma(
                                c,
                                j,
                                tasks[j],
                                sl + (j * slots + i) * sw,
                                more,
                                firsts[i] + j0,
                                counts[i] - j0,
                                avs[j * slots + i],
                                us[i] < nu,
                            )


@flyc.jit
def take_down_rank(c):
    """Return this CTA's arrival rank at the down stage."""
    if c["tid"] == 0:
        at = c["dq"].value + fx.Int64(c["tag"] * 4)
        ptr = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), at)
        rank = fx.llvm.atomic_add(ptr, fx.Int32(1), syncscope="agent")
        fx.ptr_store(rank, c["tab"] + c["rs"].queue0)
    gpu.barrier()
    return fx.ptr_load(c["tab"] + c["rs"].queue0)


def down_weights(c, tasks, rnd, slots, nu, weights=True):
    """Issue ``stage_down`` round ``rnd``'s scale and weight loads; a slot past U reloads the last."""
    s, wave, tab, a, d = c["S"], c["wave"], c["tab"], c["args"], c["d"]
    us = [wave + WAVES * (slots * rnd + i) for i in range(slots)]
    es = [c["rs"].union_expert(tab, s, fx.min(u, nu - 1)) for u in us]
    svs = [
        scale_block_loads(c, a["w2_s"], e * HIDDEN + task * 16, d.down_scale_cols)
        for task in tasks
        for e in es
    ]
    all_es = [e for task in tasks for e in es]
    avs = (
        [
            fp4_tile_weights(
                c, a["w2"], e, HIDDEN, d.inter, task, 0, d.inter // 128, d.inter_real
            )
            for task in tasks
            for e in es
        ]
        if weights
        else []
    )
    return svs, avs, all_es


def mid_operands(c, first, count):
    """Load the MFMA B operands of picks first .. first + min(count, 16) from MID into registers."""
    lane, d = c["lane"], c["d"]
    j = lane // 16
    row = first + fx.min(lane % 16, count - 1)
    steps = d.inter // 128
    # a constant offset after an opaque lane word folds into the immediate (no extra VGPR)
    lane_word = fresh(row * d.mid_words + j * 4)
    bvs = []
    for st in range_constexpr(steps):
        halves = []
        for h in range_constexpr(2):
            v = fx.Vector(
                bo.buffer_load(
                    rsrc(c["mid"].value),
                    lane_word + (st * 32 + 16 * h),
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
            if const_expr(st * 128 + 64 * h + 48 >= d.inter_real):
                # MID past the real intermediate is stale: zero it, as NaN * a zero weight is NaN
                past = st * 128 + 64 * h + 16 * j >= d.inter_real
                v = past.select(fx.Vector.filled(4, 0, fx.Int32), v)
            halves.append(v)
        bvs.append(fp8_operand(halves))
    # this lane's codes, one a K step, contiguous in MIDS: 4 a load
    base = mid_code_index(d, row, j)
    sbs = []
    for w0 in range_constexpr(0, steps, 4):
        n = min(4, steps - w0)
        v = bo.buffer_load(
            rsrc(c["mids"].value),
            base + w0,
            vec_width=n,
            dtype=T.i32,
            cache_modifier=CM_DEV,
        )
        if const_expr(n == 1):
            sbs.append(fx.Int32(v))
        else:
            v = fx.Vector(v)
            sbs += [v[k] for k in range(n)]
    for st in range_constexpr(steps):
        if const_expr((st + 1) * 128 > d.inter_real):
            # a group past the real intermediate has no code written either
            past = (4 * st + j) * 32 >= d.inter_real
            sbs[st] = past.select(fx.Int32(UNIT_SCALE), sbs[st])
    return bvs, sbs


def mid_chunk_operands(c, first, count, st0, n):
    """``mid_operands`` of K steps st0 .. st0 + n, a column past the picks reading past the
    buffer's range (zeros, no memory request) instead of the last pick again."""
    lane, d, rs = c["lane"], c["d"], c["rs"]
    j = lane // 16
    row = first + fx.min(lane % 16, count - 1)
    mid_bytes = rs.picks * d.mid_words * 4
    # a constant offset after an opaque lane word folds into the immediate (no extra VGPR)
    lane_word = (lane % 16 < count).select(
        row * d.mid_words + j * 4, fx.Int32(mid_bytes // 4)
    )
    lane_word = fresh(lane_word)
    bvs = []
    for st in range_constexpr(st0, st0 + n):
        halves = []
        for h in range_constexpr(2):
            v = fx.Vector(
                bo.buffer_load(
                    rsrc(c["mid"].value, mid_bytes),
                    lane_word + (st * 32 + 16 * h),
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
            if const_expr(st * 128 + 64 * h + 48 >= d.inter_real):
                # MID past the real intermediate is stale: zero it, as NaN * a zero weight is NaN
                past = st * 128 + 64 * h + 16 * j >= d.inter_real
                v = past.select(fx.Vector.filled(4, 0, fx.Int32), v)
            halves.append(v)
        bvs.append(fp8_operand(halves))
    # this lane's codes, one a K step, contiguous in MIDS: 4 a load
    base = mid_code_index(d, row, j)
    mids_bytes = rs.picks * (d.inter // 32) * 4
    base = (lane % 16 < count).select(base, fx.Int32(mids_bytes // 4))
    sbs = []
    for w0 in range_constexpr(st0, st0 + n, 4):
        m = min(4, st0 + n - w0)
        v = bo.buffer_load(
            rsrc(c["mids"].value, mids_bytes),
            base + w0,
            vec_width=m,
            dtype=T.i32,
            cache_modifier=CM_DEV,
        )
        if const_expr(m == 1):
            sbs.append(fx.Int32(v))
        else:
            v = fx.Vector(v)
            sbs += [v[k] for k in range(m)]
    for st in range_constexpr(st0, st0 + n):
        if const_expr((st + 1) * 128 > d.inter_real):
            # a group past the real intermediate has no code written either
            past = (4 * st + j) * 32 >= d.inter_real
            sbs[st - st0] = past.select(fx.Int32(UNIT_SCALE), sbs[st - st0])
    return bvs, sbs


def mid_code_index(d, row, group):
    """Return the MIDS word of pick row ``row``'s MXFP8 group ``group``."""
    steps = d.inter // 128
    return row * (d.inter // 32) + group % 4 * steps + group // 4


def down_ug_flags(c, ucs):
    """Return this lane's ug flags of a down round's slots."""
    rs = c["rs"]
    ug_parts = rs.ug_parts
    per_slot = rs.slot_tiles * ug_parts if rs.multi else ug_parts
    n = len(ucs) * per_slot
    return [
        _down_ug_flag(c, ucs, fx.min(c["lane"] + 64 * j, n - 1), per_slot)
        for j in range(-(-n // 64))
    ]


def _down_ug_flag(c, ucs, f, per_slot):
    rs, tab = c["rs"], c["tab"]
    ug_parts = rs.ug_parts
    mine = ucs[0]
    for i in range_constexpr(1, len(ucs)):
        mine = (f // per_slot == i).select(ucs[i], mine)
    if const_expr(not rs.multi):
        return mplan.ug_flag(mine, f % ug_parts, ug_parts)
    tile0 = rs.tile_first(tab, mine)
    tiles = rs.tile_first(tab, mine + 1) - tile0
    return mplan.ug_flag(
        mplan.polled_tile(tile0, tiles, f % per_slot // ug_parts),
        f % ug_parts,
        ug_parts,
    )


def down_shared_loads(c, tasks):
    """Issue the shared expert's down weights of ``tasks``' rows."""
    a, d = c["args"], c["d"]
    return [
        gemv_fp8_loads(c, a["sw2"], a["sw2_s"], d.sh_inter, task, row_major=True)
        for task in tasks
    ]


@flyc.jit
def down_shared_tile(c, tasks, shops, t0, nn):
    """The shared expert's down projection of ``tasks``' rows for tokens t0 .. t0 + nn into
    LDS, their rows in LDS (``load_smid_tile``)."""
    s, tid, red, d = c["S"], c["tid"], c["red"], c["d"]
    for j in range_constexpr(len(tasks)):
        gemv_fp8_mfmas(
            c, d.sh_inter, c["shared_xl"], c["shared_xsl"], red, shops[j], rows=nn
        )
        gpu.barrier()
        if tid < ROWS * nn:
            v = row_sum(red, tid % ROWS, tid // ROWS)
            at = (j * s + plus(t0, tid // ROWS)) * ROWS + tid % ROWS
            fx.ptr_store(bf16_round(v).bitcast(fx.Int32), c["sdl"] + at)
        gpu.barrier()


@flyc.jit
def down_combine(c, task, j, t0, n, polled=False):
    """Down task ``task`` for tokens t0 .. t0 + n: routed sum in top-k order plus shared, pushed to every rank
    (``polled``: the tile down's, its contributions polled from DXC, every (token, row) of the n
    tokens in one poll a thread)."""
    s, tid, d, tab = c["S"], c["tid"], c["d"], c["tab"]
    topk = c["rs"].topk
    if const_expr(not polled):
        if tid < ROWS * n:
            r = tid % ROWS
            tl = tid // ROWS
            t = plus(t0, tl)
            shared = fx.ptr_load(c["sdl"] + ((j * s + t) * ROWS + r)).bitcast(
                fx.Float32
            )
            # aiter's stage 2 rounds to bf16 at every add; here in top-k order
            routed = fx.Float32(0.0)
            for k in range_constexpr(topk):
                w = c["rs"].route_w(tab, s, t, k)
                v = contrib_load(c, j, (t * topk + k) * 16 + r)
                routed = bf16_round(routed + bf16_round(v * w))
            fx.ptr_store(bf16_round(routed + shared), c["pair"] + tid)
    else:
        per = -(-ROWS * n // THREADS)
        assert per * topk <= POLL_MAX
        # (token, row) i = tid + THREADS q of tokens t0 ..; a thread past them repeats the last
        idx = [fx.min(tid + THREADS * q, ROWS * n - 1) for q in range(per)]
        xs = c["poll"](
            [
                (
                    c["dxc"],
                    (task * c["rs"].picks + plus(t0, i // ROWS) * topk + k) * 16
                    + i % ROWS,
                    1,
                )
                for i in idx
                for k in range(topk)
            ]
        )
        for q in range_constexpr(per):
            i = idx[q]
            r = i % ROWS
            t = plus(t0, i // ROWS)
            shared = fx.ptr_load(c["sdl"] + ((j * s + t) * ROWS + r)).bitcast(
                fx.Float32
            )
            routed = fx.Float32(0.0)
            for k in range_constexpr(topk):
                w = c["rs"].route_w(tab, s, t, k)
                v = xs[q * topk + k][0].bitcast(fx.Float32)
                routed = bf16_round(routed + bf16_round(v * w))
            if tid + THREADS * q < ROWS * n:
                fx.ptr_store(bf16_round(routed + shared), c["pair"] + i)
    gpu.barrier()
    if tid < ROWS * n // 2:
        rp = tid % (ROWS // 2)
        tl = tid // (ROWS // 2)
        t = plus(t0, tl)
        v0 = fx.ptr_load(c["pair"] + (tl * ROWS + 2 * rp))
        v1 = fx.ptr_load(c["pair"] + (tl * ROWS + 2 * rp + 1))
        col = task * ROWS + 2 * rp
        own = c["own"]
        for p in range_constexpr(d.tp):
            dst = preg(c["peer_addr"](p), c["ffn_off"], "ffn")
            if const_expr(own is None):
                put_ffn(c, dst, p, t, s, col, v0, v1)
            else:
                # token parallel: to the row's owner alone, at its row there
                if t // own == p:
                    pair = region_pair(c["rank"], t - p * own, own, col)
                    c["put_bf"](dst, 2 * pair, [v0, v1])
    gpu.barrier()


# ---------------------------------------------------------------- tile down
@flyc.jit
def stage_down_groups(c):
    """The down as units (group of ``DOWN_GROUP`` row tiles, pick tile), every group's units in turn
    dealt over the CTAs in ranges (``down_range``); wave w runs its CTA's units w, w + WAVES, ..,
    each as K chunks of ``DOWN_CHUNK`` steps, a chunk's weights, scales and MID issued
    ``down_ahead`` chunks before its MFMAs, once every ug flag of the step is seen. Contributions go
    to DXC; CTA b runs the shared down of row tile b (and b + BLOCKS) first and sums the tile once
    its contributions land."""
    s, tab, d, rs, wave, tid, bid = (
        c["S"],
        c["tab"],
        c["d"],
        c["rs"],
        c["wave"],
        c["tid"],
        c["bid"],
    )
    assert DOWN_TASKS % DOWN_GROUP == 0 and DOWN_GROUP % 2 == 0
    n_tiles = rs.tile_first(tab, rs.n_union(tab, s))
    lo, hi = down_range(n_tiles, bid, d.tp)
    two = bid < DOWN_TASKS - BLOCKS
    if two:
        down_shared_all(c, [bid, BLOCKS + bid])
    else:
        down_shared_all(c, [bid])
    # every ug flag of the step: the units' MID loads then wait on nothing but themselves
    n_flags = n_tiles * rs.ug_parts
    c["poll"](
        [
            (c["ugf"], fx.min(tid + THREADS * k, n_flags - 1), 1)
            for k in range(-(-rs.max_tiles * rs.ug_parts // THREADS))
        ]
    )
    gpu.barrier()
    chunks = down_chunks(d)
    ahead = down_ahead(d)
    nc = len(chunks)

    def loads(i, q, pipe):
        return down_chunk_loads(c, n_tiles, hi, lo + wave + WAVES * i, chunks, q, pipe)

    pipe = []
    for q in range_constexpr(ahead):
        pipe = pipe + [loads(q // nc, q % nc, pipe)]
    for i in range(0, (hi - lo - wave + WAVES - 1) // WAVES, 1):
        accs = [
            [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(DOWN_CHAINS)]
            for _ in range(DOWN_GROUP)
        ]
        for q in range_constexpr(nc):
            unit, ws, svs, mid = pipe[0]
            nq = q + ahead
            pipe = pipe[1:] + [loads(i + nq // nc, nq % nc, pipe)]
            rocdl.sched_barrier(0)
            accs = down_chunk_mfma(chunks[q], ws, svs, mid, accs)
        down_unit_store(c, unit, accs)
    gpu.barrier()
    if two:
        down_sum_tiles(c, [bid, BLOCKS + bid])
    else:
        down_sum_tiles(c, [bid])


@flyc.jit
def down_shared_all(c, tasks):
    """The shared down of row tiles ``tasks`` for every token, into LDS slots 0, 1, .."""
    s, d = c["S"], c["d"]
    shops = down_shared_loads(c, tasks)
    for t0, nn in token_tiles(s):
        load_smid_tile(c, t0, nn, d.sh_inter // 32)
        down_shared_tile(c, tasks, shops, t0, nn)


@flyc.jit
def down_sum_tiles(c, tasks):
    """``down_combine`` of row tiles ``tasks`` over every token (their shared downs in LDS slots
    0, 1, ..), their contributions polled from DXC."""
    for j in range_constexpr(len(tasks)):
        down_combine(c, tasks[j], j, 0, c["S"], polled=True)


def down_range(n_tiles, bid, tp):
    """CTA bid's units [lo, hi) of the tile down's ``DOWN_GROUPS`` x n_tiles: ranges in proportion
    to ``DOWN_SHARE[tp]``, the CTAs summing two row tiles first."""
    w2, w1 = DOWN_SHARE[tp]
    n2 = DOWN_TASKS - BLOCKS
    total = DOWN_GROUPS * n_tiles
    weight = w2 * n2 + w1 * (BLOCKS - n2)

    def start(b):
        w = w2 * fx.min(b, n2) + w1 * fx.max(b - n2, 0)
        return total * w // weight

    return start(bid), start(bid + 1)


def down_chunks(d):
    """A unit's K chunks (first step, steps), ``DOWN_CHUNK`` steps at most."""
    steps = d.inter // 128
    return [(st0, min(DOWN_CHUNK, steps - st0)) for st0 in range(0, steps, DOWN_CHUNK)]


def down_ahead(d) -> int:
    """The tile down's chunks in flight past the one computing: ``DOWN_INFLIGHT`` of weights a CU."""
    st = min(DOWN_CHUNK, d.inter // 128)
    return -(-DOWN_INFLIGHT // (WAVES * DOWN_GROUP * ROWS * 64 * st))


def down_unit(c, n_tiles, hi, k):
    """Unit k (a unit past ``hi`` is the CTA's last again, or unit 0 where the CTA has none):
    (group, first pick, picks, live, expert)."""
    s, tab, rs = c["S"], c["tab"], c["rs"]
    kk = fx.max(fx.min(k, hi - 1), 0)
    g, p = kk // n_tiles, kk % n_tiles
    u = rs.tile_slot(tab, p)
    first = mplan.tile_pick0(rs.slot_first(tab, u), p, rs.tile_first(tab, u))
    count = fx.min(fx.Int32(TILE), rs.slot_first(tab, u + 1) - first)
    return g, first, count, k < hi, rs.union_expert(tab, s, u)


def down_chunk_loads(c, n_tiles, hi, k, chunks, q, pipe):
    """Issue unit k's weights of its group's row tiles, their scales and the MID of its K chunk q (a
    later chunk takes the unit from the chunk issued before it, last in ``pipe``): (unit, weights,
    scale words, MID)."""
    d, a = c["d"], c["args"]
    chunk = chunks[q]
    st0, n = chunk
    unit = pipe[-1][0] if q else down_unit(c, n_tiles, hi, k)
    g, first, count, _, e = unit
    t0 = DOWN_GROUP * g
    ws = [
        fp4_tile_weights(c, a["w2"], e, HIDDEN, d.inter, t0 + t, st0, n, d.inter_real)
        for t in range(DOWN_GROUP)
    ]
    svs = [down_scale_loads(c, e, t0 + t, chunk) for t in range(0, DOWN_GROUP, 2)]
    mid = mid_chunk_operands(c, first, count, st0, n)
    return unit, ws, svs, mid


def down_scale_loads(c, e, task, chunk):
    """Issue this lane's E8M0 scale words of expert e's row tile ``task`` (even) and the next for K
    chunk ``chunk``: a word a pair of K steps, holding both steps' scales of the lane's row in both
    tiles of their 32-row block (``scale_index``)."""
    lane, d = c["lane"], c["d"]
    st0, n = chunk
    block = (e * HIDDEN + task * 16) // 32 * (d.down_scale_cols * 8)
    return [
        fx.Int32(
            bo.buffer_load(
                rsrc(c["args"]["w2_s"]),
                block + 64 * i + lane,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CM_NT,
            )
        )
        for i in range(st0 // 2, (st0 + n - 1) // 2 + 1)
    ]


def down_chunk_mfma(chunk, ws, svs, mid, accs):
    """``down_mfma``'s chains of the group's row tiles over K chunk ``chunk``, the scales from
    ``down_scale_loads``' words (tile t: block t // 2, byte t % 2 of a step's half word)."""
    st0, n = chunk
    bvs, sbs = mid
    accs = [list(a) for a in accs]
    for i in range_constexpr(n):
        st = st0 + i
        h = st % DOWN_CHAINS
        for t in range_constexpr(DOWN_GROUP):
            word = svs[t // 2][st // 2 - st0 // 2]
            sa = (word >> (8 * (t % 2) + (st % 2) * 16)) & 0xFF
            accs[t][h] = mfma_scaled(ws[t][i], bvs[i], accs[t][h], sa, sbs[i], FP4, FP8)
    return accs


@flyc.jit
def down_unit_store(c, unit, accs):
    """A unit's contributions of its group's row tiles, each tile's chains summed in order, into
    DXC as tagged pairs."""
    lane, tab, rs = c["lane"], c["tab"], c["rs"]
    g, first, count, live, _ = unit
    jj = lane % 16
    pick = rs.pick_at(tab, first + fx.min(jj, count - 1))
    if live & (jj < count):
        for t in range_constexpr(DOWN_GROUP):
            acc = accs[t][0]
            for h in range_constexpr(1, DOWN_CHAINS):
                acc = acc + accs[t][h]
            at = ((DOWN_GROUP * g + t) * rs.picks + pick) * 16 + 4 * (lane // 16)
            # two pairs a store: 16 B, the widest buffer store
            for q in range_constexpr(0, 4, 2):
                c["put_words"](
                    c["dxc"],
                    at + q,
                    [acc[q].bitcast(fx.Int32), acc[q + 1].bitcast(fx.Int32)],
                )


def push_ffn_cell(c, t, s, col, vs):
    """Push row t's down sums of columns col .. col + 3 to every rank's FCELL, at this rank's
    cell (``seam.ffn_cell``)."""
    words = seam.cell_words(vs)
    at = seam.ffn_cell(c["rank"], t, s, col)
    for p in range_constexpr(c["d"].tp):
        dst = c["peer_addr"](p) + fx.Int64(c["fcell_off"])
        bo.buffer_store(words, rsrc(dst), at * 2, cache_modifier=CM_SYS)


def put_ffn(c, dst, p, t, s, col, v0, v1):
    """Push token t's down sums of columns col, col + 1 into rank p's FFN region ``dst``, at this
    rank's partial."""
    c["put_bf"](dst, 2 * region_pair(c["rank"], t, s, col), [v0, v1])


@flyc.jit
def down_mfma(c, j, task, sl, mid, first, count, av, live):
    """Run down task ``task``'s routed MFMA on one slot of U."""
    lane, tab, d = c["lane"], c["tab"], c["d"]
    sas = lds_scales(
        sl, task % 2 * 16 + lane % 16, lane, 0, d.inter // 128, d.down_scale_cols
    )
    jj = lane % 16
    col = fx.min(jj, count - 1)
    bvs, sbs = mid
    # the K steps on DOWN_CHAINS accumulators in turn, summed in order
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(DOWN_CHAINS)]
    for i in range_constexpr(len(av)):
        h = i % DOWN_CHAINS
        accs[h] = mfma_scaled(av[i], bvs[i], accs[h], sas[i], sbs[i], FP4, FP8)
    acc = accs[0]
    for h in range_constexpr(1, DOWN_CHAINS):
        acc = acc + accs[h]
    pick = c["rs"].pick_at(tab, first + col)
    for q in range_constexpr(4):
        r = 4 * (lane // 16) + q
        if live & (jj < count):
            contrib_store(c, j, pick * 16 + r, acc[q])


@flyc.jit
def down_mfma_pipelined(c, j, task, sl, mid, first, count, e, live, wptr):
    lane, tab, d = c["lane"], c["tab"], c["d"]
    sas = lds_scales(
        sl, task % 2 * 16 + lane % 16, lane, 0, d.inter // 128, d.down_scale_cols
    )
    jj = lane % 16
    col = fx.min(jj, count - 1)
    bvs, sbs = mid
    steps = d.inter // 128
    v = fp4_tile_weights(
        c, c["args"]["w2"], e, HIDDEN, d.inter, task, 0, 1, d.inter_real
    )[0]
    fx.ptr_store(v, wptr + lane * 4)
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(DOWN_CHAINS)]
    for i in range_constexpr(steps):
        if const_expr(i + 1 < steps):
            v = fp4_tile_weights(
                c, c["args"]["w2"], e, HIDDEN, d.inter, task, i + 1, 1, d.inter_real
            )[0]
            fx.ptr_store(v, wptr + ((i + 1) % 2) * 256 + lane * 4)
        av = fx.ptr_load(
            wptr + (i % 2) * 256 + lane * 4,
            result_type=fx.Vector.make_type(4, fx.Int32),
        )
        h = i % DOWN_CHAINS
        accs[h] = mfma_scaled(av, bvs[i], accs[h], sas[i], sbs[i], FP4, FP8)
    acc = accs[0]
    for h in range_constexpr(1, DOWN_CHAINS):
        acc = acc + accs[h]
    pick = c["rs"].pick_at(tab, first + col)
    for q in range_constexpr(4):
        r = 4 * (lane // 16) + q
        if live & (jj < count):
            contrib_store(c, j, pick * 16 + r, acc[q])


def contrib_store(c, j, i, v):
    """Task j's routed contribution word i (``[pick (t, k)][16 rows]`` f32 bits)."""
    fx.ptr_store(v.bitcast(fx.Int32), c["contrib"] + (j * c["rs"].picks * 16 + i))


def contrib_load(c, j, i):
    return fx.ptr_load(c["contrib"] + (j * c["rs"].picks * 16 + i)).bitcast(fx.Float32)


# ---------------------------------------------------------------- loaders


@flyc.jit
def load_smid_tile(c, t0, n, groups):
    """Load the shared expert's MXFP8 intermediate of tokens t0 .. t0 + n into LDS."""
    tid, words = c["tid"], c["d"].sh_inter // 4
    poll_copy(
        c,
        tid,
        THREADS,
        [
            (c["smq"], lambda u: plus(t0 * words, u), n * words, c["shared_xl"], words),
            (
                c["smc"],
                lambda u: plus(t0 * groups, u),
                n * groups,
                c["shared_xsl"],
                groups,
            ),
        ],
    )
    gpu.barrier()


# ---------------------------------------------------------------- reduce
@flyc.jit
def stage_reduce(c, task):
    """Sum columns ``RED_COLS`` task .. of the TP partials in rank order, fp32 -> bf16 -> ``out``."""
    s, tid = c["S"], c["tid"]
    for pas in range_constexpr(0, s * RED_COLS // 2, THREADS):
        reduce_pair(c, task, pas + tid)


@flyc.jit
def reduce_pair(c, task, idx):
    """Thread ``idx``'s column pair of token ``idx // (RED_COLS // 2)``."""
    s, tp = c["S"], c["d"].tp
    a = c["args"]
    if idx < s * RED_COLS // 2:
        t = idx // (RED_COLS // 2)
        col = task * RED_COLS + 2 * (idx % (RED_COLS // 2))
        own = preg(c["sym"], c["ffn_off"], "ffn")
        acc0, acc1 = sum_partials(
            c["poll"], own, lambda src: region_pair(src, t, s, col), tp
        )
        bo.buffer_store(acc0.to(fx.BFloat16), rsrc(a["out"]), t * HIDDEN + col)
        bo.buffer_store(acc1.to(fx.BFloat16), rsrc(a["out"]), t * HIDDEN + col + 1)


# ---------------------------------------------------------------- per-row MoE (``RouteShape.row_moe``)
ROW_UG_AHEAD = 3  # ug rounds a wave keeps in flight (2 KB a round)
# the shared down slice's weights in LDS, loaded beside the routing, up to this size (TP8's 36 KB);
# past it (TP4's 72 KB) a slice's row CTAs split its tiles, each for every row (``row_down_shared_split``)
ROW_SW_LDS_BYTES = 40 * 1024


def row_units(rs) -> int:
    """A CTA's ug units at most: its XCD class's list (``row_slots``: 15 entries at TP8 (18 halves), 28 at
    TP4 (36)) over the row's CTAs of its class: 3 / 6 at 40 CTAs a row, 4 at TP8's 32."""
    entries = {18: 15, 36: 28}[row_halves(rs.dims)]
    return -(-entries // (rs.row_slices // 8))


def row_sw_lds(rs) -> bool:
    """Whether the CTA's shared down slice goes through LDS (``ROW_SW_LDS_BYTES``)."""
    return rs.row_tiles * ROWS * rs.dims.sh_inter <= ROW_SW_LDS_BYTES


def row_scale_words(rs) -> int:
    """A slot wave's down scale blocks in LDS: a block (``down_scale_words``) a two tiles."""
    return rs.row_tiles // 2 * down_scale_words(rs.dims)


def row_of(rs, bid):
    """Return CTA ``bid``'s token row and hidden slice (``row_tiles`` tiles)."""
    return bid // rs.row_slices, bid % rs.row_slices


def row_halves(d) -> int:
    """A routed expert's ug units: 16 intermediate columns each."""
    return d.inter_real // 16


def row_mid_pairs(d) -> int:
    """MID-B pairs of a pick: its real intermediate, bf16 pairs."""
    return d.inter_real // 2


def lds_barrier():
    """``s_barrier`` for an LDS hand-off: the waves' loads in flight stay in flight."""
    fx.memory_fence(ordering=fx.AtomicOrdering.Release, syncscope="workgroup")
    rocdl.s_barrier()
    fx.memory_fence(ordering=fx.AtomicOrdering.Acquire, syncscope="workgroup")


@flyc.jit
def put_slot(c, k, e):
    """Slot k's expert id into LDS ``tab`` (lane 0)."""
    if c["lane"] == 0:
        fx.ptr_store(e, c["tab"] + k)


def await_slot(c, k):
    """Slot k's expert id from LDS ``tab``, once ``put_slot`` stored it."""
    return _spin(
        lambda: fx.generic_load(
            c["tab"] + k,
            memory_order=fx.AtomicOrdering.Monotonic,
            syncscope="workgroup",
        ),
        lambda v: v < 0,
        guarded=False,
    )


@flyc.jit
def row_route(c, bid):
    """``row_inputs``' top-k alone (wave 0), for a row CTA without ug units: its down reads the slots
    and weights in ``tab``."""
    lane, tid, topk, tab = c["lane"], c["tid"], c["rs"].topk, c["tab"]
    r, _ = row_of(c["rs"], bid)
    if tid < topk:
        fx.ptr_store(fx.Int32(-1), tab + tid)
    lds_barrier()
    if uniform(c["wave"]) == 0:
        my_id, my_w, scale = route_topk(c, r, lambda k, e: put_slot(c, k, e))
        if lane < topk:
            fx.ptr_store((my_w * scale).bitcast(fx.Int32), tab + (topk + lane))
    gpu.barrier()


def row_route_early(rs) -> bool:
    """Whether the row CTAs without ug units route their row before their shared unit: where a unit
    is several tasks (TP4), which would put the routing past the row's MIDs."""
    return rs.row_moe and rs.shared_unit_tasks > 1


@flyc.jit
def row_inputs(c, bid):
    """The CTA's row's top-k (``route_topk``) on wave 0 into LDS ``tab`` (each id as its slot is
    found, then the weights as f32 bits), while the other waves load its X8R row
    (``load_x8_rows``' one row) and its slice's shared down weights into LDS (``row_sw_lds``). No
    barrier at the end: the ug's waves wait on each slot they need (``await_slot``)."""
    lane, tid, topk, tab, d, rs = (
        c["lane"],
        c["tid"],
        c["rs"].topk,
        c["tab"],
        c["d"],
        c["rs"],
    )
    r, sl = row_of(rs, bid)
    if tid < topk:
        fx.ptr_store(fx.Int32(-1), tab + tid)
    lds_barrier()
    if uniform(c["wave"]) == 0:
        my_id, my_w, scale = route_topk(c, r, lambda k, e: put_slot(c, k, e))
        if lane < topk:
            fx.ptr_store((my_w * scale).bitcast(fx.Int32), tab + (topk + lane))
    else:
        if lane == 0:
            c["poll"]([(c["x8rdy"], r * FLAG_STRIDE, 1)])
        i = tid - 64
        spans = ((c["x8r"], X8_WORDS, c["x8rl"]), (c["x8rs"], HIDDEN // 32, c["x8rsl"]))
        at = 0
        for mb, width, dst in spans:
            q = i - at
            if (q >= 0) & (q < width // 4):
                v = fx.Vector(
                    bo.buffer_load(
                        rsrc(mb.value),
                        r * width + q * 4,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
                fx.ptr_store(v, dst + q * 4)
            at += width // 4
        if const_expr(row_sw_lds(rs)):
            quads = rs.row_tiles * ROWS * d.sh_inter // 16
            base = rs.row_tiles * ROWS * sl * (d.sh_inter // 4)
            w = rsrc(c["args"]["sw2"])
            for m in range_constexpr(-(-quads // (THREADS - 64))):
                u = i + (THREADS - 64) * m
                if u < quads:
                    v = fx.Vector(
                        bo.buffer_load(w, base + 4 * u, vec_width=4, dtype=T.i32)
                    )
                    fx.ptr_store(v, c["rsw"] + 4 * u)


# a row's ug units by CTA class (CTA % 8, one XCD in every row): unit (slot k, half h) of expert e with
# h below the last multiple of 8 goes to class (h + 3 e) % 8, so every row's copy of a (expert, half)
# shares one L2. The rest, balanced over the classes (5 CTAs a class in every row, 4 in classes 6 and
# 7 of a 38-CTA row):
# - TP8 (18 halves): half 17 of slots x, x + 2, x + 4 to class x < 2, half 16 of slots x - 2, x + 2 to
#   class x in 2..5 (3 units a CTA at most);
# - TP4 (36 halves): halves 32..35 of slot x to class x < 6 (6 units a CTA at most).
def row_slots(c, bid):
    """This CTA's ug units of its row, [(slot, entry, live)] x ``row_units``: entries q, q + n, q + 2 n
    .. of its class's list, the CTA the q-th of the row's n CTAs of its class. The list: each slot's
    halves below the last multiple of 8 in slot order, then the class's others."""
    rs, d = c["rs"], c["d"]
    r, sl = row_of(rs, bid)
    halves = row_halves(d)
    assert rs.topk == 6 and halves in (18, 36)
    ctas = fx.min(fx.Int32(rs.row_slices), rs.row_ug_ctas - r * rs.row_slices)
    x, q = sl % 8, sl // 8
    n = (ctas - x + 7) // 8
    slots = []
    if const_expr(halves == 18):
        low = x < 2
        entries = 12 + low.select(fx.Int32(3), (7 - x) // 2)
        for i in range(row_units(rs)):
            j = q + n * i
            t = j - 12
            k = (j < 12).select(j // 2, low.select(x + 2 * t, x - 2 + 4 * t))
            k = fx.min(fx.max(k, fx.Int32(0)), fx.Int32(rs.topk - 1))
            slots.append((k, j, j < entries))
    else:
        entries = (x < 6).select(fx.Int32(28), fx.Int32(24))
        for i in range(row_units(rs)):
            j = q + n * i
            k = (j < 24).select(j // 4, x)
            k = fx.min(k, fx.Int32(rs.topk - 1))
            slots.append((k, j, j < entries))
    return slots


def row_half(rs, bid, j, e):
    """Entry j's half of its slot's expert e (``row_slots``' list)."""
    d = rs.dims
    x = row_of(rs, bid)[1] % 8
    h1 = (x - 3 * e) & 7
    if const_expr(row_halves(d) == 18):
        return (j < 12).select(
            h1 + 8 * (j % 2), (x < 2).select(fx.Int32(17), fx.Int32(16))
        )
    return (j < 24).select(h1 + 8 * (j % 4), j + 8)


def row_unit(c, units, u):
    """Unit ``u`` (a runtime index) of ``row_units``' list."""
    k, h, live = units[-1]
    for i in range(len(units) - 2, -1, -1):
        ki, hi, li = units[i]
        k, h, live = (
            (u == i).select(ki, k),
            (u == i).select(hi, h),
            (u == i).select(li, live),
        )
    return k, h, live


def row_tile_loads(c, rw, rws, e, rg, sc0, st0, n, sc_steps):
    """``fp4_pair_loads`` of one tile ``rg`` (its 32-row scale block's round words), on resources
    of exact size: expert ``experts`` loads nothing. Default cache policy: the other rows' CTAs on
    this XCD read the same lines later, and ``nt`` lines are evicted before they arrive."""
    lane, d = c["lane"], c["d"]
    n_rows, k, scale_cols = 2 * d.inter, HIDDEN, HIDDEN // 32
    block = (e * n_rows + rg * 16) // 32 * (scale_cols * 8)
    words = sc_steps // 2
    sv = bo.buffer_load(
        rws, block + 32 * sc0 + lane * words, vec_width=words, dtype=T.i32
    )
    sv = fx.Vector(sv) if words > 1 else fx.Int32(sv)
    base = e * n_rows * (k // 2) // 4
    return sv, [
        fp4_tile_load(rw, base, rg, k, st0 + i, lane * 4, cache_modifier=0)
        for i in range(n)
    ]


def fp4_tile_mfma(c, k, xl, xsl, st0, n, av, sa, acc, col):
    """``fp4_pair_mfma`` of one tile: ``acc`` through ``n`` K steps against the MXFP8 rows in LDS."""
    lane = c["lane"]
    x_row = lds_row(k // 4)
    s_row = lds_row(k // 32)
    j = lane // 16
    for i in range_constexpr(n):
        bv = fp8_operand(
            [
                fx.ptr_load(
                    xl + (col * x_row + (st0 + i) * 32 + 16 * h + j * 4),
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
                for h in range(2)
            ]
        )
        sb = fx.ptr_load(xsl + (col * s_row + (st0 + i) * 4 + j))
        acc = mfma_scaled(av[i], bv, acc, sa[i], sb, FP4, FP8)
    return acc


def ug_row_rounds(c, ks):
    """The stream's rounds, [(unit, round)]: the units' rounds interleaved, so every CTA streams each of
    its units over the whole stage and the rows' copies of a unit on one XCD are read at about the
    same time."""
    units = row_units(c["rs"])
    return [
        (p, rd)
        for rd in ug_rounds(HIDDEN, ks, c["rs"].ug_k_slices)
        for p in range(units)
    ]


def ug_row_issue(c, rw, rws, rounds, chains, t, i):
    """Round i's loads of tile ``t`` of its unit's chain."""
    p, (sc0, st0, n, sc_steps) = rounds[i]
    e, h = chains[p]
    return row_tile_loads(c, rw, rws, e, 2 * h + t, sc0, st0, n, sc_steps)


def ug_row_stream(c, rw, rws, chains, t, ks, xl, xsl, ops):
    """Tile ``t`` of each chain's half (expert, half) over K slice ``ks``, the chains round by round in one
    load stream ``ROW_UG_AHEAD`` rounds deep, its first rounds' loads ``ops`` ({round: loads}) issued
    already; each is ``gemv_fp4_pair``'s chain of that tile."""
    lane, wave = c["lane"], c["wave"]
    sl = c["wsl"] + wave * wsl_words(c["d"])
    rounds = ug_row_rounds(c, ks)
    nxt = len(ops)
    assert sorted(ops) == list(range(min(ROW_UG_AHEAD, len(rounds))))
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in chains]
    for i in range_constexpr(len(rounds)):
        p, (sc0, st0, n, sc_steps) = rounds[i]
        sv, av = ops[i]
        fx.ptr_store(sv, sl + lane * (sc_steps // 2))
        sa = [
            lds_u8(
                sl,
                scale_index(
                    t * 16 + lane % 16, (st0 + q) * 4 + lane // 16, HIDDEN // 32
                )
                - 128 * sc0,
            )
            for q in range(n)
        ]
        accs[p] = fp4_tile_mfma(c, HIDDEN, xl, xsl, st0, n, av, sa, accs[p], 0)
        if const_expr(nxt < len(rounds)):
            ops[nxt] = ug_row_issue(c, rw, rws, rounds, chains, t, nxt)
            nxt += 1
    return accs


@flyc.jit
def stage_row_ug(c, bid):
    """This CTA's ug units against its row's X8R row: silu x up, bf16, into MID-B (tagged pairs).

    Wave w runs tile w % 2 (gate, up) over K quarter w // 2 of every unit, each
    ``gemv_fp4_pair``'s chain; the epilogue sums the quarters as ``ug_epilogue``. The stream's first
    ``ROW_UG_AHEAD`` rounds go out unit by unit, each as its unit's slot is found, before the barrier
    that hands over the X8R row."""
    tid, lane, wave, d, rs, a = (
        c["tid"],
        c["lane"],
        c["wave"],
        c["d"],
        c["rs"],
        c["args"],
    )
    r, _ = row_of(rs, bid)
    # a wave's K quarter: an ug task of one FP4 group
    assert rs.ug_k_slices == 4
    nb13 = rs.experts * 2 * d.inter * HIDDEN // 2
    rw, rws = rsrc(a["w13"], nb13), rsrc(a["w13_s"], nb13 // 16)
    t, q = wave % 2, wave // 2
    rounds = ug_row_rounds(c, q)
    early = min(ROW_UG_AHEAD, len(rounds))
    slots = row_slots(c, bid)
    units, chains, ops = [], [], {}
    nu = row_units(rs)
    for p in range_constexpr(nu):
        k, j, live = slots[p]
        e = await_slot(c, k)
        h = row_half(rs, bid, j, e)
        units.append((k, h, live))
        chains.append((live.select(e, fx.Int32(rs.experts)), h))
        for i in range_constexpr(p, early, nu):
            ops[i] = ug_row_issue(c, rw, rws, rounds, chains, t, i)
    lds_barrier()
    accs = ug_row_stream(c, rw, rws, chains, t, q, c["x8rl"], c["x8rsl"], ops)
    red = c["rred"]
    for u in range_constexpr(nu):
        fx.ptr_store(
            accs[u].bitcast(fx.Int32), red + (((u * 2 + t) * 4 + q) * 64 + lane) * 4
        )
    gpu.barrier()
    # thread x < 8 x units: unit x // 8, columns 2 (x % 8) and + 1 of its 16
    if tid < nu * 8:
        u = tid // 8
        m2 = tid % 8
        k, h, live = row_unit(c, units, u)
        vs = []
        for m in range_constexpr(2):
            col = 2 * m2 + m
            at = 16 * (col // 4) * 4 + col % 4
            g, up = [
                pairwise_sum(
                    [
                        fx.ptr_load(
                            red + (((u * 2 + t) * 4 + ks) * 64) * 4 + at
                        ).bitcast(fx.Float32)
                        for ks in range(4)
                    ]
                )
                for t in range(2)
            ]
            gc = fx.min(g, fx.Float32(LIMIT))
            uc = fx.max(fx.min(up, fx.Float32(LIMIT)), fx.Float32(-LIMIT))
            sig = hw_rcp(fx.Float32(1.0) + hw_exp2(gc * fx.Float32(-LOG2E)))
            vs.append(bf16_round(gc * sig * uc))
        if live:
            pick = r * rs.topk + k
            c["put_bf"](c["midb"], 2 * (pick * row_mid_pairs(d) + 8 * h + m2), vs)


def row_shared_loads(c, r_w, r_ws, t):
    """Shared down tile t's K steps from HBM (``gemv_fp8_loads``' row-major operands)."""
    sh = c["d"].sh_inter
    return [
        _fp8_step_load(c, r_w, r_ws, sh, t, st, row_major=True)
        for st in range(-(-sh // 128))
    ]


@flyc.jit
def row_down_slot(c, bid, k):
    """Slot k of the CTA's down (expert ids[k], its hidden slice): its pick's MID-B polled,
    the weight burst behind the first polls, MXFP8 MID in LDS as ``ug_epilogue`` writes it,
    ``down_mfma``'s chains; contributions into ``rcon``."""
    lane, d, rs, a = c["lane"], c["d"], c["rs"], c["args"]
    r, sl = row_of(rs, bid)
    tiles = rs.row_tiles
    steps = d.inter // 128
    pairs = row_mid_pairs(d)
    e = fx.ptr_load(c["tab"] + k)
    pick = r * rs.topk + k
    chunks = [lane + 64 * i for i in range(-(-pairs // 128))]
    specs = [(c["midb"], pick * pairs + fx.min(2 * u, pairs - 2), 2) for u in chunks]
    first = c["poll_issue"](specs)
    t0 = tiles * sl
    svs = [
        scale_block_loads(
            c, a["w2_s"], e * HIDDEN + (t0 + 2 * b) * 16, d.down_scale_cols
        )
        for b in range(tiles // 2)
    ]
    avs = [
        fp4_tile_weights(c, a["w2"], e, HIDDEN, d.inter, t0 + i, 0, steps, d.inter_real)
        for i in range(tiles)
    ]
    got = c["poll_wait"](specs, first)
    mb = c["rmb"] + k * lds_row(pairs)
    for i, u in enumerate(chunks):
        if 2 * u < pairs:
            fx.ptr_store(got[i][0], mb + 2 * u)
            fx.ptr_store(got[i][1], mb + 2 * u + 1)
    # MXFP8 MID as ``ug_epilogue`` quantizes it: lanes 4 g .. 4 g + 3 hold group g's 32 values,
    # 8 each; the group's amax across its 4 lanes
    mq = c["rmq"] + k * d.mid_words
    mqs = c["rmqs"] + k * row_mqs_words(d)
    groups = d.inter_real // 32
    # 16 groups a pass (TP4's 18: two)
    for p in range_constexpr(-(-groups // 16)):
        if const_expr(p == 0):
            g, m = lane // 4, lane % 4
        else:
            g = lane // 4 + 16 * p
        w4 = fx.ptr_load(
            mb + fx.min(g, groups - 1) * 16 + m * 4,
            result_type=fx.Vector.make_type(4, fx.Int32),
        )
        vs = [f(w4[q]) for q in range(4) for f in (bf_lo, bf_hi)]
        amax = abs(vs[0])
        for v in vs[1:]:
            amax = fx.max(amax, abs(v))
        amax = fx.max(butterfly(amax, (1, 2), fx.max), fx.Float32(1e-10))
        code = code_ceil(amax * fx.Float32(1.0 / FP8_MAX))
        inv = rcp_pow2(code)
        q8 = [clamp_fp8(v * inv) for v in vs]
        words = fx.Vector.from_elements(
            [fp8_pack4(*q8[4 * h : 4 * h + 4]) for h in range(2)], fx.Int32
        )
        if g < groups:
            fx.ptr_store(words, mq + (g * 8 + m * 2))
            if m == 0:
                fx.ptr_store(code, mqs + mid_code_index(d, 0, g))
    bvs, sbs = mid_operands_lds(c, mq, mqs)
    scl = c["rsc"] + c["wave"] * row_scale_words(rs)
    sw = down_scale_words(d)
    for b in range_constexpr(len(svs)):
        scale_block_store(c, svs[b], scl + b * sw)
    con = c["rcon"] + k * (tiles * ROWS)
    # every tile's scales read, then the MFMAs, then the contributions stored
    sas = [
        lds_scales(
            scl + i // 2 * sw, i % 2 * 16 + lane % 16, lane, 0, steps, d.down_scale_cols
        )
        for i in range(tiles)
    ]
    outs = []
    for i in range_constexpr(tiles):
        accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(DOWN_CHAINS)]
        for st in range_constexpr(steps):
            hh = st % DOWN_CHAINS
            accs[hh] = mfma_scaled(
                avs[i][st], bvs[st], accs[hh], sas[i][st], sbs[st], FP4, FP8
            )
        acc = accs[0]
        for hh in range_constexpr(1, DOWN_CHAINS):
            acc = acc + accs[hh]
        outs.append(acc)
    if lane % 16 == 0:
        for i in range_constexpr(tiles):
            for qq in range_constexpr(4):
                fx.ptr_store(
                    outs[i][qq].bitcast(fx.Int32),
                    con + (ROWS * i + 4 * (lane // 16) + qq),
                )


def row_mqs_words(d) -> int:
    """A pick's MXFP8 codes in LDS (``mid_code_index``'s row)."""
    return max(16, d.inter // 32)


def row_sx_words(d) -> tuple[int, int]:
    """A shared wave's SMID row in LDS: (words, codes): its K steps' reach, at least TP8's 128 and 16."""
    return max(128, 32 * -(-d.sh_inter // 128)), max(16, -(-d.sh_inter // 32 // 8) * 8)


def row_sdx_words(d, s) -> tuple[int, int]:
    """A split shared wave's SMID rows of ``s`` tokens in LDS (``lds_row`` strides): (words, codes),
    the last row's K steps' reach, in 16-byte units."""
    w = (s - 1) * lds_row(d.sh_inter // 4) + 32 * -(-d.sh_inter // 128)
    g = (s - 1) * lds_row(d.sh_inter // 32) + d.sh_inter // 32
    return -(-w // 4) * 4, -(-g // 4) * 4


def row_sd_deal(rs, r, sl):
    """The split shared down's share of row ``r``'s CTA in slice ``sl``: (first tile, tiles) of the
    slice's ``row_tiles``, dealt over the slice's rows whose CTA holds no shared unit (the last row's
    CTAs past ``row_ug_ctas``), the first rows one tile more."""
    s, tiles = rs.tokens, rs.row_tiles
    # a CTA's share on its two shared waves
    assert -(-tiles // (s - (s * rs.row_slices > rs.row_ug_ctas))) <= 2

    def deal(n):
        q, m = tiles // n, tiles % n
        first = r * q + fx.min(r, fx.Int32(m))
        count = (r < m).select(fx.Int32(q + 1), fx.Int32(q))
        return first, (r < n).select(count, fx.Int32(0))

    first, count = deal(s)
    if const_expr(s * rs.row_slices > rs.row_ug_ctas):
        f1, c1 = deal(s - 1)
        held = sl >= rs.row_ug_ctas - (s - 1) * rs.row_slices
        first, count = held.select(f1, first), held.select(c1, count)
    return first, count


def mid_operands_lds(c, mq, mqs):
    """``mid_operands`` of one pick from its MXFP8 row in LDS (words ``mq``, codes ``mqs``)."""
    lane, d = c["lane"], c["d"]
    j = lane // 16
    steps = d.inter // 128
    bvs = []
    for st in range_constexpr(steps):
        halves = []
        for h in range_constexpr(2):
            v = fx.ptr_load(
                mq + (st * 32 + 16 * h + j * 4),
                result_type=fx.Vector.make_type(4, fx.Int32),
            )
            if const_expr(st * 128 + 64 * h + 48 >= d.inter_real):
                past = st * 128 + 64 * h + 16 * j >= d.inter_real
                v = past.select(fx.Vector.filled(4, 0, fx.Int32), v)
            halves.append(v)
        bvs.append(fp8_operand(halves))
    sbs = []
    for st in range_constexpr(steps):
        sb = fx.ptr_load(mqs + (mid_code_index(d, 0, j) + st))
        if const_expr((st + 1) * 128 > d.inter_real):
            past = (4 * st + j) * 32 >= d.inter_real
            sb = past.select(fx.Int32(UNIT_SCALE), sb)
        sbs.append(sb)
    return bvs, sbs


def row_shared_ops(c, r_ws, rg, i, st):
    """``_fp8_step_load``'s row-major operands of the shared down's tile ``rg``, step st, the
    weights from the slice's copy in LDS (tile i of it)."""
    lane, k = c["lane"], c["d"].sh_inter
    j = lane // 16
    kg = k // 32
    row = i * 16 + lane % 16
    lo_at = row * (k // 4) + fx.min(st * 32 + j * 4, k // 4 - 4)
    hi_at = row * (k // 4) + min(2 * st + 1, k // 64 - 1) * 16 + j * 4
    vec = fx.Vector.make_type(4, fx.Int32)
    lo = fx.ptr_load(c["rsw"] + lo_at, result_type=vec)
    hi = fx.ptr_load(c["rsw"] + hi_at, result_type=vec)
    wsi = (rg // 2) * kg + fx.min(st * 4 + j, kg - 1)
    word = fx.Int32(bo.buffer_load(r_ws, wsi // 4, vec_width=1, dtype=T.i32))
    return lo, hi, (word >> (wsi % 4 * 8)) & 0xFF


@flyc.jit
def row_down_shared(c, bid, half):
    """The shared down of half ``half`` of the CTA's slice (``row_tiles`` // 2 tasks) for its row on one wave:
    each K step's MFMA as ``gemv_fp8_mfmas``' wave, summed as ``row_sum``; into ``rsdl``. The
    weights from the slice's copy in LDS (``row_sw_lds``)."""
    lane, d, a, rs = c["lane"], c["d"], c["args"], c["rs"]
    r, sl = row_of(rs, bid)
    sh = d.sh_inter
    steps = (sh + 127) // 128
    r_ws = rsrc(a["sw2_s"])
    hn = rs.row_tiles // 2
    tasks = [rs.row_tiles * sl + hn * half + i for i in range(hn)]
    assert row_sw_lds(rs)
    ops = [
        [row_shared_ops(c, r_ws, t, hn * half + i, st) for st in range(steps)]
        for i, t in enumerate(tasks)
    ]
    # this wave's copy of the row's SMID
    xw, xg = row_sx_words(d)
    xl = c["shared_xl"] + half * xw
    xsl = c["shared_xsl"] + half * xg
    words, groups = sh // 4, sh // 32
    specs = [
        (c["smq"], r * words + fx.min(lane + 64 * i, words - 1), 1)
        for i in range(-(-words // 64))
    ] + [(c["smc"], r * groups + fx.min(lane, groups - 1), 1)]
    got = c["poll"](specs)
    for i in range_constexpr(len(specs) - 1):
        if lane + 64 * i < words:
            fx.ptr_store(got[i][0], xl + (lane + 64 * i))
    if lane < groups:
        fx.ptr_store(got[-1][0], xsl + lane)
    zero = fx.Vector.filled(4, 0.0, fx.Float32)
    for i in range_constexpr(len(tasks)):
        ps = [
            _fp8_step_mfma(c, sh, xl, xsl, fx.Int32(st), ops[i][st], zero, rows=1)
            for st in range(steps)
        ]
        if lane % 16 == 0:
            for qq in range_constexpr(4):
                tot = fx.Float32(0.0)
                for st in range_constexpr(steps):
                    tot = tot + ps[st][qq]
                if const_expr(steps < WAVES):
                    tot = tot + fx.Float32(0.0)
                at = ROWS * (hn * half + i) + 4 * (lane // 16) + qq
                fx.ptr_store(bf16_round(tot).bitcast(fx.Int32), c["rsdl"] + at)


@flyc.jit
def row_down_shared_split(c, bid, half):
    """The shared down split over a slice's row CTAs (past ``row_sw_lds``): tile ``half`` of this CTA's
    share (``row_sd_deal``) for every row on one wave, each K step's MFMA as ``row_down_shared``'s
    against the rows' SMID (an MFMA column a row), summed in its order; the sums into SDX as tagged
    bf16 pairs. Then the 64 rows ``half`` of the CTA's own row from SDX (every share's CTA), into
    ``rsdl``."""
    lane, d, a, rs = c["lane"], c["d"], c["args"], c["rs"]
    r, sl = row_of(rs, bid)
    s, sh = rs.tokens, d.sh_inter
    steps = (sh + 127) // 128
    first, count = row_sd_deal(rs, r, sl)
    if half < count:
        rg = rs.row_tiles * sl + first + half
        ops = row_shared_loads(c, rsrc(a["sw2"]), rsrc(a["sw2_s"]), rg)
        # this wave's copy of every row's SMID
        xw, xg = row_sdx_words(d, s)
        xl = c["shared_xl"] + half * xw
        xsl = c["shared_xsl"] + half * xg
        words, groups = sh // 4, sh // 32
        spans = ((c["smq"], s * words, xl, words), (c["smc"], s * groups, xsl, groups))
        specs = [
            (mb, fx.min(lane + 64 * i, n - 1), 1)
            for mb, n, _, _ in spans
            for i in range(-(-n // 64))
        ]
        got = c["poll"](specs)
        at = 0
        for _, n, dst, row in spans:
            for i in range_constexpr(-(-n // 64)):
                u = lane + 64 * i
                if u < n:
                    fx.ptr_store(got[at][0], dst + lds_at(u, row))
                at += 1
        zero = fx.Vector.filled(4, 0.0, fx.Float32)
        ps = [
            _fp8_step_mfma(c, sh, xl, xsl, fx.Int32(st), ops[st], zero, rows=s)
            for st in range(steps)
        ]
        vs = []
        for qq in range_constexpr(4):
            tot = fx.Float32(0.0)
            for st in range_constexpr(steps):
                tot = tot + ps[st][qq]
            if const_expr(steps < WAVES):
                tot = tot + fx.Float32(0.0)
            vs.append(bf16_round(tot))
        # lane n + 16 j: column n (row n), hidden rows 16 rg + 4 j ..
        if lane % 16 < s:
            c["put_bf"](c["sdx"], (lane % 16) * HIDDEN + 16 * rg + 4 * (lane // 16), vs)
    # the CTA's own row: lane u < hp the pair of hidden rows 2 u, + 1 of the half
    hp = rs.row_tiles * ROWS // 4
    u = fx.min(lane, fx.Int32(hp - 1))
    base = (r * HIDDEN + rs.row_tiles * ROWS * sl) // 2 + hp * half
    w = c["poll"]([(c["sdx"], base + u, 1)])[0][0]
    if lane < hp:
        at = 2 * hp * half + 2 * lane
        fx.ptr_store(bf_lo(w).bitcast(fx.Int32), c["rsdl"] + at)
        fx.ptr_store(bf_hi(w).bitcast(fx.Int32), c["rsdl"] + (at + 1))


@flyc.jit
def stage_row_down(c, bid):
    """The CTA's down (row, hidden slice): slots on waves 0 .. topk - 1, the shared down on the
    last two; ``down_combine``'s sums pushed to every rank; then this (row, slice)'s TP sum."""
    s, tid, wave, d, rs = c["S"], c["tid"], c["wave"], c["d"], c["rs"]
    r, sl = row_of(rs, bid)
    topk = rs.topk
    assert topk + 2 <= WAVES
    red = c.get("reduce")
    if wave < topk:
        row_down_slot(c, bid, wave)
    if wave >= WAVES - 2:
        if const_expr(row_sw_lds(rs)):
            row_down_shared(c, bid, wave - (WAVES - 2))
        else:
            row_down_shared_split(c, bid, wave - (WAVES - 2))
    gpu.barrier()
    width = rs.row_tiles * ROWS
    if tid < width:
        shared = fx.ptr_load(c["rsdl"] + tid).bitcast(fx.Float32)
        routed = fx.Float32(0.0)
        for k in range_constexpr(topk):
            w = fx.ptr_load(c["tab"] + (topk + k)).bitcast(fx.Float32)
            v = fx.ptr_load(c["rcon"] + (k * width + tid)).bitcast(fx.Float32)
            routed = bf16_round(routed + bf16_round(v * w))
        fx.ptr_store(bf16_round(routed + shared).bitcast(fx.Int32), c["rpair"] + tid)
    gpu.barrier()
    # four sums a lane, as a cell to every rank's FCELL (``seam.ffn_cell``)
    col = width * sl + CELL_VALUES * tid
    if tid < width // CELL_VALUES:
        vs = [
            fx.ptr_load(c["rpair"] + (CELL_VALUES * tid + i)).bitcast(fx.Float32)
            for i in range(CELL_VALUES)
        ]
        push_ffn_cell(c, r, s, col, vs)
    stamp(c, 25)
    # ``seam_next``: the next layer's seam slices sum the partials (``layer.seam_tail``);
    # ``reduce`` (traced): in a multi-layer launch, the launch's last layer's own sum
    if const_expr(not c.get("seam_next", False)):
        # on wave 1: wave 0 pushed, and a wave's first wait also waits on its own pushes' acks
        u = tid - 64
        live = (u >= 0) & (u < width // CELL_VALUES)
        if const_expr(red is not None):
            live = live & red
        if live:
            cc = width * sl + CELL_VALUES * u
            fcell = c["sym"] + fx.Int64(c["fcell_off"])
            cells = [seam.ffn_cell(src, r, s, cc) for src in range(d.tp)]
            accs = seam.sum_cells(fcell, cells)
            out = rsrc(c["args"]["out"])
            for i in range_constexpr(CELL_VALUES):
                bo.buffer_store(accs[i].to(fx.BFloat16), out, r * HIDDEN + cc + i)
            seam.empty_cells(fcell, cells)


@flyc.jit
def run_row_moe(c, bid):
    """The per-row MoE of CTA ``bid``: its row's X8R row and top-k, its ug units, its down and
    the (row, slice)'s TP sum."""
    rs = c["rs"]
    r, _ = row_of(rs, bid)
    if bid < rs.tokens * rs.row_slices:
        if const_expr(row_route_early(rs)):
            if bid < rs.row_ug_ctas:
                row_inputs(c, bid)
        else:
            row_inputs(c, bid)
        stamp(c, 21)
        if bid < rs.row_ug_ctas:
            stage_row_ug(c, bid)
        else:
            gpu.barrier()
        # the MID-B stores ahead of every wave's down burst in the CU's queue
        gpu.barrier()
        stamp(c, 24)
        stage_row_down(c, bid)
    stamp(c, 26)


def row_stage_lds(s, rs):
    """``stage_lds`` of the per-row MoE: the shared units' x tile; the ug's scale staging, X8R row
    and partials; then (after the ug) the down's buffers."""
    d = rs.dims
    rows = tile_rows(s)
    x8 = rows * lds_row(X8_WORDS)
    groups = rows * lds_row(HIDDEN // 32)
    wsl = WAVES * wsl_words(d)
    x8r = wsl + lds_row(X8_WORDS)
    rred = x8r + lds_row(HIDDEN // 32)
    ug = rred + row_units(rs) * 2 * 4 * 64 * 4
    # past the ug's: the down starts while wave 0 still runs the ug epilogue
    down = {
        "rsc": rs.topk * row_scale_words(rs),
        "rmb": rs.topk * lds_row(row_mid_pairs(d)),
        "rmq": rs.topk * d.mid_words,
        "rmqs": rs.topk * row_mqs_words(d),
        "rcon": rs.topk * rs.row_tiles * ROWS,
        "rsdl": rs.row_tiles * ROWS,
        "rpair": rs.row_tiles * ROWS,
        "shared_xl": 2
        * (row_sx_words(d) if row_sw_lds(rs) else row_sdx_words(d, rs.tokens))[0],
        "shared_xsl": 2
        * (row_sx_words(d) if row_sw_lds(rs) else row_sdx_words(d, rs.tokens))[1],
    }
    if row_sw_lds(rs):
        # the shared down's weights of the CTA's slice, loaded beside the routing
        down["rsw"] = rs.row_tiles * ROWS * d.sh_inter // 4
    offsets = {"x8l": 0, "x8sl": x8, "wsl": 0, "x8rl": wsl, "x8rsl": x8r, "rred": rred}
    at = ug
    for name, n in down.items():
        offsets[name] = at
        at += -(-n // 4) * 4
    return {"offsets": offsets, "words": {"all": max(x8 + groups, ug, at)}}


def moe_smem(s, rs):
    """The MoE stages' LDS."""

    @fx.struct
    class Smem:
        # an ug task's partial C: 2 tiles a wave (``ug_red_slot``)
        red: fx.Array[fx.Float32, 2 * WAVES * 64 * 4, 16]
        tab: fx.Array[fx.Int32, rs.tab_words, 16]
        pair: fx.Array[fx.Float32, ROWS * s, 16]
        # one stage's buffers at a time (``stage_lds``)
        stage: fx.Array[fx.Int32, sum(stage_lds(s, rs)["words"].values()), 16]

    return Smem


def stage_lds(s, rs):
    """Word offsets into ``Smem.stage`` of the buffers that only one stage reads."""
    if rs.row_moe:
        return row_stage_lds(s, rs)
    d = rs.dims
    # the x tile the shared / ug stages hold (every token's up to one tile)
    rows = tile_rows(s)
    x8 = rows * lds_row(X8_WORDS)
    groups = rows * lds_row(HIDDEN // 32)
    wsl = WAVES * wsl_words(d)
    shared_xl = rows * lds_row(d.sh_inter // 4) + lds_tail(d.sh_inter)
    shared_xsl = rows * lds_row(d.sh_inter // 32)
    contrib = 2 * rs.picks * 16  # two down tasks' at most
    offsets = {
        "x8l": 0,
        "x8sl": x8,
        "wsl": 0,
        "x8rl": wsl,
        "x8rsl": wsl + x8,
        "shared_xl": wsl,
        "shared_xsl": wsl + shared_xl,
        "contrib": wsl + shared_xl + shared_xsl,
        "sdl": wsl + shared_xl + shared_xsl + contrib,
    }
    words = {
        "shared": x8 + groups,
        "ug": wsl + x8 + groups,
        "down": wsl + shared_xl + shared_xsl + contrib + 2 * s * ROWS,
    }
    return {"offsets": offsets, "words": {"all": max(words.values())}}


def moe_context(s, rs, lds, mb, bases, layout, scratch, args, rank, sym):
    """Return the MoE stages' context: LDS, mailbox, scratch regions and arguments."""
    tid = fresh(fx.thread_idx.x)
    c = {
        "S": s,
        "tid": tid,
        "bid": fx.block_idx.x,
        "lane": tid % 64,
        "wave": tid // 64,
        "red": lds.red.ptr,
        "tab": lds.tab.ptr,
        "pair": lds.pair.ptr,
        "put": mb.put,
        "put_bf": mb.put_bf,
        "put_words": mb.put_words,
        "poll": mb.poll,
        "poll_issue": mb.poll_issue,
        "poll_wait": mb.poll_wait,
        "tag": mb.tag,
        "peer_addr": lambda p: bases[p],
        "rank": rank,
        "sym": sym,
        "ffn_off": peer_offsets(s, rs.tp)["ffn"],
        # token parallel: the down sums to each row's owner, ``own`` rows a rank
        "own": None,
        "rs": rs,
        "d": rs.dims,
        "args": args,
    }
    for name, off in stage_lds(s, rs)["offsets"].items():
        c[name] = lds.stage.ptr + off
    for region, (off, _) in layout.items():
        c[region] = sreg(scratch, off, region)
    return c


@flyc.jit
def run_moe(c, key, bid, before_ug=None):
    """The MoE stages, in order (``before_ug``: work for this CTA once its shared
    expert's unit is done, off the routing's path)."""
    s, tid = key.tokens, c["tid"]
    red = c.get("reduce")
    router_tasks = c["rs"].router_tasks
    route0, shared0 = c["rs"].route0, c["rs"].shared0
    shared_tasks = c["d"].shared_tasks
    ug_tasks = c["rs"].max_u * c["rs"].ug_parts
    for t in range(first_task(bid, XQ0), s, BLOCKS):
        await_x(c, [t])
        stage_xq(c, t)
        publish(c["put"], c["x8rdy"], t * FLAG_STRIDE, 1, tid == 0)
    stamp(c, 19)
    multi = len(token_tiles(s)) > 1
    for task in range(first_task(bid, c["rs"].router0), router_tasks, BLOCKS):
        # the gate rows go out before x's wait: they do not depend on it
        wvs = router_weights(c, task)
        # x's flags through this CTA's box: scalar loads, which wait behind no weight
        await_xbox(c)
        stage_router(c, task, wvs)
    stamp(c, 20)
    # the per-row MoE routes each row on its own CTAs (``run_row_moe``)
    row = c["rs"].row_moe
    assert not row or c["own"] is None
    if const_expr(not row):
        for t in range(first_task(bid, route0), s, BLOCKS):
            stage_route(c, t)
        stamp(c, 21)
    c["xl"], c["xsl"] = c["x8l"], c["x8sl"]
    # one shared unit a CTA at most: straight-line code, so LLVM does not hoist its loads
    assert c["rs"].shared_units <= BLOCKS
    unit = first_task(bid, shared0)
    # a unit's first task's gate and up weights in flight before x's wait: one CTA streams both
    per = c["rs"].shared_unit_tasks
    assert per == 1 or not multi
    if unit < c["rs"].shared_units:
        gops, uops = shared_loads(c, unit, per)
        if const_expr(row_route_early(c["rs"])):
            # its weights in flight: the row's top-k (a row CTA without ug units) before x's wait
            if (bid >= c["rs"].row_ug_ctas) & (bid < s * c["rs"].row_slices):
                row_route(c, bid)
        if const_expr(not multi):
            load_x8_rows(c, "x8", "x8s", c["x8l"], c["x8sl"], lambda j: j, s)
            if const_expr(per == 1):
                stage_shared(c, unit, gops, uops, 0, s)
            else:
                stage_shared_unit(c, unit, per, gops, uops)
        elif const_expr(c["rs"].shared_by_task):
            # the task's every token tile, its weights in registers through them
            for t0 in range(fx.Int32(0), s, TILE):
                n = fx.min(fx.Int32(TILE), s - t0)
                load_x8_rows(
                    c, "x8", "x8s", c["x8l"], c["x8sl"], lambda j: t0 + j, n, ahead=True
                )
                stage_shared(c, unit, gops, uops, t0, n)
        else:
            t0 = unit // shared_tasks * TILE
            n = fx.min(fx.Int32(TILE), s - t0)
            # the rows' loads all in flight at once: the CTA reaches ug only past its unit
            ahead = c["rs"].tp < 8
            load_x8_rows(
                c, "x8", "x8s", c["x8l"], c["x8sl"], lambda j: t0 + j, n, ahead=ahead
            )
            stage_shared(c, unit % shared_tasks, gops, uops, t0, n)
    stamp(c, 22)
    if const_expr(before_ug is not None):
        before_ug()
    if const_expr(row):
        run_row_moe(c, bid)
    else:
        c["xl"], c["xsl"] = c["x8rl"], c["x8rsl"]
        if const_expr(multi):
            # past one token tile: the first round is placed, the rest come from the queue
            load_route(c, c["tab"])
            n_tiles = c["rs"].tile_first(c["tab"], c["rs"].n_union(c["tab"], s))
            ug_total = mplan.ug_tasks(n_tiles, c["rs"].ug_parts)
            task = first_task(bid, c["rs"].ug0)
            # the first round's tasks placed on the CTAs without a shared task where the
            # shared tasks run by task (``shared_by_task``): those CTAs reach ug late and
            # take queued tasks only
            placed = BLOCKS - c["rs"].shared_units if c["rs"].shared_by_task else BLOCKS
            if const_expr(placed < BLOCKS):
                if task >= placed:
                    task = take_ug_task(c) + placed
            while task < ug_total:
                task = stage_ug_tile(c, task, ug_total, placed)
        else:
            # one token tile: every task placed; shared-unit CTAs reach ug late, so take none of the first
            # rounds (``ug0``; past two, ``spill_task``)
            loaded = fx.Int32(0)
            free = BLOCKS - c["rs"].shared_units
            at = first_task(bid, c["rs"].ug0)
            if const_expr(c["rs"].spill_ug):
                end, step = spill_end(c["rs"], at), BLOCKS
            else:
                end, step = (at < free).select(fx.Int32(ug_tasks), at), free
            for task in range(at, end, step):
                if const_expr(c["rs"].spill_ug):
                    task = spill_task(c["rs"], at, task)
                if loaded == 0:
                    # X8R first: it is ready long before the routing
                    load_x8_rows(
                        c, "x8r", "x8rs", c["x8rl"], c["x8rsl"], lambda j: j, s
                    )
                    load_route(c, c["tab"])
                loaded = fx.Int32(1)
                stage_ug(c, task)
            if loaded == 0:
                # no ug task here: the down stage still reads the route table
                load_route(c, c["tab"])
        stamp(c, 24)
        assert BLOCKS < DOWN_TASKS <= 2 * BLOCKS
        # every CTA its tile; the first DOWN_TASKS - BLOCKS CTAs to arrive take the extra tiles
        down_task = first_task(bid, DOWN0)
        rank = take_down_rank(c)
        if const_expr(c["rs"].tile_down):
            stage_down_groups(c)
        elif rank < DOWN_TASKS - BLOCKS:
            stage_down(c, [down_task, BLOCKS + rank])
        else:
            stage_down(c, [down_task])
        stamp(c, 25)
        # token parallel: this rank's rows' sums alone, ``out`` from its first row
        cr = c if const_expr(c["own"] is None) else c["own_view"]
        # ``seam_next``: the next layer's seam slices sum the partials (``layer.seam_tail``);
        # ``reduce`` (traced): in a multi-layer launch, the launch's last layer reduces, the
        # others' next layer's slices sum them (``layer.chained_slice``)
        if const_expr(not c.get("seam_next", False)):
            if const_expr(red is None):
                for task in range(first_task(bid, RED0), RED_TASKS, BLOCKS):
                    stage_reduce(cr, task)
            else:
                if red:
                    for rtask in range(first_task(bid, RED0), RED_TASKS, BLOCKS):
                        stage_reduce(cr, rtask)
        stamp(c, 26)


def spill_task(rs, at, v):
    """The placed ug task of round (v - at) / ``BLOCKS`` of the CTA ``at`` CTAs past ``ug0``: rounds 0 and 1
    on the CTAs without a shared unit (tasks at, at + free), then rounds over every CTA from the
    shared-unit CTAs on, whose unit ends before the first round's tasks (``RouteShape.spill_ug``)."""
    free = BLOCKS - rs.shared_units
    n = (v - at) // BLOCKS
    own = at < free
    later = (
        2 * free
        + (at + rs.shared_units) % BLOCKS
        + BLOCKS * (n - own.select(fx.Int32(2), fx.Int32(0)))
    )
    return (own & (n < 2)).select(at + n * free, later)


def spill_end(rs, at):
    """The end of ``spill_task``'s rounds of the CTA ``at`` CTAs past ``ug0``, as ``at`` + ``BLOCKS`` rounds."""
    free = BLOCKS - rs.shared_units
    tasks = rs.max_u * rs.ug_parts
    own = at < free
    first = 2 * free + (at + rs.shared_units) % BLOCKS
    later = fx.max((tasks - first + BLOCKS - 1) // BLOCKS, fx.Int32(0))
    placed = own.select(
        (at < tasks).select(fx.Int32(1), fx.Int32(0))
        + (at + free < tasks).select(fx.Int32(1), fx.Int32(0)),
        fx.Int32(0),
    )
    return at + BLOCKS * (
        placed + (own & (at + free >= tasks)).select(fx.Int32(0), later)
    )


def await_x(c, tokens):
    """Wait for the FFN seam's normed rows of ``tokens``."""
    c["poll"]([(c["xrdy"], t, 1) for t in tokens])


XBOX_LINE = 128  # bytes a line of a CTA's x box: 16 words (a token each) and a pad
XBOX_WORDS = 16


def xbox_bytes(s: int) -> int:
    """The x box: a line a 16 tokens for each CTA (``signal_xbox``)."""
    return BLOCKS * -(-s // XBOX_WORDS) * XBOX_LINE


@flyc.jit
def signal_xbox(c, box, t, tag):
    """Token t's normed row landed (the caller drained its stores): its word of every
    router CTA's x box := ``tag``, a thread a CTA, the threads spread over the waves."""
    lines = -(-c["S"] // XBOX_WORDS)
    tid = c["tid"]
    n = c["rs"].router_tasks
    # thread 64 w + l signals router CTA WAVES l + w
    i = (tid % 64) * WAVES + tid // 64
    if i < n:
        cta = (c["rs"].router0 + i) % BLOCKS
        at = (cta * lines + t // XBOX_WORDS) * (XBOX_LINE // 4) + t % XBOX_WORDS
        bo.buffer_store(tag, rsrc(box), at, cache_modifier=CM_DEV)


def scalar_words(addr):
    """``XBOX_WORDS`` words at a wave-uniform address of uncached memory, a scalar glc
    load: it counts in lgkmcnt, so it returns behind none of the CU's vector loads."""
    v = llvm.inline_asm(
        T.vec(XBOX_WORDS, T.i32),
        [as_ir_value(fx.Int64(addr))],
        "s_nop 4\ns_load_dwordx16 $0, $1, 0x0 glc\ns_waitcnt lgkmcnt(0)",
        "=&s,s",
        has_side_effects=True,
    )
    v = fx.Vector(v)
    return [v[e] for e in range(XBOX_WORDS)]


@flyc.jit
def await_xbox(c):
    """Wait until this CTA's x box holds the launch's tag for every token (``signal_xbox``)."""
    s, tag = c["S"], c["xtag"]
    lines = -(-s // XBOX_WORDS)
    base = c["xbox"] + fx.Int64(c["bid"] * lines * XBOX_LINE)

    def load_all():
        words = []
        for k in range_constexpr(lines):
            words += scalar_words(base + fx.Int64(k * XBOX_LINE))
        return fx.Vector.from_elements(words, fx.Int32)

    def pending(v):
        bad = v[0] != tag
        for t in range_constexpr(1, s):
            bad = bad | (v[t] != tag)
        return bad

    _ = _spin(load_all, pending)


def moe_args(*values) -> dict:
    """The MoE stages' arguments by name, in ``ARGS`` order."""
    assert len(values) == len(ARGS)
    return dict(zip(ARGS, values))
