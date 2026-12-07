# SPDX-License-Identifier: Apache-2.0
"""The DSpark chain sampling accept of a TP verify, from each rank's vocabulary shard of the target logits, in one
launch a rank.

The result is the same bits as ``fused_sampling_accept`` (sglang ``kernels/ops/speculative/dspark``) over the
gathered logits, without the gather. That accept works on (row, 4096-column chunk) items and folds a row's 64 chunk
partials in a fixed order; a rank's shard is 16 whole chunks. Here each rank runs its own chunks' items, pushes
their partials into every rank's exchange buffer at the chunk's global index, and every fold then reads the same 64
values in the same order. Phases:

  0       stats: per (row, chunk) max and sum-exp of logits / temperature (target and draft rows); a grammar
          bitmask first writes -inf into the disallowed target logits of the shard, in place
  1 .. 10 top-p bisection passes (top-p steps only): per (row, chunk) the masses of the pass's 8 candidates
  11      mass: per (row, chunk) the mass of the final-sample weights (and of p with a simulated length); the rank
          owning a candidate token's column pushes the chain walk's p at it
  12      sample: every rank walks the chain from the pushed p and its own q; the rank owning the chunk that holds
          coin x mass draws the token and pushes it
Each item's arithmetic is the reference kernel's program for that (row, chunk); a row's constants (softmax, top-p
pivot, draft softmax) are folded again wherever they are needed, from the same partials. The chunk that draws the
final token is the reference's (``_owner``).

Transport, without barriers: every pushed value is a 64-bit word, the fp32 bits and the launch's tag (the rank's
launch count + 1), written by a system-scope atomic exchange into every rank's buffer (a peer's memory is written
where it lives). A reader polls the words it folds, in its own buffer, until each carries the launch's tag: a
workgroup waits only for the partials of its own row. Two copies of every region alternate by launch: a rank can be
one launch ahead of another, not two (it needs the other's partials of its launch). A rank's workgroups count their
ends on a local counter; the last one advances the launch count. A wait that sees no tag after ``SPIN_LIMIT`` polls
writes 1 to the error word and traps.

The grid is at most ``GMAX`` workgroups of 4 waves a rank, every one resident. ``VRANKS`` > 1 runs that many ranks in
one launch on one GPU (the shards are column ranges of one logits matrix): the tests' stand-in for a TP group.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

# These must match SGLang's fused_sampling_accept chunking (_CHUNK, _BLOCK, _FANOUT, _PASSES, _ONE_KEY).
CHUNK = 4096  # vocabulary chunk a program
BLOCK = 1024  # elements a step
FANOUT = 8  # top-p candidates a pass: 8 ** 10 = 2 ** 30 > ONE_KEY
PASSES = 10  # the last pass leaves single keys
ONE_KEY = 0x3F800000  # fp32 bits of 1.0: probabilities' keys lie in [0, ONE_KEY]
assert CHUNK == 4 * BLOCK  # an item's chunk is four blocks, loaded together
WORLD = 4
MAX_BS = 8  # requests (7 rows each)
SLOTS = 7
MAX_ROWS = MAX_BS * SLOTS
MAX_DRAFT = MAX_BS * (SLOTS - 1)
GMAX = 512  # workgroups a rank: two a CU (the kernel fits two of 4 waves a CU in registers)
SPIN_LIMIT = tl.constexpr(1 << 26)  # polls before a wait gives up
GRID_CAP = GMAX  # workgroups a rank; a test running several ranks' processes on one GPU lowers it (residency)
STOP = True  # a wait that gives up traps (stops the launch); a test may set False (it reports and goes on)


def _layout(nt: int) -> dict:
    """Offsets of the exchange buffer's regions, in 64-bit words: one copy of the pushed regions a launch parity
    (``copy`` words apart), then this rank's own words."""
    pushed = dict(
        stats=(MAX_ROWS + MAX_DRAFT) * nt * 2,
        part=PASSES * MAX_ROWS * nt * FANOUT,
        tail=MAX_ROWS * nt * FANOUT,
        rmass=MAX_ROWS * nt,
        pmass=MAX_ROWS * nt,
        pcand=MAX_ROWS,
        tok=MAX_BS * 2,
    )
    out, at = {}, 0
    for k, n in pushed.items():
        out[k] = at
        at += -(-n // 32) * 32
    out["copy"] = at
    at *= 2
    # this rank's own: the items' bisection bounds [row][local chunk][pass] (lo, hi as int32 pairs), the launch
    # count, the workgroups' ends (over every launch) and their count before this launch, the error word
    own = dict(bounds=(PASSES + 1) * MAX_ROWS * 16, launch=1, done=1, ended=1, error=1)
    for k, n in own.items():
        out[k] = at
        at += -(-n // 32) * 32
    out["words"] = at
    return out


@triton.jit
def _asm(text: tl.constexpr):
    """``text`` on every thread, ordered against the memory operations around it (a memory clobber)."""
    tl.inline_asm_elementwise(
        text + "\nv_mov_b32 $0, $1",
        "=v,v,~{memory}",
        [tl.zeros([256], tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _put(peers_ptr, at, vals, tag, WORLD: tl.constexpr):
    """``vals`` (fp32 bits) tagged with ``tag``, at 64-bit word ``at`` of every rank's buffer."""
    word = (tag.to(tl.int64) << 32) | (
        vals.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    )
    for r in tl.static_range(WORLD):
        base = tl.load(peers_ptr + r).to(tl.pointer_type(tl.int64))
        tl.atomic_xchg(base + at, word, sem="relaxed", scope="sys")


@triton.jit
def _put_i32(peers_ptr, at, vals, tag, WORLD: tl.constexpr):
    word = (tag.to(tl.int64) << 32) | (vals.to(tl.int64) & 0xFFFFFFFF)
    for r in tl.static_range(WORLD):
        base = tl.load(peers_ptr + r).to(tl.pointer_type(tl.int64))
        tl.atomic_xchg(base + at, word, sem="relaxed", scope="sys")


@triton.jit
def _get_bits(ptr, mask, tag, err_ptr, STOP: tl.constexpr):
    """The low words (int32) at 64-bit words ``ptr`` (where ``mask``) once each carries ``tag``; 0 elsewhere."""
    w = tl.atomic_add(ptr, 0, mask=mask, sem="relaxed", scope="sys")
    n = 0
    while (tl.max(tl.where(mask & ((w >> 32).to(tl.int32) != tag), 1, 0)) > 0) & (
        n < SPIN_LIMIT
    ):
        w = tl.atomic_add(ptr, 0, mask=mask, sem="relaxed", scope="sys")
        n += 1
    if n >= SPIN_LIMIT:
        tl.store(err_ptr, 1)
        if STOP:
            _asm("s_trap 2")
    return tl.where(mask, (w & 0xFFFFFFFF).to(tl.int32), 0)


@triton.jit
def _get(ptr, mask, other, tag, err_ptr, STOP: tl.constexpr):
    """The fp32 values at 64-bit words ``ptr`` (``other`` where not ``mask``) once each carries ``tag``."""
    v = _get_bits(ptr, mask, tag, err_ptr, STOP).to(tl.float32, bitcast=True)
    return tl.where(mask, v, other)


@triton.jit
def _fold_stats(
    stats_ptr,
    row,
    tag,
    err_ptr,
    NT: tl.constexpr,
    NT_P2: tl.constexpr,
    STOP: tl.constexpr,
):
    """The reference's ``_fold_stats`` on the tagged partials: (M, Z) of a row."""
    t = tl.arange(0, NT_P2)
    m = _get(stats_ptr + (row * NT + t) * 2, t < NT, -float("inf"), tag, err_ptr, STOP)
    s = _get(stats_ptr + (row * NT + t) * 2 + 1, t < NT, 0.0, tag, err_ptr, STOP)
    M = tl.max(m, axis=0)
    Z = tl.sum(tl.where(m > -float("inf"), s * tl.exp(m - M), 0.0), axis=0)
    return M, Z


@triton.jit
def _bisect(lo, hi, part_ptr, top_ps_ptr, row, num_rows, PASS, tag, err_ptr,
            SLOTS: tl.constexpr, NT: tl.constexpr, NT_P2: tl.constexpr, FANOUT: tl.constexpr,
            STOP: tl.constexpr):  # fmt: skip
    """The bounds of pass ``PASS`` from pass PASS - 1's (``lo``, ``hi``) and its masses: the reference pass
    kernel's step (``_top_p_pass_kernel``, PASS >= 1)."""
    j = tl.arange(0, FANOUT)
    t = tl.arange(0, NT_P2)
    stride_pass = num_rows * NT * FANOUT
    stride_row = NT * FANOUT
    step = (hi - lo + FANOUT) // FANOUT
    cand = tl.minimum(lo + (j + 1) * step - 1, hi)
    prev = part_ptr + (PASS - 1) * stride_pass + row * stride_row
    on = (t < NT)[:, None] & (j >= 0)[None, :]
    mass = _get(prev + t[:, None] * FANOUT + j[None, :], on, 0.0, tag, err_ptr, STOP)
    mass = tl.sum(mass, axis=0)
    target = 1.0 - tl.load(top_ps_ptr + row // SLOTS)
    first = tl.minimum(tl.min(tl.where(mass >= target, j, FANOUT), axis=0), FANOUT - 1)
    prev_cand = tl.sum(tl.where(j == first - 1, cand, 0), axis=0)
    hi = tl.sum(tl.where(j == first, cand, 0), axis=0)
    lo = tl.where(first == 0, lo, prev_cand + 1)
    return lo, hi


@triton.jit
def _final_pivot(lo, hi, part_ptr, tail_ptr, top_ps_ptr, row, num_rows, tag, err_ptr,
                 SLOTS: tl.constexpr, PASSES: tl.constexpr, NT: tl.constexpr, NT_P2: tl.constexpr,
                 FANOUT: tl.constexpr, STOP: tl.constexpr):  # fmt: skip
    """The reference's ``_final_pivot`` from the last pass's bounds (``lo``, ``hi``): (pivot key, kept mass)."""
    j = tl.arange(0, FANOUT)
    t = tl.arange(0, NT_P2)
    stride_row = NT * FANOUT
    step = (hi - lo + FANOUT) // FANOUT
    cand = tl.minimum(lo + (j + 1) * step - 1, hi)
    prev = part_ptr + (PASSES - 1) * num_rows * stride_row + row * stride_row
    on = (t < NT)[:, None] & (j >= 0)[None, :]
    mass = _get(prev + t[:, None] * FANOUT + j[None, :], on, 0.0, tag, err_ptr, STOP)
    mass = tl.sum(mass, axis=0)
    target = 1.0 - tl.load(top_ps_ptr + row // SLOTS)
    first = tl.minimum(tl.min(tl.where(mass >= target, j, FANOUT), axis=0), FANOUT - 1)
    prev_cand = tl.sum(tl.where(j == first - 1, cand, 0), axis=0)
    lo = tl.where(first == 0, lo, prev_cand + 1)
    tail = _get(
        tail_ptr + row * stride_row + t * FANOUT + first,
        t < NT,
        0.0,
        tag,
        err_ptr,
        STOP,
    )
    return lo, tl.sum(tail, axis=0)


@triton.jit
def _row_consts(stats_ptr, part_ptr, tail_ptr, top_ps_ptr, row, num_rows, tag, err_ptr,
                SLOTS: tl.constexpr, PASSES: tl.constexpr, NT: tl.constexpr, NT_P2: tl.constexpr,
                FANOUT: tl.constexpr, ONE_KEY: tl.constexpr, TOP_P: tl.constexpr, STOP: tl.constexpr):  # fmt: skip
    """(M, Z, pivot, kept) of target row ``row``, folded from the tagged partials (the bisection's bounds walked
    again from its passes' masses)."""
    M, Z = _fold_stats(stats_ptr, row, tag, err_ptr, NT, NT_P2, STOP)
    if TOP_P:
        lo = tl.full([], 0, tl.int32)
        hi = tl.full([], ONE_KEY, tl.int32)
        for PASS in range(1, PASSES):
            lo, hi = _bisect(lo, hi, part_ptr, top_ps_ptr, row, num_rows, PASS, tag, err_ptr, SLOTS, NT, NT_P2, FANOUT, STOP)  # fmt: skip
        pivot, kept = _final_pivot(lo, hi, part_ptr, tail_ptr, top_ps_ptr, row, num_rows, tag, err_ptr, SLOTS, PASSES, NT, NT_P2, FANOUT, STOP)  # fmt: skip
    else:
        pivot = tl.full([], 0, tl.int32)
        kept = tl.full([], 1.0, tl.float32)
    return M, Z, pivot, kept


@triton.jit
def _probs_of(x, inb, temp, M, Z):
    """The reference's ``_target_probs`` on loaded logits ``x``."""
    return tl.where(inb, tl.exp(x / temp - M) / Z, 0.0)


@triton.jit
def _kept_of(x, inb, temp, M, Z, pivot, kept):
    """The reference's ``_kept_probs`` on loaded logits ``x``."""
    p = _probs_of(x, inb, temp, M, Z)
    return tl.where(p.to(tl.int32, bitcast=True) >= pivot, p / kept, 0.0)


@triton.jit
def _residual_of(p, y, inb, dtemp, DM, DZ):
    """The reference's ``_residual`` on loaded draft logits ``y``."""
    q = tl.where(inb, tl.exp(y.to(tl.float32) / dtemp - DM) / DZ, 0.0)
    q = tl.where((q >= 0.0) & (q <= 1.0), q, 0.0)
    diff = p - q
    return tl.where(diff > 0.0, diff, 0.0)


@triton.jit
def _stats_step(
    m,
    acc,
    x,
    offs,
    inb,
    base,
    mask_ptr,
    row,
    mask_words,
    gcol0,
    temp,
    HAS_MASK: tl.constexpr,
):
    """One block of the reference ``_stats_kernel``'s target-row loop, on loaded logits ``x``."""
    if HAS_MASK:
        gofs = gcol0 + offs
        word = tl.load(
            mask_ptr + row.to(tl.int64) * mask_words + gofs // 32,
            mask=inb & (gofs // 32 < mask_words),
            other=-1,
        )
        banned = inb & (((word >> (gofs % 32)) & 1) == 0)
        # write-through: the final draw's workgroup reads the shard
        tl.store(base + offs, -float("inf"), mask=banned, cache_modifier=".wt")
        x = tl.where(banned, -float("inf"), x)
    x = x / temp
    m_new = tl.maximum(m, x)
    live = m_new > -float("inf")
    acc = tl.where(live, acc * tl.exp(m - m_new) + tl.exp(x - m_new), 0.0)
    return m_new, acc


@triton.jit
def _dstats_step(m, acc, y, dtemp):
    """One block of the reference ``_stats_kernel``'s draft-row loop, on loaded draft logits ``y``."""
    x = y.to(tl.float32) / dtemp
    m_new = tl.maximum(m, x)
    live = m_new > -float("inf")
    acc = tl.where(live, acc * tl.exp(m - m_new) + tl.exp(x - m_new), 0.0)
    return m_new, acc


@triton.jit
def _pass_step(mass, tail, x, inb, temp, M, Z, cand, cand_lo, LAST: tl.constexpr):
    """One block of the reference ``_top_p_pass_kernel``'s loop, on loaded logits ``x``."""
    p = _probs_of(x, inb, temp, M, Z)
    key = p.to(tl.int32, bitcast=True)
    mass += tl.where(key[:, None] <= cand[None, :], p[:, None], 0.0)
    if LAST:
        tail += tl.where(key[:, None] >= cand_lo[None, :], p[:, None], 0.0)
    return mass, tail


@triton.jit
def _mass_step(
    racc,
    pacc,
    x,
    y,
    inb,
    temp,
    M,
    Z,
    pivot,
    kept,
    dtemp,
    DM,
    DZ,
    last_slot,
    SIM: tl.constexpr,
):
    """One block of the reference ``_mass_kernel``'s loop, on loaded logits ``x`` and draft logits ``y``."""
    p = _kept_of(x, inb, temp, M, Z, pivot, kept)
    if last_slot:
        r = p
    else:
        r = _residual_of(p, y, inb, dtemp, DM, DZ)
    racc += tl.sum(r, axis=0)
    if SIM:
        pacc += tl.sum(p, axis=0)
    return racc, pacc


@triton.jit
def _owner(parts, t, target, total, NT: tl.constexpr):
    """(chunk, prefix) of the final draw, as the reference's ``_sample_kernel`` picks it: the first chunk j whose
    [prefix_j, prefix_j + mass_j) holds ``target``, else (a rounding gap) the last chunk with mass whose prefix is
    at or below it; chunk -1 (the token is vocab - 1) when ``target`` >= ``total``."""
    first = tl.full((), NT, tl.int32)
    last_at = tl.full((), 0, tl.int32)
    for j in range(NT):
        pj = tl.sum(tl.where(t < j, parts, 0.0), axis=0)
        mj = tl.sum(tl.where(t == j, parts, 0.0), axis=0)
        claims = (pj <= target) & (target < pj + mj)
        first = tl.where(claims & (first == NT), j, first)
        last_at = tl.where((mj > 0.0) & (pj <= target), j, last_at)
    owner = tl.where(first < NT, first, last_at)
    owner = tl.where(target < total, owner, -1)
    prefix = tl.sum(tl.where(t < owner, parts, 0.0), axis=0)
    return owner, prefix


@triton.jit(
    do_not_specialize=["rank", "num_rows", "mask_words", "stride_cand", "grid_rank"],
    do_not_specialize_on_alignment=[
        "temp_ptr", "draft_temp_ptr", "top_ps_ptr", "cand_ptr", "uni_ptr", "sim_len_ptr",
        "correct_len_ptr", "cap_trim_ptr", "bonus_ptr",
    ],
)  # fmt: skip
def _accept_kernel(
    logits_ptr, mask_ptr, temp_ptr, draft_ptr, draft_temp_ptr, top_ps_ptr, cand_ptr, uni_ptr, sim_len_ptr,
    correct_len_ptr, cap_trim_ptr, bonus_ptr, peers_ptr,
    rank, num_rows, mask_words, draft_row_stride, stride_l, stride_cand, grid_rank,
    VOCAB: tl.constexpr, W: tl.constexpr, SLOTS: tl.constexpr, GAMMA: tl.constexpr, HAS_MASK: tl.constexpr,
    TOP_P: tl.constexpr, SIM: tl.constexpr, NT: tl.constexpr, NT_P2: tl.constexpr, NTL: tl.constexpr,
    CHUNK: tl.constexpr, BLOCK: tl.constexpr, FANOUT: tl.constexpr, PASSES: tl.constexpr, ONE_KEY: tl.constexpr,
    SLOTS_P2: tl.constexpr, WORLD: tl.constexpr, VRANKS: tl.constexpr, L_COPY: tl.constexpr,
    L_STATS: tl.constexpr, L_PART: tl.constexpr, L_TAIL: tl.constexpr, L_RMASS: tl.constexpr,
    L_PMASS: tl.constexpr, L_PCAND: tl.constexpr, L_TOK: tl.constexpr, L_BOUNDS: tl.constexpr,
    L_LAUNCH: tl.constexpr, L_DONE: tl.constexpr, L_ENDED: tl.constexpr, L_ERROR: tl.constexpr,
    STOP: tl.constexpr,
):  # fmt: skip
    pid = tl.program_id(0)
    vr = pid // grid_rank  # the rank this workgroup stands for (0 unless VRANKS > 1)
    wg = pid % grid_rank
    rank = rank + vr
    # this rank's shard: columns [rank * W, rank * W + W) of the vocabulary, at column lcol0 of the logits rows
    gcol0 = rank * W
    lcol0 = vr * W if VRANKS > 1 else 0
    shard = logits_ptr + lcol0
    me = tl.load(peers_ptr + rank).to(tl.pointer_type(tl.int64))
    launch = tl.load((me + L_LAUNCH).to(tl.pointer_type(tl.int32)), volatile=True)
    ended = tl.load((me + L_ENDED).to(tl.pointer_type(tl.int32)), volatile=True)
    tag = launch + 1
    par = (launch % 2) * L_COPY  # this launch's copy of the pushed regions
    stats_ptr = me + par + L_STATS
    part_ptr = me + par + L_PART
    tail_ptr = me + par + L_TAIL
    rmass_ptr = me + par + L_RMASS
    pmass_ptr = me + par + L_PMASS
    pcand_ptr = me + par + L_PCAND
    tok_ptr = me + par + L_TOK
    bounds_ptr = (me + L_BOUNDS).to(tl.pointer_type(tl.int32))
    err_ptr = (me + L_ERROR).to(tl.pointer_type(tl.int32))
    bs = num_rows // SLOTS
    n_draft = bs * GAMMA
    out_cl = correct_len_ptr + vr * bs
    out_trim = cap_trim_ptr + vr * bs
    out_bonus = bonus_ptr + vr * bs * (1 + SIM)
    vocab = VOCAB

    # ---- 0: stats
    for item in range(wg, (num_rows + n_draft) * NTL, grid_rank):
        row = item // NTL
        lt = item % NTL
        tile = rank * NTL + lt
        start = lt * CHUNK
        end = start + CHUNK
        m = tl.full([BLOCK], -float("inf"), tl.float32)
        acc = tl.zeros([BLOCK], tl.float32)
        if row < num_rows:
            temp = tl.load(temp_ptr + row // SLOTS)
            base = shard + row.to(tl.int64) * stride_l
            # the chunk's four blocks loaded first, then the reference's loop in its order
            o0 = start + tl.arange(0, BLOCK)
            x0 = tl.load(base + o0, mask=o0 < end, other=-float("inf"))
            x1 = tl.load(base + o0 + BLOCK, mask=o0 + BLOCK < end, other=-float("inf"))
            x2 = tl.load(
                base + o0 + 2 * BLOCK, mask=o0 + 2 * BLOCK < end, other=-float("inf")
            )
            x3 = tl.load(
                base + o0 + 3 * BLOCK, mask=o0 + 3 * BLOCK < end, other=-float("inf")
            )
            m, acc = _stats_step(
                m,
                acc,
                x0,
                o0,
                o0 < end,
                base,
                mask_ptr,
                row,
                mask_words,
                gcol0,
                temp,
                HAS_MASK,
            )
            m, acc = _stats_step(m, acc, x1, o0 + BLOCK, o0 + BLOCK < end, base, mask_ptr, row, mask_words, gcol0, temp, HAS_MASK)  # fmt: skip
            m, acc = _stats_step(m, acc, x2, o0 + 2 * BLOCK, o0 + 2 * BLOCK < end, base, mask_ptr, row, mask_words, gcol0, temp, HAS_MASK)  # fmt: skip
            m, acc = _stats_step(m, acc, x3, o0 + 3 * BLOCK, o0 + 3 * BLOCK < end, base, mask_ptr, row, mask_words, gcol0, temp, HAS_MASK)  # fmt: skip
        else:
            drow = row - num_rows
            dtemp = tl.load(draft_temp_ptr + drow // GAMMA)
            dbase = draft_ptr + drow.to(tl.int64) * draft_row_stride + gcol0
            o0 = start + tl.arange(0, BLOCK)
            y0 = tl.load(dbase + o0, mask=o0 < end, other=-float("inf"))
            y1 = tl.load(dbase + o0 + BLOCK, mask=o0 + BLOCK < end, other=-float("inf"))
            y2 = tl.load(
                dbase + o0 + 2 * BLOCK, mask=o0 + 2 * BLOCK < end, other=-float("inf")
            )
            y3 = tl.load(
                dbase + o0 + 3 * BLOCK, mask=o0 + 3 * BLOCK < end, other=-float("inf")
            )
            m, acc = _dstats_step(m, acc, y0, dtemp)
            m, acc = _dstats_step(m, acc, y1, dtemp)
            m, acc = _dstats_step(m, acc, y2, dtemp)
            m, acc = _dstats_step(m, acc, y3, dtemp)
        row_max = tl.max(m, axis=0)
        total = tl.sum(
            tl.where(m > -float("inf"), acc * tl.exp(m - row_max), 0.0), axis=0
        )
        at = par + L_STATS + (row * NT + tile) * 2
        _put(peers_ptr, at, row_max, tag, WORLD)
        _put(peers_ptr, at + 1, total, tag, WORLD)
    # the masked logits reach memory before any later push of this workgroup releases them
    _asm("s_waitcnt vmcnt(0)")

    j = tl.arange(0, FANOUT)
    # ---- 1 .. PASSES: the top-p pivot's bisection
    if TOP_P:
        for PASS in tl.static_range(PASSES):
            stride_pass = num_rows * NT * FANOUT
            stride_row = NT * FANOUT
            for item in range(wg, num_rows * NTL, grid_rank):
                row = item // NTL
                lt = item % NTL
                tile = rank * NTL + lt
                own = bounds_ptr + (row * NTL + lt) * 2 * (
                    PASSES + 1
                )  # this item's bounds, by pass
                lo = tl.full([], 0, tl.int32)
                hi = tl.full([], ONE_KEY, tl.int32)
                if PASS >= 2:
                    lo = tl.load(own + (PASS - 1) * 2)
                    hi = tl.load(own + (PASS - 1) * 2 + 1)
                if PASS >= 1:
                    lo, hi = _bisect(lo, hi, part_ptr, top_ps_ptr, row, num_rows, PASS, tag, err_ptr, SLOTS, NT, NT_P2, FANOUT, STOP)  # fmt: skip
                    tl.store(own + PASS * 2, lo)
                    tl.store(own + PASS * 2 + 1, hi)

                temp = tl.load(temp_ptr + row // SLOTS)
                M, Z = _fold_stats(stats_ptr, row, tag, err_ptr, NT, NT_P2, STOP)
                step = (hi - lo + FANOUT) // FANOUT
                cand = tl.minimum(lo + (j + 1) * step - 1, hi)
                cand_lo = tl.minimum(lo + j * step, hi + 1)
                mass = tl.zeros([BLOCK, FANOUT], dtype=tl.float32)
                tail = tl.zeros([BLOCK, FANOUT], dtype=tl.float32)
                start = lt * CHUNK
                end = start + CHUNK
                base = shard + row.to(tl.int64) * stride_l
                LAST = PASS == PASSES - 1
                # one block at a time: the [BLOCK, FANOUT] compares of four blocks would be live together
                for v0 in range(start, end, BLOCK):
                    offs = v0 + tl.arange(0, BLOCK)
                    x = tl.load(base + offs, mask=offs < end, other=-float("inf"))
                    mass, tail = _pass_step(
                        mass, tail, x, offs < end, temp, M, Z, cand, cand_lo, LAST
                    )
                at = (
                    par
                    + L_PART
                    + PASS * stride_pass
                    + row * stride_row
                    + tile * FANOUT
                    + j
                )
                _put(peers_ptr, at, tl.sum(mass, axis=0), tag, WORLD)
                if LAST:
                    at = par + L_TAIL + row * stride_row + tile * FANOUT + j
                    _put(peers_ptr, at, tl.sum(tail, axis=0), tag, WORLD)

    # ---- PASSES + 1: the final-sample masses, p at the candidate tokens
    for item in range(wg, num_rows * NTL, grid_rank):
        row = item // NTL
        lt = item % NTL
        tile = rank * NTL + lt
        req = row // SLOTS
        slot = row % SLOTS
        temp = tl.load(temp_ptr + req)
        M, Z = _fold_stats(stats_ptr, row, tag, err_ptr, NT, NT_P2, STOP)
        if TOP_P:
            own = bounds_ptr + (row * NTL + lt) * 2 * (PASSES + 1)
            lo = tl.load(own + (PASSES - 1) * 2)
            hi = tl.load(own + (PASSES - 1) * 2 + 1)
            pivot, kept = _final_pivot(lo, hi, part_ptr, tail_ptr, top_ps_ptr, row, num_rows, tag, err_ptr, SLOTS, PASSES, NT, NT_P2, FANOUT, STOP)  # fmt: skip
        else:
            pivot = tl.full([], 0, tl.int32)
            kept = tl.full([], 1.0, tl.float32)
        drow = req * (SLOTS - 1) + tl.minimum(slot, SLOTS - 2)
        dtemp = tl.load(draft_temp_ptr + req)
        DM, DZ = _fold_stats(stats_ptr, num_rows + drow, tag, err_ptr, NT, NT_P2, STOP)
        start = lt * CHUNK
        end = start + CHUNK
        racc = 0.0
        pacc = 0.0
        base = shard + row.to(tl.int64) * stride_l
        dbase = draft_ptr + gcol0 + drow.to(tl.int64) * draft_row_stride
        last_slot = slot == SLOTS - 1
        for v0 in range(start, end, BLOCK):
            offs = v0 + tl.arange(0, BLOCK)
            inb = offs < end
            x = tl.load(base + offs, mask=inb, other=-float("inf"))
            y = tl.load(
                dbase + offs, mask=inb & (slot < SLOTS - 1), other=-float("inf")
            )
            racc, pacc = _mass_step(
                racc,
                pacc,
                x,
                y,
                inb,
                temp,
                M,
                Z,
                pivot,
                kept,
                dtemp,
                DM,
                DZ,
                last_slot,
                SIM,
            )
        _put(peers_ptr, par + L_RMASS + row * NT + tile, racc, tag, WORLD)
        if SIM:
            _put(peers_ptr, par + L_PMASS + row * NT + tile, pacc, tag, WORLD)
        if slot < SLOTS - 1:
            # the chain walk's p at slot `slot`'s candidate, on the rank whose chunk holds its column
            tok = tl.load(cand_ptr + req * stride_cand + 1 + slot)
            if tok // CHUNK == tile:
                x = tl.load(shard + row.to(tl.int64) * stride_l + (tok - gcol0))
                pc = tl.exp(x / temp - M) / Z
                pc = tl.where(pc.to(tl.int32, bitcast=True) >= pivot, pc / kept, 0.0)
                _put(peers_ptr, par + L_PCAND + row, pc, tag, WORLD)

    # ---- PASSES + 2: the chain walk and the final draw; the chunk's rank pushes the token
    task = wg
    req = task // (1 + SIM)
    which = task % (1 + SIM)
    if task < bs * (1 + SIM):
        temp = tl.load(temp_ptr + req)
        dtemp = tl.load(draft_temp_ptr + req)
        uni = uni_ptr + req * (SLOTS + SIM)
        if which == 0:
            i = tl.arange(0, SLOTS_P2)
            live = i < SLOTS - 1
            DM = tl.zeros([SLOTS_P2], tl.float32)
            DZ = tl.full([SLOTS_P2], 1.0, tl.float32)
            for ii in tl.static_range(SLOTS - 1):
                dm, dz = _fold_stats(
                    stats_ptr,
                    num_rows + req * (SLOTS - 1) + ii,
                    tag,
                    err_ptr,
                    NT,
                    NT_P2,
                    STOP,
                )
                DM = tl.where(i == ii, dm, DM)
                DZ = tl.where(i == ii, dz, DZ)
            tok = tl.load(cand_ptr + req * stride_cand + 1 + i, mask=live, other=0)
            p = _get(pcand_ptr + req * SLOTS + i, live, 0.0, tag, err_ptr, STOP)
            drow = req * (SLOTS - 1) + i
            y = tl.load(
                draft_ptr + drow.to(tl.int64) * draft_row_stride + tok,
                mask=live,
                other=0.0,
            )
            q = tl.exp(y.to(tl.float32) / dtemp - DM) / DZ
            coin = tl.load(uni + i, mask=live, other=1.0)
            accepted = ((q > 0.0) & (q <= 1.0)) & (coin * q < p)
            num_accept = tl.min(tl.where(accepted & live, SLOTS - 1, i), axis=0)
            tl.store(out_cl + req, num_accept)
            tl.store(out_trim + req, 0)
            slot = num_accept
            residual = num_accept < SLOTS - 1
            mass_ptr = rmass_ptr
            coin = tl.load(uni + SLOTS - 1)
        else:
            slot = tl.load(sim_len_ptr).to(tl.int32)
            residual = slot < 0
            mass_ptr = pmass_ptr
            coin = tl.load(uni + SLOTS)
        row = req * SLOTS + slot
        t = tl.arange(0, NT_P2)
        parts = _get(mass_ptr + row * NT + t, t < NT, 0.0, tag, err_ptr, STOP)
        total = tl.sum(parts, axis=0)
        target = coin * total
        my_tile, prefix = _owner(parts, t, target, total, NT)
        if (my_tile >= 0) & (my_tile // NTL == rank):
            # the chunk was masked by another workgroup (phase 0): read it past this CU's caches
            _asm("buffer_inv sc0 sc1")
            M, Z, pivot, kept = _row_consts(stats_ptr, part_ptr, tail_ptr, top_ps_ptr, row, num_rows, tag, err_ptr, SLOTS, PASSES, NT, NT_P2, FANOUT, ONE_KEY, TOP_P, STOP)  # fmt: skip
            drow = req * (SLOTS - 1) + tl.minimum(slot, SLOTS - 2)
            DM, DZ = _fold_stats(
                stats_ptr, num_rows + drow, tag, err_ptr, NT, NT_P2, STOP
            )
            start = (my_tile - rank * NTL) * CHUNK
            end = start + CHUNK
            cum = prefix
            token = -1
            last_live = start
            for v0 in range(start, end, BLOCK):
                if token < 0:
                    offs = v0 + tl.arange(0, BLOCK)
                    inb = offs < end
                    x = tl.load(
                        shard + row.to(tl.int64) * stride_l + offs,
                        mask=inb,
                        other=-float("inf"),
                    )
                    w = _kept_of(x, inb, temp, M, Z, pivot, kept)
                    if residual:
                        y = tl.load(
                            draft_ptr
                            + drow.to(tl.int64) * draft_row_stride
                            + gcol0
                            + offs,
                            mask=inb,
                            other=-float("inf"),
                        )
                        w = _residual_of(w, y, inb, dtemp, DM, DZ)
                    above = (cum + tl.cumsum(w, axis=0)) > target
                    if tl.max(above.to(tl.int32), axis=0) > 0:
                        token = v0 + tl.argmax(above.to(tl.int32), axis=0)
                    live = tl.max(tl.where(w > 0.0, offs, -1), axis=0)
                    last_live = tl.maximum(last_live, live)
                    cum += tl.sum(w, axis=0)
            # Rounding can leave the chunk's running sum short of its total: its last
            # positive weight then holds the target.
            token = tl.where(token >= 0, token, last_live) + gcol0
            _put_i32(peers_ptr, par + L_TOK + task, token, tag, WORLD)
        if my_tile >= 0:
            o = tl.arange(0, 2)
            bonus = tl.sum(
                _get_bits(tok_ptr + task + o, o < 1, tag, err_ptr, STOP), axis=0
            )
        else:
            bonus = tl.full([], vocab - 1, tl.int32)
        tl.store(out_bonus + req * (1 + SIM) + which, bonus.to(tl.int64))

    # ---- the launch's end on this rank: the last workgroup to end advances the launch count
    _asm("s_waitcnt vmcnt(0)")
    tl.debug_barrier()
    k = tl.arange(0, 256)  # one element a thread: the masked atomic runs once
    done = (me + L_DONE).to(tl.pointer_type(tl.int32))
    old = tl.atomic_add(done + k * 0, 1, mask=k == 0, sem="relaxed", scope="sys")
    last = tl.max(tl.where(k == 0, old - (ended + grid_rank - 1), -1), axis=0) == 0
    if last:
        tl.store((me + L_ENDED).to(tl.pointer_type(tl.int32)), ended + grid_rank)
        tl.store((me + L_LAUNCH).to(tl.pointer_type(tl.int32)), launch + 1)


class AcceptExchange:
    """One rank's exchange buffer for ``sharded_sampling_accept`` (uncached peer memory, built over the TP group's
    CPU group on every rank together, before any graph is captured), or, with ``vranks`` > 1 on one process, the
    buffers of that many ranks on this GPU."""

    def __init__(
        self,
        vocab: int,
        device: torch.device,
        group=None,
        rank: int = 0,
        vranks: int = 1,
    ):
        from sgl_amd_mono.common.peer import PeerBuffer

        assert vocab % (WORLD * CHUNK) == 0, vocab
        self.vocab, self.rank, self.vranks = vocab, rank, vranks
        self.nt = vocab // CHUNK
        self.layout = _layout(self.nt)
        nbytes = self.layout["words"] * 8
        if vranks == 1:
            self.buffers = [PeerBuffer(nbytes, group, rank, WORLD, device)]
            self.peers = self.buffers[0].addresses
        else:
            assert vranks == WORLD and rank == 0
            self.buffers = [
                PeerBuffer(nbytes, None, r, 1, device) for r in range(WORLD)
            ]
            self.peers = torch.tensor(
                [b.local for b in self.buffers], dtype=torch.int64, device=device
            )

    def error(self) -> int:
        """1 if a wait on this rank gave up, else 0 (test use)."""
        words = self.buffers[0].bytes.view(torch.int32)
        return int(words[2 * self.layout["error"]].item())


def sharded_sampling_accept(
    *,
    exchange: AcceptExchange,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: Optional[torch.Tensor],
    draft_logits: torch.Tensor,
    draft_temperatures: torch.Tensor,
    grammar_mask: Optional[torch.Tensor] = None,
    simulated_correct_len: Optional[torch.Tensor] = None,
    uniforms: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``fused_sampling_accept``'s (correct_len int32, bonus int64, cap_trim_lens int32), each [bs], with
    ``target_logits`` this rank's vocabulary shard [bs x slots, vocab / 4] fp32 (row stride free, unit column
    stride), every rank of the group calling it together. The other arguments are ``fused_sampling_accept``'s;
    ``grammar_mask`` is the whole vocabulary's (this rank applies its columns to its shard, in place). With
    ``exchange.vranks`` > 1, ``target_logits`` is the whole [rows, vocab] matrix (rank r's shard its columns
    r x vocab / 4 ..), and the outputs are each rank's, stacked: [vranks x bs]."""
    bs, slots = candidates.shape
    vocab = exchange.vocab
    w = vocab // WORLD
    vr = exchange.vranks
    num_rows = target_logits.shape[0]
    gamma = slots - 1
    assert slots == SLOTS and num_rows == bs * slots and bs <= MAX_BS
    assert (
        target_logits.shape[1] == (vocab if vr > 1 else w)
        and target_logits.stride(1) == 1
    )
    assert target_logits.dtype == torch.float32
    assert candidates.stride(1) == 1
    assert draft_logits.shape[:2] == (bs, gamma) and draft_logits.stride(2) == 1
    assert draft_logits.shape[2] >= vocab
    device = target_logits.device
    sim = simulated_correct_len is not None
    top_p = top_ps is not None
    if uniforms is None:
        uniforms = torch.rand(
            (bs, slots + int(sim)), dtype=torch.float32, device=device
        )
    temps = temperatures.reshape(-1).to(torch.float32).contiguous()
    dtemps = draft_temperatures.reshape(-1).to(torch.float32).contiguous()
    top_ps = (
        top_ps.reshape(-1).to(torch.float32).contiguous() if top_p else temps
    )  # unread without top-p
    draft_row_stride = draft_logits.stride(1)
    assert draft_logits.stride(0) == gamma * draft_row_stride
    nt = exchange.nt
    ntl = nt // WORLD
    grid_rank = min(
        GRID_CAP // vr, num_rows * ntl
    )  # one GPU standing in for the group: all ranks resident
    assert bs * (1 + int(sim)) <= grid_rank
    correct_len = torch.empty((vr * bs,), dtype=torch.int32, device=device)
    cap_trim_lens = torch.empty((vr * bs,), dtype=torch.int32, device=device)
    bonus = torch.empty((vr * bs, 1 + int(sim)), dtype=torch.int64, device=device)
    has_mask = grammar_mask is not None
    lay = exchange.layout
    _accept_kernel[(vr * grid_rank,)](
        target_logits, grammar_mask if has_mask else target_logits, temps, draft_logits, dtemps, top_ps,
        candidates, uniforms, simulated_correct_len if sim else correct_len,
        correct_len, cap_trim_lens, bonus, exchange.peers,
        exchange.rank, num_rows, grammar_mask.shape[1] if has_mask else 0, draft_row_stride,
        target_logits.stride(0), candidates.stride(0), grid_rank,
        VOCAB=vocab, W=w, SLOTS=slots, GAMMA=gamma, HAS_MASK=has_mask, TOP_P=top_p, SIM=sim,
        NT=nt, NT_P2=triton.next_power_of_2(nt), NTL=ntl, CHUNK=CHUNK, BLOCK=BLOCK, FANOUT=FANOUT,
        PASSES=PASSES, ONE_KEY=ONE_KEY, SLOTS_P2=triton.next_power_of_2(slots), WORLD=WORLD, VRANKS=vr,
        L_COPY=lay["copy"], L_STATS=lay["stats"], L_PART=lay["part"], L_TAIL=lay["tail"], L_RMASS=lay["rmass"],
        L_PMASS=lay["pmass"], L_PCAND=lay["pcand"], L_TOK=lay["tok"], L_BOUNDS=lay["bounds"],
        L_LAUNCH=lay["launch"], L_DONE=lay["done"], L_ENDED=lay["ended"], L_ERROR=lay["error"],
        STOP=STOP, num_warps=4,
    )  # fmt: skip
    return correct_len, bonus[:, -1], cap_trim_lens
