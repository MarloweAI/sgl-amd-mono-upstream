# SPDX-License-Identifier: Apache-2.0
"""In-launch all-reduce stages of a TP4 decode layer (hidden 8192, at most 56
rows), for persistent FlyDSL launches whose CTAs are all resident.

Two all-reduces, each in three device calls that every CTA of the launch makes,
in this order:

- attention (the bf16 O-projection partial [T, 8192]):
  `attn_publish` (a producer's 4 columns of a row), `attn_reduce` (the CTAs
  that own the sum do it; the others return), `attn_wait_rows` (a row's sum
  arrived: the summed rows, bf16, readable in this rank's memory) or
  `attn_wait_sum` (4 summed columns);
- MoE (the fp32 shared-expert partial and the routed-expert partial [T, 8192]),
  with the out-norm's first step in the gather: `moe_publish_shared` /
  `moe_publish_routed` (producers), then on the summing CTAs `moe_take` (a
  thread's 8 columns summed), `moe_publish_sq` / `moe_wait_sq` (the row's 16
  sum-of-squares partials, exchanged), `moe_push_branch` (the caller's normed
  branch, bf16, to every rank) and `moe_done`; `moe_wait_rows` (a row's branch
  arrived: the branch rows, bf16).

Every element is summed in fp32 in rank order 0, 1, 2, 3 on one rank and the
same bits reach every rank; the attention sum is rounded once to bf16, as the
O projection's all-reduce rounds it.

Transport: producers push their words into the summing rank's memory as
sentinel cells (`sync.put_sent`: plain words, an unwritten word is all ones),
so the sum polls local memory; the summing CTA re-arms the cells it read. The
sums are pushed as plain words into every rank's row buffer, and after their
stores are acknowledged the summing CTA stores the launch's tag into its word
of every rank's box; `*_wait_rows` polls a row's box words (its 4 quarters'
summing CTAs, one word a lane), so a row's consumer (its norm: the norm runs
in the gather) starts once that row is summed.
Pushes run 30-35 GB/s a link on MI355X against 45 GB/s for system-scope pulls,
but a pull of tagged words carries twice the bytes and a pull of plain words
needs a flag round trip first.

Both are two-shot: rank r receives column quarter r of every rank's partial,
sums it (two CTAs a row) and pushes the summed quarter to every rank. (A
one-shot attention, every rank summing every row, measured slower at 7 rows:
5.4 against 4.7 us, its pushes carry the whole partial.)
- MoE: shared and routed together. Rank q owns columns 1024 q .. + 1023 and
  4096 + 1024 q .. + 1023, the columns of the out-norm's Triton threads
  256 q .. 256 q + 255 (each sums 4 columns of each half): its summing CTAs
  take their sums of squares in the reference's order, exchange the 16 warp
  sums of a row, and gather the bf16 branch (2 bytes a column, not the fp32
  shared and routed sums' 8).
  The routed partial travels as bf16 pairs: on this model it is exactly
  bf16-valued by construction (`_expert_rmsnorm_route_sum_kernel` in
  `sglang/kernels/ops/moe/ergo.py` rounds its fp32 sum to bf16 before storing,
  and rows without a local route store 0); its sum is fp32.

The launch's tag is `step_tag(epoch, slot)`: the caller's launcher bumps the
epoch word once a step; each launch has its own slot. No region is reused before
every rank has finished reading it: a rank's next push into a peer's cells or
rows needs that peer's earlier launch to have finished (it waits for this
rank's sums), and cells are re-armed by their only reader before the reader's
box store.

Roles: CTAs [0, 2T) sum; every CTA may publish and wait. `ArStageCtx.stamps` (a device address, or None)
records the summing CTAs' arrival and done times for the stage bench.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import T as IR

from sgl_amd_mono.common.ops import (
    CM_SYS,
    ballot,
    bf2_f32,
    bf16_pair,
    clock,
    ld_i32,
    load_ptr64,
    peer_bases,
    read_lane_i32,
    rsrc,
    uniform,
    wait_vmem,
)
from sgl_amd_mono.common.sync import SENT, _spin, sent_word

WORLD = 4
HIDDEN = 8192
QUARTER = HIDDEN // WORLD  # columns a rank sums in two-shot
MAX_ROWS = 56
MAX_PARTS = 4  # summing CTAs a quarter of a row, at most
BOX_WORDS = WORLD * MAX_ROWS * MAX_PARTS  # one a summing CTA
ATTN_PARTS = 2  # two-shot attention: summing CTAs a quarter of a row (a pair a thread)
MOE_PARTS = (
    2  # MoE: summing CTAs a quarter of a row (a warp of the out-norm's 4 a CTA wave)
)
SQ_WARPS = 16  # the out-norm's warps (64 threads, 8 columns a thread)
MOE_BLOCK = (
    HIDDEN // 8
)  # MoE ownership: column blocks of 1024, rank q owns blocks q and q + 4
TAG_SLOTS = 256  # a step's tags: epoch x 256 + a launch's slot
EPOCH_PERIOD = 1 << 22  # epochs before the tag wraps (keeps it a positive int32)


def step_tag(epoch, slot):
    """This launch's tag: ``epoch`` is the address of the epoch word the launcher
    bumps once a step, ``slot`` the launch's slot in the step, so no other step's
    or launch's tag ever passes for this one's and nothing is zeroed."""
    e = uniform(ld_i32(epoch, 0))
    return (e % EPOCH_PERIOD) * TAG_SLOTS + slot + 1


def _sizes():
    """Regions of one rank's buffer, (name, words, sentinel cells?)."""
    r = MAX_ROWS
    return [
        (
            "attn_cells",
            WORLD * r * (QUARTER // 2),
            True,
        ),  # [src][row][pair of the quarter]
        ("attn_rows", r * (HIDDEN // 2), False),  # [row][pair], bf16 sums
        ("attn_box", BOX_WORDS, False),
        (
            "moe_cells_shared",
            WORLD * r * QUARTER,
            True,
        ),  # [src][row][column of the quarter]
        (
            "moe_cells_routed",
            WORLD * r * (QUARTER // 2),
            True,
        ),  # [src][row][pair of the quarter]
        ("moe_sq", r * SQ_WARPS * 2, False),  # [row][warp]: (sum of squares, tag)
        ("moe_rows_branch", r * (HIDDEN // 2), False),  # [row][pair], bf16
        ("moe_box", BOX_WORDS, False),
    ]


class Layout:
    """Word offsets of the regions in one rank's buffer (64-word aligned)."""

    def __init__(self):
        self.offsets, self.cells, off = {}, [], 0
        for name, words, cells in _sizes():
            self.offsets[name] = off
            if cells:
                self.cells.append((off, words))
            off += -(-words // 64) * 64
        self.words = off

    def __getitem__(self, name):
        return self.offsets[name]


LAYOUT = Layout()


class ArStageCtx:
    """A launch's view of the stages: every rank's buffer base (`peers`: the
    address of an int64[4] table), this rank, the launch's tag (from the epoch
    word's address and the launch's slot) and the row count `rows` (static)."""

    def __init__(self, peers, epoch, slot, rank, rows, stamps=None):
        assert 1 <= rows <= MAX_ROWS, rows
        self.peers = peers
        self.bases = peer_bases(peers, WORLD)
        self.rank = fx.Int32(rank)
        self.own = load_ptr64(peers, self.rank)
        self.tag = step_tag(epoch, slot)
        self.rows = rows
        self.stamps = stamps


def _addr(base, region):
    return base + fx.Int64(LAYOUT[region] * 4)


def _words(words):
    # One store's value: an Int32, or a vector of 2 or 4.
    if len(words) == 1:
        return fx.Int32(words[0])
    return fx.Vector.from_elements([fx.Int32(w) for w in words], fx.Int32)


@flyc.jit
def _push(ctx, dest, region, index, words):
    """Store `words` (Int32) at word `index` of `region` on rank `dest` (a
    traced rank, per lane), at system scope."""
    vec = _words(words)
    dests = [rsrc(_addr(b, region)) for b in ctx.bases]
    for p in range_constexpr(WORLD):
        if dest == p:
            bo.buffer_store(vec, dests[p], index, cache_modifier=CM_SYS)


def _push_all(ctx, region, index, words):
    vec = _words(words)
    for p in range_constexpr(WORLD):
        bo.buffer_store(
            vec, rsrc(_addr(ctx.bases[p], region)), index, cache_modifier=CM_SYS
        )


@flyc.jit
def _stamp(ctx, slot):
    """Thread 0 of a CTA records the realtime clock in stamp `slot` of its CTA."""
    if const_expr(ctx.stamps is not None):
        stamps = rsrc(ctx.stamps)
        if fx.Int32(fx.thread_idx.x) == 0:
            t = clock()
            i = (fx.Int32(fx.block_idx.x) * 8 + slot) * 2
            bo.buffer_store(
                fx.Vector.from_elements([fx.Int32(t), fx.Int32(t >> 32)], fx.Int32),
                stamps,
                i,
            )


@flyc.jit
def _box_done(ctx, region, word):
    """After this CTA's pushes are acknowledged: the tag into `word` of every
    rank's box."""
    tag = ctx.tag
    wait_vmem()
    gpu.barrier()
    tid = fx.Int32(fx.thread_idx.x)
    if tid < WORLD:
        _push(ctx, tid, region, word, [tag])


@flyc.jit
def _wait_row(ctx, region, parts, row):
    """Wave 0 polls `row`'s box words (every quarter's `parts` summing CTAs, a
    word a lane) until each holds the launch's tag; the CTA then continues."""
    tid = fx.Int32(fx.thread_idx.x)
    box = rsrc(_addr(ctx.own, region))
    tag = ctx.tag
    lane = tid % 64
    live = lane < WORLD * parts
    word = _box_word(lane // parts, row, lane % parts)

    def load_one():
        return fx.Int32(
            bo.buffer_load(
                box,
                live.select(word, fx.Int32(0)),
                vec_width=1,
                dtype=IR.i32,
                cache_modifier=CM_SYS,
            )
        )

    def pending(v):
        return ballot((v != tag) & live) != fx.Int64(0)

    if tid < 64:
        _spin(load_one, pending)
    gpu.barrier()


def _box_word(q, row, part):
    # The box word of summing CTA `part` of quarter q of `row`.
    return (q * MAX_ROWS + row) * MAX_PARTS + part


def _take_cells(base, idxs, n):
    """Words idxs[k] .. idxs[k] + n - 1, for every k, of this rank's sentinel
    cells at `base`, once none is unwritten; then re-armed (this CTA is their
    only reader)."""
    rs = rsrc(base)

    def load_all():
        words = []
        for i in idxs:
            v = bo.buffer_load(rs, i, vec_width=n, dtype=IR.i32, cache_modifier=CM_SYS)
            if n == 1:
                words.append(fx.Int32(v))
            else:
                v = fx.Vector(v)
                words += [v[e] for e in range(n)]
        return fx.Vector.from_elements(words, fx.Int32)

    def pending(v):
        bad = v[0] == fx.Int32(SENT)
        for e in range_constexpr(1, len(idxs) * n):
            bad = bad | (v[e] == fx.Int32(SENT))
        return bad

    v = _spin(load_all, pending)
    sent = _words([SENT] * n)
    for i in idxs:
        bo.buffer_store(sent, rs, i, cache_modifier=CM_SYS)
    return [[v[k * n + e] for e in range(n)] for k in range(len(idxs))]


def _sum_pairs(ws):
    # Rank-order fp32 sums of the four ranks' packed bf16 pairs `ws[src]`.
    lo, hi = bf2_f32(ws[0])
    for src in range_constexpr(1, WORLD):
        a, b = bf2_f32(ws[src])
        lo, hi = lo + a, hi + b
    return lo, hi


def _sum_words(ws):
    # Rank-order fp32 sum of the four ranks' fp32 words `ws[src]`.
    acc = ws[0].bitcast(fx.Float32)
    for src in range_constexpr(1, WORLD):
        acc = acc + ws[src].bitcast(fx.Float32)
    return acc.bitcast(fx.Int32)


# ---------------------------------------------------------------- attention


def attn_publish(ctx, row, col, w0, w1):
    """This rank's partial at columns col .. col + 3 (col % 4 == 0) of `row`:
    two packed bf16 pairs."""
    q = col // QUARTER
    i = ((ctx.rank * MAX_ROWS + row) * QUARTER + col % QUARTER) // 2
    _push(ctx, q, "attn_cells", i, [sent_word(w0), sent_word(w1)])


@flyc.jit
def attn_reduce(ctx):
    """The summing CTAs' part of the attention all-reduce: CTA b sums half
    b % 2 of this rank's quarter of row b // 2 (a pair a thread) into every
    rank's rows."""
    own, rank = ctx.own, ctx.rank
    bid, tid = fx.Int32(fx.block_idx.x), fx.Int32(fx.thread_idx.x)
    per_part = QUARTER // 2 // ATTN_PARTS  # pairs a summing CTA, one a thread
    if bid < ATTN_PARTS * ctx.rows:
        row, part = bid // ATTN_PARTS, bid % ATTN_PARTS
        if tid < per_part:
            pair = part * per_part + tid
            ws = _take_cells(
                _addr(own, "attn_cells"),
                [
                    (src * MAX_ROWS + row) * (QUARTER // 2) + pair
                    for src in range(WORLD)
                ],
                1,
            )
            _stamp(ctx, 4)
            lo, hi = _sum_pairs([ws[src][0] for src in range(WORLD)])
            _push_all(
                ctx,
                "attn_rows",
                row * (HIDDEN // 2) + rank * (QUARTER // 2) + pair,
                [bf16_pair(lo, hi).bitcast(fx.Int32)],
            )
        _box_done(ctx, "attn_box", _box_word(rank, row, part))
        _stamp(ctx, 5)


def attn_wait_rows(ctx, row):
    """The summed rows (bf16 [T, 8192] at the returned address of this rank's
    memory, uncached), once every part of `row` has arrived."""
    _wait_row(ctx, "attn_box", ATTN_PARTS, row)
    return _addr(ctx.own, "attn_rows")


def attn_wait_sum(ctx, row, col):
    """The summed columns col .. col + 3 of `row` (col % 4 == 0), four fp32
    values of bf16 sums."""
    word = _box_word(
        col // QUARTER, row, (col % QUARTER) // 2 // (QUARTER // 2 // ATTN_PARTS)
    )
    box = _addr(ctx.own, "attn_box")
    tag = ctx.tag
    _spin(lambda: ld_i32(box, word, CM_SYS), lambda v: v != tag)
    w = fx.Vector(
        bo.buffer_load(
            rsrc(_addr(ctx.own, "attn_rows")),
            (row * HIDDEN + col) // 2,
            vec_width=2,
            dtype=IR.i32,
            cache_modifier=CM_SYS,
        )
    )
    a, b = bf2_f32(w[0])
    c, d = bf2_f32(w[1])
    return [a, b, c, d]


# ---------------------------------------------------------------- MoE


def moe_slot(col):
    """(owner rank, index among its 2048 columns) of MoE column `col`."""
    half = col // (HIDDEN // 2)
    c = col % (HIDDEN // 2)
    return c // MOE_BLOCK, half * MOE_BLOCK + c % MOE_BLOCK


def moe_publish_shared(ctx, row, col, *fs):
    """This rank's shared-expert partial at columns col .. col + n - 1 (col a
    multiple of n) of `row`: n fp32 values, n of 2 or 4."""
    q, j = moe_slot(col)
    i = (ctx.rank * MAX_ROWS + row) * QUARTER + j
    _push(
        ctx,
        q,
        "moe_cells_shared",
        i,
        [sent_word(fx.Float32(f).bitcast(fx.Int32)) for f in fs],
    )


def moe_publish_routed(ctx, row, col, *ws):
    """This rank's routed-expert partial at columns col .. col + 2 n - 1 (col a
    multiple of 2 n) of `row`: n packed bf16 pairs, n of 1 or 2 (the partial is
    bf16-valued)."""
    q, j = moe_slot(col)
    i = ((ctx.rank * MAX_ROWS + row) * QUARTER + j) // 2
    _push(ctx, q, "moe_cells_routed", i, [sent_word(w) for w in ws])


def moe_take(ctx, row, j):
    """A summing CTA thread's sums (fp32, rank order) for the out-norm's thread
    256 rank + j (j < 256) of `row`: its columns 4 n .. 4 n + 3 and 4096 + 4 n ..
    + 3 (n = 256 rank + j), as (shared[8], routed[8])."""
    own = ctx.own
    blocks = (4 * j, MOE_BLOCK + 4 * j)
    ws = _take_cells(
        _addr(own, "moe_cells_shared"),
        [(src * MAX_ROWS + row) * QUARTER + b for b in blocks for src in range(WORLD)],
        4,
    )
    wr = _take_cells(
        _addr(own, "moe_cells_routed"),
        [
            ((src * MAX_ROWS + row) * QUARTER + b) // 2
            for b in blocks
            for src in range(WORLD)
        ],
        2,
    )
    shared, routed = [], []
    for h in range_constexpr(2):
        for e in range_constexpr(4):
            shared.append(
                _sum_words([ws[h * WORLD + src][e] for src in range(WORLD)]).bitcast(
                    fx.Float32
                )
            )
        for e in range_constexpr(2):
            lo, hi = _sum_pairs([wr[h * WORLD + src][e] for src in range(WORLD)])
            routed += [lo, hi]
    return shared, routed


def moe_publish_sq(ctx, row, warp, v):
    """Warp `warp`'s sum of squares of `row` (one lane) into every rank's
    `moe_sq`, with the launch's tag."""
    _push_all(
        ctx,
        "moe_sq",
        (row * SQ_WARPS + warp) * 2,
        [fx.Float32(v).bitcast(fx.Int32), ctx.tag],
    )


def moe_wait_sq(ctx, row):
    """`row`'s 16 warp sums of squares (every rank's summing CTAs'), once
    every one carries the launch's tag: a list of 16 uniform fp32 (one wave)."""
    tid = fx.Int32(fx.thread_idx.x)
    lane = tid % 64
    live = lane < SQ_WARPS
    rs = rsrc(_addr(ctx.own, "moe_sq"))
    tag = ctx.tag

    def load_one():
        return fx.Vector(
            bo.buffer_load(
                rs,
                (row * SQ_WARPS + live.select(lane, fx.Int32(0))) * 2,
                vec_width=2,
                dtype=IR.i32,
                cache_modifier=CM_SYS,
            )
        )

    def pending(v):
        return ballot((fx.Int32(v[1]) != tag) & live) != fx.Int64(0)

    v = _spin(load_one, pending)
    return [read_lane_i32(v[0], w).bitcast(fx.Float32) for w in range(SQ_WARPS)]


def moe_push_branch(ctx, row, col, words):
    """The normed branch's bf16 pairs at columns col .. col + 2 len(words) - 1
    of `row` into every rank's branch rows."""
    _push_all(ctx, "moe_rows_branch", (row * HIDDEN + col) // 2, words)


def moe_done(ctx, row, part):
    """Summing CTA `part` of this rank's columns of `row`: after its pushes, its
    box word on every rank (every thread of the CTA calls it)."""
    _box_done(ctx, "moe_box", _box_word(ctx.rank, row, part))


def moe_wait_rows(ctx, row):
    """The branch rows (bf16 [T, 8192] at the returned address of this rank's
    memory, uncached), once every part of `row` has arrived."""
    _wait_row(ctx, "moe_box", MOE_PARTS, row)
    return _addr(ctx.own, "moe_rows_branch")


# ---------------------------------------------------------------- host


class ArStages:
    """The stages' peer buffer of one rank (uncached, built over the TP group's
    CPU group outside graph capture) and the epoch word. A launch passes
    `peers` (an int64[4] device table), `epoch` and its slot to `ArStageCtx`;
    the launcher calls `begin_step` once a step."""

    def __init__(self, cpu_group, rank, device):
        import torch

        from sgl_amd_mono.common.peer import PeerBuffer

        self.buffer = PeerBuffer(LAYOUT.words * 4, cpu_group, rank, WORLD, device)
        words = self.buffer.bytes.view(torch.int32)
        for off, n in LAYOUT.cells:
            words[off : off + n].fill_(SENT)
        torch.cuda.synchronize(device)
        self.peers = self.buffer.addresses
        self.epoch = torch.zeros(1, dtype=torch.int32, device=device)

    def begin_step(self):
        self.epoch.add_(1)
