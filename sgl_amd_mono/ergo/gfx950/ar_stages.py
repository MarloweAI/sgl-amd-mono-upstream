# SPDX-License-Identifier: Apache-2.0
"""In-launch all-reduce stages of a TP4 decode layer (hidden 8192, at most 14
rows), for persistent FlyDSL launches whose CTAs are all resident.

Two all-reduces, each in three device calls that every CTA of the launch makes,
in this order:

- attention (the bf16 O-projection partial [T, 8192]):
  `attn_publish` (a producer's 4 columns of a row), `attn_reduce` (the CTAs
  that own the sum do it; the others return), `attn_wait_rows` (the summed rows,
  bf16, readable in this rank's memory) or `attn_wait_sum` (4 summed columns);
- MoE (the fp32 shared-expert partial and the routed-expert partial [T, 8192]):
  `moe_publish_shared` / `moe_publish_routed`, `moe_reduce`, `moe_wait_rows`
  (the summed shared and routed rows, fp32) or `moe_wait_sum`.

Every element is summed in fp32 in rank order 0, 1, 2, 3 on one rank and the
same bits reach every rank; the attention sum is rounded once to bf16, as the
O projection's all-reduce rounds it.

Transport: producers push their words into the summing rank's memory as
sentinel cells (`sync.put_sent`: plain words, an unwritten word is all ones),
so the sum polls local memory; the summing CTA re-arms the cells it read. The
sums are pushed as plain words into every rank's row buffer, and after their
stores are acknowledged the summing CTA stores the launch's tag into its word
of every rank's box; `*_wait_rows` polls the box (one wave, one word a lane).
Pushes run 30-35 GB/s a link on MI355X against 45 GB/s for system-scope pulls,
but a pull of tagged words carries twice the bytes and a pull of plain words
needs a flag round trip first.

Both are two-shot: rank r receives column quarter r of every rank's partial,
sums it (two CTAs a row) and pushes the summed quarter to every rank. (A
one-shot attention, every rank summing every row, measured slower at 7 rows:
5.4 against 4.7 us, its pushes carry the whole partial.)
- MoE: shared and routed together.
  The routed partial travels as bf16 pairs: on this model it is exactly
  bf16-valued by construction (`_expert_rmsnorm_route_sum_kernel` in
  `sglang/kernels/ops/moe/ergo.py` rounds its fp32 sum to bf16 before storing,
  and rows without a local route store 0); its sum is fp32.

The launch's tag is `tag.step_tag(epoch, slot)`: the caller's launcher bumps the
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

from sglang.kernels.mono.common.ops import (
    CM_SYS,
    ballot,
    bf2_f32,
    bf16_pair,
    clock,
    ld_i32,
    load_ptr64,
    peer_bases,
    rsrc,
    wait_vmem,
)
from sglang.kernels.mono.common.plan import THREADS
from sglang.kernels.mono.common.sync import SENT, _spin, sent_word
from sglang.kernels.mono.common.tag import step_tag

WORLD = 4
HIDDEN = 8192
QUARTER = HIDDEN // WORLD  # columns a rank sums in two-shot
MAX_ROWS = 14
MAX_PARTS = 4  # summing CTAs a quarter of a row, at most
BOX_WORDS = WORLD * MAX_ROWS * MAX_PARTS  # one a summing CTA; 64 lanes x 4 words
ATTN_PARTS = 2  # two-shot attention: summing CTAs a quarter of a row (a pair a thread)
MOE_PARTS = 2  # MoE: summing CTAs a quarter of a row (2 columns a thread)


def _sizes():
    """Regions of one rank's buffer, (name, words, sentinel cells?)."""
    r = MAX_ROWS
    return [
        ("attn_cells", WORLD * r * (QUARTER // 2), True),  # [src][row][pair of the quarter]
        ("attn_rows", r * (HIDDEN // 2), False),  # [row][pair], bf16 sums
        ("attn_box", BOX_WORDS, False),
        ("moe_cells_shared", WORLD * r * QUARTER, True),  # [src][row][column of the quarter]
        ("moe_cells_routed", WORLD * r * (QUARTER // 2), True),  # [src][row][pair of the quarter]
        ("moe_rows_shared", r * HIDDEN, False),  # [row][column], fp32 sums
        ("moe_rows_routed", r * HIDDEN, False),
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
        bo.buffer_store(vec, rsrc(_addr(ctx.bases[p], region)), index, cache_modifier=CM_SYS)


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
def _wait_box(ctx, region, parts):
    """Wave 0 polls the box words of every summing CTA (`parts` a quarter of a
    row; each lane 4 words) until each holds the launch's tag; the CTA then
    continues."""
    tid = fx.Int32(fx.thread_idx.x)
    box = rsrc(_addr(ctx.own, region))
    tag, rows = ctx.tag, ctx.rows
    lane = tid % 64
    lives = []
    for e in range_constexpr(4):
        w = lane * 4 + e
        lives.append(
            (w // (MAX_ROWS * MAX_PARTS) < WORLD)
            & ((w // MAX_PARTS) % MAX_ROWS < rows)
            & (w % MAX_PARTS < parts)
        )

    def load_all():
        return fx.Vector(bo.buffer_load(box, lane * 4, vec_width=4, dtype=IR.i32, cache_modifier=CM_SYS))

    def pending(v):
        bad = (v[0] != tag) & lives[0]
        for e in range_constexpr(1, 4):
            bad = bad | ((v[e] != tag) & lives[e])
        return ballot(bad) != fx.Int64(0)

    if tid < 64:
        _spin(load_all, pending)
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
                [(src * MAX_ROWS + row) * (QUARTER // 2) + pair for src in range(WORLD)],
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


def attn_wait_rows(ctx):
    """The summed rows (bf16 [T, 8192] at the returned address of this rank's
    memory, uncached), once every part has arrived."""
    _wait_box(ctx, "attn_box", ATTN_PARTS)
    return _addr(ctx.own, "attn_rows")


def attn_wait_sum(ctx, row, col):
    """The summed columns col .. col + 3 of `row` (col % 4 == 0), four fp32
    values of bf16 sums."""
    word = _box_word(col // QUARTER, row, (col % QUARTER) // 2 // (QUARTER // 2 // ATTN_PARTS))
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


def moe_publish_shared(ctx, row, col, f0, f1):
    """This rank's shared-expert partial at columns col, col + 1 (col even) of
    `row`: two fp32 values."""
    q = col // QUARTER
    i = (ctx.rank * MAX_ROWS + row) * QUARTER + col % QUARTER
    words = [sent_word(fx.Float32(f0).bitcast(fx.Int32)), sent_word(fx.Float32(f1).bitcast(fx.Int32))]
    _push(ctx, q, "moe_cells_shared", i, words)


def moe_publish_routed(ctx, row, col, w0, w1):
    """This rank's routed-expert partial at columns col .. col + 3 (col % 4 ==
    0) of `row`: two packed bf16 pairs (the partial is bf16-valued)."""
    q = col // QUARTER
    i = ((ctx.rank * MAX_ROWS + row) * QUARTER + col % QUARTER) // 2
    _push(ctx, q, "moe_cells_routed", i, [sent_word(w0), sent_word(w1)])


@flyc.jit
def moe_reduce(ctx):
    """The summing CTAs' part of the MoE all-reduce: CTA b sums half b % 2 of
    this rank's quarter of row b // 2, 2 columns a thread, into every rank's
    rows."""
    own, rank = ctx.own, ctx.rank
    bid, tid = fx.Int32(fx.block_idx.x), fx.Int32(fx.thread_idx.x)
    per_part = QUARTER // MOE_PARTS  # columns a summing CTA, two a thread
    if bid < MOE_PARTS * ctx.rows:
        row, part = bid // MOE_PARTS, bid % MOE_PARTS
        if tid < per_part // 2:
            c = part * per_part + 2 * tid
            ws = _take_cells(
                _addr(own, "moe_cells_shared"),
                [(src * MAX_ROWS + row) * QUARTER + c for src in range(WORLD)],
                2,
            )
            wr = _take_cells(
                _addr(own, "moe_cells_routed"),
                [(src * MAX_ROWS + row) * (QUARTER // 2) + c // 2 for src in range(WORLD)],
                1,
            )
            _stamp(ctx, 4)
            shared = [_sum_words([ws[src][k] for src in range(WORLD)]) for k in range(2)]
            lo, hi = _sum_pairs([wr[src][0] for src in range(WORLD)])
            at = row * HIDDEN + rank * QUARTER + c
            _push_all(ctx, "moe_rows_shared", at, shared)
            _push_all(ctx, "moe_rows_routed", at, [lo.bitcast(fx.Int32), hi.bitcast(fx.Int32)])
        _box_done(ctx, "moe_box", _box_word(rank, row, part))
        _stamp(ctx, 5)


def moe_wait_rows(ctx):
    """The summed shared and routed rows (fp32 [T, 8192] each, at the returned
    addresses of this rank's memory, uncached), once every part has arrived."""
    _wait_box(ctx, "moe_box", MOE_PARTS)
    return _addr(ctx.own, "moe_rows_shared"), _addr(ctx.own, "moe_rows_routed")


def moe_wait_sum(ctx, row, col):
    """The summed shared and routed columns col .. col + 3 of `row` (col % 4 ==
    0): two lists of four fp32 values."""
    word = _box_word(col // QUARTER, row, (col % QUARTER) // (QUARTER // MOE_PARTS))
    box = _addr(ctx.own, "moe_box")
    tag = ctx.tag
    _spin(lambda: ld_i32(box, word, CM_SYS), lambda v: v != tag)
    out = []
    for region in ("moe_rows_shared", "moe_rows_routed"):
        w = fx.Vector(
            bo.buffer_load(
                rsrc(_addr(ctx.own, region)),
                row * HIDDEN + col,
                vec_width=4,
                dtype=IR.i32,
                cache_modifier=CM_SYS,
            )
        )
        out.append([w[k].bitcast(fx.Float32) for k in range(4)])
    return out


# ---------------------------------------------------------------- host


class ArStages:
    """The stages' peer buffer of one rank (uncached, built over the TP group's
    CPU group outside graph capture) and the epoch word. A launch passes
    `peers` (an int64[4] device table), `epoch` and its slot to `ArStageCtx`;
    the launcher calls `begin_step` once a step."""

    def __init__(self, cpu_group, rank, device):
        import torch

        from sglang.kernels.mono.common.peer import PeerBuffer

        self.buffer = PeerBuffer(LAYOUT.words * 4, cpu_group, rank, WORLD, device)
        words = self.buffer.bytes.view(torch.int32)
        for off, n in LAYOUT.cells:
            words[off : off + n].fill_(SENT)
        torch.cuda.synchronize(device)
        self.peers = self.buffer.addresses
        self.epoch = torch.zeros(1, dtype=torch.int32, device=device)

    def begin_step(self):
        self.epoch.add_(1)
