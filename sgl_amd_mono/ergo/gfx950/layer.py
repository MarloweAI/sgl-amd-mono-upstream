# SPDX-License-Identifier: Apache-2.0
"""The Ergo verify layer launch at 7 or 14 rows (1 or 2 requests x 7 draft rows), TP4, gfx950.

Span: launch L of a step runs

    [layer L-1's MoE tail]   routed experts (up, shared down, down), route norm + sum,
                             MoE all-reduce, out-norm + residual blend + layer L's attention norm
    [layer L's attention]    QKV, q/k norm + RoPE + FP8 K/V store, attention, O, attention all-reduce,
                             post-attention norm + residual blend + FFN norm (the block norm)
    [layer L's MoE front]    router + top-8 + sort, shared up + ReLU^2

A step's launches (64 layers; layer 0 has a dense FFN and stays on SGLang's path):

    enter   launch 1: no MoE tail; its inputs are SGLang's residual stream after layer 0 and layer 1's attention
            input (`attention_norm` of it), copied into the run's buffers by the launcher
    layer   launch L, 2 <= L <= 63: the full span; layer L's kind (sliding-window or global) picks the attention
            stage; a kind change between L-1 and L changes nothing at the boundary (the tail is the same)
    leave   launch 64 (`TAIL`): layer 63's MoE tail only; its out-norm applies the model's final norm, and the run
            hands SGLang the residual stream and the normed rows

Execution model: 256 workgroups x 512 threads, one a CU (LDS sized past half a CU's), all
resident; no grid barrier and no cooperative launch. Every workgroup walks the launch's stages in order; a stage's
tasks spread over the workgroups (its own mapping). A task waits only for words that stages before it (or its own
stage) store (`Plan.check`), so a resident grid cannot deadlock. Waits are guarded spins with a deadline (layer
launch 1 of a step: the entry deadline) and a sticky error word.

Tag: `ar_stages.step_tag(epoch, slot)`, the AR stages' epoch word (`ArStages.epoch`, bumped once a step by the
launcher outside the graph) and slot = the launch's index in the step (1 .. 64). Every box word and AR cell of a
launch carries it; nothing is zeroed between launches.

Stage contract (what a stage function provides; the MoE stages (`moe_stream`), the global attention
(`global_segment`) and the routing front's items plug in here):
  * a `@flyc.jit` function called by every workgroup of the launch, in the stage order below, with
    `(lc, wg, tid, lds)`: the launch context (`LaunchCtx`: tag, rank, rows, requests, scratch and buffer
    addresses, the guard, the AR stage context), the workgroup id, the thread id and the LDS base (Int32 words, 16-B
    aligned, `budget.lds_words` words). A stage runs its own tasks of `wg` and returns; it neither starts nor ends with
    a workgroup barrier (the walker puts one between stages); LDS is dead between stages, so stages alias it,
    except words a stage leaves for a later one (`StageSpec.lds_keep`): only stages of the same owner, which
    share that layout, run in between.
  * its waits name the stages whose stores they read (`StageSpec.waits_on`); a stage that waits on every rank says
    so (`all_ranks`), as the two AR stages do.
  * its outputs go to the run's buffers (`Buffers`) or to the next stage's box lines; a value another workgroup
    reads in the same launch is stored write-through (sc0 sc1) or uncached, then released through a box word or an
    AR cell; a reader that loads plain (L1/L2) acquires first (`buffer_inv sc0 sc1`).
  * a budget: LDS words and VGPRs at 512 threads (`StageSpec.lds_words`, `.vgprs`); the launch's LDS is the max
    over its stages and its VGPRs the max (at most 256: one workgroup of 8 waves a CU, 2 waves a SIMD).
  * cross-launch inputs (layer L-1's routes, shared-up rows and FFN input, read by launch L's experts) are the
    previous launch's outputs: a kernel boundary publishes them; parity buffers (`slot % 2`) keep launch L's writes
    off launch L-1's still-needed rows.

Buffers of the run (one set a rank; rows <= 14; `p` = slot parity):
  residual_a[p]  fp32 [14, 8192]  the stream after layer L's attention blend   (block norm -> L+1's out-norm)
  residual_m     fp32 [14, 8192]  the stream after layer L-1's MoE blend       (out-norm -> block norm; per launch)
  x_attn         bf16 [14, 8192]  layer L's attention input                    (out-norm -> QKV; per launch)
  ffn_in[p]      bf16 [14, 8192]  layer L's FFN input (block norm output)      (-> front L, experts L in L+1)
  routes[p]      ids, weights, sorted ids / expert ids / count                 (front L -> experts L in L+1)
  sh_up[p]       bf16 [14, 2048]  layer L's shared up rows, ReLU^2             (front L -> shared down in L+1)
  (each workgroup recomputes a norm's full rows for its own use and stores only its 32-column slice)
"""

from __future__ import annotations

import dataclasses
import enum
from typing import NamedTuple

GRID = 256
THREADS = 512
WAVES = THREADS // 64
HID = 8192
ROWS = (7, 14)
NUM_LAYERS = 64
FIRST_LAYER = 1  # layer 0 (dense FFN) stays on SGLang's path
TAIL = NUM_LAYERS  # the slot of the leave launch (layer 63's MoE tail)
LDS_CU_WORDS = 160 * 1024 // 4
MAX_VGPRS = 256  # one workgroup of 8 waves a CU: 2 waves a SIMD


class Kind(enum.Enum):
    SWA = "swa"  # sliding-window attention (window 511, RoPE)
    GLOBAL = "global"  # full causal attention, no positions


def layer_kind(layer: int, every: int = 4) -> Kind:
    """Ergo's attention kind of `layer` (`global_attention_every_n_layers` = 4)."""
    return Kind.GLOBAL if (layer + 1) % every == 0 else Kind.SWA


class Boundary(enum.Enum):
    ENTER = "enter"  # launch 1: no MoE tail
    LAYER = "layer"  # the full span
    LEAVE = "leave"  # launch 64: layer 63's MoE tail only


def boundary(slot: int) -> Boundary:
    if slot == FIRST_LAYER:
        return Boundary.ENTER
    if slot == TAIL:
        return Boundary.LEAVE
    assert FIRST_LAYER < slot < TAIL, slot
    return Boundary.LAYER


@dataclasses.dataclass(frozen=True)
class StageSpec:
    """One stage of a launch: who builds it, what it waits for, its budget."""

    name: str
    owner: str  # who provides the stage function (an LDS keep spans one owner's stages only)
    layer: str  # "prev" (layer L-1's) or "this" (layer L's)
    waits_on: tuple = ()  # stages whose stores its tasks read
    all_ranks: bool = False  # a task waits for a word from every rank
    lds_words: int = 0
    vgprs: int = 0
    stub: bool = (
        True  # no device function yet: the walker skips it (outputs not produced)
    )
    fn: str = ""  # "module:function", the stage function with the contract's signature
    lds_keep: tuple = ()  # later stages that read LDS words this stage leaves


_MOE = "sgl_amd_mono.ergo.gfx950.moe_stream"
_GLOBAL = "sgl_amd_mono.ergo.gfx950.global_segment"

# The span's stages in walk order. Budgets are the measured ones of the source kernels at 512 threads (the
# attention segments, the routing front at 256 threads x 2, the MoE stream) and are updated as stages land.
TAIL_STAGES = (
    # The two MoE stages share one LDS layout (158,432 B at 7 and 14 rows); experts runs the shared down in its
    # up -> down hand-off and leaves the routes table and the down sums for route_sum. VGPR 188: 64 more held across
    # experts (128 across route_sum) fit without a spill.
    StageSpec(
        "experts",
        "moe_stream",
        "prev",
        (),
        lds_words=39608,
        vgprs=188,
        stub=False,
        fn=f"{_MOE}:experts",
        lds_keep=("route_sum",),
    ),
    StageSpec(
        "route_sum",
        "moe_stream",
        "prev",
        ("experts",),
        lds_words=39608,
        vgprs=188,
        stub=False,
        fn=f"{_MOE}:route_sum",
    ),
    StageSpec("moe_ar", "ar_stages", "prev", ("route_sum", "experts"), all_ranks=True),
    StageSpec("out_norm", "layer", "prev", ("moe_ar",)),
)
ATTENTION_STAGES = {
    Kind.SWA: (
        StageSpec(
            "qkv",
            "swa_segment",
            "this",
            ("out_norm",),
            lds_words=37184,
            vgprs=179,
            stub=False,
        ),
        StageSpec("kv_head", "swa_segment", "this", ("qkv",), stub=False),
        StageSpec("q_head", "swa_segment", "this", ("qkv", "kv_head"), stub=False),
        StageSpec("o", "swa_segment", "this", ("kv_head", "q_head"), stub=False),
    ),
    # The global attention: one function runs qkv .. o (its own plan: `global_segment.check_plan`) and
    # puts O into the attention all-reduce's cells. It reads lc.rows, lc.tag, lc.guard, lc.attn (a GlobalAttnIo),
    # lc.attn_par (the attention rows' copy, alternating between consecutive global layers), lc.x_wait (the
    # out-norm's release of x, acquiring) and lc.ar. LDS 153,088 B at either width; VGPR 256 at 14 rows, 215 at 7.
    Kind.GLOBAL: (
        StageSpec(
            "qkv",
            "global_segment",
            "this",
            ("out_norm",),
            lds_words=38272,
            vgprs=256,
            stub=False,
            fn=f"{_GLOBAL}:global_attention",
        ),
        StageSpec("head", "global_segment", "this", ("qkv",), stub=False),
        StageSpec("split", "global_segment", "this", ("head",), stub=False),
        StageSpec("combine", "global_segment", "this", ("split", "head"), stub=False),
        StageSpec("o", "global_segment", "this", ("combine",), stub=False),
    ),
}
FRONT_STAGES = (
    StageSpec("attn_ar", "ar_stages", "this", ("o",), all_ranks=True),
    StageSpec("block_norm", "layer", "this", ("attn_ar",)),
    StageSpec("front", "ergo_decode_front", "this", ("block_norm",)),
)


class Plan:
    """The stages of one launch build: walk order, waits, budgets."""

    def __init__(self, kind: Kind, bound: Boundary, rows: int):
        assert rows in ROWS, rows
        self.kind, self.bound, self.rows = kind, bound, rows
        stages = []
        if bound is not Boundary.ENTER:
            stages += TAIL_STAGES
        if bound is not Boundary.LEAVE:
            stages += ATTENTION_STAGES[kind] + FRONT_STAGES
        names = {s.name for s in stages}
        # the first stage of a launch without a tail waits on nothing in it: its input comes from the launcher
        self.stages = [
            dataclasses.replace(s, waits_on=tuple(w for w in s.waits_on if w in names))
            for s in stages
        ]

    def check(self) -> Plan:
        """Waits only point backwards (or into the waiter's own stage), every waited stage is in the launch, some
        stage waits for every rank (the AR stages: they separate a rank's consecutive launches), and the budgets fit
        one workgroup a CU."""
        seen = set()
        for s in self.stages:
            for w in s.waits_on:
                assert w in seen or w == s.name, (
                    f"stage {s.name} waits on {w}, which runs later"
                )
            seen.add(s.name)
        order = [s.name for s in self.stages]
        for i, s in enumerate(self.stages):
            for r in s.lds_keep:
                assert r in order[i + 1 :], (
                    f"stage {s.name} keeps LDS for {r}, which does not run after it"
                )
                between = self.stages[i + 1 : order.index(r)]
                assert all(b.owner == s.owner for b in between), (
                    f"stage {s.name} keeps LDS for {r}, but another owner's stage runs between them"
                )
        assert any(s.all_ranks for s in self.stages), "no stage waits for every rank"
        assert self.lds_words() <= LDS_CU_WORDS, self.lds_words()
        assert self.vgprs() <= MAX_VGPRS, self.vgprs()
        return self

    def lds_words(self) -> int:
        """The launch's LDS: the largest stage's, and past half a CU's so a CU holds one workgroup."""
        return max([s.lds_words for s in self.stages] + [LDS_CU_WORDS // 2 + 1024])

    def vgprs(self) -> int:
        return max(s.vgprs for s in self.stages)

    def describe(self) -> str:
        lines = [
            f"{self.kind.value} {self.bound.value} {self.rows} rows: LDS {self.lds_words() * 4} B, "
            f"VGPR {self.vgprs()}"
        ]
        lines += [
            f"  {s.name:12s} {s.layer:4s} {s.owner:22s} waits {','.join(s.waits_on) or '-'}"
            f"{'  (all ranks)' if s.all_ranks else ''}{'  [stub]' if s.stub else ''}"
            for s in self.stages
        ]
        return "\n".join(lines)


def step_plans(rows: int, num_layers: int = NUM_LAYERS) -> dict:
    """slot -> the checked plan of every launch of a step."""
    plans = {}
    for slot in range(FIRST_LAYER, num_layers + 1):
        bound = boundary(slot)
        kind = layer_kind(min(slot, num_layers - 1))
        plans[slot] = Plan(kind, bound, rows).check()
    return plans


# ---------------------------------------------------------------- device stages, shared by both layer kinds
#
# A kernel builds one ``LaunchCtx`` (a plain namespace of its traced values and build constants) and calls these
# functions with it, in its walk order; FlyDSL inlines them. Fields a kernel sets (``lc.<name>``):
#   build constants: nb (requests), ar (bool: the AR stages, else the one-GPU stubs), moe (bool: the launch runs the
#     MoE stages; without them the out-norm's inputs are given), norm_ctas (the norm workgroups,
#     a row each, in row order), o_set (the workgroups whose O columns the stubbed attention all-reduce waits for),
#     lines (box lines a workgroup), junk (an LDS word offset with 8 free words), and the box lines / wait sites /
#     stamp stages in ``lc.ids`` (L_O, L_N, L_XR, L_M, W_N_O, W_M, W_XR, S_O, S_N, S_T, S_RS);
#   traced: rows, tag, guard, box, wg, lane, wave, lds (the LDS base pointer), eps, ar_ctx (an ``ArStageCtx`` or
#     None), attn_par (the attention-state copy parity: ((slot - 1) // 4) & 1 in a step's walk), layer;
#   callbacks: stamp(kind, stage, dep=63), publish(word, heads_only=0), await_lines(words, site, limit=None);
#   addresses (Int64): see each stage.


import flydsl.compiler as flyc  # noqa: E402
import flydsl.expr as fx  # noqa: E402
from aiter.ops.flydsl.kernels import buffer_ops as bo  # noqa: E402
from aiter.ops.flydsl.kernels.tensor_shim import _to_raw  # noqa: E402
from flydsl._mlir.dialects import llvm  # noqa: E402
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl  # noqa: E402
from flydsl.expr.typing import T  # noqa: E402

# SGLang's Ergo MoE routing front (no equivalent in this package): its stages run inside these launches
from sglang.kernels.ops.moe import ergo_decode_front_gfx950 as fr  # noqa: E402

from sgl_amd_mono.common import ops  # noqa: E402
from sgl_amd_mono.common.ops import CM_SYS, bf16_pair  # noqa: E402
from sgl_amd_mono.ergo.gfx950 import ar_stages as ars  # noqa: E402
from sgl_amd_mono.ergo.gfx950 import moe_stream as em  # noqa: E402
from sgl_amd_mono.ergo.gfx950 import swa_segment as _S  # noqa: E402
from sgl_amd_mono.ergo.gfx950 import sync as sy  # noqa: E402


class Ids(NamedTuple):
    """Box lines, wait sites and stamp stages a kernel gives the shared stages."""

    L_O: int
    L_N: int
    L_XR: int
    L_M: int
    W_N_O: int
    W_M: int
    W_XR: int
    W_F_N: int
    S_O: int
    S_N: int
    S_T: int
    S_RS: int
    S_F0: int = 0
    S_F1: int = 0
    S_ROUTE: int = 0
    S_SORT: int = 0


class LV(NamedTuple):
    """The values the traced stages read (build constants and traced scalars / addresses): see the field list above."""

    nb: int
    ar: bool
    moe: bool
    norm_ctas: tuple
    o_set: tuple
    lines: int
    junk: int
    ids: Ids
    rows: object
    tag: object
    guard: object
    box: object
    wg: object
    tid: object
    lane: object
    wave: object
    eps: object
    layer: object
    attn_par: object
    t_sh: object
    t_rt: object
    t_res: object
    t_sn: object
    t_bn: object
    t_bc: object
    t_rc: object
    t_nn: object
    x: object
    residual: object
    o_out: object
    res_out: object
    x_next: object
    bn_w: object
    bc_w: object
    rc_w: object
    nn_w: object
    x_copies: int = 1  # the block norm writes its FFN input rows this many times, x_stride bytes apart
    x_stride: int = 0


class LaunchCtx:
    """A kernel's context for the shared stages: ``v`` (an ``LV``), ``ar_ctx`` (an ``ArStageCtx`` or None), the
    callbacks ``stamp(kind, stage, dep=63)``, ``publish(word, heads_only=0)``, ``await_lines(words, site,
    limit=None)``, ``lds`` (the LDS base pointer), and for the front ``fcfg`` and ``front`` (its buffers)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def norm_row(lc):
    """(this workgroup's row among the norm workgroups, whether it is one)."""
    nrow = _S._i32(0)
    is_norm = _S._i32(0)
    for i, c in enumerate(lc.norm_ctas):
        hit = lc.wg == _S._i32(c)
        nrow = hit.select(_S._i32(i), nrow)
        is_norm = hit.select(_S._i32(1), is_norm)
    return nrow, is_norm


def _wave_sum(lc, lds, parts):
    """A row's sum over the 16 Triton-thread groups: waves w and w + 8 here, then ((0+4)+(2+6))+((1+5)+(3+7))."""

    na = _S._row_tree(parts[0]) + _S._row_tree(parts[1])
    lds[_S._i32(lc.junk) + lc.wave] = na.bitcast(fx.Int32)
    gpu.barrier()
    nav = [lds[lc.junk + j].bitcast(fx.Float32) for j in range(8)]
    ntot = ((nav[0] + nav[4]) + (nav[2] + nav[6])) + (
        (nav[1] + nav[5]) + (nav[3] + nav[7])
    )
    gpu.barrier()
    return ntot


def _f32s(r_, at, cm=0):

    v4 = fx.Vector(bo.buffer_load(r_, at, vec_width=4, dtype=T.f32, cache_modifier=cm))
    return [fx.Float32(v4[e]) for e in range(4)]


def moe_reduce(c, wg, tid, lds):
    """Stage ``moe_ar``, the producers' side: with the AR stages every workgroup runs ``moe_reduce`` (the summing
    workgroups sum and norm, the others return); one-GPU stub: this workgroup's word to the norm workgroups
    (``L_M``)."""
    if c.v.ar:
        rocdl.s_waitcnt(0)
        gpu.barrier()
        _moe_reduce_norm(c.v, c.ar_ctx, tid)
    else:
        c.publish(c.v.ids.L_M * sy.BOX_WORDS + wg, heads_only=len(c.v.norm_ctas))


@flyc.jit
def _moe_reduce_norm(lc, ar_ctx, tid):
    """The MoE all-reduce's summing workgroups with the out-norm's first step in the gather: workgroup 2 r + p sums
    this rank's columns of row r for the out-norm's warps 4 rank + 2 p + w (its waves w < 2, a thread each), takes
    the shared row's RMS from the row's 16 warp sums of squares in the reference's order (exchanged across ranks),
    and pushes the branch, bf16(routed + shared / rms * shared_norm), to every rank (``_out_norm`` with the AR
    stages reads it)."""
    rows = ar_ctx.rows
    if lc.wg < _S._i32(ars.MOE_PARTS * rows):
        row, part = lc.wg // _S._i32(ars.MOE_PARTS), lc.wg % _S._i32(ars.MOE_PARTS)
        if tid < _S._i32(128):
            j = part * 128 + tid
            n = ar_ctx.rank * 256 + j  # the out-norm's thread
            cols = (4 * n, _S.HID // 2 + 4 * n)
            r_sn = _S._rsrc(lc.t_sn, _S.HID * 4)
            sns = _f32s(r_sn, cols[0]) + _f32s(r_sn, cols[1])
            sh, rt = ars.moe_take(ar_ctx, row, j)
            w = _S._row_tree(_S._sq8(sh))
            if lc.lane == _S._i32(0):
                ars.moe_publish_sq(ar_ctx, row, ar_ctx.rank * 4 + part * 2 + lc.wave, w)
            ws = ars.moe_wait_sq(ar_ctx, row)
            na = [ws[k] + ws[k + 8] for k in range(8)]
            tot0 = ((na[0] + na[4]) + (na[2] + na[6])) + (
                (na[1] + na[5]) + (na[3] + na[7])
            )
            rms0 = _S._f32(
                rocdl.sqrt(T.f32, _to_raw(fx.fma(tot0, _S._f32(1.0 / _S.HID), lc.eps)))
            )
            br = [
                _S._bf16(rt[e] + _S._opaque_f32(sh[e] / rms0 * sns[e]))
                for e in range(8)
            ]
            for h in range_constexpr(2):
                ars.moe_push_branch(ar_ctx, row, cols[h], [bf16_pair(br[4 * h + 2 * k], br[4 * h + 2 * k + 1])
                                                           .bitcast(fx.Int32) for k in range(2)])  # fmt: skip
        ars.moe_done(ar_ctx, row, part)


@flyc.jit
def _out_norm(lc, wg, tid, lds, ar_ctx, stamp, publish, await_lines):
    """Stage ``out_norm``: layer L-1's MoE out-norm of row ``nrow`` on its norm workgroup, as
    ``ergo_moe_out_norm_residual_norm`` (bitwise): the shared part normed in fp32 (its own norm weight) and added to
    the routed sum, rounded to bf16 once (the branch); the branch normed, blended into the fp32 residual and normed
    with layer L's attention norm. Reads ``lc.t_sh`` / ``lc.t_rt`` (the stub's summed rows; with the AR stages the
    branch rows, normed in the gather by ``_moe_reduce_norm``), ``lc.t_res`` (the stream before it) and the weights ``lc.t_sn``, ``t_bn``, ``t_bc``, ``t_rc``,
    ``t_nn``; writes ``lc.residual`` (the stream after it) and ``lc.x`` (layer L's attention input rows), then the
    row's word to every workgroup (``L_XR``; ``x_wait`` waits for them)."""

    nrow, is_norm = norm_row(lc)
    if is_norm != _S._i32(0):
        nts = [(lc.wave + 8 * hf) * 64 + lc.lane for hf in range(2)]
        c0s = [8 * nt + 4 * e for nt in nts for e in range(2)]
        # the MoE-independent inputs before the wait: the residual and the norms' weights
        r_ri = _S._rsrc(lc.t_res, lc.rows * _S.HID * 4)
        r_sn, r_tb, r_tc, r_tr, r_tn = (
            _S._rsrc(w_, _S.HID * 4)
            for w_ in (lc.t_sn, lc.t_bn, lc.t_bc, lc.t_rc, lc.t_nn)
        )
        ris = [_f32s(r_ri, nrow * _S.HID + c0) for c0 in c0s]
        sns = [_f32s(r_sn, c0) for c0 in c0s]
        bbs = [(_f32s(r_tb, c0), _f32s(r_tc, c0), _f32s(r_tr, c0)) for c0 in c0s]
        nns = [_f32s(r_tn, c0) for c0 in c0s]
        stamp("wait_begin", lc.ids.S_T, lc.ids.S_RS)
        if const_expr(lc.ar):
            # the branch, normed in the gather (``_moe_reduce_norm``)
            r_br = _S._rsrc(ars.moe_wait_rows(ar_ctx, nrow), lc.rows * _S.HID * 2)
            stamp("wait_end", lc.ids.S_T, lc.ids.S_RS)
            stamp("stage_begin", lc.ids.S_T)
            br = []
            for c0 in c0s:
                w_ = fx.Vector(bo.buffer_load(r_br, (nrow * _S.HID + c0) // 2, vec_width=2, dtype=T.i32,
                                              cache_modifier=CM_SYS))  # fmt: skip
                pr = fx.Vector.from_elements(
                    [fx.Int32(w_[0]), fx.Int32(w_[1])], fx.Int32
                ).bitcast(fx.BFloat16)
                br.append([fx.Float32(pr[e]) for e in range(4)])
        else:
            if const_expr(lc.moe):
                # every workgroup's MoE columns: 16 lines, one vector poll
                if lc.wave == _S._i32(0):
                    sy.await_lines_vec(lc.box, lc.lines, wg, lc.ids.L_M, _S.GRID // sy.BOX_WORDS, lc.tag, lc.guard,
                                       lc.ids.W_M, lc.lane)  # fmt: skip
                gpu.barrier()
            stamp("wait_end", lc.ids.S_T, lc.ids.S_RS)
            stamp("stage_begin", lc.ids.S_T)
            r_sh, r_rt = (
                _S._rsrc(a_, lc.rows * _S.HID * 4) for a_ in (lc.t_sh, lc.t_rt)
            )
            shs = [_f32s(r_sh, nrow * _S.HID + c0) for c0 in c0s]
            rts = [_f32s(r_rt, nrow * _S.HID + c0) for c0 in c0s]
            # the shared part's sum of squares in the reference's order: with fp32 parts its thread nt holds elements
            # 4 nt .. 4 nt + 3 and HID / 2 + 4 nt .. + 3 (fused_rmsnorm's layout), in register order
            sq0 = [_S._sq8(_f32s(r_sh, nrow * _S.HID + 4 * nt) + _f32s(r_sh, nrow * _S.HID + _S.HID // 2 + 4 * nt))
                   for nt in nts]  # fmt: skip
            tot0 = _wave_sum(lc, lds, sq0)
            rms0 = _S._f32(
                rocdl.sqrt(T.f32, _to_raw(fx.fma(tot0, _S._f32(1.0 / _S.HID), lc.eps)))
            )
            br = []
            for q in range_constexpr(len(c0s)):
                # fp32 parts: the normed shared value stays fp32 (its product rounded on its own), the branch is
                # rounded to bf16 once
                br.append(
                    [
                        _S._bf16(
                            rts[q][e] + _S._opaque_f32(shs[q][e] / rms0 * sns[q][e])
                        )
                        for e in range(4)
                    ]
                )
        tot1 = _wave_sum(
            lc, lds, [_S._sq8(br[2 * hf] + br[2 * hf + 1]) for hf in range(2)]
        )
        inv1 = _S._rsq(fx.fma(tot1, _S._f32(1.0 / _S.HID), lc.eps))
        r_rm = _S._rsrc(lc.residual, lc.rows * _S.HID * 4)
        news = []
        for q in range_constexpr(len(c0s)):
            bn, bc, rc = bbs[q]
            nr = [
                fx.fma(bc[e], (br[q][e] * inv1) * bn[e], rc[e] * ris[q][e])
                for e in range(4)
            ]
            bo.buffer_store(
                fx.Vector.from_elements(nr, fx.Float32), r_rm, nrow * _S.HID + c0s[q]
            )
            news.append(nr)
        tot2 = _wave_sum(
            lc, lds, [_S._sq8(news[2 * hf] + news[2 * hf + 1]) for hf in range(2)]
        )
        inv2 = _S._rsq(fx.fma(tot2, _S._f32(1.0 / _S.HID), lc.eps))
        r_xa = _S._rsrc(lc.x, lc.rows * _S.HID * 2)
        for q in range_constexpr(len(c0s)):
            nn = nns[q]
            nxv = fx.Vector.from_elements(
                [(news[q][e] * inv2) * nn[e] for e in range(4)], fx.Float32
            )
            bo.buffer_store(nxv.to(fx.BFloat16).bitcast(fx.Int32), r_xa, (nrow * _S.HID + c0s[q]) // 2,
                            cache_modifier=_S.CM_COHERENT)  # fmt: skip
        publish(lc.ids.L_XR * sy.BOX_WORDS + nrow)
        stamp("stage_end", lc.ids.S_T)


ROW_LINES_A_POLL = (
    3  # a row wait's box lines one scalar poll loads at most (16 SGPRs a line)
)


def _await_rows(line, n, site, await_lines, limit=None):
    """Wait for n rows' words from box line ``line`` on, at most ``ROW_LINES_A_POLL`` lines a poll."""
    specs = _S.row_lines(line, n)
    for i in range(0, len(specs), ROW_LINES_A_POLL):
        if limit is None:
            await_lines(specs[i : i + ROW_LINES_A_POLL], site)
        else:
            await_lines(specs[i : i + ROW_LINES_A_POLL], site, limit=limit)


@flyc.jit
def _x_wait(lc, limit, await_lines):
    """Wave 0 waits for every row the out-norm wrote (``L_XR``); the caller's barrier follows. The attention stage's
    first wait (QKV's input rows); read them at device scope (written by other workgroups in this launch)."""
    if lc.wave == _S._i32(0):
        _await_rows(lc.ids.L_XR, lc.nb * _S.L_EXT, lc.ids.W_XR, await_lines, limit)


@flyc.jit
def _attn_publish(lc, row, col, w0, w1, ar_ctx):
    """The attention all-reduce's producer side, from O's epilogue: columns col .. col + 3 of ``row`` as two packed
    bf16 pairs; with the AR stages into their cells, else (one GPU) stored to ``lc.o_out`` (bf16 [rows, 8192])."""

    if const_expr(lc.ar):
        if row < lc.rows:
            ars.attn_publish(ar_ctx, row, col, w0, w1)
    else:
        packed = fx.Vector.from_elements([fx.Int32(w0), fx.Int32(w1)], fx.Int32)
        bo.buffer_store(packed, _S._rsrc(lc.o_out, lc.rows * _S.HID * 2), (row * _S.HID + col) // 2,
                        mask=row < lc.rows, cache_modifier=_S.CM_COHERENT)  # fmt: skip


def attn_reduce(c, wg, tid, lds):
    """Stage ``attn_ar``, after a workgroup's O columns: with the AR stages every workgroup runs ``attn_reduce``;
    one-GPU stub: this workgroup's word to the norm workgroups (``L_O``)."""
    if c.v.ar:
        rocdl.s_waitcnt(0)
        gpu.barrier()
        ars.attn_reduce(c.ar_ctx)
    else:
        c.publish(c.v.ids.L_O * sy.BOX_WORDS + wg, heads_only=len(c.v.norm_ctas))


@flyc.jit
def _block_norm(lc, wg, tid, lds, ar_ctx, stamp, publish):
    """Stage ``block_norm`` on the norm workgroups (a row each): the all-reduced attention row normed, blended into
    the fp32 residual ``lc.residual`` and normed with the FFN norm (``_ergo_norm_residual_norm_kernel``'s sums and
    roundings, bitwise). Weights ``lc.bn_w``, ``bc_w``, ``rc_w``, ``nn_w``; writes ``lc.res_out`` (fp32) and
    ``lc.x_next`` (bf16, the FFN input), then the row's word to every workgroup (``L_N``)."""

    nrow, is_norm = norm_row(lc)
    if is_norm != _S._i32(0):
        r_br = _S._rsrc(lc.o_out, lc.rows * _S.HID * 2)
        r_rs = _S._rsrc(lc.residual, lc.rows * _S.HID * 4)
        r_ro = _S._rsrc(lc.res_out, lc.rows * _S.HID * 4)
        r_xn = _S._rsrc(
            lc.x_next, (lc.x_copies - 1) * lc.x_stride + lc.rows * _S.HID * 2
        )
        r_bn, r_bc, r_rc, r_nn = (
            _S._rsrc(w_, _S.HID * 4) for w_ in (lc.bn_w, lc.bc_w, lc.rc_w, lc.nn_w)
        )
        nts = [
            (lc.wave + 8 * hf) * 64 + lc.lane for hf in range(2)
        ]  # this lane's two Triton threads
        c0s = [8 * nt + 4 * e for nt in nts for e in range(2)]
        pre_in = [(_f32s(r_bn, c0), _f32s(r_bc, c0), _f32s(r_rc, c0), _f32s(r_rs, nrow * _S.HID + c0), _f32s(r_nn, c0))
                  for c0 in c0s]  # fmt: skip
        stamp("wait_begin", lc.ids.S_N, lc.ids.S_O)
        b_cm = _S.CM_DEVICE
        if const_expr(lc.ar):
            r_br = _S._rsrc(ars.attn_wait_rows(ar_ctx, nrow), lc.rows * _S.HID * 2)
            b_cm = CM_SYS
        elif lc.wave == _S._i32(0):
            # every O workgroup's word: 16 lines, one vector poll
            sy.await_lines_vec(lc.box, lc.lines, wg, lc.ids.L_O, _S.GRID // sy.BOX_WORDS, lc.tag, lc.guard,
                               lc.ids.W_N_O, lc.lane, producers=set(lc.o_set))  # fmt: skip
        gpu.barrier()
        stamp("wait_end", lc.ids.S_N, lc.ids.S_O)
        stamp("stage_begin", lc.ids.S_N)

        def bf16s(at, n):
            w_ = fx.Vector(bo.buffer_load(r_br, (nrow * _S.HID + at) // 2, vec_width=n // 2, dtype=T.i32,
                                          cache_modifier=b_cm))  # fmt: skip
            out = []
            for e in range_constexpr(n // 2):
                pr = fx.Vector.from_elements([fx.Int32(w_[e])], fx.Int32).bitcast(
                    fx.BFloat16
                )
                out += [fx.Float32(pr[0]), fx.Float32(pr[1])]
            return out

        br = [bf16s(8 * nt, 8) for nt in nts]
        tot1 = _wave_sum(lc, lds, [_S._sq8(b8) for b8 in br])
        inv1 = _S._rsq(fx.fma(tot1, _S._f32(1.0 / _S.HID), lc.eps))
        news = []
        for q in range_constexpr(len(c0s)):
            bn, bc, rc, rs, nn = pre_in[q]
            b4 = br[q // 2][4 * (q % 2) : 4 * (q % 2) + 4]
            nr = [
                fx.fma(bc[e], (b4[e] * inv1) * bn[e], rc[e] * rs[e]) for e in range(4)
            ]
            bo.buffer_store(
                fx.Vector.from_elements(nr, fx.Float32), r_ro, nrow * _S.HID + c0s[q]
            )
            news.append(nr)
        tot2 = _wave_sum(
            lc, lds, [_S._sq8(news[2 * hf] + news[2 * hf + 1]) for hf in range(2)]
        )
        inv2 = _S._rsq(fx.fma(tot2, _S._f32(1.0 / _S.HID), lc.eps))
        for q in range_constexpr(len(c0s)):
            nn = pre_in[q][4]
            nxv = fx.Vector.from_elements(
                [(news[q][e] * inv2) * nn[e] for e in range(4)], fx.Float32
            )
            for cp in range_constexpr(lc.x_copies):
                bo.buffer_store(nxv.to(fx.BFloat16).bitcast(fx.Int32), r_xn,
                                (cp * lc.x_stride + (nrow * _S.HID + c0s[q]) * 2) // 4,
                                cache_modifier=_S.CM_COHERENT)  # fmt: skip
        publish(lc.ids.L_N * sy.BOX_WORDS + nrow)
        stamp("stage_end", lc.ids.S_N)


@flyc.jit
def _front_wait(lc, await_lines, acquire):
    """Before a workgroup's front items: wave 0 waits for every row's block norm (``L_N``), a barrier, then the
    acquire the front's plain reads of ``lc.x_next`` need."""

    if lc.wave == _S._i32(0):
        _await_rows(lc.ids.L_N, lc.nb * _S.L_EXT, lc.ids.W_F_N, await_lines)
    gpu.barrier()
    if const_expr(acquire):
        _S._acquire()
    else:
        # the FFN input's loads stay after the wait (a compiler memory barrier: the workgroup barrier alone does not
        # keep loads from moving above it)
        llvm.InlineAsmOp(None, [], "", "~{memory}", has_side_effects=True)


def front_item(c, item, weights, x_vals, on_sorted=None):
    """Stage ``front``: one of the routing front's FrontStage items (``fr.front_stage``) on the FFN input ``lc.x_next``, with its
    weights issued earlier (``weights``, from ``fr.front_weights``) and its K split's input (``x_vals``). Reads the
    front's buffers from ``lc.front`` (gate, gbias, f_part, f_counter, ids_out, w_out, sids, eids, npost, sh_w,
    sh_part, sh_counter, sh_out, cap, first_local: this rank's first expert) and its config ``lc.fcfg``."""
    fb, v = c.front, c.v
    _S.fr.front_stage(c.fcfg, item, v.tid, c.lds, v.x_next, fb.gate, fb.gbias, fx.Int64(0), fb.f_part,
                      fb.f_counter, fb.ids_out, fb.w_out, fb.sids, fb.eids, fb.npost, fb.sh_w, fb.sh_part,
                      fb.sh_counter, fb.sh_out, fb.first_local, v.rows, fb.cap, v.rows, _S._i32(_S.HID),
                      weights=weights, x_vals=x_vals, on_sorted=on_sorted)  # fmt: skip


def out_norm(c, wg, tid, lds):
    """Stage ``out_norm`` (see ``_out_norm``), with a ``LaunchCtx``."""
    _out_norm(c.v, wg, tid, lds, c.ar_ctx, c.stamp, c.publish, c.await_lines)


def x_wait(c, limit=None):
    """Wave 0 waits for every row the out-norm wrote (see ``_x_wait``)."""
    _x_wait(c.v, limit, c.await_lines)


def attn_publish(c, row, col, w0, w1):
    """O's epilogue into the attention all-reduce (see ``_attn_publish``)."""
    _attn_publish(c.v, row, col, w0, w1, c.ar_ctx)


def block_norm(c, wg, tid, lds):
    """Stage ``block_norm`` (see ``_block_norm``)."""
    _block_norm(c.v, wg, tid, lds, c.ar_ctx, c.stamp, c.publish)


def front_wait(c, acquire=True):
    """Before a workgroup's front items (see ``_front_wait``). ``acquire``: invalidate this CU's caches
    (``buffer_inv sc0 sc1``) for a stage that reads the FFN input plainly (the routing front's FrontStage); the launch's own front
    (``front_lowb_*``) reads it at device scope instead (an L2-wide invalidate costs ~17 us a workgroup here)."""
    _front_wait(c.v, c.await_lines, acquire)


# ---------------------------------------------------------------- the launch's own front (router logits + shared up, one unit a CU)
#
# Every workgroup w runs one unit: the router logit of expert w and shared-up columns 8 w .. 8 w + 7, over all K, as
# one 16-row MFMA operand (rows 0-7 the shared columns, row 8 the gate row, rows 9-15 zero) read from the layer's own
# weights through one buffer descriptor: the gate sits after the shared-up weight in one allocation
# (``ergo_lowb_run.colocate_front_weights``), so the rank's shared-up slice and the gate are one descriptor's rows apart.
# The weights are input independent, so a workgroup issues all of them
# (``front_lowb_issue``) before it waits for the block norm. The sums follow the routing front's FrontStage exactly: per K split,
# 16 K parts (2 a wave) each a chain of 16x16x32 MFMAs, summed in part order; the splits summed in split order (its
# whole shared items and its router route's split sum): the logits and the shared-up rows are bitwise to it. The
# logits go out [rows, 256] fp32; nobody routes in this launch. The next launch's every workgroup routes every row
# from them into its own LDS (``routes_lds``, before its MoE experts stage): top-8 and the sort as the routing
# front's ``_route_tile`` and ``_sort``, so no workgroup waits on another's routes.

FRONT_PIN = True  # wait for the issued unit weights where they are issued (in the all-reduce / norm wait)


def _pin(vals):
    """The loads of ``vals`` land here (an asm that reads them): the compiler can neither sink them to their use
    past a wait nor drop them."""
    raw = [_to_raw(v) for v in vals]
    llvm.InlineAsmOp(
        T.i32,
        raw,
        "s_mov_b32 $0, 0",
        ",".join(["=s"] + ["v"] * len(raw)),
        has_side_effects=True,
    )


UNIT_SH = 8  # a unit's shared-up columns (operand rows 0-7); row 8 is its router expert


def front_ksplit(nb):
    """Workgroups a front unit's K range is split over: 1 up to 2 requests; 2 in the wide layout (a workgroup pair
    runs two units, each half of K, so each reads half of the FFN input's rows)."""
    return 2 if nb > 2 else 1


def _slot(c, slot):
    """(unit, K split) of weight slot ``slot`` of this workgroup: one unit's 8 splits, or with the K split a pair's
    two units' 4 splits each (the workgroup's half of K)."""
    cfg, v = c.fcfg, c.v
    if front_ksplit(v.nb) == 1:
        return v.wg, slot
    half = cfg.splits // 2
    return (v.wg // _S._i32(2)) * 2 + slot // half, (
        v.wg % _S._i32(2)
    ) * half + slot % half


def front_lowb_issue(c, shared_up, splits=None):
    """This workgroup's unit weights for the weight slots ``splits`` (default all; see ``_slot``), issued and not
    consumed: ``[slot][part][step]`` 16-byte vectors (lane (r16, grp): operand row r16, K elements k0 + 32 i + 8 grp
    .. + 8). Rows 0-7: rows 8 u .. 8 u + 7 of ``shared_up`` (the rank's shared-up slice, bf16 [256 * 8, K], row pitch
    K), u the slot's unit; row 8: router gate row u (``c.front.gate``, at or after ``shared_up``, less than 2 GiB on);
    rows 9-15 zero."""
    cfg, v = c.fcfg, c.v
    lane = v.lane
    r16, grp = lane % 16, lane // 16
    steps = fr._steps(cfg)
    pitch = cfg.k // 2  # i32 words a row
    gate_at = fx.Int32(
        (fx.Int64(c.front.gate) - fx.Int64(shared_up)) >> 2
    )  # the gate's first word
    r_w = _S._rsrc(shared_up, (gate_at + _S._i32(_S.GRID * pitch)) * _S._i32(4))
    sh = r16 < _S._i32(UNIT_SH)
    ok = r16 <= _S._i32(UNIT_SH)
    out = []
    for sl in range(cfg.splits) if splits is None else splits:
        unit, ks = _slot(c, sl)
        row = sh.select(
            (unit * _S._i32(UNIT_SH) + r16) * _S._i32(pitch),
            gate_at + unit * _S._i32(pitch),
        )
        out.append([[fx.Vector(bo.buffer_load(r_w, row + k0 // 2 + grp * 4 + i * 16, vec_width=4, dtype=T.i32, mask=ok,
                                               cache_modifier=fr.CM_NT))
                     for i in range(steps)] for k0 in fr._k0s(cfg, ks, v.wave)])  # fmt: skip
    if FRONT_PIN:
        for part_list in out:
            _pin([vec for steps_ in part_list for vec in steps_])
    return out


FRONT_P = 0  # LDS words: every K part's partials, [split][part][lane][4] (the front is the launch's last stage)
FRONT_X_AHEAD = 4  # K splits whose input loads a wave keeps in flight


@flyc.jit
def _front_lowb_run(lc, cfg, steps, wts, tid, lds, logits, sh_out, xch, bias, ids_out, w_out, sids, eids, npost, stamp,
                    s_mma, s_sum, first):  # fmt: skip
    vpw = cfg.k_parts // (cfg.threads // 64)  # K parts a wave runs a split
    nrt = _S.row_tiles(lc.nb)
    ksp = front_ksplit(lc.nb)
    nsl = cfg.splits  # weight slots: (unit, K split)s of this workgroup (see _slot)
    half = cfg.splits // ksp  # K splits this workgroup runs a unit
    kh = lc.wg % _S._i32(ksp)  # this workgroup's half of K (K split)
    k_split = cfg.k // cfg.splits
    p_at = lds + _S._i32(FRONT_P)
    s_at = lds + _S._i32(FRONT_P + nsl * cfg.k_parts * 64 * 4)
    # this workgroup's copy of the FFN input (one an XCD: every CU reading one small copy hot-spots it)
    r_x = _S._rsrc(
        lc.x_next + fx.Int64((lc.wg % _S._i32(lc.x_copies)) * _S._i32(lc.x_stride)),
        lc.rows * (cfg.k * 2),
    )  # rows past the batch read as zeros
    wide = nrt > 1
    r_lg = _S._rsrc(
        logits,
        route_words(lc.nb * _S.L_EXT) * 4 if wide else lc.rows * cfg.num_experts * 4,
    )
    r_so = _S._rsrc(sh_out, lc.rows * (cfg.sh_n * 2))
    r_xc = _S._rsrc(xch, xch_bytes(lc.nb))
    lane, wave = lc.lane, lc.wave
    r16, grp = lane % 16, lane // 16
    u0 = lc.wg if ksp == 1 else (lc.wg // _S._i32(ksp)) * ksp
    stamp("stage_begin", s_mma)
    # the row tiles in turn, the weights held (the partials of one tile fill the LDS)
    for rt in range_constexpr(nrt):
        # every slot's parts into their own LDS words: no barrier between slots; the K split's input serves every
        # unit of the slot
        xs = {}

        def x_of(ksl):
            k0s = [
                (kh * half + ksl) * k_split
                + (wave * vpw + v) * (k_split // cfg.k_parts)
                for v in range(vpw)
            ]
            return fr._operand(r_x, rt * fr.TILE, cfg.k, k0s, steps, lane, _S.CM_DEVICE)

        # the FFN input at device scope (sc1): written write-through by the norm workgroups, no cache invalidate
        for ksl in range_constexpr(min(FRONT_X_AHEAD, half)):
            xs[ksl] = x_of(ksl)
        for ksl in range_constexpr(half):
            if const_expr(ksl + FRONT_X_AHEAD < half):
                xs[ksl + FRONT_X_AHEAD] = x_of(ksl + FRONT_X_AHEAD)
            xv = xs.pop(ksl)
            for u in range_constexpr(ksp):
                sl = u * half + ksl
                accs = fr._chains(wts[sl], xv)
                for v in range_constexpr(vpw):
                    fx.ptr_store(
                        accs[v].bitcast(fx.Int32),
                        p_at + (((sl * cfg.k_parts) + wave * vpw + v) * 64 + lane) * 4,
                    )
        gpu.barrier()
        if const_expr(rt == nrt - 1):
            stamp("stage_end", s_mma)
            stamp("stage_begin", s_sum)
        # wave w sums slot w's parts in part order (one slot a wave: slots == waves)
        stot = fx.Vector(fx.ptr_load(p_at + ((wave * cfg.k_parts) * 64 + lane) * 4,
                                     result_type=fx.Vector.make_type(4, fx.Int32))).bitcast(fx.Float32)  # fmt: skip
        for p in range_constexpr(1, cfg.k_parts):
            stot = stot + fx.Vector(fx.ptr_load(p_at + ((wave * cfg.k_parts + p) * 64 + lane) * 4,
                                                result_type=fx.Vector.make_type(4, fx.Int32))).bitcast(fx.Float32)  # fmt: skip
        fx.ptr_store(stot.bitcast(fx.Int32), s_at + (wave * 64 + lane) * 4)
        gpu.barrier()
        if tid < 64:
            for u in range_constexpr(ksp):

                def split_sum(ksl):
                    return fx.Vector(fx.ptr_load(s_at + ((u * half + ksl) * 64 + tid) * 4,
                                                 result_type=fx.Vector.make_type(4, fx.Int32))).bitcast(fx.Float32)  # fmt: skip

                # the K splits in split order; the second half of K continues the first half's sum
                tot = split_sum(0)
                for ksl in range_constexpr(1, half):
                    tot = tot + split_sum(ksl)
                if const_expr(ksp > 1):
                    # the first half's sum goes to the pair's second workgroup as tagged words; the second
                    # continues it with its own splits (the pair's sum in split order, as one workgroup's)
                    xat = (
                        ((lc.wg // _S._i32(ksp)) * ksp + u) * nrt + rt
                    ) * 64 * 8 + tid * 8
                    tmp = s_at + (nsl * 64 + tid) * 4
                    if kh == _S._i32(0):
                        ti = tot.bitcast(fx.Int32)
                        for hp in range_constexpr(2):
                            bo.buffer_store(fx.Vector.from_elements(
                                [fx.Int32(ti[2 * hp]), lc.tag, fx.Int32(ti[2 * hp + 1]), lc.tag], fx.Int32),
                                r_xc, xat + 4 * hp, cache_modifier=fr.CM_COHERENT)  # fmt: skip
                    else:
                        fx.ptr_store(_xch_poll(lc, r_xc, xat).bitcast(fx.Int32), tmp)
                    part = fx.Vector(
                        fx.ptr_load(tmp, result_type=fx.Vector.make_type(4, fx.Int32))
                    ).bitcast(fx.Float32)
                    tot2 = part + split_sum(0)
                    for ksl in range_constexpr(1, half):
                        tot2 = tot2 + split_sum(ksl)
                    tot = fx.Vector.from_elements([(kh == _S._i32(1)).select(fx.Float32(tot2[e]), fx.Float32(tot[e]))
                                                   for e in range(4)], fx.Float32)  # fmt: skip
                # lane (r16 = row, grp): operand rows 4 grp + c; rows 0-7 shared columns, row 8 the router expert
                unit = u0 + u
                row = rt * fr.TILE + r16
                live = (row < lc.rows) & (kh == _S._i32(ksp - 1))
                bo.buffer_store(fr._relu2_bf16(tot), r_so, (row * cfg.sh_n + unit * UNIT_SH + grp * 4) // 2,
                                mask=live & (grp < _S._i32(2)))  # fmt: skip
                lg = fx.Float32(tot[0]).bitcast(fx.Int32)
                if const_expr(wide):
                    # tagged (logit, tag): the row owner polls the logits themselves
                    bo.buffer_store(fx.Vector.from_elements([lg, lc.tag], fx.Int32), r_lg,
                                    (row * cfg.num_experts + unit) * 2, mask=live & (grp == _S._i32(2)),
                                    cache_modifier=fr.CM_COHERENT)  # fmt: skip
                else:
                    bo.buffer_store(lg, r_lg, row * cfg.num_experts + unit, mask=live & (grp == _S._i32(2)),
                                    cache_modifier=fr.CM_COHERENT)  # fmt: skip
    stamp("stage_end", s_sum)
    if const_expr(wide):
        # the wide layout: the routed experts run after the launch, on the graph path's expert kernel. Row owner r (workgroup r)
        # routes row r once its 256 tagged logits are out; workgroup 0 then sorts every row's tagged routes
        # (bitwise to the routing front's _route_tile and _sort)
        rows = lc.nb * _S.L_EXT
        rc = RouteCfg(rows, cfg.scale, cfg.num_local)
        if lc.wg < _S._i32(rows):
            stamp("stage_begin", lc.ids.S_ROUTE)
            if wave == _S._i32(0):
                _route_row(lc, rc, cfg, logits, bias, ids_out, w_out, first, stamp)
            stamp("stage_end", lc.ids.S_ROUTE)
        if lc.wg == _S._i32(0):
            gpu.barrier()  # the table's LDS: wave 0's split sums and its row's routing are done
            stamp("stage_begin", lc.ids.S_SORT)
            _gather_tab(lc, rc, tid, lds, logits)
            gpu.barrier()
            _sort_tab(rc, wide_tab(rows, rc.num_local), tid, tid == tid, lds, ids_out, w_out, sids, eids, npost,
                      routes=False)  # fmt: skip
            stamp("stage_end", lc.ids.S_SORT)


def xch_bytes(nb):
    """Bytes of the K-split pairs' tagged half sums (the front's ``sh_part`` buffer in the wide layout): 8 words a
    thread of wave 0, a (unit, row tile) each."""
    return _S.GRID * _S.row_tiles(nb) * 64 * 8 * 4


def route_words(rows):
    """Words of the wide layout's tagged routing buffer: (logit, tag) a (row, expert) over whole row tiles, then
    (id, tag, weight, tag) a route."""
    return -(-rows // fr.TILE) * fr.TILE * fr.NUM_EXPERTS * 2 + rows * fr.TOP_K * 4


def _xch_poll(lc, r_xc, at):
    """The pair's first half-K sums (4 fp32 a lane) from its tagged words at ``at`` (wave 0), once they carry the
    launch's tag."""

    def load_all():
        a = fx.Vector(
            bo.buffer_load(
                r_xc, at, vec_width=4, dtype=T.i32, cache_modifier=_S.CM_DEVICE
            )
        )
        b = fx.Vector(
            bo.buffer_load(
                r_xc, at + 4, vec_width=4, dtype=T.i32, cache_modifier=_S.CM_DEVICE
            )
        )
        return fx.Vector.from_elements(
            [fx.Int32(a[e]) for e in range(4)] + [fx.Int32(b[e]) for e in range(4)],
            fx.Int32,
        )

    def pending(v):
        bad = ((fx.Int32(v[1]) != lc.tag) | (fx.Int32(v[3]) != lc.tag) | (fx.Int32(v[5]) != lc.tag)
               | (fx.Int32(v[7]) != lc.tag))  # fmt: skip
        return fx.Int64(rocdl.ballot(T.i64, _to_raw(bad))) != fx.Int64(0)

    v = sy.spin(load_all, pending, lc.guard, lc.ids.W_F_N, sy.G_DEADLINE)
    return fx.Vector.from_elements(
        [fx.Int32(v[e]) for e in (0, 2, 4, 6)], fx.Int32
    ).bitcast(fx.Float32)


def _route_row(lc, rc, cfg, logits, bias, ids_out, w_out, first, stamp):
    """Wave 0 of row owner ``lc.wg``: once its row's 256 tagged logits are out, its top-8 (ids local to the rank's
    experts from ``first``, weights) into the outputs and as tagged route words (``route_words``) for the sort."""
    lane, rows = lc.lane, rc.rows
    per_lane = cfg.num_experts // 64
    r_lg = _S._rsrc(logits, route_words(rows) * 4)
    r_b = _S._rsrc(bias, cfg.num_experts * 4)
    bias_l = [
        fx.Float32(bo.buffer_load(r_b, lane + 64 * j, vec_width=1, dtype=T.f32))
        for j in range(per_lane)
    ]

    def load_all():
        ws = []
        for j in range_constexpr(per_lane):
            v = fx.Vector(bo.buffer_load(r_lg, (lc.wg * cfg.num_experts + lane + 64 * j) * 2, vec_width=2, dtype=T.i32,
                                         cache_modifier=_S.CM_DEVICE))  # fmt: skip
            ws += [fx.Int32(v[0]), fx.Int32(v[1])]
        return fx.Vector.from_elements(ws, fx.Int32)

    def pending(v):
        bad = fx.Int32(v[1]) != lc.tag
        for j in range_constexpr(1, per_lane):
            bad = bad | (fx.Int32(v[2 * j + 1]) != lc.tag)
        return fx.Int64(rocdl.ballot(T.i64, _to_raw(bad))) != fx.Int64(0)

    stamp("wait_begin", lc.ids.S_ROUTE, lc.ids.S_F1)
    v = sy.spin(load_all, pending, lc.guard, lc.ids.W_M, sy.G_DEADLINE)
    stamp("wait_end", lc.ids.S_ROUTE, lc.ids.S_F1)
    lgs = [fx.Int32(v[2 * j]).bitcast(fx.Float32) for j in range(per_lane)]
    _, loc, w = _pick_rows(rc, lane, lc.wg, [lgs], bias_l, first)[0]
    ok = lane < _S._i32(fr.TOP_K)
    bo.buffer_store(loc, _S._rsrc(ids_out, rows * fr.TOP_K * 4), lc.wg * fr.TOP_K + lane, mask=ok,
                    cache_modifier=fr.CM_COHERENT)  # fmt: skip
    bo.buffer_store(w.bitcast(fx.Int32), _S._rsrc(w_out, rows * fr.TOP_K * 4), lc.wg * fr.TOP_K + lane, mask=ok,
                    cache_modifier=fr.CM_COHERENT)  # fmt: skip
    rw = route_words(rows) - rows * fr.TOP_K * 4
    bo.buffer_store(fx.Vector.from_elements([loc, lc.tag, w.bitcast(fx.Int32), lc.tag], fx.Int32), r_lg,
                    rw + (lc.wg * fr.TOP_K + lane) * 4, mask=ok, cache_modifier=fr.CM_COHERENT)  # fmt: skip


@flyc.jit
def _gather_tab(lc, rc, tid, lds, logits):
    """Every row's tagged routes (``_route_row``'s), once out, into the wide table's LDS ids and weights."""
    tab = wide_tab(rc.rows, rc.num_local)
    n_r = rc.rows * fr.TOP_K
    r_lg = _S._rsrc(logits, route_words(rc.rows) * 4)
    rw = route_words(rc.rows) - n_r * 4
    live = tid < _S._i32(n_r)
    at = rw + live.select(tid, _S._i32(0)) * 4
    if lc.wave < _S._i32(-(-n_r // 64)):

        def load_all():
            return fx.Vector(
                bo.buffer_load(
                    r_lg, at, vec_width=4, dtype=T.i32, cache_modifier=_S.CM_DEVICE
                )
            )

        def pending(v):
            bad = live & ((fx.Int32(v[1]) != lc.tag) | (fx.Int32(v[3]) != lc.tag))
            return fx.Int64(rocdl.ballot(T.i64, _to_raw(bad))) != fx.Int64(0)

        v = sy.spin(load_all, pending, lc.guard, lc.ids.W_M, sy.G_DEADLINE)
        lds[live.select(_S._i32(tab.ids) + tid, _S._i32(tab.scratch))] = fx.Int32(v[0])
        lds[live.select(_S._i32(tab.wts) + tid, _S._i32(tab.scratch))] = fx.Int32(v[2])


# ---------------------------------------------------------------- the wide layout's MoE tail (layer L-1)
#
# The routed experts ran after the previous launch on the graph path's expert kernel (route rows [rows * 8, 8192] bf16 and
# their sums of squares a 16 columns). At the launch's start: the route sum (the graph path's
# ``_expert_rmsnorm_route_sum_kernel``, bitwise: workgroup (token, 1024-column chunk)) and the shared expert's down
# projection of the front's shared-up rows (every workgroup 32 output columns, wave w the K eighth w; fp32, not
# bitwise to hipBLASLt), into the out-norm's inputs. A wave's loads return in issue order, so the route sum's go
# first, then the shared-up rows, then the down weights (the bytes that bound the tail).

RS_TREE = (
    8,
    4,
    2,
    1,
    16,
    32,
)  # Triton's tl.sum of a wave's lanes: DPP row shifts 8..1, then the row broadcasts


class WideTail(NamedTuple):
    """The wide layout's MoE-tail inputs (device addresses): route rows, their sums of squares, local ids, weights,
    the local experts' output norm scales, the shared-up rows, the shared down weight (row pitch ``sh_ld``)."""

    routes: object
    sumsq: object
    ids: object
    wts: object
    nscale: object
    sh_mid: object
    sh_w: object
    eps: object


SH_INTER = 2048  # the shared expert slice's width (its down projection's K)
SD_K = SH_INTER // 8  # a wave's K eighth
SD_STEPS = SD_K // 32  # its MFMA steps


class TailIssued(NamedTuple):
    """The tail's loads, issued: a route-sum pass each (``rs_passes``) the token's local ids and weights, this wave's
    slot's sums of squares (4 pairs), this thread's route columns (8 slots) and norm scales (8 pairs); the shared-up
    rows ([row tile][step]) and the down weights ([column tile][step])."""

    ids: list
    wts: list
    sq: list
    x: list
    sc: list
    mid: list
    w: list


def rs_passes(nb):
    """Route-sum passes: workgroup w takes (token, 1024-column chunk) task w + 256 p in pass p (8 tasks a token)."""
    return -(-nb * _S.L_EXT * 8 // _S.GRID)


def _rs_token(lc, p):
    """(token, whether it is a row, the token clamped to a row) of this workgroup's route-sum task in pass ``p``."""
    rows = lc.nb * _S.L_EXT
    tok = lc.wg // _S._i32(8) + p * (_S.GRID // 8)
    on = tok < _S._i32(rows)
    return tok, on, on.select(tok, _S._i32(0))


def _mem_fence():
    """A compiler memory barrier: the loads after it stay after the stores and loads before it."""
    llvm.InlineAsmOp(None, [], "", "~{memory}", has_side_effects=True)


def late_tail(nb):
    """Four row tiles: the route sum's later passes and the shared-up rows of tiles 2-3 load once the first pass is
    done (holding them all from the launch's start overruns the registers)."""
    return _S.row_tiles(nb) >= 4


def _rs_route_loads(lc, wt, p):
    """A route-sum pass's loads but the norm scales: (ids [2 x 4], weights [2 x 4], sums of squares [4 x 2], route
    columns [8], whether the task is a row)."""
    rows = lc.nb * _S.L_EXT
    lane, wave, tid = lc.lane, lc.wave, lc.tid
    col = (lc.wg % _S._i32(8)) * 1024 + 2 * tid
    _, on, tk = _rs_token(lc, p)
    r_ids = _S._rsrc(wt.ids, rows * 8 * 4)
    r_w = _S._rsrc(wt.wts, rows * 8 * 4)
    r_sq = _S._rsrc(wt.sumsq, rows * 8 * (_S.HID // 16) * 4)
    r_rt = _S._rsrc(wt.routes, rows * 8 * _S.HID * 2)
    idv = [
        fx.Vector(bo.buffer_load(r_ids, tk * 8 + 4 * h, vec_width=4, dtype=T.i32))
        for h in range(2)
    ]
    wtv = [
        fx.Vector(bo.buffer_load(r_w, tk * 8 + 4 * h, vec_width=4, dtype=T.i32))
        for h in range(2)
    ]
    sq = [fx.Vector(bo.buffer_load(r_sq, (tk * 8 + wave) * (_S.HID // 16) + 2 * (64 * w + lane), vec_width=2,
                                   dtype=T.f32, mask=on)) for w in range(4)]  # fmt: skip
    x = [_S._i32(bo.buffer_load(r_rt, ((tk * 8 + k) * _S.HID + col) // 2, vec_width=1, dtype=T.i32, mask=on))
         for k in range(8)]  # fmt: skip
    return idv, wtv, sq, x, on


def _rs_scale_loads(lc, wt, idv, on):
    """A route-sum pass's norm scales (their rows are the ids': the loads wait for them): (ids [8], scales [8])."""
    col = (lc.wg % _S._i32(8)) * 1024 + 2 * lc.tid
    r_ns = _S._rsrc(wt.nscale, em.NUM_LOCAL * _S.HID * 4)
    ids = [_S._i32(idv[k // 4][k % 4]) for k in range(8)]
    sc = []
    for k in range(8):
        ok = on & (ids[k] >= _S._i32(0)) & (ids[k] < _S._i32(em.NUM_LOCAL))
        sc.append(fx.Vector(bo.buffer_load(r_ns, ok.select(ids[k], _S._i32(0)) * _S.HID + col, vec_width=2,
                                           dtype=T.f32, mask=ok)))  # fmt: skip
    return ids, sc


def _rs_pass_loads(lc, wt, p):
    """Every load of route-sum pass p, in order (``late_tail``): (ids, weights, sums of squares, columns, scales)."""
    idv, wtv, sq, x, on = _rs_route_loads(lc, wt, p)
    ids, sc = _rs_scale_loads(lc, wt, idv, on)
    return ids, [_S._i32(wtv[k // 4][k % 4]) for k in range(8)], sq, x, sc


def _mid_tile(lc, wt, rt):
    """The shared-up rows of row tile rt as the shared down's B operand, this wave's K eighth ([step])."""
    rows = lc.nb * _S.L_EXT
    r16, grp = lc.lane % 16, lc.lane // 16
    r_mid = _S._rsrc(wt.sh_mid, rows * SH_INTER * 2)
    k0 = lc.wave * SD_K
    return [fx.Vector(bo.buffer_load(r_mid, ((rt * 16 + r16) * SH_INTER + k0 + 32 * i + 8 * grp) // 2, vec_width=4,
                                     dtype=T.i32, mask=rt * 16 + r16 < _S._i32(rows)))
            for i in range(SD_STEPS)]  # fmt: skip


def wide_tail_issue(lc, wt, sh_ld):
    """Every load of the tail, in the order the stages consume them (see above). The scales' rows are the ids': their
    loads wait for the ids (the first loads back) between the two halves of the down weights. With ``late_tail``
    only the first pass's and tiles 0-1's (None for the rest: the stages load them)."""
    nrt = _S.row_tiles(lc.nb)
    lane, wave = lc.lane, lc.wave
    r16, grp = lane % 16, lane // 16
    late = late_tail(lc.nb)
    n_rs = 1 if late else rs_passes(lc.nb)
    routes = [_rs_route_loads(lc, wt, p) for p in range(n_rs)]
    mid = [_mid_tile(lc, wt, rt) for rt in range(2 if late else nrt)]
    k0 = wave * SD_K
    r_sw = _S._rsrc(wt.sh_w, _S.HID * sh_ld * 2)

    def w_tile(ct):
        rocdl.sched_barrier(0)
        out = [fx.Vector(bo.buffer_load(r_sw, ((lc.wg * 32 + ct * 16 + r16) * sh_ld + k0 + 32 * i + 8 * grp) // 2,
                                        vec_width=4, dtype=T.i32, ))
               for i in range(SD_STEPS)]  # fmt: skip
        rocdl.sched_barrier(0)
        return out

    w0 = w_tile(0)
    scaled = [_rs_scale_loads(lc, wt, idv, on) for idv, _, _, _, on in routes]
    w1 = w_tile(1)
    later = [None] * (rs_passes(lc.nb) - n_rs)
    return TailIssued(
        [ids for ids, _ in scaled] + later,
        [[_S._i32(wtv[k // 4][k % 4]) for k in range(8)] for _, wtv, _, _, _ in routes]
        + later,
        [sq for _, _, sq, _, _ in routes] + later,
        [x for _, _, _, x, _ in routes] + later,
        [sc for _, sc in scaled] + later,
        mid + [None] * (nrt - len(mid)),
        [w0, w1],
    )


def _wide_route_sum(lc, ti, wt, tid, lds, eps, ar_ctx):
    """The route sum: workgroup (token, chunk) in passes (``rs_passes``), bitwise to
    ``_expert_rmsnorm_route_sum_kernel``; into ``lc.t_rt``, or with the AR stages into their cells (a bf16 pair a
    thread: the sum is bf16-valued). A pass not issued yet (``late_tail``) loads after the one before."""
    for p in range(rs_passes(lc.nb)):
        if p > 0:
            gpu.barrier()  # every wave read the last pass's rstds
        if ti.ids[p] is not None:
            loads = (ti.ids[p], ti.wts[p], ti.sq[p], ti.x[p], ti.sc[p])
        else:
            _mem_fence()
            loads = _rs_pass_loads(lc, wt, p)
        _wide_route_sum_task(lc, p, *loads, tid, lds, eps, ar_ctx)


@flyc.jit
def _wide_route_sum_task(lc, p, t_ids, t_wts, t_sq, t_x, t_sc, tid, lds, eps, ar_ctx):
    """One pass of ``_wide_route_sum``: this workgroup's (token, chunk) task of pass ``p``."""
    rows = lc.nb * _S.L_EXT
    lane, wave = lc.lane, lc.wave
    tok, _, _ = _rs_token(lc, p)
    ch = lc.wg % _S._i32(8)
    if tok < _S._i32(rows):
        # wave k: slot k's rstd from its 512 sums of squares in Triton's order (thread t of 256 holds 2 t, 2 t + 1:
        # here lane l holds the 4 warps' pairs)
        wv = []
        for w in range_constexpr(4):
            v = fx.Float32(t_sq[w][0]) + fx.Float32(t_sq[w][1])
            for off in RS_TREE:
                v = (
                    v + ops.xshfl(v, off)
                    if off < 16
                    else ops.xred(v, off, lambda a_, b_: a_ + b_)
                )
            wv.append(v)
        tot = (wv[0] + wv[2]) + (
            wv[1] + wv[3]
        )  # the 4 warps' sums: quad_perm (2, 3, 0, 1), then (1, 0, 3, 2)
        lds[_S._i32(0) + wave] = ops.hw_rsq(
            tot * fx.Float32(1.0 / _S.HID) + eps
        ).bitcast(fx.Int32)
        gpu.barrier()
        # thread t: columns 1024 ch + 2 t, + 1, every slot in order
        acc = [fx.Float32(0.0), fx.Float32(0.0)]
        for k in range_constexpr(8):
            ok = (t_ids[k] >= _S._i32(0)) & (t_ids[k] < _S._i32(em.NUM_LOCAL))
            xr = fx.Vector.from_elements([t_x[k]], fx.Int32).bitcast(fx.BFloat16)
            rs = lds[_S._i32(k)].bitcast(fx.Float32)
            wk = t_wts[k].bitcast(fx.Float32)
            for e in range_constexpr(2):
                nrm = ok.select(
                    (fx.Float32(xr[e]) * rs) * fx.Float32(t_sc[k][e]), fx.Float32(0.0)
                )
                nrm = fx.Float32(nrm.to(fx.BFloat16))
                acc[e] = acc[e] + nrm * wk  # a multiply, then an add (no fma)
        pair = fx.Vector.from_elements([fx.Float32(a_) for a_ in acc], fx.Float32).to(
            fx.BFloat16
        )
        if const_expr(lc.ar):
            ars.moe_publish_routed(
                ar_ctx, tok, ch * 1024 + 2 * tid, pair.bitcast(fx.Int32)[0]
            )
        else:
            out = fx.Vector.from_elements(
                [fx.Float32(pair[e]) for e in range(2)], fx.Float32
            )
            bo.buffer_store(out.bitcast(fx.Int32), _S._rsrc(lc.t_rt, rows * _S.HID * 4),
                            tok * _S.HID + ch * 1024 + 2 * tid, cache_modifier=_S.CM_COHERENT)  # fmt: skip


@flyc.jit
def _wide_shared_down(lc, ti, tid, lds, ar_ctx):
    """The shared down: wave w the K eighth w, both column tiles, every row tile; the eighths summed in order, into
    ``lc.t_sh`` or with the AR stages into their cells."""
    rows = lc.nb * _S.L_EXT
    nrt = _S.row_tiles(lc.nb)
    lane, wave = lc.lane, lc.wave
    r16, grp = lane % 16, lane // 16
    for ct in range_constexpr(2):
        for rt in range_constexpr(nrt):
            acc = fx.full(4, 0.0, fx.Float32)
            for i in range_constexpr(SD_STEPS):
                acc = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(
                    T.f32x4, [_to_raw(ti.w[ct][i].bitcast(fx.BFloat16)), _to_raw(ti.mid[rt][i].bitcast(fx.BFloat16)),
                              _to_raw(acc), 0, 0, 0]))  # fmt: skip
            # LDS from word 64: [eighth][column tile][row tile][lane][4]
            fx.ptr_store(
                acc.bitcast(fx.Int32),
                lds + _S._i32(64) + (((wave * 2 + ct) * nrt + rt) * 64 + lane) * 4,
            )
    gpu.barrier()
    if tid < _S._i32(2 * nrt * 64):
        q, ln = tid // 64, tid % 64
        tot = fx.Vector(fx.ptr_load(lds + _S._i32(64) + (q * 64 + ln) * 4,
                                    result_type=fx.Vector.make_type(4, fx.Int32))).bitcast(fx.Float32)  # fmt: skip
        for e8 in range_constexpr(1, 8):
            tot = tot + fx.Vector(fx.ptr_load(lds + _S._i32(64) + ((e8 * 2 * nrt + q) * 64 + ln) * 4,
                                              result_type=fx.Vector.make_type(4, fx.Int32))).bitcast(fx.Float32)  # fmt: skip
        ct, rt = q // nrt, q % nrt
        row = rt * 16 + ln % 16
        col = lc.wg * 32 + ct * 16 + (ln // 16) * 4
        if const_expr(lc.ar):
            if row < _S._i32(rows):
                ars.moe_publish_shared(ar_ctx, row, col, *[tot[e] for e in range(4)])
        else:
            bo.buffer_store(tot.bitcast(fx.Int32), _S._rsrc(lc.t_sh, rows * _S.HID * 4), row * _S.HID + col,
                            mask=row < _S._i32(rows), cache_modifier=_S.CM_COHERENT)  # fmt: skip


def wide_tail(c, wg, tid, lds, wt, ti, stamp, s_rs, s_sd):
    """The wide layout's MoE tail of layer L-1 (see above) into the out-norm's inputs ``t_rt`` / ``t_sh`` (one GPU:
    then every workgroup's word to the norm workgroups) or into the MoE all-reduce (``moe_reduce``)."""
    stamp("stage_begin", s_rs)
    _wide_route_sum(c.v, ti, wt, tid, lds, wt.eps, c.ar_ctx)
    stamp("stage_end", s_rs)
    stamp("stage_begin", s_sd)
    if any(m is None for m in ti.mid):
        _mem_fence()
        ti = ti._replace(
            mid=[
                m if m is not None else _mid_tile(c.v, wt, rt)
                for rt, m in enumerate(ti.mid)
            ]
        )
    _wide_shared_down(c.v, ti, tid, lds, c.ar_ctx)
    gpu.barrier()
    moe_reduce(c, wg, tid, lds)
    stamp("stage_end", s_sd)


def _no_stamp(kind, stage, dep=63):
    pass


def front_lowb_run(c, wts):
    """This workgroup's front unit after the block norm (``front_wait`` first): MFMAs over its issued weights and the
    FFN input (a 16-row tile at a time), its shared-up columns (ReLU²) and its router logit (into ``c.front.f_part``,
    [rows, 256] fp32). In the wide layout (more than one row tile) ``f_part`` is the tagged routing buffer
    (``route_words``): the row owners route and workgroup 0 sorts into ``c.front``'s routes (the experts run after
    the launch)."""
    assert c.fcfg.splits == c.fcfg.threads // 64, (
        "one weight slot a wave in the split sums"
    )
    fb = c.front
    _front_lowb_run(c.v, c.fcfg, fr._steps(c.fcfg), wts, c.v.tid, c.lds, fb.f_part, fb.sh_out, fb.sh_part,
                    fb.gbias, fb.ids_out, fb.w_out, fb.sids, fb.eids, fb.npost, c.stamp, c.v.ids.S_F0, c.v.ids.S_F1,
                    fb.first_local)  # fmt: skip


class RouteCfg(NamedTuple):
    """Build parameters of ``routes_lds``: the rows, the routed scaling factor, the rank's local experts."""

    rows: int
    scale: float
    num_local: int


class RouteTab(NamedTuple):
    """LDS word offsets of a routes table (``_routes_lds`` fills it): local ids, weights, the sort, its expert of a
    block, misc (word 1: the padded count), and the sort's scratch."""

    ids: int
    wts: int
    sids: int
    eids: int
    misc: int
    scratch: int


def e2_tab():
    """The MoE experts stage's table (``MoeStreamConfig.routes_lds``); the scratch in its partials region (free until
    its up stream)."""
    return RouteTab(em.IDS, em.WTS, em.SIDS, em.EIDS, em.MISC, em.PART)


def wide_tab(rows, num_local):
    """A table from LDS word 0 (the wide layout's routing, after the front)."""
    routes = rows * fr.TOP_K
    cap = fr.sort_capacity(routes, num_local)
    ids, wts = 0, routes
    sids = wts + routes
    eids = sids + cap
    misc = eids + -(-cap // fr.BLOCK)
    return RouteTab(ids, wts, sids, eids, misc, misc + 16)


# a lane's 4 router candidates sorted (key descending, then id ascending: within a lane ids ascend with the slot)
SORT4 = ((0, 1), (2, 3), (0, 2), (1, 3), (1, 2))


def _pick_rows(rc, lane, wave, lgss, bias_l, first_local, waves=8):
    """The routing front's _route_tile top-k of rows wave + waves rr (lgss[rr]: this lane's experts lane + 64 j): the sigmoid
    score plus bias as an order-preserving key (unsigned here), the 8 largest keys with ties to the lowest id, in
    (key, id) order, picked one at a time as the wave maximum of every lane's best remaining candidate (a lane's 4
    sorted); no LDS, no barrier. Returns [(row, local id, weight)] a row, valid in lanes < 8 (route lane)."""
    top_k = fr.TOP_K
    per_lane = fr.NUM_EXPERTS // 64
    rpw = len(lgss)
    keys, eids_, scs = [], [], []
    for rr in range_constexpr(rpw):
        k_, e_, s_ = [], [], []
        for j in range_constexpr(per_lane):
            sc = fx.Float32(1.0) / (
                fx.Float32(1.0)
                + fx.Float32(
                    rocdl.exp2(T.f32, _to_raw(lgss[rr][j] * fx.Float32(-fr.LOG2E)))
                )
            )
            b = sc + bias_l[j]
            b = (b == b).select(b, fx.Float32(-1e30))
            bits = b.bitcast(fx.Int32)
            k_.append(
                fx.Uint32(
                    (bits ^ ((bits >> 31) & _S._i32(0x7FFFFFFF))) ^ _S._i32(fr.INT_MIN)
                )
            )
            e_.append(lane + 64 * j)
            s_.append(sc)
        for a, b_ in SORT4:
            first = (k_[a] > k_[b_]) | ((k_[a] == k_[b_]) & (e_[a] < e_[b_]))
            ka, kb, ea, eb, sa, sb = k_[a], k_[b_], e_[a], e_[b_], s_[a], s_[b_]
            k_[a], k_[b_] = first.select(ka, kb), first.select(kb, ka)
            e_[a], e_[b_] = first.select(ea, eb), first.select(eb, ea)
            s_[a], s_[b_] = first.select(sa, sb), first.select(sb, sa)
        # a real key is never 0 (that needs a NaN, mapped to -1e30): 0 marks a spent candidate
        keys.append(k_ + [fx.Uint32(_S._i32(0))])
        eids_.append(e_ + [_S._i32(fr.NUM_EXPERTS)])
        scs.append(s_ + [fx.Float32(0.0)])
    picks = [[] for _ in range(rpw)]
    for k in range_constexpr(top_k):
        for rr in range_constexpr(rpw):
            k_, e_, s_ = keys[rr], eids_[rr], scs[rr]
            m = fx.Uint32(ops.wave_umax(fx.Int32(k_[0])))
            tie = k_[0] == m
            won = ops.wave_umax(tie.select(_S._i32(fr.NUM_EXPERTS) - e_[0], _S._i32(0)))
            expert = ops.uniform(_S._i32(fr.NUM_EXPERTS) - won)
            hit = tie & (e_[0] == expert)
            score = ops.read_lane_i32(
                s_[0].bitcast(fx.Int32), expert % _S._i32(64)
            ).bitcast(fx.Float32)
            picks[rr].append((expert, score))
            n = per_lane
            keys[rr] = [hit.select(k_[i + 1], k_[i]) for i in range(n)] + [k_[n]]
            eids_[rr] = [hit.select(e_[i + 1], e_[i]) for i in range(n)] + [e_[n]]
            scs[rr] = [hit.select(s_[i + 1], s_[i]) for i in range(n)] + [s_[n]]
    out = []
    for rr in range_constexpr(rpw):
        r = wave + rr * waves
        total = fr._router_sum([sc for _, sc in picks[rr]])
        norm = (total > fx.Float32(0.0)).select(total, fx.Float32(1.0))
        my_e, my_s = picks[rr][0]
        for k in range_constexpr(1, top_k):
            on = lane == _S._i32(k)
            my_e, my_s = (
                on.select(picks[rr][k][0], my_e),
                on.select(picks[rr][k][1], my_s),
            )
        w = my_s / norm * fx.Float32(rc.scale)
        loc = my_e - first_local
        loc = ((loc >= _S._i32(0)) & (loc < _S._i32(rc.num_local))).select(
            loc, _S._i32(-1)
        )
        out.append((r, loc, w))
    return out


@flyc.jit
def _routes_lds(
    rc,
    tab,
    tid,
    dump,
    buf,
    loaded,
    first_local,
    stamp,
    s_sel,
    d_ids,
    d_wts,
    d_sids,
    d_eids,
    d_np,
):
    rows, top_k, num_local = rc.rows, fr.TOP_K, rc.num_local
    waves = _S.THREADS // 64
    per_lane = fr.NUM_EXPERTS // 64
    num_routes = rows * top_k
    cap = fr.sort_capacity(num_routes, num_local)
    groups = (
        num_local + 1
    )  # bucket 0: other ranks' experts; bucket e + 1: local expert e
    mask_words = -(-num_routes // 32)
    n_blocks = -(-cap // fr.BLOCK)
    base = tab.scratch
    lane, wave = tid % 64, tid // 64
    rpw = -(-rows // waves)  # rows a wave routes: wave w routes rows w, w + waves, ...
    bias_l, lgss = loaded
    stamp("stage_begin", s_sel)
    # the routing front's _route_tile top-k, one row a wave: the sigmoid score plus bias as an order-preserving key (unsigned
    # here), the 8 largest keys with ties to the lowest id, in (key, id) order; picked one at a time as the wave
    # maximum of every lane's best remaining candidate (a lane's 4 sorted), so no LDS and no barrier
    for rr, (r, loc, w) in enumerate(
        _pick_rows(rc, lane, wave, lgss, bias_l, first_local)
    ):
        if (r < _S._i32(rows)) & (lane < _S._i32(top_k)):
            buf[tab.ids + r * top_k + lane] = loc
            buf[tab.wts + r * top_k + lane] = w.bitcast(fx.Int32)
    gpu.barrier()
    stamp("stage_end", s_sel)
    _sort_tab(rc, tab, tid, dump, buf, d_ids, d_wts, d_sids, d_eids, d_np)


@flyc.jit
def _sort_tab(rc, tab, tid, dump, buf, d_ids, d_wts, d_sids, d_eids, d_np, routes=True):
    """The routing front's _sort on the table's ids (LDS), into its sort, expert of a block and padded count; with ``dump`` the
    table to device memory (the ids and weights too with ``routes``)."""
    rows, top_k, num_local = rc.rows, fr.TOP_K, rc.num_local
    num_routes = rows * top_k
    cap = fr.sort_capacity(num_routes, num_local)
    groups = (
        num_local + 1
    )  # bucket 0: other ranks' experts; bucket e + 1: local expert e
    mask_words = -(-num_routes // 32)
    n_blocks = -(-cap // fr.BLOCK)
    base = tab.scratch
    # the routing front's _sort: each group's routes as a bit set, group sizes padded to the block, then each route at its group's
    # offset plus the routes of its group before it
    gmask = base  # [group][mask word]: a bit a route
    cum = gmask + groups * mask_words
    cnt = cum + groups * mask_words
    pre = cnt + groups + 3
    for j in range_constexpr(-(-(groups * mask_words) // _S.THREADS)):
        if tid + j * _S.THREADS < _S._i32(groups * mask_words):
            buf[gmask + tid + j * _S.THREADS] = _S._i32(0)
    for j in range_constexpr(-(-cap // _S.THREADS)):
        p = tid + j * _S.THREADS
        if p < _S._i32(cap):
            buf[tab.sids + p] = _S._i32(num_routes)
    gpu.barrier()
    gmask_base = fx.Int64(fx.ptrtoint(buf + _S._i32(gmask)))
    if tid < _S._i32(num_routes):
        word = (
            gmask_base + fx.Int64((buf[tab.ids + tid] + 1) * mask_words + tid // 32) * 4
        )
        fr.comm.atomic_add_workgroup(word, _S._i32(1) << (tid % 32))
    gpu.barrier()
    if tid < _S._i32(groups):
        c = _S._i32(0)
        for mw in range_constexpr(mask_words):
            buf[cum + tid * mask_words + mw] = c
            c = c + _S._i32(fx.ctpop(buf[gmask + tid * mask_words + mw]))
        buf[cnt + tid] = (c + (fr.BLOCK - 1)) // fr.BLOCK * fr.BLOCK
    gpu.barrier()
    if tid <= _S._i32(groups):
        off = _S._i32(0)
        for g in range_constexpr(groups):
            off = off + (tid > _S._i32(g)).select(buf[cnt + g], _S._i32(0))
        buf[pre + tid] = off
    gpu.barrier()
    if tid < _S._i32(num_routes):
        g = buf[tab.ids + tid] + 1
        at = g * mask_words + tid // 32
        buf[tab.sids + buf[pre + g] + buf[cum + at]
            + _S._i32(fx.ctpop(buf[gmask + at] & ((_S._i32(1) << (tid % 32)) - 1)))] = tid  # fmt: skip
    if tid < _S._i32(groups):
        for blk in range(buf[pre + tid] // fr.BLOCK, buf[pre + tid + 1] // fr.BLOCK, 1):
            buf[tab.eids + blk] = tid - 1
    if tid == _S._i32(0):
        buf[tab.misc + 1] = buf[pre + groups]
    gpu.barrier()
    if dump:
        # the table to device memory (the launch's routes for a caller that reads them)
        if const_expr(routes):
            if tid < _S._i32(num_routes):
                bo.buffer_store(
                    buf[tab.ids + tid], _S._rsrc(d_ids, num_routes * 4), tid
                )
                bo.buffer_store(
                    buf[tab.wts + tid], _S._rsrc(d_wts, num_routes * 4), tid
                )
        for j in range_constexpr(-(-cap // _S.THREADS)):
            p = tid + j * _S.THREADS
            bo.buffer_store(buf[tab.sids + fx.min(p, _S._i32(cap - 1))], _S._rsrc(d_sids, cap * 4), p,
                            mask=p < _S._i32(cap))  # fmt: skip
        if tid < _S._i32(n_blocks):
            bo.buffer_store(buf[tab.eids + tid], _S._rsrc(d_eids, n_blocks * 4), tid)
        if tid == _S._i32(0):
            bo.buffer_store(buf[tab.misc + 1], _S._rsrc(d_np, 4), _S._i32(0))


def routes_issue(rc, tid, logits, bias, cm=0):
    """``routes_lds``'s loads (the router logits and bias, ``logits`` fp32 [rows, 256], ``bias`` fp32 [256]), issued
    ahead of the loads the caller issues before ``routes_lds``: lane l of wave w holds experts l + 64 j of rows
    w, w + 8, ..."""
    lane, wave = tid % 64, tid // 64
    waves = _S.THREADS // 64
    per_lane = fr.NUM_EXPERTS // 64
    r_lg = _S._rsrc(logits, rc.rows * fr.NUM_EXPERTS * 4)
    r_b = _S._rsrc(bias, fr.NUM_EXPERTS * 4)
    bias_l = [
        fx.Float32(bo.buffer_load(r_b, lane + 64 * j, vec_width=1, dtype=T.f32))
        for j in range(per_lane)
    ]
    lgss = [[fx.Float32(bo.buffer_load(r_lg, (wave + rr * waves) * fr.NUM_EXPERTS + lane + 64 * j, vec_width=1,
                                       dtype=T.f32, cache_modifier=cm))
             for j in range(per_lane)] for rr in range(-(-rc.rows // waves))]  # fmt: skip
    return bias_l, lgss


def routes_lds(rc, tid, wg, buf, loaded, first_local, dump, stamp, s_sel):
    """Every row's top-8 and the sort, routed by this workgroup from the layer's router logits (``loaded``, from
    ``routes_issue``) into the MoE experts stage's LDS routes table (``IDS``, ``WTS``, ``SIDS``,
    ``EIDS``, the padded count at ``MISC + 1``; its ``routes_lds`` build), bitwise to the routing front's
    ``_route_tile`` and ``_sort``; ``first_local``: the rank's first expert. Ends with a workgroup barrier. Workgroup 0 also stores the
    table to ``dump`` (ids, weights, sorted ids, expert ids, padded count: device addresses)."""
    _routes_lds(
        rc,
        e2_tab(),
        tid,
        wg == _S._i32(0),
        buf,
        loaded,
        first_local,
        stamp,
        s_sel,
        *dump,
    )
