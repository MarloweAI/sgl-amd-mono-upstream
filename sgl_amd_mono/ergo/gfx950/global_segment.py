"""The full-context (global) attention segment of a verify layer for 1 to 4 requests of 7 rows on gfx950 (FlyDSL),
in one launch: QKV projection -> per-head q/k RMS norm (no position encoding) and FP8 K/V store -> split-KV attention
over each request's prefix -> merge with the draft keys -> O projection.

QKV and the head norms are the same as ``splitk_gemm`` + ``fused_qk_rmsnorm_rope_kv_from_qkv`` (no RoPE) on ROCm. The
attention is not bitwise to ``verify_shared_kv_fwd``: it keeps its quantization points (P as E4M3, fp32
accumulation) and is more accurate against an fp64 reference:
  * q is two E4M3 operands (q_hi + q_lo, about bf16's precision) where ``verify_shared_kv_fwd`` has one;
  * the softmax is base 2 with P scaled by 2^8 against each tile's own max (P <= 256, so E4M3 keeps small
    probabilities, and every tile's top key is exact however long its split);
  * a split's row sum is the fp32 sum of P before its E4M3 rounding;
  * splits are whole 128-key tiles, their partials fp32.

Work, one workgroup of 8 waves a CU (256), every workgroup walking the stages in order:
  1. QKV: as ``ergo_lowb_swa_segment`` (workgroup = K chunk x 5 column tiles).
  2. Heads (20 workgroups, one a head over every row): norm; q heads store q, K/V heads their rows and the FP8
     cache rows; each publishes its word.
  3. Split attention: workgroup (K/V head g, split s) runs split s (whole 128-key tiles) of one request for the 8 q
     heads of g (one request: 128 splits a K/V head; 2-4: the grid shared by the (request, K/V head)s). K/V tiles go
     global -> LDS by DMA into a ring of 4 slots (the split's key rows are staged in LDS at the launch's start; its
     first two tiles are issued right after QKV); one tile a step, every wave on it: wave (key half gi = w // 4, row
     pair rp = w % 4) folds keys 64 gi .. + 63 for heads 8 g + 2 rp and + 1 (the 16 MFMA columns: 7 rows of each).
     QK^T is 16x16x128 E4M3 MFMAs (q_hi + q_lo), PV is V^T P^T in 16x16x32 E4M3 MFMAs (a lane's accumulators are
     its own row's), the row sum fp32 adds of P before its rounding. The key halves merge through LDS; the
     normalized partial (fp32) and its base-2 lse go to scratch slots that hold a sentinel until written. O's
     weights go into registers early in the loop.
  4. Merge: workgroup (request, head, row) polls the row's lses, then its partials of every split, until none is the
     sentinel, puts the sentinels back, merges them and the draft keys, and writes the attention row into this
     launch's copy of the rows (they alternate); it puts the sentinel into the other copy for the next launch.
  5. O: every workgroup, 2 column tiles, each tile's 2048 K in quarters on 4 waves (weights in registers, the
     attention rows straight from memory after a one-word-a-slot poll), summed in LDS.

Residency and hand-offs as ``ergo_lowb_swa_segment`` (one workgroup a CU, waits only on earlier stages, scalar-polled
boxes for QKV -> heads -> splits, step tags, guarded waits, uncached scratch); the split -> merge -> O hand-offs are
guarded polls of the data. Barriers inside the split and after it wait for LDS only, and every LDS read the tile DMAs
cannot touch carries a no-alias scope, so no wave waits for DMAs or weights it does not need. ``check_plan`` lists the
wait edges.
"""

import functools
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels import communication_ops_utils as comm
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

from sgl_amd_mono.ergo.gfx950 import sync as sy
from sgl_amd_mono.ergo.gfx950.attn import _bf16, _i32, _rsrc, _uniform
from sgl_amd_mono.ergo.gfx950.swa_segment import (  # fmt: skip
    CM_COHERENT,
    CM_DEVICE,
    CM_STREAM,
    DEPTH,
    GRID,
    GROUPS,
    HEAD,
    HEADS,
    HID,
    KV_SIZE,
    L_EXT,
    LDS_BYTES_PER_CU,
    LOG2E,
    N_QKV,
    NKV,
    NQ,
    O_K,
    Q_SIZE,
    QKV_WAVES,
    SPLITS,
    THREADS,
    TILE,
    WAVES,
    WROW,
    X_COPIES,
    XROW,
    _asm_i64,
    _bf16_pair,
    _f32,
    _fp8_quad,
    _groups,
    _logical_head,
    _merge,
    _opaque_zero,
    _sum_sq_dpp,
    _swap,
    stage_bufs,
)

MAX_BS = 8
RT = 64  # rows of the QKV partials (up to four 16-row tiles)
NG = NKV  # K/V heads: head groups of 8 q heads
GQ = NQ // NG  # q heads a group
ASPLITS = 128  # splits a (request, K/V head): one a workgroup of the head
BLOCK_N = 128  # keys a tile
ROW_WORDS = HEAD // 4  # a 128 B K or V row in LDS
KV_WORDS = BLOCK_N * ROW_WORDS  # a tile's K (or V)
SLOT_WORDS = 2 * KV_WORDS  # a ring slot: K then V of one tile
NSLOTS = 4
RSLOTS = 16  # slots of the tiles' cache rows in LDS (tiles 0-8 staged at the start, then 3 live)
ROWS_PRE = 9  # jobs whose rows are staged at the start
DMA_WORDS = 256  # LDS words one 16 B-a-lane DMA fills
MROWS = NQ * L_EXT  # merge tasks a request
O_LOADS = (
    O_K // 4 // 32
)  # 16 B loads a lane of O's weights (a 16-column tile's K quarter a wave)
SENT = -1  # an unwritten partial or attention slot (0xFFFFFFFF: a NaN no fp32 or bf16 result here is)
P_BIAS = 8.0  # P = 2^(s C - r C + 8) <= 256 < 448 (E4M3 max), r the state's reference
REF_SPAN = 24.0  # the reference stays within this (base 2) of the running max: up-scales <= 2^24
LDS_MAX_WORDS = (LDS_BYTES_PER_CU - 2048) // 4
AUX_SLOTS = 128  # mkprof builds' aux stamps a workgroup: 1-7 stage points, 8 + 4 k + i the split loop's phases  # leaves room for mkprof's LDS records
# box lines a workgroup: QKV words (256), head words (20); the x words are the shared state's
L_QKV, L_HEAD = 0, 16
LINES = 18
# wait sites
W_X, W_H_QKV, W_S1_H, W_M_H, W_M_S1, W_O = 1, 2, 3, 4, 5, 6
# stamp stages
S_QKV, S_HEAD, S_S1, S_CMB, S_O = 1, 2, 3, 4, 5
D_X = 0


def head_cta(j):
    """Workgroup of logical head j: its last QKV tile's in K chunk 7."""
    return (SPLITS - 1) * GROUPS + _groups(j)[1]


def wide(nb):
    """2-8 requests: a split workgroup folds one request's split ((request, K/V head, split) items)."""
    return nb > 1


def aspl(nb):
    """Splits a (request, K/V head): 128 up to 2 requests, else the grid shared by the (request, K/V head)s."""
    return GRID // (NG * nb) if wide(nb) else ASPLITS


def row_tiles(nb):
    """16-row MFMA tiles of the batch's rows."""
    return -(-nb * L_EXT // TILE)


def merge_dual(nb):
    """Two merge tasks a workgroup (more tasks than workgroups): one a wave half, at once."""
    return nb * MROWS > GRID


def mspl(nb):
    """Splits a merge thread group takes (16 groups, 8 a task with ``merge_dual``; a multiple of 4: the lses load
    4 a load)."""
    return (
        ASPLITS // 16
        if not wide(nb)
        else -(-aspl(nb) // (32 if merge_dual(nb) else 64)) * 4
    )


def split_cta(g, s, nb=1, b=0):
    return (b * NG + g) * aspl(nb) + s if wide(nb) else g * ASPLITS + s


def cmb_cta(b, h, l_):
    """The merge task's workgroup (tasks past the grid wrap: a workgroup runs them in turn)."""
    return (b * MROWS + h * L_EXT + l_) % GRID


def wait_edges(nb):
    """Every wait: (consumer workgroup, stage, producer workgroup, stage). A merge waits on every split of its K/V
    head (its partial slots) and the K/V heads (the draft keys); O on every merge (the attention rows)."""
    edges = []
    for j in range(HEADS):
        lo, hi = _groups(j)
        edges += [
            (head_cta(j), S_HEAD, s * GROUPS + g, S_QKV)
            for s in range(SPLITS)
            for g in range(lo, hi + 1)
        ]
    for b in range(nb if wide(nb) else 1):
        for g in range(NG):
            for s in range(aspl(nb)):
                edges += [
                    (split_cta(g, s, nb, b), S_S1, head_cta(2 * NKV + h), S_HEAD)
                    for h in range(NQ)
                ]
    for b in range(nb):
        for h in range(NQ):
            g = h // GQ
            for l_ in range(L_EXT):
                c = cmb_cta(b, h, l_)
                edges += [
                    (c, S_CMB, split_cta(g, s, nb, b), S_S1) for s in range(aspl(nb))
                ]
                edges += [(c, S_CMB, head_cta(j), S_HEAD) for j in (g, NKV + g)]
    for c in range(GRID):
        edges += [
            (c, S_O, cmb_cta(b, h, l_), S_CMB)
            for b in range(nb)
            for h in range(NQ)
            for l_ in range(L_EXT)
        ]
    return edges


STAGES = (
    ("qkv", ()),
    ("head", ("qkv",)),
    ("split", ("head",)),
    ("combine", ("split", "head")),
    ("o", ("combine",)),
)
STAGE_OF = {S_QKV: "qkv", S_HEAD: "head", S_S1: "split", S_CMB: "combine", S_O: "o"}


def check_plan(nb):
    """Waits only point to earlier stages (as ``layer.Plan.check``), each edge's producer runs its stage and the waiting
    workgroup does not run it after the wait; returns the edges."""
    order = [n for n, _ in STAGES]
    seen = set()
    for name, waits in STAGES:
        for w in waits:
            assert w in seen, f"stage {name} waits on {w}, which runs later"
        seen.add(name)
    runs = {c: ["qkv", "split", "o"] for c in range(GRID)}
    for j in range(HEADS):
        runs[head_cta(j)].insert(1, "head")
    for c in range(min(nb * MROWS, GRID)):
        runs[c].insert(runs[c].index("o"), "combine")
    edges = wait_edges(nb)
    for c, sc, p, sp in edges:
        cs, ps = STAGE_OF[sc], STAGE_OF[sp]
        assert cs in runs[c] and ps in runs[p], (c, cs, p, ps)
        assert ps in dict(STAGES)[cs] and order.index(ps) < order.index(cs), (
            c,
            cs,
            p,
            ps,
        )
        assert runs[c].index(ps) < runs[c].index(cs) if ps in runs[c] else True, (
            c,
            cs,
            p,
            ps,
        )
    assert len({head_cta(j) for j in range(HEADS)}) == HEADS and 1 <= nb <= MAX_BS
    assert NG * aspl(nb) * (nb if wide(nb) else 1) <= GRID
    return edges


def split_plan(seq):
    """(tiles, active splits) of a request of ``seq`` keys: split s takes tiles [s T // A, (s + 1) T // A)."""
    tiles = -(-seq // BLOCK_N)
    return tiles, max(1, min(ASPLITS, tiles))


def split_tiles(seq):
    """Tiles of the request's longest split."""
    tiles, active = split_plan(seq)
    return -(-tiles // active)


def _lds_layout(nb):
    """Word offsets: the ring of 4 tile slots, then the merge's and O's sums, then the ring of the tiles' cache rows
    (``RSLOTS`` slots of 128 rows). The QKV stage's staging aliases the ring (it ends before any tile is issued);
    after the splits the ring holds the key halves' exchange."""
    ring = 0
    qkv = ring  # (no tile is issued before QKV's drain)
    qkv_words = row_tiles(nb) * TILE * XROW + QKV_WAVES * stage_bufs(nb) * TILE * WROW
    xch = ring  # the key halves' (acc, m, l) exchange, [request][row pair][34][lane]
    mg = (
        ring + NSLOTS * SLOT_WORDS
    )  # the merge's per-wave max, weight sums and partial rows
    o_sum = mg + 16 + WAVES * HEAD  # O's quarter sums, a wave's 256 words
    # the QKV staging may run into the merge's and O's sums (both used after the splits), never into the cache rows
    assert xch + 4 * 34 * 64 <= mg
    idx = max(o_sum + WAVES * 256, qkv + qkv_words)
    end = idx + RSLOTS * BLOCK_N
    words = max(end + 64, LDS_BYTES_PER_CU // 8 + 1024)
    assert words <= LDS_MAX_WORDS, words
    return dict(ring=ring, qkv=qkv, xch=xch, mg=mg, o_sum=o_sum, idx=idx, words=words)


def _swz_k(r):
    """16 B chunk swizzle of K row r (XOR into the chunk index). A QK read of lane (r16, grp) is row 64 gi +
    16 (r16 // 4) + 4 b + r16 % 4: the swizzle uses row bits 0, 1 and 4 only (fixed per lane over the blocks b)."""
    return (r & 3) + 4 * ((r >> 4) & 1)


def _swz_v(r):
    """16 B chunk swizzle of V row r for the transposed PV reads: lane group grp reads rows 64 gi + 16 grp + 8 jj +
    0 .. 7, so rows 2 apart and the two lane groups of a cycle (row bit 4) land on other banks."""
    return ((r >> 1) & 3) | (((r >> 4) & 1) << 2)


class GlobalConfig(NamedTuple):
    """A build of the global attention stage: ``nb`` requests (1 or 2) of 7 rows, int64 (``loc64``) or int32 cache
    rows in ``cache_loc``, ``prof`` "none" / "off" / "on" (mkprof stamps), ``pre`` tiles issued right after QKV,
    ``coherent_o``: O's rows stored write-through (sc0 sc1) for a consumer in the same launch."""

    nb: int
    loc64: bool = True
    prof: str = "none"
    pre: int = 2
    coherent_o: bool = False


class GlobalAttnIo(NamedTuple):
    """The stage's device addresses (Int64) and scalars: inputs x [rows, 8192] bf16, wqkv, wo, the q/k norm weights,
    the K/V caches, the new keys' cache rows ``cache_loc``, the prefix ``kv_indptr`` (int32) / ``kv_indices`` (int64);
    outputs q / k / v and O (``o_out``, unless the caller's ``o_store`` takes O); the stage's scratch (a
    ``GlobalState``'s ``part``, ``box``, ``s1_out``, ``s1_lse``, ``att`` and the x words ``xw``); mkprof's
    ``prof_buf`` and ``aux``; ``rows``, ``sm_scale``, ``eps`` and ``first`` (Int32, 1 on a step's first launch:
    the default input wait's entry deadline)."""

    x: object
    wqkv: object
    part: object
    box: object
    q_out: object
    k_out: object
    v_out: object
    k_cache: object
    v_cache: object
    qn_w: object
    kn_w: object
    cache_loc: object
    kv_indices: object
    s1_out: object
    s1_lse: object
    att: object
    wo: object
    o_out: object
    prof_buf: object
    aux: object
    kv_indptr: object
    xw: object
    rows: object
    sm_scale: object
    eps: object
    first: object


def global_attn_lds_words(cfg: GlobalConfig) -> int:
    """Int32 words of LDS the stage uses (16 B aligned base)."""
    return _lds_layout(cfg.nb)["words"]


def _mkprof():
    import mkprof_flydsl

    return mkprof_flydsl


@flyc.jit
def global_attn_stage(
    cfg,
    io,
    tag,
    apar,
    guard,
    wg,
    tid,
    lds,
    alloc=None,
    x_wait=None,
    o_store=None,
    on_o=None,
    stamp_cb=None,
):
    """A global layer's attention, x -> O, as one stage of a persistent launch (the module docstring's five steps).

    Caller contract:
      * Workgroups: ``GRID`` (256) workgroups of ``THREADS`` (512) threads, all co-resident; workgroup ``wg`` (0 ..
        255, uniform) runs the stage once per layer, ``tid`` its thread. The stage's waits only point to earlier
        steps of this stage in other workgroups (``check_plan``), so it needs no grid barrier, only co-residency.
      * LDS: ``global_attn_lds_words(cfg)`` Int32 words at ``lds``. Nothing lives in it between calls; the caller puts
        a workgroup barrier between this stage and another stage that uses the same LDS.
      * ``io``: a ``GlobalAttnIo``. ``guard``: the launch sequence's guard words (deadlines, error site). ``tag``
        (Int32): this launch's tag, distinct from every earlier launch's on the same scratch; every box word carries
        it. ``apar`` (Int32 0 / 1): the attention rows' copy, alternating between consecutive calls on one scratch
        (the merges put the sentinel into the other copy for the next call). The partial and attention slots hold
        the sentinel between calls; the stage puts it back itself.
      * Input wait: ``x`` is read at device scope (sc1 loads) after ``x_wait()`` (every thread, then a workgroup
        barrier). Default: wave 0 waits for its x word in ``io.xw`` to read ``tag - 1`` (the previous launch's end).
        A caller that writes x in the same launch (write-through) passes its own wait for that release. QKV's
        weights are issued before the wait.
      * Outputs: q, k, v [rows, ...] bf16 (stored write-through), the new keys' FP8 rows into the caches at
        ``cache_loc``, the attention rows in ``att`` (copy ``apar``) and O: this workgroup's 2 column tiles (``wg``
        and ``wg + 256``), 4 columns a lane: ``o_store(row, col, w0, w1)`` (two packed bf16 pairs; called for rows
        below ``rows`` only), default stored into ``o_out`` (write-through with ``cfg.coherent_o``). Then
        (``s_waitcnt`` 0 and a barrier) ``on_o()`` runs on every thread; default: ``tag`` into the workgroup's x word
        in ``xw`` (the next launch's input wait).
      * Budget: LDS as above (149.5 KB at either width, so one workgroup a CU); VGPR 215 at 1 request, 256 at 2.
    ``alloc``: the kernel's ``SharedAllocator`` for mkprof builds (``cfg.prof`` != "none"), or ``stamp_cb(kind,
    stage, dep)``: the caller's mkprof stamps (a launch with one profiler)."""
    x, wqkv, part, box, q_out, k_out, v_out = (
        io.x,
        io.wqkv,
        io.part,
        io.box,
        io.q_out,
        io.k_out,
        io.v_out,
    )
    k_cache, v_cache, qn_w, kn_w, cache_loc = (
        io.k_cache,
        io.v_cache,
        io.qn_w,
        io.kn_w,
        io.cache_loc,
    )
    kv_indices, s1_out, s1_lse, att, wo, o_out = (
        io.kv_indices,
        io.s1_out,
        io.s1_lse,
        io.att,
        io.wo,
        io.o_out,
    )
    prof_buf, aux, kv_indptr, xw = io.prof_buf, io.aux, io.kv_indptr, io.xw
    rows, sm_scale, eps = io.rows, io.sm_scale, io.eps
    nb, loc64, prof, pre = cfg.nb, cfg.loc64, cfg.prof, cfg.pre
    ks = HID // SPLITS
    steps = ks // 32
    nrt = row_tiles(nb)
    sbufs = stage_bufs(nb)
    AS = aspl(nb)
    MS = mspl(nb)
    x_pieces = nrt * TILE * (ks // 8) // THREADS
    lay = _lds_layout(nb)
    npre = min(
        pre, NSLOTS
    )  # tiles issued right after QKV (on waves 4-7), the others at the loop's start
    lane = tid % 64
    wave = _uniform(tid // 64)
    grp = lane // 16
    r16 = lane % 16
    even = lane % 2 == _i32(0)
    buf = lds
    # LDS reads the tile DMAs cannot touch: without the scope the compiler waits for every DMA before them
    dom = (
        '#llvm.alias_scope_domain<id = distinct[0]<>, description = "ergo_global_ring">'
    )
    dma_as = ir.ArrayAttr.get(
        [ir.Attribute.parse(f"#llvm.alias_scope<id = distinct[1]<>, domain = {dom}>")]
    )

    def lds_st(i, v):
        buf[i] = v

    def lds_rd(off, n):
        ty = T.i32 if n == 1 else T.vec(n, T.i32)
        r = llvm.LoadOp(
            ty, fx.to_llvm_ptr(buf + off), alignment=4 * n, noalias_scopes=dma_as
        ).result
        return fx.Int32(r) if n == 1 else fx.Vector(r)

    def lds_tr8(off):
        return fx.Vector(rocdl.ds_read_tr8_b64(T.vec(2, T.i32), fx.to_llvm_ptr(buf + off),
                                               noalias_scopes=dma_as).result)  # fmt: skip

    def dma16(gaddr, off):
        """16 B a lane from ``gaddr`` (per lane) into LDS words off + 4 lane (``off`` wave-uniform), streamed."""
        _rocdl.global_load_lds(fx.to_llvm_ptr(comm._to_ptr_global(gaddr)), fx.to_llvm_ptr(buf + off), 16, 0,
                               aux=ir.IntegerAttr.get(T.i32, 2), alias_scopes=dma_as)  # fmt: skip

    pf = None
    if fx.const_expr(prof != "none" and stamp_cb is None):
        pf = _mkprof().Profiler(prof_buf, enabled=(prof == "on"), allocator=alloc)
    r_aux = _rsrc(aux, GRID * AUX_SLOTS * 8)

    def aux_stamp(slot, w):
        if fx.const_expr(prof == "on"):
            t = _asm_i64("s_memrealtime $0\ns_waitcnt lgkmcnt(0)")
            bo.buffer_store(
                t,
                r_aux,
                wg * AUX_SLOTS + slot,
                mask=(wave == _i32(w)) & (lane == _i32(0)),
            )

    def stamp(kind, stage, dep=63):
        if fx.const_expr(prof != "none" and stamp_cb is not None):
            stamp_cb(kind, stage, dep)
        if fx.const_expr(prof != "none" and stamp_cb is None):
            getattr(pf, kind)(stage, dep) if kind.startswith("wait") else getattr(
                pf, kind
            )(stage)

    par = apar  # this launch's copy of the attention rows
    r_bx = _rsrc(box, GRID * LINES * sy.BOX_LINE)

    def signal_one(c, word, live):
        """``tag`` into word ``word`` of workgroup c's lines (lanes where ``live``)."""
        bo.buffer_store(tag, r_bx, (c * LINES + word // sy.BOX_WORDS) * (sy.BOX_LINE // 4) + word % sy.BOX_WORDS,
                        mask=live, cache_modifier=sy.CM_DEV)  # fmt: skip

    def drain():
        rocdl.s_waitcnt(0)
        gpu.barrier()

    def lds_barrier():
        """A workgroup barrier that waits for LDS only (gpu.barrier also waits for every vector memory op, so a
        wave's tile DMAs or O weights in flight would hold the others)."""
        llvm.InlineAsmOp(
            None,
            [],
            "s_waitcnt lgkmcnt(0)\n s_barrier",
            "~{memory}",
            has_side_effects=True,
        )

    def vm_wait(n):
        """s_waitcnt vmcnt(n) (gfx9 encoding), no other counter."""
        rocdl.s_waitcnt((n & 0xF) | ((n >> 4) << 14) | (0x7 << 4) | (0xF << 8))

    def await_lines(words, site, expect=None, limit=sy.G_DEADLINE):
        sy.await_box(
            box, LINES, wg, words, tag if expect is None else expect, guard, site, limit
        )

    def any_lane(pred):
        return fx.Int64(rocdl.ballot(T.i64, _to_raw(pred))) != fx.Int64(0)

    def poll(load_all, miss, site):
        """``load_all`` re-issued (guarded) until no lane of the wave sees ``miss``; its last values."""
        return sy.spin(
            load_all, lambda v: any_lane(miss(v)), guard, site, sy.G_DEADLINE
        )

    r_kvp = _rsrc(kv_indptr, (MAX_BS + 1) * 4)

    # ================= the split's bounds (request b's keys: kv_indices[kv_indptr[b] .. kv_indptr[b + 1]]) ========
    kvp = [
        _i32(bo.buffer_load(r_kvp, _i32(b), vec_width=1, dtype=T.i32, is_scalar=True))
        for b in range(nb + 1)
    ]
    seqs_all = [kvp[b + 1] - kvp[b] for b in range(nb)]
    if fx.const_expr(wide(nb)):
        # this workgroup's split: request b_me, K/V head g_me, split s_me (workgroups past the items fold nothing)
        b_raw = wg // (NG * AS)
        item = b_raw < _i32(nb)
        b_me = fx.min(b_raw, _i32(nb - 1))
        g_me = (wg // AS) % NG
        s_me = wg % AS

        def of_req(vals):
            v = vals[0]
            for b in range_constexpr(1, nb):
                v = (b_me == _i32(b)).select(vals[b], v)
            return v

        seq = of_req(seqs_all)
        kbase = of_req(kvp[:nb])
        req = b_me
    else:
        # this workgroup's split: K/V head g_me, split s_me of the request
        item = wg == wg
        g_me = wg // ASPLITS
        s_me = wg % ASPLITS
        seq = seqs_all[0]
        kbase = kvp[0]
        req = _i32(0)
    # the split: its first tile, its tiles (one a step of the split loop) and whether it runs
    sp_tiles = (seq + (BLOCK_N - 1)) // BLOCK_N
    sp_act = fx.max(_i32(1), fx.min(_i32(AS), sp_tiles))
    sp_t0 = (s_me * sp_tiles) // sp_act
    sp_run = (s_me < sp_act) & item
    sp_n = sp_run.select(((s_me + 1) * sp_tiles) // sp_act - sp_t0, _i32(0))

    # vector memory ops issued so far by waves 0-3 ("lo") and 4-7 ("hi"), in order: (label, count). A wait for a
    # label is vmcnt(the ops after it) for the waves that issued it (in-order counters)
    vm_ops = {"lo": [], "hi": []}

    def vm_track(classes, label, n):
        for c in classes:
            vm_ops[c].append((label, n))

    def vm_wait_for(*labels):
        cnt = {}
        for c, ops in vm_ops.items():
            idx = [i for i, (lb, _) in enumerate(ops) if lb in labels]
            cnt[c] = sum(n for _, n in ops[idx[-1] + 1 :]) if idx else None
        if cnt["lo"] == cnt["hi"]:
            if fx.const_expr(cnt["lo"] is not None):
                vm_wait(min(cnt["lo"], 63))
        else:
            if wave < _i32(4):
                if fx.const_expr(cnt["lo"] is not None):
                    vm_wait(min(cnt["lo"], 63))
            else:
                if fx.const_expr(cnt["hi"] is not None):
                    vm_wait(min(cnt["hi"], 63))

    def rows_stage(t, slot):
        """Rows 16 wave .. + 15 of the split's tile t (dynamic) as cache rows (the low words of ``kv_indices``) into
        the row ring's slot ``slot`` (dynamic): one 4 B-a-lane DMA of lanes 0-15. A row past the prefix reads its
        last key, a tile past the split's end (or an empty prefix) its first key, so every wave issues the same ops
        whatever the split's length. In the split loop a wave reads only its own rows, after its own vmcnt wait."""
        live = t < sp_n
        r = wave * 16 + lane
        key = fx.max(
            fx.min(sp_t0 * BLOCK_N + live.select(t * BLOCK_N + r, _i32(0)), seq - 1),
            _i32(0),
        )
        at = _i32(lay["idx"]) + slot * BLOCK_N + wave * 16
        if lane < _i32(16):
            _rocdl.global_load_lds(fx.to_llvm_ptr(comm._to_ptr_global(kv_indices + fx.Int64(kbase + key) * 8)),
                                   fx.to_llvm_ptr(buf + at), 4, 0, aux=ir.IntegerAttr.get(T.i32, 2),
                                   alias_scopes=dma_as)  # fmt: skip

    def rows_stage_all(t, slot):
        """``rows_stage`` of all 128 rows by this wave: two 4 B-a-lane DMAs (rows 64 i + lane)."""
        live = t < sp_n
        for i in range_constexpr(2):
            r = i * 64 + lane
            key = fx.max(
                fx.min(
                    sp_t0 * BLOCK_N + live.select(t * BLOCK_N + r, _i32(0)), seq - 1
                ),
                _i32(0),
            )
            _rocdl.global_load_lds(fx.to_llvm_ptr(comm._to_ptr_global(kv_indices + fx.Int64(kbase + key) * 8)),
                                   fx.to_llvm_ptr(buf + (_i32(lay["idx"]) + slot * BLOCK_N + i * 64)), 4, 0,
                                   aux=ir.IntegerAttr.get(T.i32, 2), alias_scopes=dma_as)  # fmt: skip

    def rows_read(slot, nw, w0):
        """The cache rows of this wave's DMA rows of the tile in row slot ``slot``, as ``dma_tile`` takes them (waves
        w0 .. w0 + nw - 1: rows 8 j + lane // 8, j = (wave - w0) (16 // nw) + jj)."""
        at = (
            _i32(lay["idx"]) + slot * BLOCK_N + (wave - w0) * (16 // nw) * 8 + lane // 8
        )
        return [lds_rd(at + 8 * jj, 1) for jj in range(16 // nw)]

    def dma_tile(slot, locs, nw, w0):
        """A tile into ring slot ``slot`` (dynamic): 16 K and 16 V DMAs of 8 rows, shared by waves w0 .. w0 + nw
        - 1, from the cache rows ``locs`` (``rows_read``). Lane l of a DMA takes row 8 j + l // 8, the chunk that
        goes to LDS position l % 8."""
        for jj in range_constexpr(16 // nw):
            j = (wave - w0) * (16 // nw) + jj
            r = j * 8 + lane // 8
            base = fx.Int64(
                (seq > _i32(0)).select(locs[jj], _i32(0))
            ) * KV_SIZE + fx.Int64(g_me * HEAD)
            pk = (lane % 8) ^ _swz_k(r)
            pv = (lane % 8) ^ _swz_v(r)
            at = _i32(lay["ring"]) + slot * SLOT_WORDS + j * DMA_WORDS
            dma16(k_cache + base + fx.Int64(pk * 16), at)
            dma16(v_cache + base + fx.Int64(pv * 16), at + KV_WORDS)

    def issue(k, waves_hi_only, track=True):
        """Step k's tile (static k: one of the first four) by waves 4-7 (``waves_hi_only``) or every wave, from the
        rows staged at the start."""
        if fx.const_expr(waves_hi_only):
            if wave >= _i32(4):
                dma_tile(_i32(k % NSLOTS), rows_read(_i32(k % RSLOTS), 4, 4), 4, 4)
            if fx.const_expr(track):
                vm_track(["hi"], ("dma", k), 2 * 16 // 4)
        else:
            dma_tile(_i32(k % NSLOTS), rows_read(_i32(k % RSLOTS), 8, 0), 8, 0)
            vm_track(["lo", "hi"], ("dma", k), 2 * 16 // 8)

    # ================= stage 1: QKV partials =================
    s = wg // GROUPS
    tg = wg % GROUPS
    ltile = tg * QKV_WAVES + wave - 1
    wtile = (ltile < 2 * NKV * 8).select(ltile + NQ * 8, ltile - 2 * NKV * 8)
    qkv_wave = (wave >= _i32(1)) & (wave <= _i32(QKV_WAVES))
    r_x = _rsrc(x, rows * (HID * 2))
    r_w = _rsrc(wqkv, N_QKV * HID * 2)
    r_p = _rsrc(part, SPLITS * RT * N_QKV * 4)
    w_off = (wtile * TILE + lane % 8) * (HID // 2) + s * (ks // 2) + (lane // 8) * 4

    def w_load(i):
        return fx.Vector(bo.buffer_load(r_w, w_off + (i % 2) * 8 * (HID // 2) + (i // 2) * 32, vec_width=4,
                                        dtype=T.i32, mask=qkv_wave, cache_modifier=CM_STREAM))  # fmt: skip

    stamp("stage_begin", S_QKV)
    pre = [fx.full(4, 0, fx.Int32) for _ in range(DEPTH)]
    if qkv_wave:
        pre = [w_load(i) for i in range(DEPTH)]
    wv = [fx.Vector(pre[i]) for i in range(DEPTH)]
    stamp("wait_begin", S_QKV, D_X)
    if fx.const_expr(x_wait is None):
        if wave == _i32(0):
            sy.await_words([(xw + fx.Int64(wg * sy.BOX_LINE), 1, 1)], tag - 1, guard, W_X,
                           (io.first != _i32(0)).select(_i32(sy.G_ENTRY), _i32(sy.G_DEADLINE)))  # fmt: skip
    else:
        x_wait()
    gpu.barrier()
    stamp("wait_end", S_QKV, D_X)
    qb = buf + lay["qkv"]
    xv = []
    for j in range_constexpr(x_pieces):
        p = tid + j * THREADS
        row = p // (ks // 8)
        xv.append(fx.Vector(bo.buffer_load(r_x, row * (HID // 2) + s * (ks // 2) + (p % (ks // 8)) * 4,
                                           vec_width=4, dtype=T.i32, mask=row < rows, cache_modifier=CM_DEVICE)))  # fmt: skip
    for j in range_constexpr(x_pieces):
        p = tid + j * THREADS
        fx.ptr_store(xv[j], qb + ((p // (ks // 8)) * XROW + (p % (ks // 8)) * 4))
    gpu.barrier()
    # the split's first jobs' cache rows, by wave 0 (no QKV tile of its own, so no QKV wait behind them); QKV's
    # drain makes them every wave's. So the prologue's first steps stage none (a step's wait for rows staged after a
    # tile's DMAs waits for those too)
    if wave == _i32(0):
        for k in range_constexpr(ROWS_PRE):
            rows_stage_all(fx.Int32(k), _i32(k % RSLOTS))
    if qkv_wave:
        qring = list(wv) + [None] * (steps - DEPTH)
        stage = qb + nrt * TILE * XROW
        accs = [fx.full(4, 0.0, fx.Float32) for _ in range(nrt)]
        for i in range_constexpr(steps):
            if fx.const_expr(i + DEPTH < steps):
                qring[i + DEPTH] = w_load(i + DEPTH)
            sb = stage + (
                (((wave + QKV_WAVES - 1) % QKV_WAVES) * sbufs + (i // 2) % sbufs)
                * (TILE * WROW)
            )
            if fx.const_expr(i % 2 == 0):
                for u in range_constexpr(2):
                    fx.ptr_store(
                        qring[i + u], sb + ((8 * u + lane % 8) * WROW + (lane // 8) * 4)
                    )
                rocdl.sched_barrier(0x7F)
            wi = fx.Vector(
                fx.ptr_load(
                    sb + (r16 * WROW + (i % 2) * 16 + grp * 4),
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
            )
            for rt in range_constexpr(nrt):
                xi = fx.Vector(fx.ptr_load(qb + ((rt * TILE + r16) * XROW + i * 16 + grp * 4),
                                           result_type=fx.Vector.make_type(4, fx.Int32)))  # fmt: skip
                accs[rt] = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(
                    T.f32x4, [_to_raw(wi.bitcast(fx.BFloat16)), _to_raw(xi.bitcast(fx.BFloat16)), _to_raw(accs[rt]),
                              0, 0, 0]))  # fmt: skip
        for rt in range_constexpr(nrt):
            bo.buffer_store(accs[rt].bitcast(fx.Int32), r_p,
                            (s * RT + rt * TILE + r16) * N_QKV + wtile * TILE + grp * 4,
                            mask=rt * TILE + r16 < rows, cache_modifier=CM_COHERENT)  # fmt: skip
    drain()
    if wave == _i32(0):
        # only the head workgroups wait on QKV words
        hj = fx.min(lane, _i32(HEADS - 1))
        hc = (SPLITS - 1) * GROUPS + (8 * hj + 7) // QKV_WAVES
        signal_one(hc, L_QKV * sy.BOX_WORDS + wg, lane < _i32(HEADS))
    stamp("stage_end", S_QKV)

    is_head = _i32(0)
    lhead = _i32(0)
    for j in range_constexpr(HEADS):
        hit = wg == _i32(head_cta(j))
        is_head = hit.select(_i32(1), is_head)
        lhead = hit.select(_i32(j), lhead)
    h = _i32(0)
    for j in range_constexpr(HEADS):
        h = (lhead == _i32(j)).select(_i32(_logical_head(j)), h)
    is_q = h < _i32(NQ)
    is_k = (h >= _i32(NQ)) & (h < _i32(NQ + NKV))
    # the head's norm weights before the tiles' DMAs, so they do not wait behind them
    r_nw = _rsrc(is_k.select(kn_w, qn_w), HEAD * 4)
    wts = [
        _f32(bo.buffer_load(r_nw, lane + 64 * hf, vec_width=1, dtype=T.f32))
        for hf in range(2)
    ]

    # the split's first ``npre`` tiles, now that the QKV staging is free, on waves 4-7: with one request the heads
    # run on waves 0-3, with two the head workgroups issue them after their heads (on every wave)
    stamp("stage_begin", S_S1)
    if fx.const_expr(nb == 1):
        for k in range_constexpr(npre):
            issue(k, True)
    else:
        if is_head == _i32(0):
            for k in range_constexpr(npre):
                issue(k, True, track=False)
        for k in range_constexpr(npre):
            vm_track(
                ["hi"], ("dma", k), 2 * 16 // 4
            )  # the same ops at either site (head workgroups: below)

    # ================= stage 2: heads (q, K, V of every row) =================
    r_loc = _rsrc(cache_loc, rows * (8 if loc64 else 4))
    if is_head != _i32(0):
        g_lo = (lhead * 8) // QKV_WAVES
        n_g = (lhead * 8 + 7) // QKV_WAVES - g_lo + 1
        hw = (
            4 if nb == 1 else WAVES
        )  # waves running the head's rows (one request: 4-7 have tiles in flight)
        ts = [wave + j * hw for j in range(-(-nb * L_EXT // hw))]
        locs = [fx.Int64(_i32(bo.buffer_load(r_loc, t * (2 if loc64 else 1), vec_width=1, is_scalar=True)))
                for t in ts]  # fmt: skip
        stamp("wait_begin", S_HEAD, S_QKV)
        if wave == _i32(0):
            specs = []
            for c in range_constexpr(SPLITS):
                line = L_QKV + 2 * c + g_lo // sy.BOX_WORDS
                at = (
                    sy.line_addr(box, LINES, wg, line)
                    + fx.Int64(g_lo % sy.BOX_WORDS) * 4
                )
                specs.append((at, 4, n_g))
            sy.await_words(specs, tag, guard, W_H_QKV)
        lds_barrier()
        stamp("wait_end", S_HEAD, S_QKV)
        for j in range_constexpr(len(ts)):
            t = ts[j]
            # (wave-uniform) waves past hw issue nothing: with one request their DMAs are in flight
            if (t < rows) & (wave < _i32(hw)):
                words = [fx.Int32(bo.buffer_load(r_p, (c * RT + t) * N_QKV + h * HEAD + lane + 64 * hf,
                                                 vec_width=1, dtype=T.i32, cache_modifier=CM_DEVICE))
                         for hf in range(2) for c in range(SPLITS)]  # fmt: skip
                ab = []
                for hf in range_constexpr(2):
                    tot = words[hf * SPLITS].bitcast(fx.Float32)
                    for c in range_constexpr(1, SPLITS):
                        tot = tot + words[hf * SPLITS + c].bitcast(fx.Float32)
                    ab.append(_bf16(tot))
                total = _sum_sq_dpp(ab[0]) + _sum_sq_dpp(ab[1])
                rms = _f32(
                    rocdl.sqrt(T.f32, _to_raw(fx.fma(total, _f32(1.0 / HEAD), eps)))
                )
                for hf in range_constexpr(2):
                    normed = _bf16(ab[hf] / rms * wts[hf])
                    val = (is_q | is_k).select(normed, ab[hf])
                    col = lane + 64 * hf
                    kvh = is_k.select(h - NQ, h - NQ - NKV)
                    dst = is_q.select(q_out, is_k.select(k_out, v_out))
                    width = is_q.select(_i32(Q_SIZE), _i32(KV_SIZE))
                    hh = is_q.select(h, kvh)
                    bo.buffer_store(_bf16_pair(val), _rsrc(dst, rows * Q_SIZE * 2),
                                    (t * width + hh * HEAD + col) // 2, mask=even, cache_modifier=CM_COHERENT)  # fmt: skip
                    cache = is_k.select(k_cache, v_cache)
                    bo.buffer_store(_fp8_quad(val), _rsrc(cache, 1 << 30),
                                    (locs[j] * KV_SIZE + kvh * HEAD + col) // 4,
                                    mask=(lane % 4 == _i32(0)) & ~is_q)  # fmt: skip
        if wave < _i32(hw):
            rocdl.s_waitcnt(0)  # the rows and cache rows stored
        lds_barrier()
        if wave == _i32(0):
            # q heads: to every split workgroup; K/V heads: to every merge workgroup
            for i in range_constexpr(GRID // 64):
                c = lane + 64 * i
                live = is_q | (c < _i32(min(nb * MROWS, GRID)))
                signal_one(c, L_HEAD * sy.BOX_WORDS + lhead, live)
        stamp("stage_end", S_HEAD)
        if fx.const_expr(nb >= 2):
            for k in range_constexpr(npre):
                issue(k, True, track=False)

    # ================= stage 3: split attention =================
    # wave (key half gi = wave // 4, row pair rp = wave % 4) folds keys 64 gi .. + 63 of every step's tile for
    # heads 8 g + 2 rp and + 1 (the 16 MFMA columns: 7 rows of each)
    gi = wave // 4
    rp = wave % 4
    cq = sm_scale * _f32(LOG2E)  # scores to base 2
    ref_span = _f32(REF_SPAN) / cq  # REF_SPAN in score units
    ninf = _f32(float("-inf"))
    r_q = _rsrc(q_out, rows * Q_SIZE * 2)

    def q_operand(req):
        """Request req's rows of the wave as the scores' B operands: lane (row r16, grp): head 8 g + 2 rp +
        r16 // 8, row r16 % 8 (row 7: zero), dims 32 grp .. + 31 as two E4M3 words: q_hi (q rounded to 3 mantissa
        bits, 0 below 2^-6, so exact in E4M3) and q_lo = 16 (q - q_hi), scaled back by 2^-4 in its MFMA."""
        hq = g_me * GQ + 2 * rp + r16 // 8
        lr = r16 % 8
        ok = lr < L_EXT
        t = req * L_EXT + lr
        qh, ql = [], []
        for half in range_constexpr(2):
            v = fx.Vector(bo.buffer_load(r_q, (t * Q_SIZE + hq * HEAD + grp * 32 + half * 16) // 2, vec_width=4,
                                         dtype=T.i32, mask=ok, cache_modifier=CM_DEVICE))  # fmt: skip
            v2 = fx.Vector(bo.buffer_load(r_q, (t * Q_SIZE + hq * HEAD + grp * 32 + half * 16 + 8) // 2,
                                          vec_width=4, dtype=T.i32, mask=ok, cache_modifier=CM_DEVICE))  # fmt: skip
            vals = []
            for vv in (v, v2):
                bf = vv.bitcast(fx.BFloat16)
                vals += [fx.Float32(bf[e]) for e in range(8)]
            his, los = [], []
            for x_ in vals:
                xb = x_.bitcast(fx.Int32)
                hb = (xb + _i32(0x7FFFF) + ((xb >> 20) & 1)) & _i32(-0x100000)
                hi = hb.bitcast(fx.Float32)
                small = (x_ < _f32(2.0**-6)) & (x_ > _f32(-(2.0**-6)))
                hi = small.select(
                    _f32(0.0), fx.max(fx.min(hi, _f32(448.0)), _f32(-448.0))
                )
                his.append(hi)
                los.append((x_ - hi) * _f32(16.0))
            for wd in range_constexpr(4):
                for src, dst in ((his, qh), (los, ql)):
                    x4 = src[4 * wd : 4 * wd + 4]
                    lo = rocdl.cvt_pk_fp8_f32(
                        T.i32, _to_raw(x4[0]), _to_raw(x4[1]), _to_raw(_i32(0)), False
                    )
                    dst.append(
                        fx.Int32(
                            rocdl.cvt_pk_fp8_f32(
                                T.i32, _to_raw(x4[2]), _to_raw(x4[3]), lo, True
                            )
                        )
                    )
        return fx.Vector.from_elements(qh, fx.Int32), fx.Vector.from_elements(
            ql, fx.Int32
        )

    def mfma8(a, b_, c, scale_b=None):
        """16x16x128 E4M3 MFMA; ``scale_b``: an E8M0 scale of B (A's 1.0), else unscaled."""
        sa, sb = (0, 0) if scale_b is None else (127, scale_b)
        return fx.Vector(
            rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                T.f32x4,
                [
                    _to_raw(a),
                    _to_raw(b_),
                    _to_raw(c),
                    0,
                    0,
                    0,
                    _to_raw(_i32(sa)),
                    0,
                    _to_raw(_i32(sb)),
                ],
            )
        )

    # per-lane LDS offsets of the reads (the swizzles of _swz_k / _swz_v are fixed per lane): QK block b, MFMA
    # row i reads key 64 gi + 16 (i // 4) + 4 b + i % 4, so lane (r16, grp) scores keys 64 gi + 16 grp + 4 b + c;
    # PV's k index 8 jj + e of lane group grp (MFMA jj) is key 64 gi + 16 grp + 8 jj + e
    sk = _swz_k(_i32(64) * gi + _i32(16) * (r16 // 4) + r16 % 4)
    k_rd = [
        (_i32(64) * gi + _i32(16) * (r16 // 4) + r16 % 4) * ROW_WORDS
        + 4 * ((2 * grp + u) ^ sk)
        for u in range(2)
    ]
    sv = _swz_v(_i32(64) * gi + _i32(16) * grp + r16 // 2)
    v_rd = (
        (_i32(64) * gi + _i32(16) * grp + r16 // 2) * ROW_WORDS
        + 2 * (r16 % 2)
        + KV_WORDS
    )
    v_at = [
        v_rd + 4 * (_i32(d) ^ sv) for d in range(HEAD // 16)
    ]  # dims 16 d .., keys 8 jj .. at + 256 jj

    def mfma32(a, b_, c):
        """16x16x32 E4M3 MFMA (A, B: 8 bytes a lane)."""
        return fx.Vector(
            rocdl.mfma_f32_16x16x32_fp8_fp8(
                T.f32x4, [_to_raw(a), _to_raw(b_), _to_raw(c), 0, 0, 0]
            )
        )

    def qk(qop, kb):
        """The scores of this wave's 64 keys of the tile at slot words kb (16x16x128 E4M3 MFMAs, q_hi + q_lo)."""
        q_hi, q_lo = qop
        sc = []
        for blk in range_constexpr(4):
            a = [lds_rd(kb + k_rd[u] + blk * 4 * ROW_WORDS, 4) for u in range(2)]
            av = fx.Vector.from_elements(
                [fx.Int32(a[u][e]) for u in range(2) for e in range(4)], fx.Int32
            )
            sc.append(
                mfma8(
                    av,
                    q_lo,
                    mfma8(av, q_hi, fx.full(4, 0.0, fx.Float32)),
                    scale_b=127 - 4,
                )
            )
        return sc

    def soft(state, sc, lim, masked):
        """The tile's scores ``sc`` into the online softmax: the new max, the accumulators rescaled, and P as two
        8-byte E4M3 B operands (keys 8 jj .. 8 jj + 7 of the lane group's 16). ``masked``: tile-local keys at or
        past ``lim`` score -inf (a tile past the split's end: lim 0, so it changes nothing); the selects run only
        when ``lim`` cuts the tile (a branch over the scores alone, so the fold state does not pass through it).

        The state's accumulators and row sum are referenced to r = max(tile max, running max - ``REF_SPAN``):
        they are rescaled to the tile's r before its PV adds in, so a tile's largest P is 256 exactly (E4M3 keeps
        every tile's top key exact whatever the split's length); a tile more than ``REF_SPAN`` below the running
        max weighs under 2^-24 of it."""
        m_old, r_old, lacc, acc = state
        s_ = [_f32(sc[blk][c]) for blk in range(4) for c in range(4)]
        if fx.const_expr(masked):
            if lim < _i32(BLOCK_N):
                s_ = [
                    (_i32(64) * gi + _i32(16) * grp + e < lim).select(s_[e], ninf)
                    for e in range(16)
                ]
        m = s_[0]
        for e in range_constexpr(1, 16):
            m = fx.max(m, s_[e])
        for w in (16, 32):
            a_, b_ = _swap(m, m, w)
            m = fx.max(a_, b_)
        m_new = fx.max(m_old, m)
        r_new = (m_new == ninf).select(
            ninf, fx.max(m, m_new - ref_span)
        )  # -inf: no key yet
        r_use = (r_new == ninf).select(_f32(0.0), r_new)
        # (the tile max's P is 256 to fp32 rounding, so exactly 256 in E4M3)
        nb_ = fx.fma(r_use, _f32(0.0) - cq, _f32(P_BIAS))
        p = [_f32(rocdl.exp2(T.f32, _to_raw(fx.fma(v, cq, nb_)))) for v in s_]
        alpha = _f32(rocdl.exp2(T.f32, _to_raw((r_old - r_use) * cq)))
        pw = []
        for blk in range_constexpr(4):
            lo = rocdl.cvt_pk_fp8_f32(
                T.i32,
                _to_raw(p[4 * blk]),
                _to_raw(p[4 * blk + 1]),
                _to_raw(_i32(0)),
                False,
            )
            pw.append(
                fx.Int32(
                    rocdl.cvt_pk_fp8_f32(
                        T.i32,
                        _to_raw(p[4 * blk + 2]),
                        _to_raw(p[4 * blk + 3]),
                        lo,
                        True,
                    )
                )
            )
        pb = [
            fx.Vector.from_elements(pw[2 * jj : 2 * jj + 2], fx.Int32).bitcast(
                fx.Int64
            )[0]
            for jj in range(2)
        ]
        # the row sum of P in fp32, before its E4M3 rounding: here the lane's 16 keys pairwise into the lane's own
        # running sum (a row's 4 lane groups share its max, so they rescale alike); the lane groups are summed once,
        # at the split's end (``row_sums``). Nothing reads it before then, so it runs beside the PV MFMAs.
        ps = p
        for _ in range_constexpr(4):
            ps = [ps[i] + ps[i + 1] for i in range(0, len(ps), 2)]
        ps = ps[0]
        # the rescale only when some row's reference moved (alpha is exactly 1 otherwise)
        if any_lane(alpha != _f32(1.0)):
            acc = [
                fx.Vector.from_elements(
                    [_f32(acc[d][c]) * alpha for c in range(4)], fx.Float32
                )
                for d in range(8)
            ]
            lacc = lacc * alpha
        return (m_new, r_new, lacc + ps, acc), pb

    def pv(state, pb, kb):
        """PV of the tile at slot words kb: V^T P^T in 16x16x32 E4M3 MFMAs (a lane's accumulators are its own
        row's)."""
        m_, r_, lacc, acc = state
        acc = list(acc)
        for dblk in range_constexpr(8):
            for jj in range_constexpr(2):
                va = lds_tr8(kb + v_at[dblk] + jj * 8 * ROW_WORDS).bitcast(fx.Int64)[0]
                acc[dblk] = mfma32(va, pb[jj], acc[dblk])
        return m_, r_, lacc, acc

    # the q heads of this group
    stamp("wait_begin", S_S1, S_HEAD)
    if wave == _i32(0):
        # every q head's word (logical heads 4 .. 19: words 4 .. 15 and 16 .. 19)
        sy.await_words(
            [
                (
                    sy.line_addr(box, LINES, wg, L_HEAD),
                    sy.BOX_WORDS,
                    sy.BOX_WORDS,
                    0xFFFF & ~((1 << 2 * NKV) - 1),
                ),
                (sy.line_addr(box, LINES, wg, L_HEAD + 1), 4, HEADS - sy.BOX_WORDS),
            ],
            tag,
            guard,
            W_S1_H,
        )
    lds_barrier()
    stamp("wait_end", S_S1, S_HEAD)
    qop = q_operand(req)
    vm_track(["lo", "hi"], "q", 4)
    for k in range_constexpr(npre, NSLOTS):
        issue(k, False)

    def fresh():
        return (
            ninf,
            ninf,
            _f32(0.0),
            [fx.full(4, 0.0, fx.Float32) for _ in range(HEAD // 16)],
        )

    st0 = fresh()

    def fold_step(t, slot, st):
        """The split's tile t (dynamic) from ring slot ``slot`` (dynamic) into the state ``st``: nothing past the
        split's end; the key mask only where ``lim`` cuts the tile (the prefix's last tile)."""
        kb = _i32(lay["ring"]) + slot * SLOT_WORDS
        lim = seq - (sp_t0 + t) * BLOCK_N
        if t < sp_n:
            st2, pb = soft(st, qk(qop, kb), lim, True)
            st = pv(st2, pb, kb)
        return st

    # O's weights (wave w: tile wg + 256 (w // 4), K quarter w % 4) go into registers at step 1, after the q
    # loads (which so do not wait behind them), and land long before O
    o_i = wave // 4
    o_q = wave % 4
    o_tile = wg + o_i * GRID
    r_wo = _rsrc(wo, HID * O_K * 2)
    wo_off = (o_tile * TILE + r16) * (O_K // 2) + o_q * (O_K // 8) + grp * 4
    ovl = None
    # step k folds tile k from slot k % 4 and issues tile k + 3's DMAs (into slot (k - 1) % 4, which the step's
    # barrier frees) from cache rows staged in LDS two steps earlier: step k stages tile k + 5's. A static
    # prologue of PRO steps (the first tiles, O's weights), then a dynamic loop two steps a pass with fixed vmcnt
    # waits
    PRO = 6
    for k in range_constexpr(PRO):
        if fx.const_expr(k >= 1):
            vm_wait_for(("dma", k), ("rows", k + 3))
        else:
            vm_wait_for(("dma", k))
        if fx.const_expr(8 + 4 * k + 1 < AUX_SLOTS):
            aux_stamp(8 + 4 * k, 0)
            aux_stamp(8 + 4 * k + 1, 4)
        lds_barrier()
        if fx.const_expr(k == 0):
            aux_stamp(1, 0)
        if fx.const_expr(k + 5 >= ROWS_PRE):
            rows_stage(fx.Int32(k + 5), _i32((k + 5) % RSLOTS))
            vm_track(["lo", "hi"], ("rows", k + 5), 1)
        if fx.const_expr(k >= 1):
            dma_tile(
                _i32((k + 3) % NSLOTS), rows_read(_i32((k + 3) % RSLOTS), 8, 0), 8, 0
            )
            vm_track(["lo", "hi"], ("dma", k + 3), 2 * 16 // 8)
        if fx.const_expr(k == 1):
            stamp("stage_begin", S_O)
            ovl = [fx.Vector(bo.buffer_load(r_wo, wo_off + i * 16, vec_width=4, dtype=T.i32,
                                            cache_modifier=CM_STREAM)) for i in range(O_LOADS)]  # fmt: skip
            vm_track(["lo", "hi"], "o", O_LOADS)
        st0 = fold_step(_i32(k), _i32(k % NSLOTS), st0)
    kk = _i32(PRO)
    # two steps a pass (kk even). Step k: 1 row DMA (tile k + 5's rows), then 4 tile DMAs (tile k + 3's, from the rows
    # staged at step k - 2). Its wait covers this wave's tile DMAs of step k - 3 and row DMA of step k - 2: 9 ops
    # (step k - 2's tile DMAs and step k - 1's 5 ops) after the latter
    while kk < sp_n:
        for h in range_constexpr(2):
            k = kk + h
            vm_wait(1 + 2 * 16 // 8 + 2 * 16 // 8)
            aux_stamp(fx.min(8 + 4 * k, _i32(AUX_SLOTS - 2)), 0)
            aux_stamp(fx.min(8 + 4 * k + 1, _i32(AUX_SLOTS - 1)), 4)
            lds_barrier()
            rows_stage(k + 5, (k + 5) % RSLOTS)
            dma_tile((k + 3) % NSLOTS, rows_read((k + 3) % RSLOTS, 8, 0), 8, 0)
            st0 = fold_step(k, k % NSLOTS, st0)
        kk = kk + 2
    rocdl.s_waitcnt(0)  # the DMAs and loads past the last tile
    aux_stamp(2, 0)
    r_so = _rsrc(s1_out, MAX_BS * NQ * 8 * ASPLITS * HEAD * 4)
    r_sl = _rsrc(s1_lse, MAX_BS * NQ * 8 * ASPLITS * 4)
    lds_barrier()  # every wave past its last tile: the ring is free

    def row_sums(st):
        """A state's row sum over its row's 4 lane groups (each holds its keys' running sum), with its reference
        (in the max's place from here: the partial's lse and the key halves' merge take it)."""
        m_, r_, l_, acc_ = st
        for w in (16, 32):
            a_, b_ = _swap(l_, l_, w)
            l_ = a_ + b_
        return r_, l_, acc_

    st0 = row_sums(st0)

    # the key halves: waves 4-7 pass their state to waves 0-3, which merge and store it
    g0 = gi == _i32(0)
    xb = _i32(lay["xch"]) + rp * (34 * 64) + lane
    m_g, l_g, acc_g = st0
    if (gi == _i32(1)) | (wave >= _i32(4)):
        xo = xb
        for d in range_constexpr(8):
            for c in range_constexpr(4):
                lds_st(xo + (4 * d + c) * 64, _f32(acc_g[d][c]).bitcast(fx.Int32))
        lds_st(xo + 32 * 64, m_g.bitcast(fx.Int32))
        lds_st(xo + 33 * 64, _f32(l_g).bitcast(fx.Int32))
    lds_barrier()
    xi = xb
    m0, lacc0, acc0 = st0
    m1 = lds_rd(xi + 32 * 64, 1).bitcast(fx.Float32)
    l1 = lds_rd(xi + 33 * 64, 1).bitcast(fx.Float32)
    mm = fx.max(m0, m1)
    a0 = _f32(rocdl.exp2(T.f32, _to_raw((m0 - mm) * cq)))
    a1 = _f32(rocdl.exp2(T.f32, _to_raw((m1 - mm) * cq)))
    acc = [fx.Vector.from_elements(
        [fx.fma(_f32(acc0[d][c]), a0, lds_rd(xi + (4 * d + c) * 64, 1).bitcast(fx.Float32) * a1) for c in range(4)],
        fx.Float32) for d in range(8)]  # fmt: skip
    l_fin = fx.fma(_f32(lacc0), a0, l1 * a1)
    m_fin = mm
    # the normalized partial (fp32) and its base-2 lse; row r16: head 8 g + 2 rp + r16 // 8, draft row r16 % 8
    live = (r16 % 8 < L_EXT) & (sp_run.select(_i32(1), _i32(0)) != _i32(0)) & g0
    hq = g_me * GQ + 2 * rp + r16 // 8
    prow = ((req * NQ + hq) * 8 + r16 % 8) * ASPLITS + s_me  # this row's slot
    inv = _f32(1.0) / l_fin
    for d in range_constexpr(8):
        o4 = fx.Vector.from_elements(
            [_f32(acc[d][c]) * inv for c in range(4)], fx.Float32
        )
        bo.buffer_store(o4.bitcast(fx.Int32), r_so, prow * HEAD + 16 * d + 4 * grp, mask=live,
                        cache_modifier=CM_COHERENT)  # fmt: skip
    lse = fx.fma(m_fin, cq, _f32(rocdl.log(T.f32, _to_raw(l_fin)))) - _f32(P_BIAS)
    bo.buffer_store(
        lse.bitcast(fx.Int32),
        r_sl,
        prow,
        mask=live & (grp == _i32(0)),
        cache_modifier=CM_COHERENT,
    )
    aux_stamp(3, 0)
    stamp("stage_end", S_S1)

    # ================= stage 4: merge (request, head, row) =================
    r_att = _rsrc(att, 2 * MAX_BS * L_EXT * Q_SIZE * 2)
    dual = merge_dual(nb)
    hm = wave // 4 if dual else _i32(0)  # the task's wave half (with ``dual``)
    mwaves = WAVES // 2 if dual else WAVES  # waves a task
    per_pass = 2 * GRID if dual else GRID  # merge tasks a pass
    for mpass in range_constexpr(-(-nb * MROWS // per_pass)):
        # merge task wg (+ 256): (request, head, row); with ``dual`` waves 0-3 take task wg, waves 4-7 task wg + 256
        # (a pass later: + 512)
        task0 = wg + mpass * per_pass
        if task0 < _i32(nb * MROWS):
            task = task0 + hm * GRID
            mw = (task < _i32(nb * MROWS)) if dual else wave >= _i32(0)
            stamp("wait_begin", S_CMB, S_S1)
            mb = task // MROWS
            mh = (task % MROWS) // L_EXT
            ml = task % L_EXT
            mg = mh // GQ
            seq_m = seqs_all[0]
            for b in range_constexpr(1, nb):
                seq_m = (mb == _i32(b)).select(seqs_all[b], seq_m)
            active = fx.max(
                _i32(1), fx.min(_i32(AS), (seq_m + (BLOCK_N - 1)) // BLOCK_N)
            )
            t_ = mb * L_EXT + ml
            r_k = _rsrc(k_out, rows * KV_SIZE * 2)
            r_v = _rsrc(v_out, rows * KV_SIZE * 2)
            w0 = wave == hm * 4
            l32 = lane % 32
            # thread: split group sg = tid // 32 of the task's waves (MS splits), dims 4 dq
            sg = (tid - hm * 256) // 32
            dq = tid % 32
            base_o = (((mb * NQ + mh) * 8 + ml) * ASPLITS + sg * MS) * HEAD + 4 * dq
            base_l = ((mb * NQ + mh) * 8 + ml) * ASPLITS + sg * MS
            act = [mw & ((sg * MS + i) < active) for i in range(MS)]
            mgw = _i32(lay["mg"])

            def l_load():
                z = _opaque_zero()
                vals = []
                for i in range_constexpr(MS // 4):
                    v = fx.Vector(bo.buffer_load(r_sl, base_l + 4 * i + z, vec_width=4, dtype=T.i32,
                                                 mask=act[4 * i], cache_modifier=CM_DEVICE))  # fmt: skip
                    vals += [fx.Int32(v[e]) for e in range(4)]
                return fx.Vector.from_elements(vals, fx.Int32)

            def l_miss(v):
                miss = _i32(0)
                for i in range_constexpr(MS):
                    miss = miss | (act[i] & (fx.Int32(v[i]) == _i32(SENT))).select(
                        _i32(1), _i32(0)
                    )
                return miss != _i32(0)

            def o_load():
                z = _opaque_zero()
                vals = []
                for i in range_constexpr(MS):
                    v = fx.Vector(bo.buffer_load(r_so, base_o + i * HEAD + z, vec_width=4, dtype=T.i32, mask=act[i],
                                                 cache_modifier=CM_DEVICE))  # fmt: skip
                    vals += [fx.Int32(v[e]) for e in range(4)]
                return fx.Vector.from_elements(vals, fx.Int32)

            def o_miss(v):
                miss = _i32(0)
                for i in range_constexpr(MS):
                    for e in range_constexpr(4):
                        miss = miss | (
                            act[i] & (fx.Int32(v[4 * i + e]) == _i32(SENT))
                        ).select(_i32(1), _i32(0))
                return miss != _i32(0)

            def tree(xs):
                """Pairwise sum of a power-of-two list (unrolled)."""
                for _ in range_constexpr(len(xs).bit_length() - 1):
                    xs = [xs[i] + xs[i + 1] for i in range(0, len(xs), 2)]
                return xs[0]

            dr = [
                _i32(0)
            ] * 17  # wave 0: the q row (2 words), draft K (4 x 2) and V (7) words
            lv = fx.full(MS, 0, fx.Int32)
            ov = fx.full(4 * MS, 0, fx.Int32)
            if mw:
                if w0:
                    # the draft keys' rows (K/V heads, done long before)
                    w_kv = sy.line_addr(box, LINES, wg, L_HEAD)
                    sy.await_words([(w_kv + fx.Int64(mg) * 4, 1, 1), (w_kv + fx.Int64(NKV + mg) * 4, 1, 1)], tag,
                                   guard, W_M_H)  # fmt: skip
                    qv = fx.Vector(bo.buffer_load(r_q, (t_ * Q_SIZE + mh * HEAD + l32 * 4) // 2, vec_width=2,
                                                  dtype=T.i32, cache_modifier=CM_DEVICE))  # fmt: skip
                    dr2 = [fx.Int32(qv[0]), fx.Int32(qv[1])]
                    for m_ in range_constexpr(4):
                        kr = mb * L_EXT + fx.min(2 * m_ + lane // 32, _i32(L_EXT - 1))
                        kv2 = fx.Vector(bo.buffer_load(r_k, (kr * KV_SIZE + mg * HEAD + l32 * 4) // 2, vec_width=2,
                                                       dtype=T.i32, cache_modifier=CM_DEVICE))  # fmt: skip
                        dr2 += [fx.Int32(kv2[0]), fx.Int32(kv2[1])]
                    for jd in range_constexpr(L_EXT):
                        vd_at = ((mb * L_EXT + jd) * KV_SIZE + mg * HEAD) // 2 + lane
                        dr2.append(_i32(bo.buffer_load(r_v, vd_at, vec_width=1, dtype=T.i32,
                                                       cache_modifier=CM_DEVICE)))  # fmt: skip
                    dr = dr2
                # the splits' lses (small), then their rows; a row slot seen without its lse is re-polled
                lv = poll(l_load, l_miss, W_M_S1)
                ov = poll(o_load, o_miss, W_M_S1)
                # the slots back to the sentinel for the next launch
                sent4 = fx.full(4, SENT, fx.Int32)
                for i in range_constexpr(MS):
                    bo.buffer_store(
                        sent4,
                        r_so,
                        base_o + i * HEAD,
                        mask=act[i],
                        cache_modifier=CM_COHERENT,
                    )
                for i in range_constexpr(MS // 4):
                    bo.buffer_store(sent4, r_sl, base_l + 4 * i, mask=act[4 * i] & (dq == _i32(0)),
                                    cache_modifier=CM_COHERENT)  # fmt: skip
                lses = [
                    act[i].select(fx.Int32(lv[i]).bitcast(fx.Float32), ninf)
                    for i in range(MS)
                ]
                mx = lses[0]
                for i in range_constexpr(1, MS):
                    mx = fx.max(mx, lses[i])
                a_, b_ = _swap(mx, mx, 32)
                mx = fx.max(a_, b_)
                if lane == _i32(0):
                    lds_st(mgw + wave, mx.bitcast(fx.Int32))
            stamp("wait_end", S_CMB, S_S1)
            aux_stamp(4, 0)
            lds_barrier()
            w_lo = hm * 4  # the task's first wave
            m_all = lds_rd(mgw + w_lo, 1).bitcast(fx.Float32)
            for w_ in range_constexpr(1, mwaves):
                m_all = fx.max(m_all, lds_rd(mgw + w_lo + w_, 1).bitcast(fx.Float32))
            if mw:
                lses = [
                    act[i].select(fx.Int32(lv[i]).bitcast(fx.Float32), ninf)
                    for i in range(MS)
                ]
                wsp = [
                    _f32(rocdl.exp2(T.f32, _to_raw(lses[i] - m_all))) for i in range(MS)
                ]
                sums = [
                    tree(
                        [
                            wsp[i] * fx.Int32(ov[4 * i + e]).bitcast(fx.Float32)
                            for i in range(MS)
                        ]
                    )
                    for e in range(4)
                ]
                wsum = tree(wsp)
                # split groups 2 w and 2 w + 1 (lanes l and l + 32), then the task's waves in LDS
                for e in range_constexpr(4):
                    a_, b_ = _swap(sums[e], sums[e], 32)
                    sums[e] = a_ + b_
                a_, b_ = _swap(wsum, wsum, 32)
                wsum = a_ + b_
                if lane < _i32(32):
                    for e in range_constexpr(4):
                        lds_st(
                            mgw + 16 + wave * HEAD + 4 * dq + e,
                            sums[e].bitcast(fx.Int32),
                        )
                if lane == _i32(0):
                    lds_st(mgw + 8 + wave, wsum.bitcast(fx.Int32))
            lds_barrier()
            if w0 & mw:
                # the draft keys (fp32 dots of the bf16 rows, as the combine kernel); lane: dims 2 lane, + 1
                qv = fx.Vector.from_elements(dr[0:2], fx.Int32).bitcast(fx.BFloat16)
                qf = [fx.Float32(qv[e]) for e in range(4)]
                qkd = []
                for m_ in range_constexpr(4):
                    kd = fx.Vector.from_elements(
                        dr[2 + 2 * m_ : 4 + 2 * m_], fx.Int32
                    ).bitcast(fx.BFloat16)
                    kf = [fx.Float32(kd[e]) for e in range(4)]
                    sd = fx.fma(qf[0], kf[0], qf[2] * kf[2]) + fx.fma(
                        qf[1], kf[1], qf[3] * kf[3]
                    )
                    for off in (16, 8, 4, 2, 1):
                        sd = sd + _f32(sd.shuffle_xor(_i32(off), _i32(64)))
                    sd = sd * cq
                    for hf2 in range_constexpr(2):
                        if fx.const_expr(2 * m_ + hf2 < L_EXT):
                            v = fx.Int32(
                                rocdl.readlane(
                                    T.i32, _to_raw(sd.bitcast(fx.Int32)), 32 * hf2
                                )
                            ).bitcast(fx.Float32)
                            qkd.append((_i32(2 * m_ + hf2) <= ml).select(v, ninf))
                md = qkd[0]
                for jd in range_constexpr(1, L_EXT):
                    md = fx.max(md, qkd[jd])
                pd = [_f32(rocdl.exp2(T.f32, _to_raw(v - md))) for v in qkd]

                def tree7(xs):
                    return ((xs[0] + xs[1]) + (xs[4] + xs[5])) + (
                        (xs[2] + xs[3]) + xs[6]
                    )

                den = tree7(pd)
                lse_d = md + _f32(rocdl.log(T.f32, _to_raw(den)))
                wtot = tree(
                    [
                        lds_rd(mgw + 8 + w_lo + w_, 1).bitcast(fx.Float32)
                        for w_ in range(mwaves)
                    ]
                )
                lse_p = m_all + _f32(rocdl.log(T.f32, _to_raw(wtot)))
                mm = fx.max(lse_p, lse_d)
                wp = _f32(rocdl.exp2(T.f32, _to_raw(lse_p - mm)))
                wdr = _f32(rocdl.exp2(T.f32, _to_raw(lse_d - mm)))
                vds = [
                    fx.Vector.from_elements([dr[10 + jd]], fx.Int32).bitcast(
                        fx.BFloat16
                    )
                    for jd in range(L_EXT)
                ]
                o2 = []
                for e in range_constexpr(2):
                    d = 2 * lane + e
                    o_p = tree([lds_rd(mgw + 16 + (w_lo + w_) * HEAD + d, 1).bitcast(fx.Float32)
                                for w_ in range(mwaves)]) / wtot  # fmt: skip
                    o_d = (
                        tree7([pd[jd] * fx.Float32(vds[jd][e]) for jd in range(L_EXT)])
                        / den
                    )
                    o2.append(
                        _merge(o_p, wp, o_d, wdr, d)
                    )  # contracted per column as the verify combine
                packed = (
                    fx.Vector.from_elements(o2, fx.Float32)
                    .to(fx.BFloat16)
                    .bitcast(fx.Int32)[0]
                )
                a_at = ((par * MAX_BS * L_EXT + t_) * Q_SIZE + mh * HEAD) // 2 + lane
                bo.buffer_store(packed, r_att, a_at, cache_modifier=CM_COHERENT)
                # the other copy: the sentinel, for the next launch's O (with one request, request 1's row too, so
                # the next launch finds every row empty whatever its request count)
                other = a_at + (1 - 2 * par) * (MAX_BS * L_EXT * Q_SIZE // 2)
                for b2 in range_constexpr(MAX_BS - nb + 1):
                    bo.buffer_store(
                        _i32(SENT),
                        r_att,
                        other + b2 * (L_EXT * Q_SIZE // 2),
                        cache_modifier=CM_COHERENT,
                    )
            aux_stamp(5, 0)
            stamp("stage_end", S_CMB)
        lds_barrier()

    # ================= stage 5: O =================
    # wave (tile o_i = w // 4, K quarter o_q = w % 4): weights in registers, the attention rows straight from
    # memory as the B operand. Waves 0-3 first poll one word of each (row, head) slot, then every wave loads its
    # pieces (again while any is still the sentinel).
    nseg = nb * L_EXT * NQ
    npoll = -(-nseg // THREADS)  # slots a thread polls
    a_base = (par * MAX_BS * L_EXT * Q_SIZE) // 2
    stamp("wait_begin", S_O, S_CMB)

    def s_load():
        z = _opaque_zero()
        return fx.Vector.from_elements([_i32(bo.buffer_load(
            r_att, a_base + ((tid + u * THREADS) // NQ) * (Q_SIZE // 2) + ((tid + u * THREADS) % NQ) * (HEAD // 2) + z,
            vec_width=1, dtype=T.i32, mask=tid + u * THREADS < nseg, cache_modifier=CM_DEVICE)) for u in range(npoll)],
            fx.Int32)  # fmt: skip

    def s_miss(v):
        miss = (tid < nseg) & (fx.Int32(v[0]) == _i32(SENT))
        for u in range_constexpr(1, npoll):
            miss = miss | ((tid + u * THREADS < nseg) & (fx.Int32(v[u]) == _i32(SENT)))
        return miss

    if wave < _i32(-(-min(nseg, THREADS) // 64)):
        poll(s_load, s_miss, W_O)
    lds_barrier()

    for rt in range_constexpr(nrt):
        # row tile rt: rows 16 rt .. + 15 as the MFMA's B operand
        ok_r = rt * TILE + r16 < rows

        def b_load():
            z = _opaque_zero()
            vals = []
            for i in range_constexpr(O_LOADS):
                at = (
                    a_base
                    + (rt * TILE + r16) * (Q_SIZE // 2)
                    + o_q * (O_K // 8)
                    + i * 16
                    + grp * 4
                    + z
                )
                v = fx.Vector(bo.buffer_load(r_att, at, vec_width=4, dtype=T.i32, mask=ok_r,
                                             cache_modifier=CM_DEVICE))  # fmt: skip
                vals += [fx.Int32(v[e]) for e in range(4)]
            return fx.Vector.from_elements(vals, fx.Int32)

        def b_miss(v):
            miss = _i32(0)
            for e in range_constexpr(4 * O_LOADS):
                miss = miss | (ok_r & (fx.Int32(v[e]) == _i32(SENT))).select(
                    _i32(1), _i32(0)
                )
            return miss != _i32(0)

        bv = poll(b_load, b_miss, W_O)
        if fx.const_expr(rt == 0):
            stamp("wait_end", S_O, S_CMB)
            aux_stamp(6, 0)
        acc_o = fx.full(4, 0.0, fx.Float32)
        for i in range_constexpr(O_LOADS):
            wa = ovl[i]
            bi = fx.Vector.from_elements(
                [fx.Int32(bv[4 * i + e]) for e in range(4)], fx.Int32
            )
            acc_o = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(
                T.f32x4, [_to_raw(wa.bitcast(fx.BFloat16)), _to_raw(bi.bitcast(fx.BFloat16)), _to_raw(acc_o),
                          0, 0, 0]))  # fmt: skip
        slot = _i32(lay["o_sum"]) + wave * 256
        lds_st_v = buf + slot + lane * 4
        fx.ptr_store(acc_o.bitcast(fx.Int32), lds_st_v)
        lds_barrier()
        if o_q == _i32(0):
            qs = [
                lds_rd(slot + u * 256 + lane * 4, 4).bitcast(fx.Float32)
                for u in range(4)
            ]
            tot = [
                (_f32(qs[0][c]) + _f32(qs[1][c])) + (_f32(qs[2][c]) + _f32(qs[3][c]))
                for c in range(4)
            ]
            packed = (
                fx.Vector.from_elements(tot, fx.Float32)
                .to(fx.BFloat16)
                .bitcast(fx.Int32)
            )
            if fx.const_expr(o_store is None):
                o_at = ((rt * TILE + r16) * HID + o_tile * TILE + grp * 4) // 2
                if fx.const_expr(cfg.coherent_o):
                    bo.buffer_store(packed, _rsrc(o_out, rows * HID * 2), o_at, mask=ok_r,
                                    cache_modifier=CM_COHERENT)  # fmt: skip
                else:
                    bo.buffer_store(
                        packed, _rsrc(o_out, rows * HID * 2), o_at, mask=ok_r
                    )
            if fx.const_expr(
                o_store is not None
            ):  # (a device if in a const_expr's else is not rewritten)
                if ok_r:
                    o_store(
                        rt * TILE + r16,
                        o_tile * TILE + grp * 4,
                        fx.Int32(packed[0]),
                        fx.Int32(packed[1]),
                    )
        lds_barrier()  # the quarter sums' words are reused by the next row tile
    aux_stamp(7, 0)
    stamp("stage_end", S_O)
    drain()
    if fx.const_expr(on_o is None):
        bo.buffer_store(tag, _rsrc(xw, GRID * sy.BOX_LINE), wg * (sy.BOX_LINE // 4), mask=tid == _i32(0),
                        cache_modifier=sy.CM_DEV)  # fmt: skip
    else:
        on_o()
    if fx.const_expr(prof != "none" and stamp_cb is None):
        pf.finish()


@functools.cache
def _build(cfg: GlobalConfig):
    """The standalone launch of the stage (one workgroup a CU, the grid the device's CUs)."""
    lds_words = global_attn_lds_words(cfg)
    assert lds_words * 4 * 2 > LDS_BYTES_PER_CU and lds_words * 4 <= LDS_BYTES_PER_CU
    cus = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count
    assert cus == GRID, (
        f"the grid is one workgroup a CU: {GRID} CUs expected, the device has {cus}"
    )
    check_plan(cfg.nb)
    name = f"ergo_lowb_global_seg_l{int(cfg.loc64)}_b{cfg.nb}_p{cfg.pre}_{cfg.prof}" + (
        "_co" if cfg.coherent_o else ""
    )

    @fx.struct
    class Lds:
        buf: fx.Array[fx.Int32, lds_words, 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        x: fx.Int64, wqkv: fx.Int64, part: fx.Int64, guard: fx.Int64, box: fx.Int64, q_out: fx.Int64,
        k_out: fx.Int64, v_out: fx.Int64, k_cache: fx.Int64, v_cache: fx.Int64, qn_w: fx.Int64, kn_w: fx.Int64,
        cache_loc: fx.Int64, kv_indices: fx.Int64, s1_out: fx.Int64, s1_lse: fx.Int64, att: fx.Int64, wo: fx.Int64,
        o_out: fx.Int64, prof_buf: fx.Int64, aux: fx.Int64, kv_indptr: fx.Int64, xw: fx.Int64,
        rows: fx.Int32, layer: fx.Int32, lps: fx.Int32, apar_in: fx.Int32, sm_scale: fx.Float32, eps: fx.Float32,
    ):  # fmt: skip
        alloc = fx.SharedAllocator()
        smem = alloc.allocate(Lds).peek()
        wg = _i32(fx.block_idx.x)
        tid = _i32(fx.thread_idx.x)
        # the sequence's tag (the x words): the host adds 1 to the step word once a step (after its last launch).
        # With a shared state (apar_in -2) the box tag and the attention copy come from the state's own launch count
        # instead (its word after the box lines; workgroup 0 advances it at its end, after every workgroup read it:
        # its O waits, through the merges, splits and heads, on every workgroup's QKV partials), so they alternate
        # whatever the sequence's global layers a step and whether its step advances
        cnt_at = box + fx.Int64(GRID * LINES * sy.BOX_LINE)
        step, cnt = [_uniform(w) for w in sy.sloads([(guard, 1), (cnt_at, 1)])]
        seq_tag = step * lps + layer + 1
        own = apar_in == _i32(-2)
        tag = own.select(cnt + 1, seq_tag)
        apar = own.select(
            cnt & _i32(1), (apar_in < _i32(0)).select(seq_tag & _i32(1), apar_in)
        )
        io = GlobalAttnIo(x, wqkv, part, box, q_out, k_out, v_out, k_cache, v_cache, qn_w, kn_w, cache_loc,
                          kv_indices, s1_out, s1_lse, att, wo, o_out, prof_buf, aux, kv_indptr, xw, rows, sm_scale,
                          eps, (layer == _i32(0)).select(_i32(1), _i32(0)))  # fmt: skip

        def x_wait():
            if tid < _i32(64):
                sy.await_words([(xw + fx.Int64(wg * sy.BOX_LINE), 1, 1)], seq_tag - 1, guard, W_X,
                               (layer == _i32(0)).select(_i32(sy.G_ENTRY), _i32(sy.G_DEADLINE)))  # fmt: skip

        def on_o():
            bo.buffer_store(seq_tag, _rsrc(xw, GRID * sy.BOX_LINE), wg * (sy.BOX_LINE // 4), mask=tid == _i32(0),
                            cache_modifier=sy.CM_DEV)  # fmt: skip
            bo.buffer_store(cnt + 1, _rsrc(cnt_at, 4), _i32(0), mask=own & (wg == _i32(0)) & (tid == _i32(0)),
                            cache_modifier=sy.CM_DEV)  # fmt: skip

        global_attn_stage(
            cfg,
            io,
            tag,
            apar,
            guard,
            wg,
            tid,
            smem.buf.ptr,
            alloc=alloc,
            x_wait=x_wait,
            on_o=on_o,
        )

    @flyc.jit
    def launch(
        x: fx.Int64, wqkv: fx.Int64, part: fx.Int64, guard: fx.Int64, box: fx.Int64, q_out: fx.Int64,
        k_out: fx.Int64, v_out: fx.Int64, k_cache: fx.Int64, v_cache: fx.Int64, qn_w: fx.Int64, kn_w: fx.Int64,
        cache_loc: fx.Int64, kv_indices: fx.Int64, s1_out: fx.Int64, s1_lse: fx.Int64, att: fx.Int64, wo: fx.Int64,
        o_out: fx.Int64, prof_buf: fx.Int64, aux: fx.Int64, kv_indptr: fx.Int64, xw: fx.Int64,
        rows: fx.Int32, layer: fx.Int32, lps: fx.Int32, apar_in: fx.Int32, sm_scale: fx.Float32, eps: fx.Float32,
        stream: fx.Stream,
    ):  # fmt: skip
        kernel(
            x, wqkv, part, guard, box, q_out, k_out, v_out, k_cache, v_cache, qn_w, kn_w, cache_loc, kv_indices,
            s1_out, s1_lse, att, wo, o_out, prof_buf, aux, kv_indptr, xw, rows, layer, lps, apar_in, sm_scale, eps,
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


class GlobalState:
    """One launch sequence's uncached scratch: guard words, x words, QKV partials, box lines, the split partials (out,
    lse) and two copies of the attention rows. The partial and attention slots start as the sentinel; a launch's
    merges put it back into the partial slots they read and into the attention copy the next launch writes, so
    consecutive launches on the state alternate copies: by tag parity on a state of its own (consecutive tags); a
    shared one counts its launches on the device (a word after the box lines) and takes its box tags and copies
    from that count, so any number of its layers a step works (a window of a deeper model, whose step never
    advances, included).
    ``launches_per_step`` as ``SegState``; ``shared``: an ``ergo_lowb_swa_segment.SegState`` whose step, deadlines
    and x words this state uses, for a sequence of launches of both segments."""

    def __init__(
        self,
        device,
        launches_per_step=1,
        deadline_s=2.0,
        entry_deadline_s=20.0,
        shared=None,
    ):
        self.lps = launches_per_step if shared is None else shared.lps
        self.shared = shared
        sizes = dict(
            guard=sy.GUARD_WORDS * 4, xw=GRID * sy.BOX_LINE, part=SPLITS * RT * N_QKV * 4,
            box=(GRID * LINES + 1) * sy.BOX_LINE, s1_out=MAX_BS * NQ * 8 * ASPLITS * HEAD * 4,
            s1_lse=MAX_BS * NQ * 8 * ASPLITS * 4, att=2 * MAX_BS * L_EXT * Q_SIZE * 2,
            lbox=GRID * LLINES * sy.BOX_LINE, x_next=MAX_BS * L_EXT * HID * 2 * X_COPIES,
        )  # fmt: skip
        total = sum(-(-v // 256) * 256 for v in sizes.values())
        base = sy.alloc_uncached(total)
        self.addr = {}
        off = 0
        for k, v in sizes.items():
            self.addr[k] = base + off
            off += -(-v // 256) * 256
        for k in ("s1_out", "s1_lse", "att"):
            _view(self.addr[k], sizes[k], torch.int32, device).fill_(SENT)
        torch.cuda.synchronize(device)
        if shared is None:
            self.guard_t = _view(
                self.addr["guard"], sizes["guard"], torch.int32, device
            )
            self.guard_t[sy.G_DEADLINE] = sy.deadline_units(deadline_s)
            self.guard_t[sy.G_ENTRY] = sy.deadline_units(entry_deadline_s)
        else:
            self.addr["guard"], self.addr["xw"], self.guard_t = (
                shared.guard,
                shared.xw,
                shared.guard_t,
            )
        self.att_t = _view(self.addr["att"], sizes["att"], torch.bfloat16, device).view(
            2, MAX_BS * L_EXT, Q_SIZE
        )
        self.x_next_t = _view(
            self.addr["x_next"], sizes["x_next"] // X_COPIES, torch.bfloat16, device
        ).view(MAX_BS * L_EXT, HID)
        self.host_step = 0
        self.front_bufs = {}  # the layer launch's front scratch (the wide layout's arrival counter)
        self.launches = 0  # shared: launches on this state (the device's count while launches are not graph replays)

    def apar_mode(self):
        """The kernel's ``apar_in``: -1 (the sequence's tag) on a state of its own, -2 (the state's launch count)
        on a shared one, whose launches are this state's global layers among another state's sequence."""
        return -1 if self.shared is None else -2

    def error_site(self):
        return int(self.guard_t[sy.G_ERROR].item())


_DEFAULT = {}


def default_state(device):
    key = str(device)
    if key not in _DEFAULT:
        _DEFAULT[key] = GlobalState(device)
    return _DEFAULT[key]


def ergo_lowb_global_segment(
    x, wqkv, wo, q_weight, k_weight, eps, *, k_cache, v_cache, cache_loc, kv_indptr, kv_indices, sm_scale,
    prof="none", prof_buf=None, aux=None, state=None, layer=0, pre=2,
):  # fmt: skip
    """q, k, v (bf16), the attention output [T, 2048] and the O projection [T, 8192] of 1 to 4 requests of 7 rows
    (T = 7 bs) over full prefixes: request b's keys are ``kv_indices[kv_indptr[b]:kv_indptr[b + 1]]`` (int32 indptr,
    int64 cache rows below 2^31; read on the device, so a captured graph serves any lengths); K/V stored as E4M3 at
    ``cache_loc``. The attention output is a view of this launch's copy of the state's scratch (outside graph
    replays with a state of its own), valid until the launch after next."""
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
    assert (
        k_cache.shape[0] < 2**31
        and kv_indices.dtype == torch.int64
        and kv_indptr.dtype == torch.int32
    )
    dev = x.device
    st = default_state(dev) if state is None else state
    assert 0 <= layer < st.lps
    q = torch.empty((rows, Q_SIZE), dtype=torch.bfloat16, device=dev)
    k = torch.empty((rows, KV_SIZE), dtype=torch.bfloat16, device=dev)
    v = torch.empty((rows, KV_SIZE), dtype=torch.bfloat16, device=dev)
    o = torch.empty((rows, HID), dtype=torch.bfloat16, device=dev)
    launch = _build(GlobalConfig(bs, cache_loc.dtype == torch.int64, prof, pre))
    a = st.addr
    _run_compiled(
        launch, x.data_ptr(), wqkv.data_ptr(), a["part"], a["guard"], a["box"], q.data_ptr(), k.data_ptr(),
        v.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), q_weight.data_ptr(), k_weight.data_ptr(),
        cache_loc.data_ptr(), kv_indices.data_ptr(), a["s1_out"], a["s1_lse"], a["att"], wo.data_ptr(), o.data_ptr(),
        0 if prof_buf is None else prof_buf.data_ptr(), 0 if aux is None else aux.data_ptr(), kv_indptr.data_ptr(),
        a["xw"], rows, layer, st.lps, st.apar_mode(), float(sm_scale), float(eps),
        fx.Stream(torch.cuda.current_stream(dev).cuda_stream),
    )  # fmt: skip
    # this launch's copy of the attention rows while launches are not graph replays
    par = (
        st.launches if st.shared is not None else st.host_step * st.lps + layer + 1
    ) & 1
    st.launches += 1
    if layer == st.lps - 1:
        st.guard_t[sy.G_STEP : sy.G_STEP + 1].add_(
            1
        )  # the step's last launch: a captured add in a graph
        st.host_step += 1
    return q, k, v, st.att_t[par, :rows], o


def global_attention(c, wg, tid, lds):
    """``ergo_lowb_layer``'s global attention stages (qkv, head, split, combine, o) in one call, with a
    ``LaunchCtx``: reads ``c.v`` (its ``LV``: tag, guard, attn_par), ``c.attn`` (this layer's ``GlobalAttnIo``; its x
    is the out-norm's rows), ``c.gcfg`` (a ``GlobalConfig``) and ``c.x_limit`` (the input wait's deadline word).
    x: after the out-norm's rows (``x_wait``), read at device scope; O: into the attention all-reduce
    (``attn_publish``, then ``attn_reduce``: the AR stages, or the one-GPU stub)."""
    from sgl_amd_mono.ergo.gfx950 import layer as LY

    def x_wait():
        LY.x_wait(c, limit=c.x_limit)

    global_attn_stage(
        c.gcfg, c.attn, c.v.tag, c.v.attn_par, c.v.guard, wg, tid, lds, x_wait=x_wait,
        o_store=lambda row, col, w0, w1: LY.attn_publish(c, row, col, w0, w1),
        on_o=lambda: LY.attn_reduce(c, wg, tid, lds), stamp_cb=c.stamp,
    )  # fmt: skip


# ================= the global layer launch (ergo_lowb_layer's span with the global attention) =================
# the layer stages' box (the shared stages' lines; the attention stage keeps its own): MoE words (a word a
# workgroup), the out-norm's rows (up to 56: 4 lines), O words (a word a workgroup), the block norm's rows (4 lines)
LL_M, LL_XR, LL_O, LL_N = 0, 16, 20, 36
LLINES = 40
W_M, W_XR, W_N_O, W_F_N = 7, 8, 9, 10
S_E, S_RS, S_T, S_N, S_F, S_F0, S_F1, S_ROUTE, S_SEL = 6, 7, 8, 9, 10, 11, 12, 13, 14


def layer_norm_ctas(nb):
    """The workgroup of each row's out-norm and block norm: the last ones (no merge row there at 7 rows)."""
    return [GRID - 1 - i for i in range(nb * L_EXT)]


@functools.cache
def _build_layer(gcfg: GlobalConfig, fkey, ar: bool, moe=None):
    """The global layer launch: layer L-1's routes (``moe`` "logits": every workgroup, from that layer's router
    logits, into the experts stage's LDS; "routes": the table the launch is given), its MoE stages (``moe_stream``:
    experts with the shared down, route sum) and MoE all-reduce, the
    out-norm, this module's global attention, the attention all-reduce, the block norm and the launch's own front (one router
    expert and 8 shared-up columns a workgroup: router logits out, routed in the next launch). ``ar``: the
    all-reduces on the in-launch AR stages (``ar_stages``, TP4), else stubbed (one GPU). In the wide layout (3-4 requests) the routed
    experts run between the launches, on the graph path's expert kernel (``ergo_decode_experts``): with ``moe`` the launch starts with layer L-1's route
    sum and shared down (``layer.wide_tail``), without it at the out-norm (its summed rows given); its
    front's row owners route every row and the last one sorts them for that kernel."""
    from sglang.kernels.mono.common.plan import kernel_sources

    from sgl_amd_mono.ergo.gfx950 import layer as LY
    from sgl_amd_mono.ergo.gfx950 import moe_stream as em
    from sgl_amd_mono.ergo.gfx950 import swa_segment as SW

    fr = SW.fr
    nb = gcfg.nb
    rows_max = nb * L_EXT
    ly_src = kernel_sources("sgl_amd_mono.ergo.gfx950.layer")
    ar_src = kernel_sources("sgl_amd_mono.ergo.gfx950.ar_stages") if ar else ""
    if ar:
        from sgl_amd_mono.ergo.gfx950 import ar_stages as ars
    fcfg = SW._front_cfg(fkey, nb)
    assert SW._lowb_front(fkey) and fcfg.num_experts == GRID, (
        "lowb's front: one unit a workgroup"
    )
    assert moe or not ar, (
        "the AR stages take both all-reduces: the launch runs the MoE tail"
    )
    # the front's unit (every K part's partials of a row tile, then each split's sum, and wide the pair's sum) and,
    # wide, its routing
    lds_words = max(global_attn_lds_words(gcfg), em.lds_words(rows_max) if moe and nb <= 2 else 0,
                    fr.front_lds_words(fcfg), fr.front_lds_words(fcfg._replace(splits=1)),
                    fcfg.splits * fcfg.k_parts * 64 * 4 + (fcfg.splits + 1) * 64 * 4)  # fmt: skip
    assert lds_words * 4 * 2 > LDS_BYTES_PER_CU and lds_words * 4 <= LDS_BYTES_PER_CU
    cus = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count
    assert cus == GRID, (
        f"the grid is one workgroup a CU: {GRID} CUs expected, the device has {cus}"
    )
    check_plan(nb)
    norm = tuple(layer_norm_ctas(nb))
    assert moe in (None, "logits", "routes", "wide")
    name = (
        f"ergo_lowb_global_layer_l{int(gcfg.loc64)}_b{nb}_p{gcfg.pre}{'_ar' if ar else ''}"
        f"{ {None: '_t', 'logits': '', 'routes': '_mr', 'wide': '_mw'}[moe] }_{gcfg.prof}"
    )

    @fx.struct
    class Lds:
        buf: fx.Array[fx.Int32, lds_words, 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        x: fx.Int64, wqkv: fx.Int64, part: fx.Int64, guard: fx.Int64, box: fx.Int64, q_out: fx.Int64,
        k_out: fx.Int64, v_out: fx.Int64, k_cache: fx.Int64, v_cache: fx.Int64, qn_w: fx.Int64, kn_w: fx.Int64,
        cache_loc: fx.Int64, kv_indices: fx.Int64, s1_out: fx.Int64, s1_lse: fx.Int64, att: fx.Int64, wo: fx.Int64,
        o_out: fx.Int64, prof_buf: fx.Int64, aux: fx.Int64, kv_indptr: fx.Int64, xw: fx.Int64, lbox: fx.Int64,
        residual: fx.Int64, bn_w: fx.Int64, bc_w: fx.Int64, rc_w: fx.Int64, nn_w: fx.Int64, res_out: fx.Int64,
        x_next: fx.Int64, gate: fx.Int64, gbias: fx.Int64, f_part: fx.Int64, f_counter: fx.Int64, ids_out: fx.Int64,
        w_out: fx.Int64, sids: fx.Int64, eids: fx.Int64, npost: fx.Int64, sh_w: fx.Int64, sh_part: fx.Int64,
        sh_counter: fx.Int64, sh_out: fx.Int64, t_sh: fx.Int64, t_rt: fx.Int64, t_res: fx.Int64, t_sn: fx.Int64,
        t_bn: fx.Int64, t_bc: fx.Int64, t_rc: fx.Int64, t_nn: fx.Int64, m_x: fx.Int64, m_w1: fx.Int64,
        m_w1s: fx.Int64, m_w2: fx.Int64, m_w2s: fx.Int64, m_ns: fx.Int64, m_shw: fx.Int64, m_shin: fx.Int64,
        m_ids: fx.Int64, m_wts: fx.Int64, m_sids: fx.Int64, m_eids: fx.Int64, m_npost: fx.Int64, m_scratch: fx.Int64,
        m_lg: fx.Int64, m_gb: fx.Int64, m_eps: fx.Float32, ar_peers: fx.Int64, ar_epoch: fx.Int64, ar_slot: fx.Int32,
        ar_rank: fx.Int32,
        cap: fx.Int32, neps: fx.Float32, rows: fx.Int32, layer: fx.Int32, lps: fx.Int32, sm_scale: fx.Float32,
        eps: fx.Float32,
    ):  # fmt: skip
        _ = (
            ly_src,
            ar_src,
            (em.SOURCES if moe and nb <= 2 else ""),
        )  # the shared stages' sources key this build
        tid = _i32(fx.thread_idx.x)
        wg = _i32(fx.block_idx.x)
        lane = tid % 64
        wave = _uniform(tid // 64)
        alloc = fx.SharedAllocator()
        smem = alloc.allocate(Lds).peek()
        buf = smem.buf.ptr
        pf = None
        if fx.const_expr(gcfg.prof != "none"):
            pf = _mkprof().Profiler(
                prof_buf, enabled=(gcfg.prof == "on"), allocator=alloc
            )

        def stamp(kind, stage, dep=63):
            if fx.const_expr(gcfg.prof != "none"):
                getattr(pf, kind)(stage, dep) if kind.startswith("wait") else getattr(
                    pf, kind
                )(stage)

        arc = None
        if fx.const_expr(ar):
            arc = ars.ArStageCtx(ar_peers, ar_epoch, ar_slot, ar_rank, nb * L_EXT)
        # the launch's tag: the host adds 1 to the step word once a step (after its last launch)
        tag = _uniform(sy.sloads([(guard, 1)])[0]) * lps + layer + 1

        def publish(word, heads_only=0, first=0):
            """Every wave's stores drained, a barrier, then wave 0 stores ``tag`` into word ``word`` of every
            workgroup's layer box (``heads_only`` > 0: of the first ``heads_only`` norm workgroups' only; ``first``
            > 0: of workgroups 0 .. first - 1 only)."""
            rocdl.s_waitcnt(0)
            gpu.barrier()
            if wave == _i32(0):
                if fx.const_expr(first > 0):
                    assert first <= 64
                    bo.buffer_store(tag, _rsrc(lbox, GRID * LLINES * sy.BOX_LINE),
                                    (lane * LLINES + word // sy.BOX_WORDS) * (sy.BOX_LINE // 4) + word % sy.BOX_WORDS,
                                    mask=lane < _i32(first), cache_modifier=sy.CM_DEV)  # fmt: skip
                elif fx.const_expr(heads_only):
                    c = _i32(GRID - 1) - lane
                    bo.buffer_store(tag, _rsrc(lbox, GRID * LLINES * sy.BOX_LINE),
                                    (c * LLINES + word // sy.BOX_WORDS) * (sy.BOX_LINE // 4) + word % sy.BOX_WORDS,
                                    mask=lane < _i32(heads_only), cache_modifier=sy.CM_DEV)  # fmt: skip
                else:
                    sy.signal(lbox, LLINES, GRID, word, tag, lane)

        def await_lines(words, site, limit=None):
            sy.await_box(
                lbox,
                LLINES,
                wg,
                words,
                tag,
                guard,
                site,
                sy.G_DEADLINE if limit is None else limit,
            )

        lv = LY.LV(
            nb=nb, ar=ar, moe=bool(moe), norm_ctas=norm, o_set=tuple(range(GRID)), lines=LLINES, junk=0,
            ids=LY.Ids(L_O=LL_O, L_N=LL_N, L_XR=LL_XR, L_M=LL_M, W_N_O=W_N_O, W_M=W_M, W_XR=W_XR, W_F_N=W_F_N, S_O=S_O,
                       S_N=S_N, S_T=S_T, S_RS=S_RS, S_F0=S_F0, S_F1=S_F1),
            rows=rows, tag=tag, guard=guard, box=lbox, wg=wg, tid=tid, lane=lane, wave=wave, eps=neps, layer=layer,
            attn_par=(layer // _i32(4)) % _i32(2), t_sh=t_sh, t_rt=t_rt, t_res=t_res, t_sn=t_sn, t_bn=t_bn, t_bc=t_bc,
            t_rc=t_rc, t_nn=t_nn, x=x, residual=residual, o_out=o_out, res_out=res_out, x_next=x_next, bn_w=bn_w,
            bc_w=bc_w, rc_w=rc_w, nn_w=nn_w, x_copies=SW.X_COPIES, x_stride=SW.X_STRIDE,
        )  # fmt: skip
        io = GlobalAttnIo(x, wqkv, part, box, q_out, k_out, v_out, k_cache, v_cache, qn_w, kn_w, cache_loc,
                          kv_indices, s1_out, s1_lse, att, wo, o_out, prof_buf, aux, kv_indptr, xw, rows, sm_scale,
                          eps, (layer == _i32(0)).select(_i32(1), _i32(0)))  # fmt: skip
        lc = LY.LaunchCtx(
            v=lv, ar_ctx=arc, lds=buf, fcfg=fcfg, stamp=stamp, publish=publish, await_lines=await_lines, attn=io,
            gcfg=gcfg, x_limit=(layer == _i32(0)).select(_i32(sy.G_ENTRY), _i32(sy.G_DEADLINE)),
            front=_FrontBufs(gate, gbias, f_part, f_counter, ids_out, w_out, sids, eids, npost, sh_w, sh_part,
                             sh_counter, sh_out, cap, ar_rank * _i32(em.NUM_LOCAL) if ar else _i32(0)),
        )  # fmt: skip

        # ===== layer L-1's MoE tail: its routes, the MoE stages, the MoE all-reduce, the out-norm (wide: the out-norm
        # on the given sums)
        if fx.const_expr(moe == "wide"):
            # the wide layout: layer L-1's route sum and shared down (its routed experts ran after the last launch)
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
                S_E,
            )
            gpu.barrier()
        elif fx.const_expr(moe):
            mio = em.MoeTailIo(m_x, m_w1, m_w1s, m_w2, m_w2s, m_ns, m_shw, m_shin, m_ids, m_wts, m_sids, m_eids,
                               m_npost, m_scratch, m_eps)  # fmt: skip
            mcfg = em.MoeStreamConfig(
                rows_max, em.LAYER_SH_LD, True, routes_lds=moe == "logits"
            )

            def pub(dst):
                r_dst = _rsrc(dst, rows * HID * 4)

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
                pub_sh, pub_rt = pub(t_sh), pub(t_rt)
            stamp("stage_begin", S_E)
            if fx.const_expr(moe == "logits"):
                # the layer before's routes, from its router logits, by this workgroup into the stage's LDS
                rc = LY.RouteCfg(rows_max, float(fkey[0]), em.NUM_LOCAL)
                first = ar_rank * _i32(em.NUM_LOCAL) if ar else _i32(0)
                loaded = LY.routes_issue(
                    rc, tid, m_lg, m_gb
                )  # before the stage's x loads
                rocdl.sched_barrier(0)

                def routes():
                    stamp("stage_begin", S_ROUTE)
                    LY.routes_lds(rc, tid, wg, buf, loaded, first, (m_ids, m_wts, m_sids, m_eids, m_npost), stamp,
                                  S_SEL)  # fmt: skip
                    stamp("stage_end", S_ROUTE)
            else:
                routes = em._no_wait  # the given table: the stages read it

            em.experts_stage(
                mcfg, mio, tag, guard, tid, wg, buf, routes, pub_sh, em._no_stamp
            )
            stamp("stage_end", S_E)
            gpu.barrier()
            stamp("stage_begin", S_RS)
            em.route_sum_stage(
                mcfg, mio, tag, guard, tid, wg, buf, pub_rt, em._no_stamp
            )
            LY.moe_reduce(lc, wg, tid, buf)
            stamp("stage_end", S_RS)
            gpu.barrier()
        LY.out_norm(lc, wg, tid, buf)
        gpu.barrier()

        # ===== layer L's global attention (x after the out-norm's rows; O into the attention all-reduce)
        global_attention(lc, wg, tid, buf)
        gpu.barrier()

        # ===== the block norm (norm workgroups), then this workgroup's front unit: its weights issued after O's
        # all-reduce and the norm (whose releases would drain them), in flight during the norms' wait (wide: the
        # last unit then routes and sorts every row)
        LY.block_norm(lc, wg, tid, buf)
        fw = LY.front_lowb_issue(lc, sh_w)
        stamp("wait_begin", S_F, S_N)
        LY.front_wait(lc, acquire=False)
        stamp("wait_end", S_F, S_N)
        stamp("stage_begin", S_F)
        LY.front_lowb_run(lc, fw)
        stamp("stage_end", S_F)
        if fx.const_expr(gcfg.prof != "none"):
            pf.finish()

    @flyc.jit
    def launch(
        x: fx.Int64, wqkv: fx.Int64, part: fx.Int64, guard: fx.Int64, box: fx.Int64, q_out: fx.Int64,
        k_out: fx.Int64, v_out: fx.Int64, k_cache: fx.Int64, v_cache: fx.Int64, qn_w: fx.Int64, kn_w: fx.Int64,
        cache_loc: fx.Int64, kv_indices: fx.Int64, s1_out: fx.Int64, s1_lse: fx.Int64, att: fx.Int64, wo: fx.Int64,
        o_out: fx.Int64, prof_buf: fx.Int64, aux: fx.Int64, kv_indptr: fx.Int64, xw: fx.Int64, lbox: fx.Int64,
        residual: fx.Int64, bn_w: fx.Int64, bc_w: fx.Int64, rc_w: fx.Int64, nn_w: fx.Int64, res_out: fx.Int64,
        x_next: fx.Int64, gate: fx.Int64, gbias: fx.Int64, f_part: fx.Int64, f_counter: fx.Int64, ids_out: fx.Int64,
        w_out: fx.Int64, sids: fx.Int64, eids: fx.Int64, npost: fx.Int64, sh_w: fx.Int64, sh_part: fx.Int64,
        sh_counter: fx.Int64, sh_out: fx.Int64, t_sh: fx.Int64, t_rt: fx.Int64, t_res: fx.Int64, t_sn: fx.Int64,
        t_bn: fx.Int64, t_bc: fx.Int64, t_rc: fx.Int64, t_nn: fx.Int64, m_x: fx.Int64, m_w1: fx.Int64,
        m_w1s: fx.Int64, m_w2: fx.Int64, m_w2s: fx.Int64, m_ns: fx.Int64, m_shw: fx.Int64, m_shin: fx.Int64,
        m_ids: fx.Int64, m_wts: fx.Int64, m_sids: fx.Int64, m_eids: fx.Int64, m_npost: fx.Int64, m_scratch: fx.Int64,
        m_lg: fx.Int64, m_gb: fx.Int64, m_eps: fx.Float32, ar_peers: fx.Int64, ar_epoch: fx.Int64, ar_slot: fx.Int32,
        ar_rank: fx.Int32,
        cap: fx.Int32, neps: fx.Float32, rows: fx.Int32, layer: fx.Int32, lps: fx.Int32, sm_scale: fx.Float32,
        eps: fx.Float32, stream: fx.Stream,
    ):  # fmt: skip
        kernel(
            x, wqkv, part, guard, box, q_out, k_out, v_out, k_cache, v_cache, qn_w, kn_w, cache_loc, kv_indices,
            s1_out, s1_lse, att, wo, o_out, prof_buf, aux, kv_indptr, xw, lbox, residual, bn_w, bc_w, rc_w, nn_w,
            res_out, x_next, gate, gbias, f_part, f_counter, ids_out, w_out, sids, eids, npost, sh_w, sh_part,
            sh_counter, sh_out, t_sh, t_rt, t_res, t_sn, t_bn, t_bc, t_rc, t_nn, m_x, m_w1, m_w1s, m_w2, m_w2s, m_ns,
            m_shw, m_shin, m_ids, m_wts, m_sids, m_eids, m_npost, m_scratch, m_lg, m_gb, m_eps, ar_peers, ar_epoch,
            ar_slot, ar_rank, cap, neps, rows, layer, lps, sm_scale, eps,
        ).launch(grid=(GRID, 1, 1), block=(THREADS, 1, 1), stream=stream)  # fmt: skip

    return launch


class _FrontBufs(NamedTuple):
    """The front's buffers (``ergo_lowb_layer.front_item`` reads them from ``LaunchCtx.front``)."""

    gate: object
    gbias: object
    f_part: object
    f_counter: object
    ids_out: object
    w_out: object
    sids: object
    eids: object
    npost: object
    sh_w: object
    sh_part: object
    sh_counter: object
    sh_out: object
    cap: object
    first_local: object


def ergo_lowb_global_layer(
    x, wqkv, wo, q_weight, k_weight, eps, *, k_cache, v_cache, cache_loc, kv_indptr, kv_indices, sm_scale, front,
    tail, moe, ar=None, state=None, layer=0, prof="none", prof_buf=None, aux=None, pre=2,
):  # fmt: skip
    """The global layer launch (``_build_layer``) for 1 to 4 requests of 7 rows: arguments as
    ``ergo_lowb_global_segment`` for the attention, and ``front`` / ``tail`` / ``moe`` / ``ar`` as
    ``ergo_lowb_swa_segment``'s with the launch's own front (the gate after the shared-up weight),
    ``front["residual"]`` (the stream the out-norm writes and the block norm reads). With ``moe["logits"]`` /
    ``moe["bias"]`` (the layer before's router logits and bias) the launch routes them and its routes table goes to
    ``moe``'s ids, weights, sorted ids, expert ids, count; without them it reads that table (forced routes). ``x`` is written: the out-norm's attention input rows.
    ``state``: a ``GlobalState`` (its layer scratch). Returns q, k, v, the attention rows, O (one GPU; with ``ar``
    the summed rows live in the AR stages) and the front's outputs: the residual, the FFN input row ``x``, the
    shared-up rows and the router logits. At 3-4 requests (the wide layout) the routed experts run between the
    launches on the graph path's expert kernel (``ergo_decode_experts``): ``moe`` is None (``tail["shared"]`` / ``tail["routed"]`` given) or that kernel's
    outputs as ``ergo_lowb_swa_segment`` takes them (``routes``, ``sumsq``, ``ids``, ``weights``, ``norm_scale``,
    ``shared_mid``, ``shared_down``, ``eps``: the launch runs the route sum and shared down into ``tail``), and the
    outputs also hold the routes the front sorts (ids, weights, sorted ids, expert ids, padded count) for it."""
    from sgl_amd_mono.ergo.gfx950 import swa_segment as SW

    fr = SW.fr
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
    assert kv_indices.dtype == torch.int64 and kv_indptr.dtype == torch.int32
    wide = bs > 2
    assert (ar is None or moe is not None) and (moe is not None or wide)
    dev = x.device
    st = default_state(dev) if state is None else state
    assert 0 <= layer < st.lps and st.shared is None
    q = torch.empty((rows, Q_SIZE), dtype=torch.bfloat16, device=dev)
    k = torch.empty((rows, KV_SIZE), dtype=torch.bfloat16, device=dev)
    v = torch.empty((rows, KV_SIZE), dtype=torch.bfloat16, device=dev)
    o = torch.empty((rows, HID), dtype=torch.bfloat16, device=dev)
    sh_n = front["shared_up"].shape[0]
    sh_w = front["shared_up"]
    assert sh_w.shape[1] == HID and sh_w.stride(1) == 1 and sh_w.stride(0) == HID
    SW._check_colocated(front["gate"], sh_w)
    fkey = (float(front["scale"]), sh_n, int(front["num_local"]), 0, True, True)
    cfg = SW._front_cfg(fkey, bs)
    cap = fr.sort_capacity(rows * fr.TOP_K, cfg.num_local)
    fouts = dict(
        residual=torch.empty((rows, HID), dtype=torch.float32, device=dev),
        shared=torch.empty((rows, sh_n), dtype=torch.bfloat16, device=dev),
        # whole row tiles: the routing front's _route_tile reads a tile's 16 rows
        logits=torch.empty(
            (-(-rows // fr.TILE) * fr.TILE, fr.NUM_EXPERTS),
            dtype=torch.float32,
            device=dev,
        )[:rows],
    )
    rargs = [0] * 6  # the front's arrival counter and the routes (wide)
    xch = 0  # the front pairs' half-K sums (wide)
    if wide:
        from sgl_amd_mono.ergo.gfx950 import layer as LY

        if "xch" not in st.front_bufs:
            st.front_bufs["xch"] = torch.zeros(
                (LY.xch_bytes(MAX_BS) // 4,), dtype=torch.int32, device=dev
            )
            # the tagged routing buffer (zeroed once: the tags only grow); the logits are its even words
            st.front_bufs["routes"] = torch.zeros(
                (LY.route_words(MAX_BS * L_EXT),), dtype=torch.float32, device=dev
            )
        xch = st.front_bufs["xch"].data_ptr()
        fouts["logits"] = st.front_bufs["routes"][: rows * fr.NUM_EXPERTS * 2].view(
            rows, fr.NUM_EXPERTS, 2
        )[..., 0]
        fouts.update(
            ids=torch.empty((rows, fr.TOP_K), dtype=torch.int32, device=dev),
            weights=torch.empty((rows, fr.TOP_K), dtype=torch.float32, device=dev),
            sorted_ids=torch.empty((cap,), dtype=torch.int32, device=dev),
            expert_ids=torch.empty((-(-cap // fr.BLOCK),), dtype=torch.int32, device=dev),
            num_post=torch.empty((1,), dtype=torch.int32, device=dev),
        )  # fmt: skip
        rargs = [0] + [fouts[kk].data_ptr() for kk in (
            "ids", "weights", "sorted_ids", "expert_ids", "num_post")]  # fmt: skip
    res = front["residual"]
    assert (
        res.dtype == torch.float32 and res.shape == (rows, HID) and res.is_contiguous()
    )
    for kk in ("shared", "routed", "residual"):
        assert (
            tail[kk].dtype == torch.float32
            and tail[kk].shape == (rows, HID)
            and tail[kk].is_contiguous()
        )
    targs = [tail[kk].data_ptr() for kk in ("shared", "routed", "residual", "shared_norm", "branch_norm",
                                           "branch_coefficient", "residual_coefficient", "next_norm")]  # fmt: skip
    margs = [0] * 16 + [0.0]
    mode = None
    if moe is not None and wide:
        # layer L-1's MoE tail: the experts kernel's route rows and sums of squares, the routes, the experts' norm
        # scales, the front's shared-up rows and the shared down weight (row pitch 8192: the replicated view)
        assert moe["shared_down"].stride(0) == HID and moe["shared_down"].stride(1) == 1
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
        mode = "wide"
    elif moe is not None:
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
        mode = "logits" if moe.get("logits") is not None else "routes"
        lg = (
            [moe[kk].data_ptr() for kk in ("logits", "bias")]
            if mode == "logits"
            else [0, 0]
        )
        margs += [int(moe["scratch"]), *lg, float(moe["eps"])]
    aargs = [0, 0, 0, 0] if ar is None else [ar["peers"].data_ptr(), ar["epoch"].data_ptr(), int(ar["slot"]),
                                             int(ar["rank"])]  # fmt: skip
    launch = _build_layer(
        GlobalConfig(bs, cache_loc.dtype == torch.int64, prof, pre),
        fkey,
        ar is not None,
        mode,
    )
    a = st.addr
    args = (
        x.data_ptr(), wqkv.data_ptr(), a["part"], a["guard"], a["box"], q.data_ptr(), k.data_ptr(),
        v.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), q_weight.data_ptr(), k_weight.data_ptr(),
        cache_loc.data_ptr(), kv_indices.data_ptr(), a["s1_out"], a["s1_lse"], a["att"], wo.data_ptr(), o.data_ptr(),
        0 if prof_buf is None else prof_buf.data_ptr(), 0 if aux is None else aux.data_ptr(), kv_indptr.data_ptr(),
        a["xw"], a["lbox"], res.data_ptr(), front["branch_norm"].data_ptr(), front["branch_coefficient"].data_ptr(),
        front["residual_coefficient"].data_ptr(), front["next_norm"].data_ptr(), fouts["residual"].data_ptr(),
        a["x_next"], front["gate"].data_ptr(), front["bias"].data_ptr(), fouts["logits"].data_ptr(), *rargs,
        sh_w.data_ptr(), xch, 0, fouts["shared"].data_ptr(), *targs, *margs, *aargs,
        cap, float(front["eps"]), rows, layer, st.lps, float(sm_scale), float(eps),
        fx.Stream(torch.cuda.current_stream(dev).cuda_stream),
    )  # fmt: skip
    if ar is not None:
        # the kernel built (compiled, not launched) before the ranks' sync: the first call's build would
        # otherwise run after it, and a peer's waits on this launch carry deadlines
        _preload_compiled(launch, *args)
        ar["sync"]()
    _run_compiled(launch, *args)
    tag = st.host_step * st.lps + layer + 1
    if layer == st.lps - 1:
        st.guard_t[sy.G_STEP : sy.G_STEP + 1].add_(
            1
        )  # the step's last launch: a captured add in a graph
        st.host_step += 1
    fouts["x"] = st.x_next_t[:rows]
    return q, k, v, st.att_t[((layer // 4) % 2), :rows], o, fouts
