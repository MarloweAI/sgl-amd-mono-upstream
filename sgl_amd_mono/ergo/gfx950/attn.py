"""The front of an attention layer for 1 to ``MAX_ROWS`` rows on gfx950 (FlyDSL), in one launch: the QKV projection
``x @ w.T`` (bf16 ``[T, K]`` x bf16 ``[N, K]``, N = (q heads + 2 kv heads) x 128), then per head the RMS norm of q and
k, RoPE on sliding-window layers, q (bf16) and k / v (bf16, for target verify) out, and K / V stored to the FP8 cache.

Bit-identical to ``splitk_gemm`` (S = 8 K chunks of 1024, fp32 partials summed in chunk order and rounded to bf16)
followed by ``fused_qk_rmsnorm_rope_kv_from_qkv(..., quantize_q=False)`` on ROCm, by construction:

  * a partial is one 16x16x32 BF16 MFMA chain over its 1024 K in order, as the Triton GEMM's;
  * the norm's sum of squares follows the Triton kernel's reduction tree (BLOCK 128, 4 warps): warp ``u`` holds
    columns ``64 u + lane``; per DPP row of 16 lanes, ``fma(a, a, a[l - 8]^2)``, then sums with lanes l - 4, l - 2,
    l - 1; rows (0 + 1) + (2 + 3); warps 0 + 1. Then ``v_sqrt_f32(fma(sum, 1 / 128, eps))``, an IEEE divide, and
    the same bf16 roundings and FP8 conversion as the Triton kernel.

Work: one workgroup a CU, (K chunk, group of 5 column tiles of 16), 5 waves, one tile a wave: 8 x 32 = 256 workgroups
for N = 2560 (an equal share of the weights on every CU). Each wave streams its tile's 16 weight rows over its K chunk
in 128 B row pieces (16 loads ahead, ``sc0 nt``), passes them through its LDS rows into the MFMA layout, multiplies them
with the workgroup's activation chunk in LDS, and writes its fp32 partial through to memory.

Hand-off: a partial slot holds ``SENTINEL`` (a NaN no bf16 product or sum produces) until its partial lands. A head's
epilogue runs in the workgroup that takes the last K chunk of the head's last tile: the head's highest workgroup id, so
it only waits on workgroups dispatched before it. Its waves take one row each in turn (row = wave + 5 j) and load all
their rows' partials at once with agent-scope monotonic loads, again while any is still ``SENTINEL``; then put
``SENTINEL`` back, sum the chunks in order and run the norm, RoPE and stores. No atomics, no barrier across
workgroups, no state left between launches but sentinels.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels import communication_ops_utils as comm
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, _to_raw
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

MAX_ROWS = 14  # rows the launch takes (the caller's rule); a head's epilogue has ROW_SLOTS x WAVES row slots
TILE = 16  # rows and columns of a 16x16x32 MFMA
HEAD = 128
SPLITS = 8  # K chunks, as splitk_gemm's QKV launch
WAVES = 5  # column tiles (and waves) a workgroup
THREADS = 64 * WAVES
ROW_SLOTS = 3  # rows a wave takes in a head's epilogue
DEPTH = 16  # weight loads a wave keeps in flight
STAGE_BUFS = 4  # a wave's LDS staging buffers of 16 rows x 128 B
WROW = 36  # dwords of a staged 128 B weight row (padded)
SENTINEL = -1  # an empty partial slot: 0xFFFFFFFF
CM_STREAM = 3  # sc0 nt, as the Triton GEMM's weight loads
CM_COHERENT = 0x11  # sc0 sc1: partials cross XCDs, which do not share L2
FP8_MAX = 448.0


def _rsrc(addr, nbytes):
    return bo.create_buffer_resource_from_addr(addr, num_records_bytes=nbytes)


def _i32(v):
    return fx.Int32(v)


def _uniform(v):
    return fx.Int32(rocdl.readfirstlane(T.i32, _to_raw(fx.Int32(v))))


def _bf16(v):
    """``v`` rounded to bf16 (nearest even), as fp32."""
    return fx.Float32(fx.Float32(v).to(fx.BFloat16))


def _poll_load(base, index):
    """The i32 at ``base + 4 index`` as an agent-scope monotonic load (sc1: past this XCD's L2). Atomic, so the
    compiler neither hoists it out of a spin loop nor sinks it, and it adds no wait of its own."""
    return fx.Int32(
        fx.generic_load(
            comm._to_ptr_global(base + fx.Int64(index) * 4), dtype=fx.Int32,
            memory_order=fx.AtomicOrdering.Monotonic, syncscope="agent-one-as",
        )
    )  # fmt: skip


def _readlane_f32(v, lane):
    return fx.Int32(rocdl.readlane(T.i32, _to_raw(v.bitcast(fx.Int32)), lane)).bitcast(
        fx.Float32
    )


def _up(v, off, lane16):
    """Lane l's value from lane l - ``off`` of its 16-lane row, 0 for the row's first ``off`` lanes (DPP row_shr with
    bound_ctrl)."""
    s = fx.Float32(gpu.shuffle_up(v, _i32(off), _i32(64)))
    return (lane16 >= _i32(off)).select(s, fx.Float32(0.0))


def _warp_sum_sq(a, lane16):
    """The Triton AMD reduction of ``a * a`` over a warp's 64 lanes, in its order."""
    sq = a * a
    s = fx.fma(a, a, _up(sq, 8, lane16))
    s = s + _up(s, 4, lane16)
    s = s + _up(s, 2, lane16)
    s = s + _up(s, 1, lane16)
    r = [_readlane_f32(s, 16 * i + 15) for i in range(4)]
    return (r[0] + r[1]) + (r[2] + r[3])


def _clamp_fp8(v):
    v = (v > fx.Float32(FP8_MAX)).select(fx.Float32(FP8_MAX), v)
    return (v < fx.Float32(-FP8_MAX)).select(fx.Float32(-FP8_MAX), v)


def _fp8_word(v):
    """Lanes 4j .. 4j + 3's values as E4M3 (satfinite) bytes of one dword, valid in lane 4j."""
    v = _clamp_fp8(v)
    v1 = fx.Float32(v.shuffle_xor(_i32(1), _i32(64)))
    v2 = fx.Float32(v.shuffle_xor(_i32(2), _i32(64)))
    v3 = fx.Float32(v.shuffle_xor(_i32(3), _i32(64)))
    lo = rocdl.cvt_pk_fp8_f32(T.i32, _to_raw(v), _to_raw(v1), _to_raw(_i32(0)), False)
    return fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, _to_raw(v2), _to_raw(v3), lo, True))


def _bf16_word(v):
    """Lanes 2j, 2j + 1's values as bf16 in one dword, valid in lane 2j."""
    p = fx.Float32(v.shuffle_xor(_i32(1), _i32(64)))
    return (
        fx.Vector.from_elements([v, p], fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)[0]
    )


@functools.cache
def _build(
    nq: int,
    nkv: int,
    k: int,
    rope: bool,
    eps: float,
    pos64: bool,
    loc64: bool,
    store_kv: bool,
):
    """The launch for ``nq`` q heads and ``nkv`` kv heads of 128 over depth ``k``; ``rope``: sliding-window layer;
    ``pos64`` / ``loc64``: int64 positions / cache locations; ``store_kv``: k and v also out in bf16."""
    heads = nq + 2 * nkv
    n = heads * HEAD
    tiles = n // TILE
    groups = tiles // WAVES  # column tile groups: workgroups a K chunk
    head_tiles = HEAD // TILE
    q_size = nq * HEAD
    kv_size = nkv * HEAD
    ks = k // SPLITS
    steps = ks // 32  # 16x16x32 MFMAs of a chunk
    xrow = ks // 2 + 4  # dwords of an activation row in LDS (padded)
    x_total = TILE * (ks // 8)  # 16 B activation pieces of a chunk
    x_pieces = -(-x_total // THREADS)
    grid = groups * SPLITS
    name = f"ergo_lowb_qkv_front_q{nq}_kv{nkv}_k{k}_r{int(rope)}_p{int(pos64)}{int(loc64)}_s{int(store_kv)}"

    @fx.struct
    class Lds:
        x: fx.Array[
            fx.Int32, max(TILE * xrow, WAVES * ROW_SLOTS * 2 * SPLITS * 64), 16
        ]  # then the polled partials
        stage: fx.Array[fx.Int32, WAVES * STAGE_BUFS * TILE * WROW, 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        x: fx.Int64,
        w: fx.Int64,
        part: fx.Int64,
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
        k_scale: fx.Int64,
        v_scale: fx.Int64,
        rows: fx.Int32,
        k_row_bytes: fx.Int32,
        v_row_bytes: fx.Int32,
    ):
        tid = _i32(fx.thread_idx.x)
        wg = _i32(fx.block_idx.x)
        lane = tid % 64
        wave = _uniform(tid // 64)
        grp = lane // 16
        r16 = lane % 16
        smem = fx.SharedAllocator().allocate(Lds).peek()
        xs = smem.x.ptr
        stage = smem.stage.ptr

        # Workgroup (K chunk, tile group), the group fastest; wave w takes column tile WAVES * group + w.
        s = wg // groups
        tg = wg % groups
        tile = tg * WAVES + wave
        r_x = _rsrc(x, rows * (k * 2))  # rows past the batch read as zeros
        r_w = _rsrc(w, n * k * 2)
        r_p = _rsrc(part, SPLITS * TILE * n * 4)

        # ---- activation chunk loads; the weights in 128 B row pieces (load 2 j + u: rows 8 u + lane % 8, piece
        # lane // 8 of K 64 j .. 64 j + 63), DEPTH loads ahead; the chunk into LDS
        xv = []
        for j in range_constexpr(x_pieces):
            p = tid + j * THREADS
            row = p // (ks // 8)
            xv.append(
                fx.Vector(
                    bo.buffer_load(
                        r_x, row * (k // 2) + s * (ks // 2) + (p % (ks // 8)) * 4, vec_width=4, dtype=T.i32,
                        mask=(row < rows) & (p < x_total),
                    )
                )
            )  # fmt: skip
        w_off = (tile * TILE + lane % 8) * (k // 2) + s * (ks // 2) + (lane // 8) * 4

        def w_load(i):
            return fx.Vector(
                bo.buffer_load(
                    r_w, w_off + (i % 2) * 8 * (k // 2) + (i // 2) * 32, vec_width=4, dtype=T.i32,
                    cache_modifier=CM_STREAM,
                )
            )  # fmt: skip

        wv = [None] * steps
        for i in range_constexpr(DEPTH):
            wv[i] = w_load(i)
        for j in range_constexpr(x_pieces):
            p = tid + j * THREADS
            dst = xs + ((p // (ks // 8)) * xrow + (p % (ks // 8)) * 4)
            if fx.const_expr((j + 1) * THREADS <= x_total):
                fx.ptr_store(xv[j], dst)
            else:
                if p < x_total:
                    fx.ptr_store(xv[j], dst)
        gpu.barrier()

        # ---- the tile's partial: one MFMA chain over the chunk in K order (weights as A, the 16 rows as B); lane
        # (r16, grp) ends with columns 16 tile + 4 grp + c of row r16 in element c
        acc = fx.full(4, 0.0, fx.Float32)
        for i in range_constexpr(steps):
            if fx.const_expr(i + DEPTH < steps):
                wv[i + DEPTH] = w_load(i + DEPTH)
            buf = stage + ((wave * STAGE_BUFS + (i // 2) % STAGE_BUFS) * (TILE * WROW))
            if fx.const_expr(i % 2 == 0):
                for u in range_constexpr(2):
                    fx.ptr_store(
                        wv[i + u], buf + ((8 * u + lane % 8) * WROW + (lane // 8) * 4)
                    )
                # the reads below take pieces other lanes of this wave wrote: keep them after the writes
                rocdl.sched_barrier(0x7F)
            wi = fx.Vector(
                fx.ptr_load(
                    buf + (r16 * WROW + (i % 2) * 16 + grp * 4),
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
            )
            xi = fx.Vector(
                fx.ptr_load(
                    xs + (r16 * xrow + i * 16 + grp * 4),
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
            )
            acc = fx.Vector(
                rocdl.mfma_f32_16x16x32_bf16(
                    T.f32x4,
                    [
                        _to_raw(wi.bitcast(fx.BFloat16)),
                        _to_raw(xi.bitcast(fx.BFloat16)),
                        _to_raw(acc),
                        0,
                        0,
                        0,
                    ],
                )
            )
        bo.buffer_store(
            acc.bitcast(fx.Int32), r_p, (s * TILE + r16) * n + tile * TILE + grp * 4, mask=r16 < rows,
            cache_modifier=CM_COHERENT,
        )  # fmt: skip

        # ---- the epilogue of the head whose last tile is in this group, in the last K chunk
        num = tg * WAVES + (WAVES - 1) - (head_tiles - 1)
        h = num // head_tiles
        if (
            (s == _i32(SPLITS - 1))
            & (num >= _i32(0))
            & (h * head_tiles + (head_tiles - 1) >= tg * WAVES)
        ):
            lane16 = lane % 16
            col = (
                h * HEAD + lane
            )  # warp 0's column of the Triton kernel; warp 1's is col + 64
            r_pos = _rsrc(positions, rows * (8 if pos64 else 4))
            r_loc = _rsrc(cache_loc, rows * (8 if loc64 else 4))
            # every wave is past its MFMAs: the activation LDS takes the polled partials, a wave's own rows
            gpu.barrier()
            pb = wave * (ROW_SLOTS * 2 * SPLITS * 64) + lane
            meta = []
            for j in range_constexpr(ROW_SLOTS):
                t = wave + j * WAVES
                offs = [
                    (c * TILE + t) * n + col + 64 * hf
                    for hf in range(2)
                    for c in range(SPLITS)
                ]
                loc = fx.Int64(
                    _i32(
                        bo.buffer_load(
                            r_loc, t * (2 if loc64 else 1), vec_width=1, is_scalar=True
                        )
                    )
                )
                cs = None
                if fx.const_expr(rope):
                    pos = fx.Int64(
                        _i32(
                            bo.buffer_load(
                                r_pos,
                                t * (2 if pos64 else 1),
                                vec_width=1,
                                is_scalar=True,
                            )
                        )
                    )
                    r_cs = _rsrc(cos_sin + pos * (HEAD * 4), HEAD * 4)
                    pair = lane // 2  # warp 0's pair; warp 1's is pair + 32
                    cs = [
                        fx.Float32(
                            bo.buffer_load(r_cs, pair + off, vec_width=1, dtype=T.f32)
                        )
                        for off in (0, HEAD // 2, 32, 32 + HEAD // 2)
                    ]  # cos a, sin a, cos b, sin b
                meta.append((t, t < rows, offs, loc, cs))

            def poll_round():
                """Every partial of the wave's rows loaded at once into LDS; 1 while any is still SENTINEL."""
                miss = _i32(0)
                for j in range_constexpr(ROW_SLOTS):
                    t, ok, offs, _, _ = meta[j]
                    got = [_poll_load(part, o) for o in offs]
                    for e in range_constexpr(2 * SPLITS):
                        xs[pb + (j * 2 * SPLITS + e) * 64] = got[e]
                        miss = miss | ((got[e] == _i32(SENTINEL)) & ok).select(
                            _i32(1), _i32(0)
                        )
                ballot = fx.Int64(rocdl.ballot(T.i64, _to_raw(miss != _i32(0))))
                return (ballot != fx.Int64(0)).select(_i32(1), _i32(0))

            missing = poll_round()
            while missing != _i32(0):
                missing = poll_round()
            # the partials, then their slots back to SENTINEL
            slots = []
            for j in range_constexpr(ROW_SLOTS):
                t, ok, offs, loc, cs = meta[j]
                got = [
                    fx.Int32(xs[pb + (j * 2 * SPLITS + e) * 64])
                    for e in range(2 * SPLITS)
                ]
                for e in range_constexpr(2 * SPLITS):
                    bo.buffer_store(
                        _i32(SENTINEL),
                        r_p,
                        offs[e],
                        mask=ok,
                        cache_modifier=CM_COHERENT,
                    )
                slots.append((t, ok, offs, got, loc, cs))

            def head_sum(vals):
                tot = vals[0].bitcast(fx.Float32)
                for c in range_constexpr(1, SPLITS):
                    tot = tot + vals[c].bitcast(fx.Float32)
                return _bf16(tot)

            kv_first = nq + nkv
            if h >= kv_first:
                # a V head: bf16 out (verify) and E4M3 into the cache
                vh = h - kv_first
                inv_v = fx.Float32(1.0) / fx.Int32(
                    bo.buffer_load(
                        _rsrc(v_scale, 4), _i32(0), vec_width=1, is_scalar=True
                    )
                ).bitcast(fx.Float32)
                for j in range_constexpr(ROW_SLOTS):
                    t, ok, offs, got, loc, _ = slots[j]
                    r_vc = _rsrc(v_cache + loc * fx.Int64(v_row_bytes), kv_size)
                    for hf in range_constexpr(2):
                        v = head_sum(got[hf * SPLITS : (hf + 1) * SPLITS])
                        c0 = vh * HEAD + lane + 64 * hf
                        bo.buffer_store(
                            _fp8_word(v * inv_v),
                            r_vc,
                            c0 // 4,
                            mask=ok & (lane % 4 == _i32(0)),
                        )
                        if fx.const_expr(store_kv):
                            bo.buffer_store(_bf16_word(v), _rsrc(v_out, rows * kv_size * 2), (t * kv_size + c0) // 2,
                                            mask=ok & (lane % 2 == _i32(0)))  # fmt: skip
            else:
                # a q or k head: RMS norm, RoPE (sliding-window layers), bf16 q / k out, E4M3 k into the cache
                is_k = h >= nq
                kh = h - nq
                r_nw = _rsrc(is_k.select(kn_w, qn_w), HEAD * 4)
                wa = fx.Float32(bo.buffer_load(r_nw, lane, vec_width=1, dtype=T.f32))
                wb = fx.Float32(
                    bo.buffer_load(r_nw, lane + 64, vec_width=1, dtype=T.f32)
                )
                inv_k = fx.Float32(1.0) / fx.Int32(
                    bo.buffer_load(
                        _rsrc(k_scale, 4), _i32(0), vec_width=1, is_scalar=True
                    )
                ).bitcast(fx.Float32)
                even = lane % 2 == _i32(0)
                for j in range_constexpr(ROW_SLOTS):
                    t, ok, offs, got, loc, cs = slots[j]
                    a = head_sum(got[:SPLITS])
                    b = head_sum(got[SPLITS:])
                    total = _warp_sum_sq(a, lane16) + _warp_sum_sq(b, lane16)
                    rms = fx.Float32(
                        rocdl.sqrt(
                            T.f32,
                            _to_raw(
                                fx.fma(total, fx.Float32(1.0 / HEAD), fx.Float32(eps))
                            ),
                        )
                    )
                    outs = []
                    for hf in range_constexpr(2):
                        nv = _bf16(
                            (a if hf == 0 else b) / rms * (wa if hf == 0 else wb)
                        )
                        if fx.const_expr(rope):
                            # sgl_kernel's ROCm rotary_embedding: bf16 table, every product and sum rounded to bf16
                            cos = _bf16(cs[2 * hf])
                            sin = _bf16(cs[2 * hf + 1])
                            other = fx.Float32(nv.shuffle_xor(_i32(1), _i32(64)))
                            xe = even.select(nv, other)
                            yo = even.select(other, nv)
                            nv = even.select(_bf16(_bf16(xe * cos) - _bf16(yo * sin)),
                                             _bf16(_bf16(yo * cos) + _bf16(xe * sin)))  # fmt: skip
                        outs.append(nv)
                    r_kc = _rsrc(k_cache + loc * fx.Int64(k_row_bytes), kv_size)
                    for hf in range_constexpr(2):
                        nv = outs[hf]
                        c_q = h * HEAD + lane + 64 * hf
                        c_k = kh * HEAD + lane + 64 * hf
                        word = _bf16_word(nv)
                        bo.buffer_store(word, _rsrc(q_out, rows * q_size * 2), (t * q_size + c_q) // 2,
                                        mask=ok & even & (h < nq))  # fmt: skip
                        if fx.const_expr(store_kv):
                            bo.buffer_store(word, _rsrc(k_out, rows * kv_size * 2), (t * kv_size + c_k) // 2,
                                            mask=ok & even & is_k)  # fmt: skip
                        bo.buffer_store(_fp8_word(nv * inv_k), r_kc, c_k // 4,
                                        mask=ok & is_k & (lane % 4 == _i32(0)))  # fmt: skip

    @flyc.jit
    def launch(
        x: fx.Int64,
        w: fx.Int64,
        part: fx.Int64,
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
        k_scale: fx.Int64,
        v_scale: fx.Int64,
        rows: fx.Int32,
        k_row_bytes: fx.Int32,
        v_row_bytes: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            x, w, part, q_out, k_out, v_out, k_cache, v_cache, qn_w, kn_w, cos_sin, positions, cache_loc,
            k_scale, v_scale, rows, k_row_bytes, v_row_bytes,
        ).launch(grid=(grid, 1, 1), block=(THREADS, 1, 1), stream=stream)  # fmt: skip

    return launch


@functools.cache
def _partials(device: torch.device, n: int) -> torch.Tensor:
    """The launch's fp32 partial slots, ``SENTINEL`` between launches, shared by every layer of a device: layers run
    one after another on one stream."""
    return torch.full((SPLITS * TILE * n,), SENTINEL, dtype=torch.int32, device=device)


def applies(x: torch.Tensor, weight: torch.Tensor, head_dim: int) -> bool:
    """Whether the launch takes this projection: bf16, 1 to ``MAX_ROWS`` rows, heads of 128, a whole number of
    ``WAVES``-tile groups, K a multiple of ``SPLITS`` x 64."""
    return (
        x.dim() == 2
        and 0 < x.shape[0] <= MAX_ROWS
        and x.dtype == weight.dtype == torch.bfloat16
        and head_dim == HEAD
        and weight.shape[1] == x.shape[1]
        and x.shape[1] % (SPLITS * 64) == 0
        and weight.shape[0] % (TILE * WAVES) == 0
    )


def ergo_lowb_qkv_front(
    x,
    weight,
    q_weight,
    k_weight,
    eps,
    *,
    q_size,
    kv_size,
    k_cache,
    v_cache,
    cache_loc,
    k_scale,
    v_scale,
    positions=None,
    cos_sin_cache=None,
    return_kv=False,
):
    """``fused_qk_rmsnorm_rope_kv_from_qkv(splitk_gemm(x, weight), ..., quantize_q=False, return_k=return_kv)`` in one
    launch, bit for bit: q bf16 ``[T, q_size]`` (normed, rotated when ``cos_sin_cache`` is given), K / V stored as
    E4M3 at ``k_cache[cache_loc[t]]`` / ``v_cache[cache_loc[t]]`` divided by ``k_scale`` / ``v_scale``. With
    ``return_kv``, returns (q, k, v): k the normed (rotated) K and v the projection's V, bf16 ``[T, kv_size]``.

    ``weight`` bf16 ``[q_size + 2 kv_size, K]`` contiguous (``applies``); ``q_weight`` / ``k_weight`` fp32 ``[128]``;
    caches ``[slots, kv_size]`` FP8 E4M3 with unit column stride."""
    rows, k = x.shape
    n = weight.shape[0]
    assert (
        applies(x, weight, HEAD) and n == q_size + 2 * kv_size and kv_size % HEAD == 0
    )
    assert x.is_contiguous() and weight.is_contiguous()
    assert (
        q_weight.dtype == k_weight.dtype == torch.float32
        and q_weight.is_contiguous()
        and k_weight.is_contiguous()
    )
    assert k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
    assert (
        k_cache.stride(1) == v_cache.stride(1) == 1
        and k_cache.shape[1] == v_cache.shape[1] == kv_size
    )
    assert k_scale.dtype == v_scale.dtype == torch.float32
    assert (
        cache_loc.shape == (rows,)
        and cache_loc.is_contiguous()
        and cache_loc.dtype in (torch.int32, torch.int64)
    )
    rope = cos_sin_cache is not None
    if rope:
        assert cos_sin_cache.dtype == torch.float32 and cos_sin_cache.is_contiguous()
        assert cos_sin_cache.shape[1] == HEAD
        assert positions.shape == (rows,) and positions.is_contiguous()
        assert positions.dtype in (torch.int32, torch.int64)
    dev = x.device
    q = torch.empty((rows, q_size), dtype=torch.bfloat16, device=dev)
    kk = (
        torch.empty((rows, kv_size), dtype=torch.bfloat16, device=dev)
        if return_kv
        else None
    )
    vv = (
        torch.empty((rows, kv_size), dtype=torch.bfloat16, device=dev)
        if return_kv
        else None
    )
    pos64 = rope and positions.dtype == torch.int64
    launch = _build(
        q_size // HEAD,
        kv_size // HEAD,
        k,
        rope,
        float(eps),
        pos64,
        cache_loc.dtype == torch.int64,
        return_kv,
    )
    _run_compiled(
        launch,
        x.data_ptr(),
        weight.data_ptr(),
        _partials(dev, n).data_ptr(),
        q.data_ptr(),
        kk.data_ptr() if return_kv else 0,
        vv.data_ptr() if return_kv else 0,
        k_cache.data_ptr(),
        v_cache.data_ptr(),
        q_weight.data_ptr(),
        k_weight.data_ptr(),
        cos_sin_cache.data_ptr() if rope else 0,
        positions.data_ptr() if rope else 0,
        cache_loc.data_ptr(),
        k_scale.data_ptr(),
        v_scale.data_ptr(),
        rows,
        k_cache.stride(0),
        v_cache.stride(0),
        fx.Stream(torch.cuda.current_stream(dev).cuda_stream),
    )
    return (q, kk, vv) if return_kv else q
