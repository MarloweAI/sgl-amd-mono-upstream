# SPDX-License-Identifier: Apache-2.0
"""The DSpark draft's Markov chain (``VanillaMarkov``: step bias = markov_w2 . markov_w1[previous token]) over a
vocab sharded across the TP ranks, all steps in one launch per rank (Triton, gfx950).

Each rank holds its vocab shard [start, start + width) of the base logits (the draft LM head's local output) and of
markov_w2. Per step every program takes ``width // programs`` vocab rows of the shard:

  step logits = bf16(base + markov_w2[rows] . markov_w1[previous token])   (fp32 dot over the 256-wide latent)

and picks its candidate per batch row exactly as ``markov_sample``'s kernels do (argmax at temperature 0, else the
Gumbel-max key value / T - log(-log1p(-u)) from the same Philox words: key, (global token // 4, row, step, offset));
candidates merge by (any NaN first, then the largest value, then the lowest token id), which is the same choice as
``markov_sample``'s block-and-finish over the whole vocab. Program 0 of each rank merges the rank's candidates and
pushes the rank's into every rank's exchange cells; every program merges the ranks' four in rank order and has the
step's token. Each rank's step logits go into every rank's whole-vocab step-logits buffer (the fused accept reads
them whole); the launch ends once every rank's pushes into this rank's buffer have landed.

Hand-offs are tagged words in uncached memory, stored and polled at system coherence (a wait traps after 60 s); tags come from a per-rank launch counter that the host advances after each launch (a captured add in a
graph), so nothing is reset between launches.
Residency: ``programs`` is at most the CU count and nothing else runs on the stream meanwhile, so every program is
resident at once; every wait is on a write that program 0 or a peer rank makes earlier in the same step.

On one process standing in for a TP rank (single-GPU tests) the exchange has one rank: the tokens are the shard's.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

GAMMA = 6
RANK_DIM = 256  # markov_rank: the latent width
TILE_V = 256  # vocab rows a program takes at a time
BB = 16  # batch rows of a tile (the dot's M), at most 8 used
MAX_BS = 8
PHILOX_ROUNDS = 10
_NO_INDEX = tl.constexpr(2147483647)
_UNIFORM_SCALE = tl.constexpr(2.3283064365386963e-10)

# exchange words (int32) of one rank's buffer, after its step logits
X_CELL1 = (
    0  # [2][programs][BB][2] (value bits, token): this rank's programs' candidates
)
X_FLAG1 = 2 * 1024 * BB * 2  # [2][programs]: their tags
X_CELL2 = X_FLAG1 + 2 * 1024  # [2][4 ranks][BB][2]: the ranks' candidates
X_FLAG2 = X_CELL2 + 2 * 4 * BB * 2  # [2][4 ranks]: their tags
X_DONE = (
    X_FLAG2 + 2 * 4 + 8
)  # [4 ranks][programs]: the launch whose step-logit pushes into this rank have landed
X_FENCE = (
    X_DONE + 4 * 1024
)  # [programs][BB]: scratch words a program's last stores drain behind
X_WORDS = X_FENCE + 1024 * BB
# the kernel's copies (Triton reads globals only as constexprs)
_GAMMA, _TILE_V, _BB = tl.constexpr(GAMMA), tl.constexpr(TILE_V), tl.constexpr(BB)
_X_CELL1, _X_FLAG1, _X_CELL2 = (
    tl.constexpr(X_CELL1),
    tl.constexpr(X_FLAG1),
    tl.constexpr(X_CELL2),
)
_X_FLAG2, _X_DONE, _X_FENCE = (
    tl.constexpr(X_FLAG2),
    tl.constexpr(X_DONE),
    tl.constexpr(X_FENCE),
)
DEADLINE_S = 60.0  # a wait's deadline: a stalled rank only delays the step, a deadlock still stops the launch
_DEADLINE_TICKS = tl.constexpr(
    int(DEADLINE_S * 100e6)
)  # of the 100 MHz realtime counter
_CHECK_POLLS = tl.constexpr(1024)  # polls between two reads of the counter


@triton.jit
def _pick(a, ia, b, ib):
    """The candidate kept of two: a NaN first (the lower token among NaNs), else the larger value, the lower token
    on a tie."""
    an = a != a
    bn = b != b
    take_b = (
        (bn & (~an))
        | (bn & an & (ib < ia))
        | ((~an) & (~bn) & ((b > a) | ((b == a) & (ib < ia))))
    )
    return tl.where(take_b, b, a), tl.where(take_b, ib, ia)


@triton.jit
def _first_half(x):
    """x's first half of rows (x: [rows, cols], rows a power of two >= 2)."""
    lo, hi = tl.split(
        tl.permute(tl.reshape(x, [2, x.shape[0] // 2, x.shape[1]]), [1, 2, 0])
    )
    return lo


@triton.jit
def _peer(r: tl.constexpr, P0, P1, P2, P3):
    if r == 0:
        return P0
    elif r == 1:
        return P1
    elif r == 2:
        return P2
    else:
        return P3


@triton.jit
def _ld_sys(ptrs):
    """int32 loads at system coherence (sc0 sc1: past every cache), waited for."""
    return tl.inline_asm_elementwise(
        "global_load_dword $0, $1, off sc0 sc1\ns_waitcnt vmcnt(0)",
        "=v,v",
        [ptrs.to(tl.int64, bitcast=True)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _st_sys(ptrs, val):
    """int32 stores at system coherence (sc0 sc1), waited for (vmcnt 0: every earlier store of the thread too)."""
    return tl.inline_asm_elementwise(
        "global_store_dword $1, $2, off sc0 sc1\ns_waitcnt vmcnt(0)\nv_mov_b32 $0, $2",
        "=v,v,v",
        [ptrs.to(tl.int64, bitcast=True), val],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _clock(x):
    """The 100 MHz realtime counter (``x``: any int32 tensor, for the shape; every element the same value)."""
    return tl.inline_asm_elementwise(
        "s_memrealtime $0\ns_waitcnt lgkmcnt(0)",
        "=s,v",
        [x],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wait_tags(base, idx, mask, tag):
    """Spin until every masked word ``base[idx]`` equals ``tag`` (system-coherent loads); a wait that has not seen
    them ``DEADLINE_S`` after it started traps, which stops the launch with a GPU fault."""
    safe = base + tl.where(mask, idx, 0)
    t0 = tl.max(_clock(idx), 0)
    ok = 0
    polls = 0
    while ok == 0:
        f = _ld_sys(safe)
        ok = tl.min(tl.where(mask, (f == tag).to(tl.int32), 1), 0)
        polls += 1
        if polls % _CHECK_POLLS == 0:
            if tl.max(_clock(f), 0) - t0 > _DEADLINE_TICKS:
                tl.inline_asm_elementwise(
                    "s_trap 2\nv_mov_b32 $0, $1",
                    "=v,v",
                    [f],
                    dtype=tl.int32,
                    is_pure=False,
                    pack=1,
                )
                ok = 1


@triton.jit(
    do_not_specialize=[
        "base_stride",
        "anchor_stride",
        "bs",
        "vocab_start",
        "key",
        "rank",
    ]
)
def _markov_chain_kernel(
    BASE,  # [bs * _GAMMA, >= WIDTH] bf16: the rank's shard of the base logits, row b * _GAMMA + step
    base_stride,
    W1,  # [vocab, RANK] bf16
    W2,  # [WIDTH, RANK] bf16: the rank's shard of markov_w2
    ANCHOR,  # [bs] int64 (stride anchor_stride)
    anchor_stride,
    TEMPS,  # [bs] fp32 step temperatures (0: argmax)
    OFFSET,  # [1] int64: the noise counter
    TOKENS,  # [bs * _GAMMA] int64 out
    L0,  # rank r's [MAX_BS, _GAMMA, VOCAB] bf16 step logits (L0 .. L3; WORLD of them used)
    L1,
    L2,
    L3,
    X0,  # rank r's exchange words (int32)
    X1,
    X2,
    X3,
    OWN,  # this rank's exchange words
    EPOCH,  # [1] int32: launches so far on this rank
    bs,
    vocab_start,
    key,
    rank,
    WIDTH: tl.constexpr,
    VOCAB: tl.constexpr,
    PROGRAMS: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    PHILOX: tl.constexpr,
    NB: tl.constexpr,
):
    pid = tl.program_id(0)
    SUB: tl.constexpr = WIDTH // PROGRAMS // _TILE_V
    rows = tl.arange(0, _BB)
    live = rows < bs
    kk = tl.arange(0, RANK)
    cols = tl.arange(0, _TILE_V)
    epoch = tl.load(EPOCH)
    own = OWN
    noise_off = (tl.load(OFFSET) & 0xFFFFFFFF).to(tl.uint32)
    rows_b = tl.arange(
        0, NB
    )  # the select's rows: the batch rounded up to a power of two
    temps = tl.load(TEMPS + rows_b, mask=rows_b < bs, other=0.0)
    sampled = temps != 0.0
    safe_t = tl.where(sampled, temps, 1.0)
    prev = tl.load(ANCHOR + rows * anchor_stride, mask=live, other=0)
    # one tile a program: its markov_w2 rows stay in registers over the steps, each step's base logits are loaded a
    # step ahead
    w2_keep = tl.load(W2 + (pid * _TILE_V + cols)[:, None] * RANK + kk[None, :])
    vt = pid * _TILE_V + cols
    next_base = tl.load(
        BASE + (rows[:, None] * _GAMMA) * base_stride + vt[None, :],
        mask=live[:, None],
        other=0.0,
    )
    value = tl.zeros([_BB, _TILE_V], tl.float32)
    for step in tl.static_range(_GAMMA):
        par = step % 2
        tag = epoch * 8 + step + 1
        lat = tl.load(
            W1 + prev[:, None] * RANK + kk[None, :], mask=live[:, None], other=0.0
        )  # [_BB, RANK]
        best_v = tl.full([NB], float("-inf"), tl.float32)
        best_i = tl.full([NB], _NO_INDEX, tl.int32)
        for sub in tl.static_range(SUB):
            v0 = (pid * SUB + sub) * _TILE_V
            v = v0 + cols
            if SUB == 1:
                w2 = w2_keep
                base = next_base.to(tl.float32)
                if step + 1 < _GAMMA:
                    next_base = tl.load(
                        BASE
                        + (rows[:, None] * _GAMMA + step + 1) * base_stride
                        + vt[None, :],
                        mask=live[:, None],
                        other=0.0,
                    )
            else:
                w2 = tl.load(W2 + v[:, None] * RANK + kk[None, :])  # [_TILE_V, RANK]
                base = tl.load(
                    BASE + (rows[:, None] * _GAMMA + step) * base_stride + v[None, :],
                    mask=live[:, None],
                    other=0.0,
                ).to(tl.float32)
            bias = tl.dot(lat, tl.trans(w2))  # [_BB, _TILE_V] fp32
            value = (base + bias).to(tl.bfloat16).to(tl.float32)
            if SUB > 1:
                for r in tl.static_range(WORLD):
                    dst = _peer(r, L0, L1, L2, L3)
                    tl.store(
                        dst
                        + (rows[:, None] * _GAMMA + step) * VOCAB
                        + vocab_start
                        + v[None, :],
                        value.to(tl.bfloat16),
                        mask=live[:, None],
                    )
            tok = vocab_start + v
            # markov_sample's select over the bucket's rows: one Philox call a quad of global tokens, word k to token
            # 4 q + k; the argmax where a row's temperature is 0
            vb = value  # its first NB rows: [NB, _TILE_V]
            if NB <= 8:
                vb = _first_half(vb)
            if NB <= 4:
                vb = _first_half(vb)
            if NB <= 2:
                vb = _first_half(vb)
            if NB <= 1:
                vb = _first_half(vb)
            quad = (vocab_start + v0) // 4 + tl.arange(0, _TILE_V // 4)
            zero = tl.zeros([NB, _TILE_V // 4], tl.int64)
            w0, w1, w2_, w3 = tl.philox(
                key,
                (zero + quad[None, :]).to(tl.uint32),
                (zero + rows_b[:, None]).to(tl.uint32),
                (zero + step).to(tl.uint32),
                (zero + noise_off.to(tl.int64)).to(tl.uint32),
                PHILOX,
            )
            bits = tl.interleave(tl.interleave(w0, w2_), tl.interleave(w1, w3))
            uniform = (bits.to(tl.float32) + 0.5) * _UNIFORM_SCALE
            exp_noise = -libdevice.log1p(-uniform)
            noised = vb / safe_t[:, None] - tl.log(exp_noise)
            keyv = tl.where(sampled[:, None], noised, vb)
            nan = keyv != keyv
            has_nan = tl.sum(nan.to(tl.int32), 1) > 0
            maximum = tl.max(tl.where(~nan, keyv, -float("inf")), 1)
            wins = tl.where(has_nan[:, None], nan, keyv == maximum[:, None])
            idx = tl.min(tl.where(wins, tok[None, :], _NO_INDEX), 1)
            maximum = tl.where(has_nan, float("nan"), maximum)
            best_v, best_i = _pick(best_v, best_i, maximum, idx)
        # this program's candidates to the rank's cells, then its tag
        cell1 = own + _X_CELL1 + ((par * PROGRAMS + pid) * _BB + rows_b) * 2
        _st_sys(cell1, best_v.to(tl.int32, bitcast=True))
        _st_sys(cell1 + 1, best_i)
        tl.debug_barrier()
        _st_sys(own + _X_FLAG1 + par * PROGRAMS + pid + rows_b * 0, rows_b * 0 + tag)
        # one tile a program: the step's logits into every rank's buffer after the tag (they drain behind the hop)
        if SUB == 1:
            for r in tl.static_range(WORLD):
                dst = _peer(r, L0, L1, L2, L3)
                tl.store(
                    dst
                    + (rows[:, None] * _GAMMA + step) * VOCAB
                    + vocab_start
                    + vt[None, :],
                    value.to(tl.bfloat16),
                    mask=live[:, None],
                )
        if pid == 0:
            # the rank's candidate: every program's merged, pushed to every rank
            progs = tl.arange(0, PROGRAMS)
            _wait_tags(own + _X_FLAG1 + par * PROGRAMS, progs, progs < PROGRAMS, tag)
            tl.debug_barrier()
            at = (
                own
                + _X_CELL1
                + ((par * PROGRAMS + progs[:, None]) * _BB + rows_b[None, :]) * 2
            )
            cv = _ld_sys(at).to(tl.float32, bitcast=True)
            ci = _ld_sys(at + 1)
            rv, ri = tl.reduce((cv, ci), 0, _pick)
            for r in tl.static_range(WORLD):
                peer = _peer(r, X0, X1, X2, X3)
                cell2 = peer + _X_CELL2 + ((par * 4 + rank) * _BB + rows_b) * 2
                _st_sys(cell2, rv.to(tl.int32, bitcast=True))
                _st_sys(cell2 + 1, ri)
            tl.debug_barrier()
            for r in tl.static_range(WORLD):
                peer = _peer(r, X0, X1, X2, X3)
                _st_sys(peer + _X_FLAG2 + par * 4 + rank + rows_b * 0, rows_b * 0 + tag)
        # the ranks' candidates, merged in rank order: the step's token
        rk = tl.arange(0, 4)
        _wait_tags(own + _X_FLAG2 + par * 4, rk, rk < WORLD, tag)
        tl.debug_barrier()
        m2 = (rk < WORLD)[:, None] & (rows_b >= 0)[None, :]
        at2 = (
            own
            + _X_CELL2
            + ((par * 4 + tl.where(rk < WORLD, rk, 0)[:, None]) * _BB + rows_b[None, :])
            * 2
        )
        gv = tl.where(m2, _ld_sys(at2), -8388608).to(tl.float32, bitcast=True)
        gi = tl.where(m2, _ld_sys(at2 + 1), _NO_INDEX)
        gi = gi & _NO_INDEX
        tv, ti = tl.reduce((gv, gi), 0, _pick)
        if pid == 0:
            tl.store(TOKENS + rows_b * _GAMMA + step, ti.to(tl.int64), mask=rows_b < bs)
        # the next step's previous tokens, on the dot's rows (rows past the batch: 0)
        pick_row = (rows[:, None] == rows_b[None, :]) & (rows_b < bs)[None, :]
        prev = tl.sum(tl.where(pick_row, ti.to(tl.int64)[None, :], 0), 1)
    # this program's step-logit pushes have landed everywhere: its done word in each rank's buffer; program 0 waits
    # until every rank's programs have stored theirs into this rank's
    _st_sys(
        own + _X_FENCE + pid * _BB + rows_b, rows_b
    )  # (its vmcnt(0) waits for this thread's step-logit stores)
    tl.debug_barrier()
    for r in tl.static_range(WORLD):
        peer = _peer(r, X0, X1, X2, X3)
        _st_sys(peer + _X_DONE + rank * PROGRAMS + pid + rows * 0, rows * 0 + epoch + 1)
    if pid == 0:
        dn = tl.arange(0, 4 * PROGRAMS)
        _wait_tags(own + _X_DONE, dn, dn < WORLD * PROGRAMS, epoch + 1)


class MarkovChain:
    """One rank's launches of the chain: its exchange and step-logits buffers (peer memory over the TP group's CPU
    group, or local memory when ``cpu_group`` is None: one process standing in for a rank), the launch counter, and
    the output buffers. ``step_logits`` [MAX_BS, GAMMA, vocab] bf16 is the whole-vocab buffer the fused accept reads.
    """

    def __init__(
        self,
        *,
        vocab: int,
        width: int,
        rank: int,
        world: int,
        cpu_group,
        device,
        programs: int = 256,
    ):
        assert width % (programs * TILE_V) == 0 and vocab % 4 == 0
        self.vocab, self.width, self.rank, self.world, self.programs = (
            vocab,
            width,
            rank,
            world,
            programs,
        )
        self.device = device
        logits_bytes = MAX_BS * GAMMA * vocab * 2
        xch_bytes = X_WORDS * 4
        if cpu_group is None:
            from sgl_amd_mono.common.peer import _alloc_uncached

            assert world == 1
            self._logits_addr = [_alloc_uncached(logits_bytes)]
            self._xch_addr = [_alloc_uncached(xch_bytes)]
        else:
            from sgl_amd_mono.common.peer import PeerBuffer

            self._lbuf = PeerBuffer(logits_bytes, cpu_group, rank, world, device)
            self._xbuf = PeerBuffer(xch_bytes, cpu_group, rank, world, device)
            self._logits_addr = [int(a) for a in self._lbuf.addresses.tolist()]
            self._xch_addr = [int(a) for a in self._xbuf.addresses.tolist()]
        pad = lambda a: a + [a[0]] * (4 - len(a))  # noqa: E731  (unused slots: never read)
        self.logits_ptrs = [_Ptr(a, torch.bfloat16) for a in pad(self._logits_addr)]
        self.xch_ptrs = [_Ptr(a, torch.int32) for a in pad(self._xch_addr)]
        self.own_xch = self.xch_ptrs[rank if cpu_group is not None else 0]
        self.epoch = torch.zeros(1, dtype=torch.int32, device=device)
        self.step_logits = (
            _bytes_view(
                self._logits_addr[rank if cpu_group is not None else 0],
                logits_bytes,
                device,
            )
            .view(torch.bfloat16)
            .view(MAX_BS, GAMMA, vocab)
        )
        self.tokens = torch.empty(MAX_BS * GAMMA, dtype=torch.int64, device=device)

    def run(
        self,
        *,
        base_logits,
        w1,
        w2_shard,
        anchor,
        temperatures,
        key: int,
        offset,
        vocab_start: int,
        tokens_out=None,
    ):
        """Draft ``bs`` rows' GAMMA tokens ([bs, GAMMA] int64; into ``tokens_out`` when given) and their step logits
        (``step_logits[:bs]``). ``base_logits`` [bs * GAMMA, >= width] bf16 (unit column stride); ``w2_shard``
        [width, 256] bf16 contiguous; ``anchor`` [bs] int64; ``temperatures`` [bs] fp32; ``offset`` [1] int64."""
        bs = anchor.shape[0]
        assert (
            1 <= bs <= MAX_BS
            and base_logits.shape[0] == bs * GAMMA
            and base_logits.stride(1) == 1
        )
        assert base_logits.dtype == w1.dtype == w2_shard.dtype == torch.bfloat16
        assert (
            w2_shard.shape == (self.width, RANK_DIM)
            and w2_shard.is_contiguous()
            and w1.is_contiguous()
        )
        assert temperatures.dtype == torch.float32 and offset.dtype == torch.int64
        out = self.tokens[: bs * GAMMA] if tokens_out is None else tokens_out
        _markov_chain_kernel[(self.programs,)](
            base_logits, base_logits.stride(0), w1, w2_shard, anchor, anchor.stride(0), temperatures, offset, out,
            *self.logits_ptrs, *self.xch_ptrs, self.own_xch, self.epoch, bs, vocab_start, key, self.rank,
            WIDTH=self.width, VOCAB=self.vocab, PROGRAMS=self.programs, WORLD=self.world, RANK=RANK_DIM,
            PHILOX=PHILOX_ROUNDS, NB=triton.next_power_of_2(bs), num_warps=8,
        )  # fmt: skip
        self.epoch.add_(1)  # a captured add in a graph
        return out.view(bs, GAMMA)


class _Ptr:
    """A raw device address passed to Triton as a typed pointer."""

    def __init__(self, addr: int, dtype: torch.dtype):
        self.addr, self.dtype = int(addr), dtype

    def data_ptr(self) -> int:
        return self.addr


class _DeviceBytes:
    def __init__(self, ptr, nbytes):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


def _bytes_view(ptr, nbytes, device):
    return torch.as_tensor(_DeviceBytes(ptr, nbytes), device=device)
