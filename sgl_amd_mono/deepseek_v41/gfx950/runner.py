# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host runner and buffers of the mono decode launches."""

from __future__ import annotations

import os
import struct
from pathlib import Path

import msgspec
import torch
from aiter.ops.flydsl.kernels.tensor_shim import _preload_compiled, _run_compiled

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.plan import BLOCKS

from .attention.index_query import DIM as IQ_DIM
from .attention.index_query import HEADS as IQ_HEADS
from .attention.index_query import cp_cols
from .attention.index_query import fused as iq_fused
from .attention.plan import DATA, HEAD_DIM, KEYS, Q_RANK, TOPK, WINDOW, Dims
from .layer import (
    EG_ARGS,
    EPOCH_WORDS,
    HIDDEN,
    K1_ARGS,
    K1_CP_ARGS,
    K1_KC_ARGS,
    K2_ARGS,
    K2_GLUE_ARGS,
    K2_OF_LAYER,
    L2_ARGS,
    LAYER_ARGS,
    MAX_TOKENS,
    SEAM_ARGS,
    XL_FIRST,
    XL_LAYERS,
    XL_STEP,
    MonoBuild,
    acell_offset,
    acell_region_bytes,
    build_mono_ffn,
    build_mono_k1,
    build_mono_k2,
    build_mono_layer,
    build_mono_layers,
    fcell_offset,
    fcell_region_bytes,
    peer_half_bytes,
    scratch_bytes,
    scratch_layout,
    xl_row,
)
from .stages import engram, seam
from .stages.dims import Dims as MoeDims
from .stages.moe_shape import EXPERTS
from .stages.moe_shape import TOPK as ROUTE_TOPK
from .token_par import token_par

__all__ = [
    "BLOCKS",
    "MAX_TOKENS",
    "DSV41MonoRunner",
    "K1Weights",
    "K2Weights",
    "FFNWeights",
    "EngramWeights",
]

HC = 4
# below this many rows an ug task takes one FP4 group (``route_at``)
FINE_UG_ROWS = 7
# TP8 holds 9 FP4 groups of an expert: two a task leave 5 parts, ~240 tasks at 8 rows
# for 238 CTAs, and the CTAs with two run a second 328 KB round
FINE_UG_ROWS_TP8 = 9
# TP4's 7 rows (a DSpark block-6 verify step at one request) take one group a task too:
# 3.55 -> 3.46 ms a step serving the Tetris prompt
FINE_UG_ROWS_TP4 = 8
RECORD = DATA + 8  # a token's KV record: 576 B of data, then 8 B of scales
_LOG2E = 1.4426950408889634
# a wait's deadline until the framework sets one from its watchdog timeout
DEFAULT_DEADLINE_S = 60.0


def compile_only(launch) -> None:
    """Build the launcher without dispatching its kernels."""
    import inspect

    names = [n for n in inspect.signature(launch.func).parameters if n != "stream"]
    _preload_compiled(launch, *([0] * len(names)), torch.cuda.current_stream())


def _ensure_writable_flydsl_cache() -> None:
    """Point FlyDSL at a writable cache (aiter sets a read-only one)."""
    cur = os.environ.get("FLYDSL_RUNTIME_CACHE_DIR")
    if cur and os.access(cur, os.W_OK):
        return
    path = Path.home() / ".flydsl" / "cache"
    path.mkdir(parents=True, exist_ok=True)
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = str(path)


def _check_tensors(owner, tag: str, want: dict) -> None:
    """Raise unless each named tensor has the expected shape and dtype and is contiguous."""
    for name, (shape, dtype) in want.items():
        t = getattr(owner, name)
        if not (
            tuple(t.shape) == shape
            and t.dtype == dtype
            and t.is_contiguous()
            and t.is_cuda
        ):
            raise RuntimeError(
                f"{tag} {name}: {tuple(t.shape)} {t.dtype}, want {shape} {dtype}"
            )


def check_rows(tag: str, rows: int, device, want: dict) -> None:
    """Raise unless each (tensor, row size, dtype) is ``rows`` contiguous rows on ``device``."""
    for name, (t, size, dtype) in want.items():
        if not (
            t.dtype == dtype
            and t.numel() == rows * size
            and t.is_contiguous()
            and t.device == device
        ):
            raise RuntimeError(
                f"{tag} {name}: {tuple(t.shape)} {t.dtype} {t.device}, want {rows} x {size} {dtype}"
            )


# SWA cache slots as SGLang's backends hand them out; the kernels read the low word
SLOT_DTYPES = (torch.int32, torch.int64)


def slot_words(slot: torch.Tensor) -> int:
    """A slot's stride in int32 words."""
    return slot.element_size() // 4


def check_cache(tag: str, cache: torch.Tensor, block: int) -> None:
    """Raise unless ``cache`` is uint8 [pages, page bytes] with ``block`` records a page."""
    if not (
        cache.dtype == torch.uint8
        and cache.dim() == 2
        and cache.stride(1) == 1
        and cache.stride(0) >= block * RECORD
    ):
        raise RuntimeError(
            f"{tag}: {cache.dtype} {tuple(cache.shape)} {cache.stride()}, "
            f"want uint8 pages of {block} x {RECORD} B"
        )


def no_capture(what: str) -> None:
    """Raise inside a CUDA graph capture: builds and allocations run eagerly."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"DSv4.1 mono decode: {what} first reached inside a CUDA graph capture"
        )


class FFNWeights(msgspec.Struct):
    """One layer's FFN-launch tensors on this rank, in SGLang's loaded layout."""

    hc_ffn_fn: torch.Tensor  # [24, 4 * 5120] f32
    hc_ffn_scale: torch.Tensor  # [3] f32
    hc_ffn_base: torch.Tensor  # [24] f32
    ffn_norm: torch.Tensor  # [5120] bf16
    gate_w: torch.Tensor  # [384, 5120] bf16
    bias: torch.Tensor  # [384] f32 (e_score_correction_bias)
    w13: torch.Tensor  # [384, 2 inter, 2560] fp4x2, aiter (16, 16) shuffle
    w13_s: torch.Tensor  # its scales, aiter shuffle_scale order
    w2: torch.Tensor  # [384, 5120, inter / 2] fp4x2
    w2_s: torch.Tensor
    sgu: torch.Tensor  # shared gate_up [2 inter, 5120] e4m3, row-major
    sgu_s: torch.Tensor  # [2 inter / 32, 160] E8M0
    sw2: torch.Tensor  # shared down [5120, inter] e4m3
    sw2_s: torch.Tensor

    def check(self, tp: int, experts: int = EXPERTS) -> None:
        """Raise unless the MoE tensors have SGLang's loaded layout."""
        d, fp4, e4m3, u8 = (
            MoeDims(tp),
            torch.float4_e2m1fn_x2,
            torch.float8_e4m3fn,
            torch.uint8,
        )
        want = {
            "gate_w": ((experts, HIDDEN), torch.bfloat16),
            "bias": ((experts,), torch.float32),
            "w13": ((experts, 2 * d.inter, HIDDEN // 2), fp4),
            "w13_s": ((experts * 2 * d.inter, HIDDEN // 32), u8),
            "w2": ((experts, HIDDEN, d.inter // 2), fp4),
            "w2_s": ((experts * HIDDEN, d.down_scale_cols), u8),
            "sgu": ((2 * d.sh_inter, HIDDEN), e4m3),
            "sgu_s": ((2 * d.sh_inter // 32, HIDDEN // 32), u8),
            "sw2": ((HIDDEN, d.sh_inter), e4m3),
            "sw2_s": ((HIDDEN // 32, d.sh_inter // 32), u8),
        }
        _check_tensors(self, "MoE", want)


class K1Weights(msgspec.Struct):
    """One layer's attention-seam and attention-front tensors on this rank, as K1 reads them."""

    hc_fn: torch.Tensor  # [24, 4 * 5120] f32
    hc_scale: torch.Tensor  # [3] f32
    hc_base: torch.Tensor  # [24] f32
    norm: torch.Tensor  # [5120] input_layernorm
    wqkv: torch.Tensor  # [1792, 5120] e4m3, row-major: wq_a then wkv_a
    wqkv_s: torch.Tensor  # [56, 160] E8M0 (32 x 32 blocks)
    q_norm: torch.Tensor  # [1280] bf16
    kv_norm: torch.Tensor  # [512] bf16
    wqb: torch.Tensor  # [heads * 512, 1280] e4m3, row-major
    wqb_s: torch.Tensor  # [heads * 16, 40] E8M0
    cos_sin: torch.Tensor  # [positions, 64] f32: 32 cos, then 32 sin
    # an index source's indexer (replicated), for K1's index query; None without one
    iq_w: torch.Tensor | None = None  # wq_b [4096, 1280] e4m3
    iq_ws: torch.Tensor | None = None  # its E8M0 blocks [128, 40]
    iw_w: torch.Tensor | None = None  # weights_proj [32, 5120] bf16
    iw_scale: float = 0.0
    # an index KV source's compressor (replicated), for K1's projection with the index
    # query: wkv_gate [1024, 5120] bf16 at compress ratio 2, wkv [512, 5120] at ratio 1
    cp_w: torch.Tensor | None = None
    cp_ratio: int = 0
    # its indexer's wk, for the rest of the compressor (``kc``): [128, 512] bf16 in KC's
    # thread order (``compress.wk_order``)
    kc_wk: torch.Tensor | None = None

    def check(self, d: Dims) -> None:
        """Raise unless the attention-front tensors have K1's layout."""
        e4m3, u8, f32, bf = (
            torch.float8_e4m3fn,
            torch.uint8,
            torch.float32,
            torch.bfloat16,
        )
        want = {
            "hc_fn": ((24, HC * HIDDEN), f32),
            "hc_scale": ((3,), f32),
            "hc_base": ((24,), f32),
            "wqkv": ((1792, HIDDEN), e4m3),
            "wqkv_s": ((1792 // 32, HIDDEN // 32), u8),
            "q_norm": ((1280,), bf),
            "kv_norm": ((512,), bf),
            "wqb": ((d.heads * HEAD_DIM, 1280), e4m3),
            "wqb_s": ((d.heads * HEAD_DIM // 32, 1280 // 32), u8),
        }
        if self.iq_w is not None:
            want |= {
                "iq_w": ((IQ_HEADS * IQ_DIM, 1280), e4m3),
                "iq_ws": ((IQ_HEADS * IQ_DIM // 32, 1280 // 32), u8),
                "iw_w": ((IQ_HEADS, HIDDEN), bf),
            }
        if self.cp_w is not None:
            want["cp_w"] = ((cp_cols(self.cp_ratio), HIDDEN), bf)
        _check_tensors(self, "K1", want)
        if not (
            self.norm.shape == (HIDDEN,)
            and self.norm.is_contiguous()
            and self.norm.is_cuda
        ):
            raise RuntimeError(f"K1 norm: {tuple(self.norm.shape)}")
        cs = self.cos_sin
        if not (
            cs.dtype == f32
            and cs.dim() == 2
            and cs.shape[1] == 64
            and cs.is_contiguous()
        ):
            raise RuntimeError(
                f"K1 cos_sin: {tuple(cs.shape)} {cs.dtype}, want [positions, 64] f32"
            )


class K2Weights(msgspec.Struct):
    """One layer's attention-back tensors on this rank, as K2 reads them."""

    woa: torch.Tensor  # [G * 1024, 4096] e4m3, row-major
    woa_s: torch.Tensor  # [G * 32, 128] E8M0 (32 x 32 blocks)
    wob: torch.Tensor  # [5120, G * 1024] e4m3, row-major
    wob_s: torch.Tensor  # [160, G * 32] E8M0
    sink: torch.Tensor  # [heads] f32, this rank's
    cos_sin: torch.Tensor  # [positions, 64] f32: 32 cos, then 32 sin

    def check(self, d: Dims) -> None:
        """Raise unless the attention-back tensors have K2's layout."""
        g, e4m3, u8 = d.groups, torch.float8_e4m3fn, torch.uint8
        want = {
            "woa": ((g * 1024, d.group_k), e4m3),
            "woa_s": ((g * 32, d.group_k // 32), u8),
            "wob": ((HIDDEN, g * 1024), e4m3),
            "wob_s": ((HIDDEN // 32, g * 32), u8),
            "sink": ((d.heads,), torch.float32),
        }
        _check_tensors(self, "K2", want)
        cs = self.cos_sin
        if not (cs.dtype == torch.float32 and cs.dim() == 2 and cs.shape[1] == 64):
            raise RuntimeError(f"K2 cos_sin: {tuple(cs.shape)} {cs.dtype}")


class EngramWeights(msgspec.Struct):
    """A launch's share of a later Engram layer's projection on this rank
    (``stages.engram``): rows ``row0`` .. of this rank's rows of ``wkv`` (an N shard, all
    of K)."""

    w: torch.Tensor  # [rows, 6144] e4m3 in the GEMV's tile order (``tile_order``)
    ws: torch.Tensor  # [rows / 32, 192] E8M0 (32 x 32 blocks)
    row0: int = 0

    @property
    def tasks(self) -> int:
        return self.w.shape[0] // 16

    def check(self, tp: int) -> None:
        n = self.w.shape[0]
        if not (
            n % 32 == 0 and 0 <= self.row0 and self.row0 + n <= engram.rank_rows(tp)
        ):
            raise RuntimeError(
                f"Engram rows {self.row0} + {n} of {engram.rank_rows(tp)}"
            )
        want = {
            "w": ((n, engram.K), torch.float8_e4m3fn),
            "ws": ((n // 32, engram.K // 32), torch.uint8),
        }
        _check_tensors(self, "Engram", want)


class DSV41MonoRunner:
    """The mono decode runner of one TP rank (``group``: gloo, for the peer handle exchange).

    The route and window are the target's by default; the DSpark draft's runner has its
    own (128 experts, top-3, a FP4 group an ug task, and a window of 128 plus the block's
    keys)."""

    def __init__(
        self,
        tp: int,
        rank: int,
        group,
        device: torch.device | str = "cuda",
        experts: int = EXPERTS,
        topk: int = ROUTE_TOPK,
        ug_groups: int | None = None,
        swa_width: int = WINDOW,
        shuffled: bool = False,
    ):
        _ensure_writable_flydsl_cache()
        from sgl_amd_mono.common.peer import PeerBuffer

        self.tp, self.rank, self.group = tp, rank, group
        self.route = dict(experts=experts, topk=topk, swa_width=swa_width)
        if ug_groups not in (None, 1, 2):
            raise ValueError(
                f"ug_groups is the FP4 groups an ug task takes, 1 or 2 (None: by "
                f"width), got {ug_groups}"
            )
        self.ug_groups = ug_groups
        self.timeline_on = os.environ.get("SGLANG_AMD_MONO_TIMELINE") == "1"
        self.token_par_on = os.environ.get("SGLANG_AMD_MONO_TOKEN_PAR", "1") == "1"
        # K1 / K2 read wqkv, wq_b and wo_b in aiter's (16, 16) preshuffle
        self.shuffled = shuffled
        self.d = Dims(tp)
        dev = torch.device(device)
        if dev.index is None:
            dev = torch.device(dev.type, torch.cuda.current_device())
        self.device = dev
        self._scratch: dict = {}  # width -> its scratch's PeerBuffer
        self._seam: dict = {}  # width -> its seam state (``seam_state``)
        self._xl_tables: dict = {}  # a multi-layer launch's rows -> its device table
        self._xl_seams: dict = {}  # a run's layer buffers (``_xl_seam``, ``_xl_mids``)
        # [epoch, the guard block (deadline, error words), a mark per CTA, the MoE's counters]
        self.epoch = torch.zeros(EPOCH_WORDS, dtype=torch.int32, device=dev)
        self.fault_site, self.fault_after = guard.fault_injection(rank) or (0, 0)
        self.set_deadline(DEFAULT_DEADLINE_S)
        self.q = torch.zeros(
            MAX_TOKENS, self.d.heads, HEAD_DIM, dtype=torch.bfloat16, device=dev
        )
        # K1's outputs: the attention seam's residual and mixes
        self.res_mid = torch.zeros(
            MAX_TOKENS, HC, HIDDEN, dtype=torch.bfloat16, device=dev
        )
        self.post_a = torch.zeros(MAX_TOKENS, HC, dtype=torch.float32, device=dev)
        self.comb_a = torch.zeros(MAX_TOKENS, HC, HC, dtype=torch.float32, device=dev)
        self.pre_a = torch.zeros(MAX_TOKENS, HC, dtype=torch.float32, device=dev)
        # K2's key table, by K1 (by K2 on an index source): a slot a key, (kv_len, ntopk) a token
        self.kt = torch.zeros(MAX_TOKENS * KEYS, dtype=torch.int32, device=dev)
        self.klen = torch.zeros(2 * MAX_TOKENS, dtype=torch.int32, device=dev)
        # a window-only layer's top-k: none (K1 reads the table, ntopk is 0)
        self.no_topk = torch.zeros(MAX_TOKENS, TOPK, dtype=torch.int32, device=dev)
        self.no_topk_lens = torch.zeros(MAX_TOKENS, dtype=torch.int32, device=dev)
        # the first layer's incoming pre mix: copy 0 of the broadcast embedding
        self.first_pre = torch.zeros(MAX_TOKENS, HC, dtype=torch.float32, device=dev)
        self.first_pre[:, 0] = 1.0
        # an index source's K1 outputs, its compressor and indexer's inputs
        self.normed = torch.zeros(MAX_TOKENS, HIDDEN, dtype=torch.bfloat16, device=dev)
        self.qr = torch.zeros(MAX_TOKENS, Q_RANK, dtype=torch.bfloat16, device=dev)
        # K1's index query (``index_query``) in SGLang's index_q_rope_pack_weights_flydsl layout
        self.iq = torch.zeros(
            MAX_TOKENS, IQ_HEADS, IQ_DIM // 2, dtype=torch.int8, device=dev
        )
        self.iqs = torch.zeros(MAX_TOKENS, 1, 4, 16, 4, dtype=torch.uint8, device=dev)
        self.iw = torch.zeros(MAX_TOKENS, IQ_HEADS, dtype=torch.bfloat16, device=dev)
        # an index KV source's compressor projection: [rows, 1024] f32 at compress ratio 2,
        # [rows, 512] bf16 at ratio 1 (``cproj``)
        self._cproj = torch.zeros(MAX_TOKENS, 1024, dtype=torch.float32, device=dev)
        # an Engram layer's kv, where the layer launches before it project it (``layer(eg=)``)
        self.egkv = torch.zeros(MAX_TOKENS, engram.N, dtype=torch.bfloat16, device=dev)
        # the record an absent key reads: zero data and scales, masked anyway
        self.zero_rec = torch.zeros(1024, dtype=torch.uint8, device=dev)
        self.qk_scale = (
            torch.tensor([HEAD_DIM**-0.5 * _LOG2E], dtype=torch.float32)
            .view(torch.int32)
            .item()
        )
        # two parity halves, then the guard's flags: rank r's failed wait sets word r on every rank
        half = peer_half_bytes(tp)

        def empty_cells(b):
            """The cells start empty (``seam.attn_cell``, ``seam.ffn_cell``)."""
            for cells, size in (
                (acell_offset(tp), acell_region_bytes(tp)),
                (fcell_offset(tp), fcell_region_bytes(tp)),
            ):
                for h in range(2):
                    b[h * half + cells : h * half + cells + size].fill_(0xFF)

        self.peer = PeerBuffer(
            2 * half + guard.FLAG_BYTES, group, rank, tp, dev, init=empty_cells
        )
        self._kernels: dict = {}
        # the index sources' indexer (``enable_k2i``): the target's runner only
        self.k2i = None

    def enable_k2i(self, bound_max: int):
        """K2i's buffers and builds, for column bounds up to ``bound_max`` (the
        server's longest context: a ratio-1 source's compressed length). At a TP with a
        context-parallel band its top-k exchange too: collective, every rank calls this."""
        from .indexer.runner import CP_BAND, K2iRunner
        from .indexer.topk_one import Exchange

        no_capture("the K2i buffers")
        exchange = None
        if ("full", self.tp) in CP_BAND:
            exchange = Exchange(
                rank=self.rank, tp=self.tp, group=self.group, device=self.device
            )
        self.k2i = K2iRunner(device=self.device, bound_max=bound_max, exchange=exchange)
        return self.k2i

    def set_deadline(self, seconds: float) -> None:
        """Every wait's deadline (below the server's watchdog timeout)."""
        ticks = guard.deadline_ticks(seconds)
        lo = ticks & 0xFFFFFFFF
        self.epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
        self.epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32

    def scratch(self, tokens: int) -> torch.Tensor:
        """Return this width's scratch, allocated before graph capture: uncached (a
        one-rank ``PeerBuffer``), so the hand-offs between CTAs miss no cache, and
        zeroed."""
        from sgl_amd_mono.common.peer import PeerBuffer

        buf = self._scratch.get(tokens)
        if buf is None:
            no_capture(f"step width {tokens}")
            nbytes = scratch_bytes(
                tokens, self.tp, self.timeline_on, **self.route_at(tokens)
            )
            buf = PeerBuffer(nbytes, None, self.rank, 1, self.device)
            self._scratch[tokens] = buf
        return buf.bytes

    def new_seam_state(self, tokens: int) -> torch.Tensor:
        """A seam state of this width (``stages.seam.seam_state_layout``): the next layer's
        attention R_new, LIN and mixes' partials, as a launch's tail writes them."""
        return torch.zeros(
            seam.seam_state_bytes(tokens), dtype=torch.uint8, device=self.device
        )

    def seam_state(self, tokens: int) -> torch.Tensor:
        """This width's seam state, allocated before graph capture: a launch's tail writes
        it (``layer(nxt=)``), the next launch reads it (``layer(seamed=True)``)."""
        buf = self._seam.get(tokens)
        if buf is None:
            no_capture(f"seam state width {tokens}")
            buf = self._seam[tokens] = self.new_seam_state(tokens)
        return buf

    def _check_seam(self, state: torch.Tensor, tokens: int) -> None:
        if not (
            state.dtype == torch.uint8
            and state.is_contiguous()
            and state.numel() >= seam.seam_state_bytes(tokens)
            and state.device == self.device
        ):
            raise RuntimeError(f"seam state: {tuple(state.shape)} {state.dtype}")

    def _check_aux(self, aux: torch.Tensor, tokens: int) -> None:
        if not (
            aux.dtype == torch.bfloat16
            and aux.shape[0] >= tokens
            and aux.shape[-1] == HIDDEN
            and aux.stride(-1) == 1
            and aux.stride(0) % 8 == 0
            and aux.device == self.device
        ):
            raise RuntimeError(f"aux: {tuple(aux.shape)} {aux.stride()} {aux.dtype}")

    def seam_moves(self, tokens: int, tok_par: bool = False) -> bool:
        """Whether a reuse layer's launch at this width runs the next reuse layer's
        attention seam (``layer(nxt=)``): TP8 (the per-row MoE's), up to
        ``SEAM_MAX_TOKENS`` rows, not token parallel."""
        return self.tp == 8 and not tok_par and tokens <= seam.SEAM_MAX_TOKENS

    def chains(self, tokens: int, tok_par: bool = False) -> bool:
        """Whether a run of reuse layers at this width runs in one launch (``layers``): TP4
        and TP8, up to ``SEAM_MAX_TOKENS`` rows (the previous layer's sums run on the slice's
        threads, as the seam tail's), not token parallel. At TP8 each boundary of the run is
        the seam move, in the launch."""
        return self.tp in (4, 8) and not tok_par and tokens <= seam.SEAM_MAX_TOKENS

    def _xl_seam(self, tokens: int, i: int) -> tuple:
        """Layer i's (from 1) seam state and attention-gate outputs (post, comb, pre) in a
        TP8 multi-layer launch: a set a layer of the run, so no buffer is written twice in
        a launch, allocated before graph capture."""
        key = (tokens, i)
        got = self._xl_seams.get(key)
        if got is None:
            no_capture(f"multi-layer seam state width {tokens}")
            f32, dev = torch.float32, self.device
            got = self._xl_seams[key] = (
                self.new_seam_state(tokens),
                torch.zeros(tokens, HC, dtype=f32, device=dev),
                torch.zeros(tokens, HC, HC, dtype=f32, device=dev),
                torch.zeros(tokens, HC, dtype=f32, device=dev),
            )
        return got

    def _xl_mids(self, tokens: int, i: int) -> tuple:
        """Layer i's K1 outputs (R_new, post, comb, pre) in a TP4 multi-layer launch, a set a
        layer of the run but the last (which writes the runner's own): other CTAs read
        them, so no buffer is written twice in a launch. Allocated before graph capture."""
        key = ("mids", tokens, i)
        got = self._xl_seams.get(key)
        if got is None:
            no_capture(f"multi-layer K1 outputs width {tokens}")
            f32, dev = torch.float32, self.device
            got = self._xl_seams[key] = (
                torch.zeros(tokens, HC, HIDDEN, dtype=torch.bfloat16, device=dev),
                torch.zeros(tokens, HC, dtype=f32, device=dev),
                torch.zeros(tokens, HC, HC, dtype=f32, device=dev),
                torch.zeros(tokens, HC, dtype=f32, device=dev),
            )
        return got

    def seam_res(self, state: torch.Tensor, tokens: int) -> torch.Tensor:
        """The R_new rows [tokens, 4, 5120] bf16 of a seam state."""
        off, n = seam.seam_state_layout(tokens)["res"]
        return state[off : off + n].view(torch.bfloat16).view(tokens, HC, HIDDEN)

    def route_at(self, tokens: int) -> dict:
        """The route every launch and the scratch of this width share.

        Below ``FINE_UG_ROWS`` rows an ug task takes one FP4 group, so twice the tasks
        end closer together (ROCm/ATOM's fine ug); the draft fixes its own."""
        ug = self.ug_groups
        if ug is None:
            fine = (
                FINE_UG_ROWS_TP8
                if self.tp >= 8
                else FINE_UG_ROWS_TP4
                if self.tp == 4
                else FINE_UG_ROWS
            )
            ug = 1 if tokens < fine else 2
        return {**self.route, "ug_groups": ug}

    def timeline(self, tokens: int) -> torch.Tensor:
        """The last launch's stage marks at this width: int64 [BLOCKS, TL_POINTS],
        100 MHz ticks (SGLANG_AMD_MONO_TIMELINE=1 builds only)."""
        from sgl_amd_mono.common.stamps import TL_POINTS

        lay = scratch_layout(tokens, self.tp, True, **self.route_at(tokens))
        off, n = lay["timeline"]
        return (
            self.scratch(tokens)[off : off + n]
            .view(torch.int64)
            .view(BLOCKS, TL_POINTS)
        )

    def tok_par(self, tokens: int) -> bool:
        """Whether a target step of this width runs token parallel (``token_par``)."""
        return self.token_par_on and token_par(tokens, self.tp)

    @staticmethod
    def supports(tokens: int) -> bool:
        return 1 <= tokens <= MAX_TOKENS

    def cproj(self, rows: int, ratio: int) -> torch.Tensor:
        """K1's compressor projection of ``rows`` rows at compress ratio ``ratio``, as SGLang's
        compressor returns it: ``project_fused`` [rows, 1024] f32, or ``wkv`` [rows, 512] bf16."""
        if ratio == 2:
            return self._cproj[:rows]
        return self._cproj.view(torch.bfloat16).view(-1)[: rows * 512].view(rows, 512)

    def eg_fused(self, tokens: int, tok_par: bool) -> bool:
        """Whether a layer launch at this width projects its share of a later Engram layer's rows (all
        of the step's rows: not token parallel); else SGLang's projection does."""
        return self.supports(tokens) and not tok_par

    def cp_fused(self, tokens: int, tok_par: bool) -> bool:
        """Whether an index KV source's K1 at this width computes its compressor projection
        (with the index query, not token parallel); else SGLang's compressor does."""
        return self.iq_fused(tokens, tok_par) and not tok_par

    def iq_fused(self, tokens: int, tok_par: bool = False) -> bool:
        """Whether an index source's K1 at this width computes its index query
        (``index_query``); else SGLang's chain does, after K1."""
        return iq_fused(tokens, tok_par)

    def k1_kernel(
        self,
        tokens: int,
        fold: bool = True,
        index: bool = False,
        iq: bool = False,
        cp: int = 0,
        tok_par: bool = False,
        embed: bool = False,
    ):
        """K1 at this width; it writes K2's key table unless the layer is an index
        source (whose top-k comes after K1). ``iq``: the index query too, where
        ``iq_fused``; ``cp``: with it, an index KV source's compressor projection (its
        compress ratio). ``embed``: the first layer, on the embedding table."""
        iq = iq and self.iq_fused(tokens, tok_par)
        cp = cp if iq and not tok_par else 0
        key = (tokens, "k1", fold, index, iq, cp, tok_par, embed)
        if key not in self._kernels:
            no_capture(f"K1 width {tokens}")
            self._kernels[key] = build_mono_k1(
                MonoBuild(
                    tokens,
                    self.tp,
                    kt=not index,
                    fold=fold,
                    index=index,
                    shuffled=self.shuffled,
                    fault_site=self.fault_site,
                    fault_after=self.fault_after,
                    timeline=self.timeline_on,
                    tok_par=tok_par,
                    iq=iq,
                    embed=embed,
                    cp=cp,
                    **self.route_at(tokens),
                )
            )
        return self._kernels[key]

    def precompile(
        self,
        tokens: int,
        k1=(),
        k2=(),
        layer=(),
        ffn: bool = False,
        k2i: bool = False,
        tok_par: bool = False,
        layers=(),
    ) -> None:
        """Allocate this width's scratch and compile its launches without running them.

        K1 for each (fold, index, iq, cp) in ``k1``, K2 for each (compressed, index, glue) in
        ``k2``, the layer launch for each (fold, compressed, embed, eg) in ``layer``, the
        multi-layer launch for each (compressed, eg) in ``layers`` where the width ``chains``, the
        FFN launch, and K2i (``enable_k2i`` first)."""
        self.scratch(tokens)
        kernels = [self.k1_kernel(tokens, *v, tok_par=tok_par) for v in sorted(k1)]
        kernels += [
            self.k2_kernel(tokens, c, i, tok_par=tok_par, glue=g)
            for c, i, g in sorted(k2)
        ]
        kernels += [
            self.layer_kernel(tokens, *v, tok_par=tok_par) for v in sorted(layer)
        ]
        if self.chains(tokens, tok_par):
            kernels += [self.layers_kernel(tokens, *v) for v in sorted(layers)]
        if ffn:
            kernels.append(self.ffn_kernel(tokens))
        if k2i:
            # a producer's build keeps its block maxima too
            kernels += [self.k2i.kernel(tokens), self.k2i.kernel(tokens, blocks=True)]
            from .indexer.topk_one import TopKOne, cp_module

            if self.k2i.cp is not None and TopKOne.fits(tokens):
                # a two-level step's context-parallel builds, and its top-k module
                kernels += [
                    self.k2i.kernel(tokens, cp=True),
                    self.k2i.kernel(tokens, True, True),
                ]
                cp_module()
        for launch in kernels:
            compile_only(launch)

    def ffn_kernel(self, tokens: int):
        key = (tokens, "ffn")
        if key not in self._kernels:
            no_capture(f"FFN launch width {tokens}")
            self._kernels[key] = build_mono_ffn(
                MonoBuild(
                    tokens,
                    self.tp,
                    fault_site=self.fault_site,
                    fault_after=self.fault_after,
                    timeline=self.timeline_on,
                    **self.route_at(tokens),
                )
            )
        return self._kernels[key]

    def k2_kernel(
        self, tokens: int, compressed: bool = True, index: bool = False, tok_par=False,
        glue: int = 0,
    ):  # fmt: skip
        key = (tokens, "k2", compressed, index, tok_par, glue)
        if key not in self._kernels:
            no_capture(f"K2 width {tokens}")
            self._kernels[key] = build_mono_k2(
                MonoBuild(
                    tokens,
                    self.tp,
                    kt=True,
                    index=index,
                    compressed=compressed,
                    shuffled=self.shuffled,
                    fault_site=self.fault_site,
                    fault_after=self.fault_after,
                    timeline=self.timeline_on,
                    tok_par=tok_par,
                    glue=glue,
                    **self.route_at(tokens),
                )
            )
        return self._kernels[key]

    @staticmethod
    def _outs(M: int, residual: torch.Tensor) -> tuple:
        dev = residual.device
        return (
            torch.empty(M, HIDDEN, dtype=torch.bfloat16, device=dev),
            torch.empty_like(residual),
            torch.empty(M, HC, 1, dtype=torch.float32, device=dev),
            torch.empty(M, HC, HC, dtype=torch.float32, device=dev),
            torch.empty(M, HC, dtype=torch.float32, device=dev),
        )

    def ffn(
        self,
        w: FFNWeights,
        part: torch.Tensor,  # [M, 5120] bf16: this rank's unreduced wo_b output
        residual: torch.Tensor,  # [M, 4, 5120] bf16, after the attention seam
        post_mix: torch.Tensor,  # [M, 4, 1] f32, the attention seam's
        res_mix: torch.Tensor,  # [M, 4, 4] f32
        pre_mix: torch.Tensor,  # [M, 4] f32
        outs: tuple | None = None,
    ):
        """Run the FFN launch: attention TP reduce, FFN seam, MoE and all-reduce."""
        M = part.shape[0]
        if not self.supports(M):
            raise RuntimeError(f"DSv4.1 mono decode: {M} rows")
        bf, f32 = torch.bfloat16, torch.float32
        check_rows(
            "FFN",
            M,
            self.device,
            {
                "part": (part, HIDDEN, bf),
                "residual": (residual, HC * HIDDEN, bf),
                "post": (post_mix, HC, f32),
                "comb": (res_mix, HC * HC, f32),
                "pre": (pre_mix, HC, f32),
            },
        )
        if outs is None:
            outs = self._outs(M, residual)
        out, res_out, post_out, comb_out, pre_out = outs
        check_rows(
            "FFN",
            M,
            self.device,
            {
                "out": (out, HIDDEN, bf),
                "res_out": (res_out, HC * HIDDEN, bf),
                "post_out": (post_out, HC, f32),
                "comb_out": (comb_out, HC * HC, f32),
                "pre_out": (pre_out, HC, f32),
            },
        )
        _run_compiled(
            self.ffn_kernel(M),
            part.data_ptr(),
            residual.data_ptr(),
            post_mix.data_ptr(),
            res_mix.data_ptr(),
            pre_mix.data_ptr(),
            w.hc_ffn_fn.data_ptr(),
            w.hc_ffn_scale.data_ptr(),
            w.hc_ffn_base.data_ptr(),
            w.ffn_norm.data_ptr(),
            res_out.data_ptr(),
            post_out.data_ptr(),
            comb_out.data_ptr(),
            pre_out.data_ptr(),
            w.gate_w.data_ptr(),
            w.bias.data_ptr(),
            w.w13.data_ptr(),
            w.w13_s.data_ptr(),
            w.w2.data_ptr(),
            w.w2_s.data_ptr(),
            w.sgu.data_ptr(),
            w.sgu_s.data_ptr(),
            w.sw2.data_ptr(),
            w.sw2_s.data_ptr(),
            out.data_ptr(),
            self.scratch(M).data_ptr(),
            self.peer.local,
            self.peer.addresses.data_ptr(),
            self.rank,
            self.epoch.data_ptr(),
            torch.cuda.current_stream(),
        )
        return outs

    def _k1_args(
        self,
        w: K1Weights,
        x: torch.Tensor | None,  # [M, 5120] bf16: the prior layer's pending MoE output
        residual: torch.Tensor,  # [M, 4, 5120] bf16: its pending residual
        post: torch.Tensor | None,  # [M, 4, 1] f32: its pending FFN post mix
        comb: torch.Tensor | None,  # [M, 4, 4] f32
        pre: torch.Tensor,  # [M, 4] f32: the incoming pre mix (its FFN pre mix)
        pos: torch.Tensor,  # [>= M] int64 positions
        slot: torch.Tensor,  # [>= M] int32 or int64 SWA cache slots
        swa: torch.Tensor,  # the layer's SWA cache: uint8 [pages, page bytes]
        swa_block: int,
        keys: tuple,  # int32 [>= M, ...]: window slots, window lengths, top-k slots, top-k lengths
        index: bool = False,
        tok_par: bool = False,
        aux: torch.Tensor | None = None,  # [>= M, 5120] bf16, any row stride: a capture
        embed: tuple | None = None,  # (table [vocab, 5120] bf16, ids [M] int32 / int64)
        kc: tuple | None = None,  # ``K2iRunner.kc_args``: the source's compressor
    ):
        """K1's launch arguments by name (``K1_ARGS``, ``K1_CP_ARGS``, ``K1_KC_ARGS``),
        after the checks, and (rows, fold, iq, cp). ``embed``: the first layer, its streams each the
        token's embedding row (``residual`` None)."""
        bf, f32 = torch.bfloat16, torch.float32
        ids, ids_words = None, 0
        if embed is not None:
            table, ids = embed
            if residual is not None or x is not None:
                raise RuntimeError("K1 on the embedding takes no residual and no post")
            if not (
                table.dtype == bf
                and table.dim() == 2
                and table.shape[1] == HIDDEN
                and table.is_contiguous()
                and table.device == self.device
                # the seam's row loads take 32-bit byte offsets
                and table.numel() * 2 < 2**31
            ):
                raise RuntimeError(f"K1 embedding: {tuple(table.shape)} {table.dtype}")
            if not (
                ids.dtype in SLOT_DTYPES and ids.dim() == 1 and ids.is_contiguous()
            ):
                raise RuntimeError(f"K1 token ids: {tuple(ids.shape)} {ids.dtype}")
            ids_words = slot_words(ids)
            residual = table
        M = residual.shape[0] if ids is None else ids.shape[0]
        if not self.supports(M):
            raise RuntimeError(f"DSv4.1 mono decode: {M} rows")
        fold = x is not None
        want = {"pre": (pre, HC, f32)}
        if ids is None:
            want["residual"] = (residual, HC * HIDDEN, bf)
        if fold:
            want |= {
                "x": (x, HIDDEN, bf),
                "post": (post, HC, f32),
                "comb": (comb, HC * HC, f32),
            }
        check_rows("K1", M, self.device, want)
        if aux is not None and not (
            aux.dtype == bf
            and aux.shape[0] >= M
            and aux.shape[-1] == HIDDEN
            and aux.stride(-1) == 1
            and aux.stride(0) % 8 == 0
            and aux.device == self.device
        ):
            raise RuntimeError(f"K1 aux: {tuple(aux.shape)} {aux.stride()} {aux.dtype}")
        if not fold:  # unread: the seam takes the residual as it is
            x = post = comb = residual
        for name, t, dtypes in (
            ("positions", pos, (torch.int64,)),
            ("slots", slot, SLOT_DTYPES),
        ):
            if not (t.dtype in dtypes and t.numel() >= M and t.is_contiguous()):
                raise RuntimeError(f"K1 {name}: {tuple(t.shape)} {t.dtype}")
        check_cache("K1 SWA cache", swa, swa_block)
        for name, t, width in zip(
            ("window slots", "window lengths", "top-k slots", "top-k lengths"),
            keys,
            ((self.route["swa_width"],), None, (TOPK,), None),
        ):
            if not (
                t is not None
                and t.dtype == torch.int32
                and t.is_contiguous()
                and t.shape[0] >= M
                and (width is None or tuple(t.shape[1:]) == width)
            ):
                raise RuntimeError(
                    f"K1 {name}: "
                    + ("None" if t is None else f"{tuple(t.shape)} {t.dtype}")
                )
        swa_idx, swa_lens, topk, topk_lens = (t.data_ptr() for t in keys)
        iq = w.iq_w is not None and self.iq_fused(M, tok_par)
        iqa = (
            (w.iq_w.data_ptr(), w.iq_ws.data_ptr(), w.iw_w.data_ptr())
            if iq
            else (0, 0, 0)
        )
        iw_bits = struct.unpack("<i", struct.pack("<f", w.iw_scale))[0]
        cp = w.cp_ratio if iq and not tok_par and w.cp_w is not None else 0
        args = {
            "res_in": residual.data_ptr(),
            "pend": x.data_ptr(),
            "post_in": post.data_ptr(),
            "comb_in": comb.data_ptr(),
            "pre_in": pre.data_ptr(),
            "hc_fn": w.hc_fn.data_ptr(),
            "hc_scale": w.hc_scale.data_ptr(),
            "hc_base": w.hc_base.data_ptr(),
            "attn_w": w.norm.data_ptr(),
            "res_out": self.res_mid.data_ptr(),
            "aux_out": 0 if aux is None else aux.data_ptr(),
            "aux_stride": HIDDEN if aux is None else aux.stride(0),
            "post_out": self.post_a.data_ptr(),
            "comb_out": self.comb_a.data_ptr(),
            "pre_out": self.pre_a.data_ptr(),
            "wqkv": w.wqkv.data_ptr(),
            "wqkv_s": w.wqkv_s.data_ptr(),
            "qn_w": w.q_norm.data_ptr(),
            "kvn_w": w.kv_norm.data_ptr(),
            "wqb": w.wqb.data_ptr(),
            "wqb_s": w.wqb_s.data_ptr(),
            "cos_sin": w.cos_sin.data_ptr(),
            "pos": pos.data_ptr(),
            "slot": slot.data_ptr(),
            "slot_words": slot_words(slot),
            "swa": swa.data_ptr(),
            "swa_stride": swa.stride(0),
            "swa_block": swa_block,
            "swa_idx": swa_idx,
            "swa_lens": swa_lens,
            "topk": topk,
            "topk_lens": topk_lens,
            "kt": self.kt.data_ptr(),
            "klen": self.klen.data_ptr(),
            "q": self.q.data_ptr(),
            "normed_out": self.normed.data_ptr(),
            "qr_out": self.qr.data_ptr(),
            **dict(zip(("iq_w", "iq_ws", "iw_w"), iqa)),
            "iw_scale": iw_bits,
            "num_pos": w.cos_sin.shape[0],
            "iq_out": self.iq.data_ptr(),
            "iqs_out": self.iqs.data_ptr(),
            "iw_out": self.iw.data_ptr(),
            "cp_w": w.cp_w.data_ptr() if cp else 0,
            "cp_out": self._cproj.data_ptr(),
            # no compressor: no live rows
            **dict(zip(K1_KC_ARGS, kc if cp and kc else (0,) * len(K1_KC_ARGS))),
            "scratch": self.scratch(M).data_ptr(),
            "sym": self.peer.local,
            "peers": self.peer.addresses.data_ptr(),
            "rank": self.rank,
            "epoch": self.epoch.data_ptr(),
            "ids": 0 if ids is None else ids.data_ptr(),
            "ids_words": ids_words,
        }
        return args, M, fold, iq, cp

    def k1(
        self,
        w: K1Weights,
        x: torch.Tensor | None,  # [M, 5120] bf16: the prior layer's pending MoE output
        residual: torch.Tensor,  # [M, 4, 5120] bf16: its pending residual
        post: torch.Tensor | None,  # [M, 4, 1] f32: its pending FFN post mix
        comb: torch.Tensor | None,  # [M, 4, 4] f32
        pre: torch.Tensor,  # [M, 4] f32: the incoming pre mix (its FFN pre mix)
        pos: torch.Tensor,  # [>= M] int64 positions
        slot: torch.Tensor,  # [>= M] int32 or int64 SWA cache slots
        swa: torch.Tensor,  # the layer's SWA cache: uint8 [pages, page bytes]
        swa_block: int,
        keys: tuple,  # int32 [>= M, ...]: window slots, window lengths, top-k slots, top-k lengths
        index: bool = False,
        tok_par: bool = False,
        aux: torch.Tensor | None = None,  # [>= M, 5120] bf16, any row stride: a capture
        embed: tuple | None = None,
        kc: tuple | None = None,  # ``K2iRunner.kc_args``: the source's compressor
    ):
        """Run K1: the pending post, this layer's attention seam and the attention front.

        It writes the step's SWA KV records and K2's key table, and returns (q, residual,
        post, comb, pre) as views of the runner's buffers. ``x`` None: the residual
        arrives settled, with no post to fold in (the first layer, after an Engram
        write). ``index``: an index source, whose top-k comes after K1, so K1 writes
        ``normed`` and ``qr`` for the indexer and leaves the key table to K2.
        ``tok_par`` (``token_par``): the residual, post, comb and pre rows in and out
        are this rank's alone. ``aux`` receives the residual streams' mean for DSpark.
        ``kc``: where K1 computes an index KV source's compressor projection, the rest
        of that compressor, which K1 runs too (None: it compresses nothing)."""
        args, M, fold, iq, cp = self._k1_args(
            w, x, residual, post, comb, pre, pos, slot, swa, swa_block, keys, index,
            tok_par, aux, embed, kc,
        )  # fmt: skip
        _run_compiled(
            self.k1_kernel(M, fold, index, iq, cp, tok_par, embed is not None),
            *(args[n] for n in K1_ARGS + K1_CP_ARGS + K1_KC_ARGS),
            torch.cuda.current_stream(),
        )
        return (
            self.q[:M],
            self.res_mid[:M],
            self.post_a[:M],
            self.comb_a[:M],
            self.pre_a[:M],
        )

    def _k2_args(
        self,
        aw: K2Weights,
        w: FFNWeights,
        rows: int,
        pos: torch.Tensor,  # [>= rows] int64, K1's positions
        swa: torch.Tensor,  # the layer's SWA cache: uint8 [pages, page bytes]
        swa_block: int,
        comp: torch.Tensor | None,  # its compressed cache, the same layout
        comp_block: int,
        outs: tuple | None = None,
        slot: torch.Tensor | None = None,  # an index source's: K1's slots and keys
        keys: tuple | None = None,
        index: bool = False,
        tok_par: bool = False,
    ):
        """K2's launch arguments by name (``K2_ARGS``) and its outputs, after the checks."""
        M = rows
        if not self.supports(M):
            raise RuntimeError(f"DSv4.1 mono decode: {M} rows")
        residual = self.res_mid[:M]
        post, comb, pre = self.post_a[:M], self.comb_a[:M], self.pre_a[:M]
        if outs is None:
            outs = self._outs(M, residual)
        out, res_out, post_out, comb_out, pre_out = outs
        bf, f32 = torch.bfloat16, torch.float32
        check_rows(
            "K2",
            M,
            self.device,
            {
                "out": (out, HIDDEN, bf),
                "res_out": (res_out, HC * HIDDEN, bf),
                "post_out": (post_out, HC, f32),
                "comb_out": (comb_out, HC * HC, f32),
                "pre_out": (pre_out, HC, f32),
            },
        )
        check_cache("K2 SWA cache", swa, swa_block)
        compressed = comp is not None
        if compressed:
            check_cache("K2 compressed cache", comp, comp_block)
        else:  # unread: the window's keys only
            comp, comp_block = swa, swa_block
        if not (pos.dtype == torch.int64 and pos.numel() >= M and pos.is_contiguous()):
            raise RuntimeError(f"K2 positions: {tuple(pos.shape)} {pos.dtype}")
        if index:
            if slot is None or keys is None:
                raise RuntimeError("K2 of an index source needs K1's slots and keys")
            table = (slot, *keys)
        else:  # unread
            table = (self.klen, self.klen, self.klen, self.no_topk, self.no_topk_lens)
        slot_ptr, *key_ptrs = (t.data_ptr() for t in table)
        args = {
            "q": self.q.data_ptr(),
            "swa": swa.data_ptr(),
            "swa_stride": swa.stride(0),
            "swa_block": swa_block,
            "comp": comp.data_ptr(),
            "comp_stride": comp.stride(0),
            "comp_block": comp_block,
            "kt": self.kt.data_ptr(),
            "klen": self.klen.data_ptr(),
            "slot": slot_ptr,
            "slot_words": slot_words(table[0]),
            **dict(zip(("swa_idx", "swa_lens", "topk", "topk_lens"), key_ptrs)),
            "pos": pos.data_ptr(),
            "sink": aw.sink.data_ptr(),
            "qk_scale": self.qk_scale,
            "cos_sin": aw.cos_sin.data_ptr(),
            "woa": aw.woa.data_ptr(),
            "woa_s": aw.woa_s.data_ptr(),
            "wob": aw.wob.data_ptr(),
            "wob_s": aw.wob_s.data_ptr(),
            "zrec": self.zero_rec.data_ptr(),
            "res_in": residual.data_ptr(),
            "post_in": post.data_ptr(),
            "comb_in": comb.data_ptr(),
            "pre_in": pre.data_ptr(),
            "hc_fn": w.hc_ffn_fn.data_ptr(),
            "hc_scale": w.hc_ffn_scale.data_ptr(),
            "hc_base": w.hc_ffn_base.data_ptr(),
            "ffn_w": w.ffn_norm.data_ptr(),
            "res_out": res_out.data_ptr(),
            "post_out": post_out.data_ptr(),
            "comb_out": comb_out.data_ptr(),
            "pre_out": pre_out.data_ptr(),
            "gate_w": w.gate_w.data_ptr(),
            "bias": w.bias.data_ptr(),
            "w13": w.w13.data_ptr(),
            "w13_s": w.w13_s.data_ptr(),
            "w2": w.w2.data_ptr(),
            "w2_s": w.w2_s.data_ptr(),
            "sgu": w.sgu.data_ptr(),
            "sgu_s": w.sgu_s.data_ptr(),
            "sw2": w.sw2.data_ptr(),
            "sw2_s": w.sw2_s.data_ptr(),
            "out": out.data_ptr(),
            "scratch": self.scratch(M).data_ptr(),
            "sym": self.peer.local,
            "peers": self.peer.addresses.data_ptr(),
            "rank": self.rank,
            "epoch": self.epoch.data_ptr(),
        }
        return args, outs, compressed

    def k2(
        self,
        aw: K2Weights,
        w: FFNWeights,
        rows: int,
        pos: torch.Tensor,  # [>= rows] int64, K1's positions
        swa: torch.Tensor,  # the layer's SWA cache: uint8 [pages, page bytes]
        swa_block: int,
        comp: torch.Tensor | None,  # its compressed cache, the same layout
        comp_block: int,
        outs: tuple | None = None,
        slot: torch.Tensor | None = None,  # an index source's: K1's slots and keys
        keys: tuple | None = None,
        index: bool = False,
        tok_par: bool = False,
        glue: tuple | None = None,
    ):
        """Run K2 on K1's outputs: attention back, TP reduce, FFN seam, MoE and all-reduce.

        ``comp`` None: a window-only layer. ``index``: an index source; K2 first builds
        the key table from ``keys``, whose top-k the indexer selected after K1. ``glue``:
        (kind, its tensors and ints by name), the selection's glue K2 also runs
        (``K2iRunner.select``, ``stages.index_glue``)."""
        args, outs, compressed = self._k2_args(
            aw,
            w,
            rows,
            pos,
            swa,
            swa_block,
            comp,
            comp_block,
            outs,
            slot,
            keys,
            index,
            tok_par,
        )
        kind, gl = glue if glue is not None else (0, {})
        gargs = []
        for n in K2_GLUE_ARGS:
            v = gl.get(n, 0)
            gargs.append(v.data_ptr() if isinstance(v, torch.Tensor) else int(v))
        _run_compiled(
            self.k2_kernel(rows, compressed, index, tok_par, kind),
            *(args[n] for n in K2_ARGS),
            *gargs,
            torch.cuda.current_stream(),
        )
        return outs

    def layer_kernel(
        self,
        tokens: int,
        fold: bool = True,
        compressed: bool = True,
        embed: bool = False,
        eg: int = 0,
        tok_par: bool = False,
        seamed: bool = False,
        seam_next: bool = False,
    ):
        """A reuse layer's one launch at this width (``build_mono_layer``); ``embed``:
        the first layer, on the embedding table; ``eg``: with this many tasks of a later
        Engram layer's projection, where ``eg_fused`` (else none); ``seamed``,
        ``seam_next``: ``MonoBuild``'s."""
        eg = eg if self.eg_fused(tokens, tok_par) else 0
        key = (tokens, "layer", fold, compressed, tok_par, embed, eg, seamed, seam_next)
        if key not in self._kernels:
            no_capture(f"layer launch width {tokens}")
            self._kernels[key] = build_mono_layer(
                MonoBuild(
                    tokens,
                    self.tp,
                    kt=True,
                    fold=fold,
                    compressed=compressed,
                    shuffled=self.shuffled,
                    fault_site=self.fault_site,
                    fault_after=self.fault_after,
                    timeline=self.timeline_on,
                    tok_par=tok_par,
                    embed=embed,
                    eg=eg,
                    seamed=seamed,
                    seam_next=seam_next,
                    **self.route_at(tokens),
                )
            )
        return self._kernels[key]

    def layers_kernel(self, tokens: int, compressed: bool = True, eg: int = 0):
        """Up to ``XL_LAYERS`` consecutive reuse layers' one launch at this width
        (``build_mono_layers``); ``eg``: each layer's tasks of a later Engram layer's
        projection (0: none)."""
        key = (tokens, "layers", compressed, eg)
        if key not in self._kernels:
            no_capture(f"multi-layer launch width {tokens}")
            self._kernels[key] = build_mono_layers(
                MonoBuild(
                    tokens,
                    self.tp,
                    kt=True,
                    compressed=compressed,
                    shuffled=self.shuffled,
                    fault_site=self.fault_site,
                    fault_after=self.fault_after,
                    timeline=self.timeline_on,
                    eg=eg,
                    chain=True,
                    **self.route_at(tokens),
                )
            )
        return self._kernels[key]

    def layers(self, steps: list, outs: list) -> list:
        """Run ``len(steps)`` consecutive reuse layers in one launch (``build_mono_layers``):
        ``steps[l]`` is ``layer``'s arguments of layer l as a dict (w, aw, fw, x, residual,
        post, comb, pre, pos, slot, swa, swa_block, comp, comp_block, keys, ``aux``, and ``eg``:
        (rows, EngramWeights), every layer's share of one later Engram layer's projection, of
        equal tasks, or none); a later layer's x, residual, post, comb and pre are the layer
        before's ``outs``. Every
        layer's outputs (``outs[l]``) come from the caller, allocated before graph capture:
        the launch's argument table is built once a distinct set, outside capture. Returns
        ``outs``."""
        n = len(steps)
        moves = self.tp == 8
        if not 1 + moves <= n <= XL_LAYERS or len(outs) != n:
            raise RuntimeError(
                f"a multi-layer launch of {n} layers, {len(outs)} outputs"
            )
        k2_name = {v: k for k, v in K2_OF_LAYER.items()}
        rows, M, compressed, step, tasks = [], None, None, None, None
        for i, (st, out) in enumerate(zip(steps, outs)):
            if st["aw"].cos_sin.data_ptr() != st["w"].cos_sin.data_ptr():
                raise RuntimeError(
                    "the layer launch takes K1's rope table for K2's too"
                )
            if i > 0:
                given = (st["x"], st["residual"], st["post"], st["comb"], st["pre"])
                if any(
                    g.data_ptr() != o.data_ptr() for g, o in zip(given, outs[i - 1])
                ):
                    raise RuntimeError(
                        f"layer {i}'s inputs are not layer {i - 1}'s outputs"
                    )
            x, res, post, comb, pre = (
                st[k] for k in ("x", "residual", "post", "comb", "pre")
            )
            aux = st.get("aux")
            if moves and i > 0:
                # seamed: the layer before's tail ran this layer's seam into its state
                m0 = res.shape[0]
                state, post, comb, pre = self._xl_seam(m0, i)
                res = self.seam_res(state, m0)
                off, nb = seam.seam_state_layout(m0)["lin"]
                x = state[off : off + nb].view(torch.bfloat16).view(m0, HIDDEN)
                aux = None
            a1, m, fold, _, _ = self._k1_args(
                st["w"], x, res, post, comb, pre, st["pos"], st["slot"], st["swa"],
                st["swa_block"], st["keys"], False, False, aux,
            )  # fmt: skip
            mids = None
            if moves and i > 0:
                # its gates' outputs, which its FFN seam reads (``layer.seam_gates``)
                mids = (res, post, comb, pre)
            elif not moves and i < n - 1:
                # R_new and the gates' outputs, which its FFN seam's CTAs read: a set of its own
                mids = self._xl_mids(m, i)
            if mids is not None:
                a1 |= {
                    k: t.data_ptr()
                    for k, t in zip(
                        ("res_out", "post_out", "comb_out", "pre_out"), mids
                    )
                }
            a2, _, comp = self._k2_args(
                st["aw"], st["fw"], m, st["pos"], st["swa"], st["swa_block"],
                st["comp"], st["comp_block"], out,
            )  # fmt: skip
            if (
                not (fold and self.chains(m))
                or M not in (None, m)
                or compressed not in (None, comp)
            ):
                raise RuntimeError(
                    "a multi-layer launch: one width and kind, a post owed"
                )
            M, compressed = m, comp
            a2 |= dict.fromkeys(EG_ARGS + SEAM_ARGS + L2_ARGS, 0)
            a2 |= {"nx_aux_stride": HIDDEN, "seam_in": 0}
            if moves and i > 0:
                a2["seam_in"] = state.data_ptr()
            if moves and i < n - 1:
                # the next layer's seam into its state, its capture into its aux
                naux = steps[i + 1].get("aux")
                if naux is not None:
                    self._check_aux(naux, m)
                a2 |= {
                    "nx_aux": 0 if naux is None else naux.data_ptr(),
                    "nx_aux_stride": HIDDEN if naux is None else naux.stride(0),
                    "seam_out": self._xl_seam(m, i + 1)[0].data_ptr(),
                }
            eg = st.get("eg")
            if eg is not None:
                ex, ew = eg
                if not (
                    ex.dtype == torch.bfloat16
                    and tuple(ex.shape) == (m, engram.K)
                    and ex.is_contiguous()
                ):
                    raise RuntimeError(f"Engram rows: {tuple(ex.shape)} {ex.dtype}")
                a2 |= {
                    "eg_x": ex.data_ptr(),
                    "eg_w": ew.w.data_ptr(),
                    "eg_ws": ew.ws.data_ptr(),
                    "eg_kv": self.egkv.data_ptr(),
                    "eg_row0": ew.row0,
                }
            if tasks not in (None, eg[1].tasks if eg is not None else 0):
                raise RuntimeError(
                    "a multi-layer launch's layers project equal Engram shares"
                )
            tasks = eg[1].tasks if eg is not None else 0
            vals = {n_: a1[n_] for n_ in K1_ARGS}
            vals |= {n_: a2[k2_name.get(n_, n_)] for n_ in LAYER_ARGS[len(K1_ARGS) :]}
            if i == 0:
                step = {n_: vals[n_] for n_ in XL_STEP + XL_FIRST}
            elif any(vals[n_] != step[n_] for n_ in XL_STEP):
                raise RuntimeError(
                    "a multi-layer launch's layers share their step's keys"
                )
            # the launch passes these itself (a later layer's inputs are the persistent
            # outputs before it): a table stays the same from step to step
            vals |= dict.fromkeys(XL_STEP + (XL_FIRST if i == 0 else ()), 0)
            rows.append(xl_row(vals))
        blob = b"".join(rows)
        table = self._xl_tables.get(blob)
        if table is None:
            no_capture("a multi-layer launch's argument table")
            table = torch.frombuffer(bytearray(blob), dtype=torch.uint8).to(self.device)
            self._xl_tables[blob] = table
        _run_compiled(
            self.layers_kernel(M, compressed, tasks),
            table.data_ptr(),
            n,
            self.scratch(M).data_ptr(),
            self.peer.local,
            self.peer.addresses.data_ptr(),
            self.rank,
            self.epoch.data_ptr(),
            *(step[n_] for n_ in XL_STEP + XL_FIRST),
            torch.cuda.current_stream(),
        )
        return outs

    def layer(
        self,
        w: K1Weights,
        aw: K2Weights,
        fw: FFNWeights,
        x: torch.Tensor | None,
        residual: torch.Tensor,
        post: torch.Tensor | None,
        comb: torch.Tensor | None,
        pre: torch.Tensor,
        pos: torch.Tensor,
        slot: torch.Tensor,
        swa: torch.Tensor,
        swa_block: int,
        comp: torch.Tensor | None,
        comp_block: int,
        keys: tuple,
        outs: tuple | None = None,
        tok_par: bool = False,
        aux: torch.Tensor | None = None,
        embed: tuple | None = None,
        eg: tuple | None = None,  # (rows [M, 6144] bf16, EngramWeights)
        nxt: K1Weights | None = None,
        nxt_aux: torch.Tensor | None = None,
        seamed: bool = False,
        seam_in: torch.Tensor | None = None,
        seam_out: torch.Tensor | None = None,
    ):
        """Run a reuse layer (not an index source) in one launch: ``k1``, then ``k2`` on
        its outputs, with their arguments; returns K2's outputs. ``eg``: a later Engram
        layer's rows and this launch's share of its projection, into ``egkv``
        (``eg_fused``).

        ``nxt``: the next layer's weights; the launch ends with that layer's attention
        seam (its capture into ``nxt_aux``) into the seam state ``seam_out`` (default
        ``seam_state``), and its MoE output (K2's first output) is not written.
        ``seamed``: the previous launch ran this layer's attention seam into ``seam_in``
        (default ``seam_state``); x, residual, post, comb and pre are not read (None).
        One state may be both a launch's ``seam_in`` and its ``seam_out``."""
        if aw.cos_sin.data_ptr() != w.cos_sin.data_ptr():
            raise RuntimeError("the layer launch takes K1's rope table for K2's too")
        if seamed or nxt is not None:
            # a seamed launch's rows: its positions' (the step's, as the caller slices them)
            if seamed:
                M = pos.shape[0]
            else:
                M = residual.shape[0] if embed is None else embed[1].shape[0]
            if not self.seam_moves(M, tok_par) or (seamed and embed is not None):
                raise RuntimeError(f"seam move at width {M}, token parallel {tok_par}")
        if seamed:
            if aux is not None:
                raise RuntimeError("a seamed launch's capture is the previous launch's")
            seam_in = self.seam_state(M) if seam_in is None else seam_in
            self._check_seam(seam_in, M)
            # the seam's outputs K1 would write: R_new from the state, the others unread
            residual = self.seam_res(seam_in, M)
            off, n = seam.seam_state_layout(M)["lin"]
            x = seam_in[off : off + n].view(torch.bfloat16).view(M, HIDDEN)
            post, comb, pre = self.post_a[:M], self.comb_a[:M], self.pre_a[:M]
        a1, M, fold, _, _ = self._k1_args(
            w, x, residual, post, comb, pre, pos, slot, swa, swa_block, keys, False,
            tok_par, aux, embed,
        )  # fmt: skip
        if seamed:
            a1["res_out"] = residual.data_ptr()
        a2, outs, compressed = self._k2_args(
            aw, fw, M, pos, swa, swa_block, comp, comp_block, outs, tok_par=tok_par
        )
        a2 |= dict.fromkeys(EG_ARGS, 0)
        a2 |= dict.fromkeys(SEAM_ARGS, 0)
        a2 |= dict.fromkeys(L2_ARGS, 0)
        a2["nx_aux_stride"] = HIDDEN
        a2["seam_in"] = seam_in.data_ptr() if seamed else 0
        if nxt is not None:
            seam_out = self.seam_state(M) if seam_out is None else seam_out
            self._check_seam(seam_out, M)
            if nxt_aux is not None:
                self._check_aux(nxt_aux, M)
            a2 |= {
                "nx_aux": 0 if nxt_aux is None else nxt_aux.data_ptr(),
                "nx_aux_stride": HIDDEN if nxt_aux is None else nxt_aux.stride(0),
                "seam_out": seam_out.data_ptr(),
                # its front weights, loaded into the L2 at this launch's end
                "nx_wqkv": nxt.wqkv.data_ptr(),
                "nx_wqkv_s": nxt.wqkv_s.data_ptr(),
                "nx_wqb": nxt.wqb.data_ptr(),
                "nx_wqb_s": nxt.wqb_s.data_ptr(),
            }
        if eg is not None:
            rows, ew = eg
            if not (
                rows.dtype == torch.bfloat16
                and tuple(rows.shape) == (M, engram.K)
                and rows.is_contiguous()
            ):
                raise RuntimeError(f"Engram rows: {tuple(rows.shape)} {rows.dtype}")
            a2 |= {
                "eg_x": rows.data_ptr(),
                "eg_w": ew.w.data_ptr(),
                "eg_ws": ew.ws.data_ptr(),
                "eg_kv": self.egkv.data_ptr(),
                "eg_row0": ew.row0,
            }
        k2_name = {v: k for k, v in K2_OF_LAYER.items()}
        _run_compiled(
            self.layer_kernel(
                M,
                fold,
                compressed,
                embed is not None,
                eg[1].tasks if eg else 0,
                tok_par,
                seamed,
                nxt is not None,
            ),
            *(a1[n] for n in K1_ARGS),
            *(a2[k2_name.get(n, n)] for n in LAYER_ARGS[len(K1_ARGS) :]),
            torch.cuda.current_stream(),
        )
        return outs
