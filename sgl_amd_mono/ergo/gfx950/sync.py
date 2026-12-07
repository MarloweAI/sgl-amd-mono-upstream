# SPDX-License-Identifier: Apache-2.0
# Adapted from sgl-project/sgl-amd-mono at b444319c (Apache-2.0):
# sgl_amd_mono/common/guard.py (deadlines, the null-page stop), sgl_amd_mono/common/sync.py (``_spin``'s guarded
# loop), sgl_amd_mono/common/peer.py (``_alloc_uncached``) and sgl_amd_mono/glm53_flash/gfx950/kernel.py (the
# scalar-polled box: ``sloads``, ``signal``, ``await_box``; ``layout.py``: ``BOX_LINE``, ``BOX_WORDS``).
"""Hand-offs between the workgroups of one persistent launch (FlyDSL, gfx950).

Tags: a launch's tag is ``step * launches_per_step + layer + 1``. The host adds 1 to the step word once a step (a
captured add in a graph), so tags only grow and no word is ever reset.

Boxes: each consumer workgroup owns 128-byte lines, a word a producer. A producer drains its payload stores
(``vmcnt(0)``), then one wave stores the tag into its word of every workgroup's line. Wave 0 of a consumer polls its
own lines with scalar ``glc`` loads, which count in ``lgkmcnt`` and so never wait behind the workgroup's vector loads
(the weights it issued before the wait).

Guard: a wait that has not seen its words after ``CHECK_POLLS`` polls starts checking the 100 MHz realtime clock
against its deadline; past it the wait writes its site to the guard's error word and stops the launch with a store to
the null page. The step's first launch has its own (longer) entry deadline.

Scratch is uncached device memory (``hipDeviceMallocUncached``): consumers read at the home memory, not through the
producer XCD's L2. It is never freed (pages used uncached and then reused gave stale lines on MI355X)."""

import ctypes
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels import communication_ops_utils as comm
from aiter.ops.flydsl.kernels.tensor_shim import _to_raw
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import rocdl
from flydsl.expr.typing import T

BOX_LINE = 128  # bytes of a consumer's line
BOX_WORDS = 16  # producers a line (one s_load_dwordx16)
CHECK_POLLS = 64  # a pending wait checks its deadline this often
TICK_SHIFT = (
    8  # deadlines in 2^8 ticks of the 100 MHz clock (2.56 us), as 32-bit scalars
)
CLOCK_HZ = 100_000_000
CM_DEV = 0x10  # sc1
STOP = True  # a timed-out wait stops the launch; a test build may set False (the wait reports and gives up)

# guard words (int32)
G_STEP = 0  # the step (host-advanced)
G_DEADLINE = 1  # a wait's deadline, 2.56 us units
G_ENTRY = 2  # the step's first wait's deadline
G_ERROR = 3  # 1 + the site of the first wait that timed out
GUARD_WORDS = 8


def box_lines(producers):
    return -(-producers // BOX_WORDS)


def deadline_units(seconds):
    return int(seconds * CLOCK_HZ) >> TICK_SHIFT


def sloads(loads):
    """Scalar glc loads of [(wave-uniform address, n words)], n of 1, 2, 4, 8 or 16, issued together; the words."""
    types = [T.i32 if n == 1 else T.vec(n, T.i32) for _, n in loads]
    k = len(loads)
    asm = "\n".join(
        ["s_nop 4"]
        + [
            f"s_load_dword{'' if n == 1 else f'x{n}'} ${i}, ${k + i}, 0x0 glc"
            for i, (_, n) in enumerate(loads)
        ]
        + ["s_waitcnt lgkmcnt(0)"]
    )
    ty = types[0] if k == 1 else llvm.StructType.get_literal(types)
    res = llvm.InlineAsmOp(ty, [_to_raw(fx.Int64(a)) for a, _ in loads], asm, ",".join(["=&s"] * k + ["s"] * k),
                           has_side_effects=True).res  # fmt: skip
    words = []
    for i, (_, n) in enumerate(loads):
        v = res if k == 1 else llvm.ExtractValueOp(types[i], res, [i]).result
        words += (
            [fx.Int32(v)] if n == 1 else [fx.Int32(fx.Vector(v)[e]) for e in range(n)]
        )
    return words


def clock():
    return fx.Int64(llvm.InlineAsmOp(ir.IntegerType.get_signless(64), [], "s_memrealtime $0\ns_waitcnt lgkmcnt(0)",
                                     "=s", has_side_effects=True).res)  # fmt: skip


def stop_launch():
    """A volatile store to the null page: the runtime tears the queue down (a deliberate stop, at address 0)."""
    fx.generic_store(comm._to_ptr_global(fx.Int64(0)), fx.Int32(1), volatile=True)


@flyc.jit
def spin(load_all, pending, guard, site, limit_word):
    """Re-issue ``load_all`` until ``pending`` clears (wave-uniform), guarded by the deadline in guard word
    ``limit_word`` (``G_DEADLINE``, or ``G_ENTRY`` for the step's first wait). ``site``: this wait's number (static),
    reported on a timeout. With ``STOP`` False (a test build) a timed-out wait reports and gives up instead of stopping
    the launch."""
    v = load_all()
    t0 = fx.Int64(0)
    polls = fx.Int32(0)
    stop = fx.Int32(0)
    while pending(v) & (stop == fx.Int32(0)):
        rocdl.s_sleep(1)
        v = load_all()
        polls = polls + 1
        if (polls & (CHECK_POLLS - 1)) == fx.Int32(0):
            now = clock()
            t0 = (polls == fx.Int32(CHECK_POLLS)).select(now, t0)
            limit = sloads([(guard + fx.Int64(fx.Int32(limit_word)) * 4, 1)])[0]
            late = fx.Int32((now - t0) >> TICK_SHIFT) > limit
            stop = late.select(fx.Int32(1), fx.Int32(0))
    if stop != fx.Int32(0):
        r_g = bo.create_buffer_resource_from_addr(
            guard, num_records_bytes=GUARD_WORDS * 4
        )
        bo.buffer_store(fx.Int32(site + 1), r_g, fx.Int32(G_ERROR), cache_modifier=0x11)
        rocdl.s_waitcnt(0)
        if fx.const_expr(STOP):
            stop_launch()
    return v


def line_addr(box_base, lines_per_cta, cta, line):
    return box_base + fx.Int64((cta * lines_per_cta + line) * BOX_LINE)


def await_words(specs, tag, guard, site, limit_word=G_DEADLINE):
    """Wait (guarded) until every spec's words hold ``tag``. specs: [(wave-uniform address, n, count[, mask])]: one
    scalar load of n words (1, 2, 4, 8 or 16) a spec, of which the first ``count`` (static or wave-uniform) are
    checked, or with a static bit ``mask``, those words."""

    def load_all():
        return fx.Vector.from_elements(
            sloads([(sp[0], sp[1]) for sp in specs]), fx.Int32
        )

    def pending(v):
        acc, e = fx.Int32(0), 0
        for spec in specs:
            n, cnt = spec[1], spec[2]
            mask = spec[3] if len(spec) > 3 else None
            for q in range(n):
                d = fx.Int32(v[e + q]) ^ tag
                if mask is not None:
                    if (mask >> q) & 1:
                        acc = acc | d
                elif isinstance(cnt, int):
                    if q < cnt:
                        acc = acc | d
                else:
                    acc = acc | (fx.Int32(q) < cnt).select(d, fx.Int32(0))
            e += n
        return acc != fx.Int32(0)

    spin(load_all, pending, guard, site, limit_word)


def await_lines_vec(
    box_base,
    lines_per_cta,
    cta,
    line0,
    n_lines,
    tag,
    guard,
    site,
    lane,
    producers=None,
    limit_word=G_DEADLINE,
):
    """Wave-wide wait (guarded) until every word of lines ``line0`` .. ``line0 + n_lines - 1`` of workgroup ``cta``'s
    box holds ``tag`` (up to 16 lines; ``producers``: only these words, numbered from line ``line0``'s first): a poll
    is one vector load (lane l: 4 words of line l // 4) and a ballot, so the lines cost one round trip, not one a
    group of scalar loads."""
    assert n_lines * BOX_WORDS <= 64 * 4
    r = bo.create_buffer_resource_from_addr(line_addr(box_base, lines_per_cta, cta, line0),
                                            num_records_bytes=n_lines * BOX_LINE)  # fmt: skip
    live = lane < fx.Int32(n_lines * BOX_WORDS // 4)

    def load_all():
        return fx.Vector(bo.buffer_load(r, (lane // 4) * (BOX_LINE // 4) + (lane % 4) * 4, vec_width=4,
                                        dtype=T.i32, mask=live, cache_modifier=CM_DEV))  # fmt: skip

    # a lane's live words as 4 bits (lane l's word e is producer 4 l + e), from a static 256-bit set
    if producers is None:
        bits = fx.Int32(15)
    else:
        words = [
            sum(1 << (w % 32) for w in producers if w // 32 == i) for i in range(8)
        ]
        word = fx.Int32(0)
        for i in range(8):
            c = words[i] - (1 << 32) if words[i] >= 1 << 31 else words[i]
            word = ((lane // 8) == fx.Int32(i)).select(fx.Int32(c), word)
        bits = (word >> ((lane % 8) * 4)) & fx.Int32(15)

    def pending(v):
        bad = fx.Int32(0)
        for e in range(4):
            bad = bad | (
                ((bits >> e) & fx.Int32(1))
                & ((fx.Int32(v[e]) ^ tag) != fx.Int32(0)).select(
                    fx.Int32(1), fx.Int32(0)
                )
            )
        return fx.Int64(
            rocdl.ballot(T.i64, _to_raw(live & (bad != fx.Int32(0))))
        ) != fx.Int64(0)

    spin(load_all, pending, guard, site, limit_word)


def await_box(
    box_base, lines_per_cta, cta, words, tag, guard, site, limit_word=G_DEADLINE
):
    """Wait (guarded) until this workgroup's ``words`` = [(line, first word, count)] (static) all hold ``tag``: one
    scalar load a line."""
    specs = []
    for line, w0, cnt in words:
        n = 1 << (cnt - 1).bit_length()
        assert n <= BOX_WORDS and w0 + n <= BOX_WORDS
        specs.append(
            (line_addr(box_base, lines_per_cta, cta, line) + fx.Int64(w0 * 4), n, cnt)
        )
    await_words(specs, tag, guard, site, limit_word)


def signal(box_base, lines_per_cta, grid, word, tag, lane):
    """The calling wave stores ``tag`` into word ``word`` (a producer's) of every workgroup's lines, a lane a
    workgroup."""
    r = bo.create_buffer_resource_from_addr(
        box_base, num_records_bytes=grid * lines_per_cta * BOX_LINE
    )
    for i in range(grid // 64):
        c = lane + 64 * i
        line = c * lines_per_cta + word // BOX_WORDS
        bo.buffer_store(
            tag, r, line * (BOX_LINE // 4) + word % BOX_WORDS, cache_modifier=CM_DEV
        )


# ---------------------------------------------------------------- host: uncached scratch
_GRANULE = 2 << 20
_DEVICE_MALLOC_UNCACHED = 0x3
_RETIRED = []  # never freed (see the module docstring)


@functools.cache
def _hip():
    path = None
    with open("/proc/self/maps") as maps:
        for line in maps:
            if "libamdhip64" in line:
                path = line.split()[-1]
                break
    lib = ctypes.CDLL(path or "libamdhip64.so", mode=ctypes.RTLD_GLOBAL)
    lib.hipExtMallocWithFlags.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_size_t,
        ctypes.c_uint,
    ]
    lib.hipExtMallocWithFlags.restype = ctypes.c_int
    lib.hipMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    lib.hipMemset.restype = ctypes.c_int
    return lib


def alloc_uncached(nbytes):
    """A zeroed uncached device allocation of at least ``nbytes`` (2 MiB granules); its address."""
    size = -(-nbytes // _GRANULE) * _GRANULE
    ptr = ctypes.c_void_p()
    err = _hip().hipExtMallocWithFlags(ctypes.byref(ptr), size, _DEVICE_MALLOC_UNCACHED)
    if err:
        raise RuntimeError(f"hipExtMallocWithFlags: {err}")
    err = _hip().hipMemset(ptr, 0, size)
    if err:
        raise RuntimeError(f"hipMemset: {err}")
    _RETIRED.append(int(ptr.value))
    return int(ptr.value)
