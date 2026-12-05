# SPDX-License-Identifier: Apache-2.0
"""Ergo verify-step layer launches at 1 or 2 requests (7 or 14 rows), TP4: the gfx950
kernels in ``gfx950``.

There is no spec: the Ergo model in SGLang calls these launches directly
(``sglang.srt.models.ergo_lowb_run``), and the kernels build on that SGLang's own
device runtime (``sglang.kernels.mono.common``) and MoE routing front and experts
(``sglang.kernels.ops.moe.ergo_decode_front_gfx950``,
``sglang.kernels.ops.moe.ergo_decode_experts_gfx950``)."""
