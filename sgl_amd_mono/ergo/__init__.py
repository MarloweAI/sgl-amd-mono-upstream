# SPDX-License-Identifier: Apache-2.0
"""Ergo verify-step layer launches at 1 to 8 requests (7 to 56 rows), TP4, the DSpark
draft layer, Markov chain and sharded sampling accept: the gfx950 kernels in ``gfx950``.

There is no spec: the Ergo model in SGLang calls these launches directly, and the
kernels build on this package's device runtime (``sgl_amd_mono.common``) and on
SGLang's Ergo MoE routing front and experts
(``sglang.kernels.ops.moe.ergo_decode_front_gfx950``,
``sglang.kernels.ops.moe.ergo_decode_experts_gfx950``). The sharded accept returns the
same bits as SGLang's DSpark fused sampling accept
(``sglang.kernels.ops.speculative.dspark.fused_sampling_accept``), with the same chunking."""
