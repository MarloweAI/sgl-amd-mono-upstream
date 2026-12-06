# SPDX-License-Identifier: Apache-2.0
"""Ergo's gfx950 layer launch: the stage plan and shared stages (``layer``), the
sliding-window and global launches (``swa_segment``, ``global_segment``), the MoE
tail (``moe_stream``), the in-launch all-reduces (``ar_stages``), the one-launch
attention front and the shared device helpers (``attn``), the guarded hand-offs (``sync``), and the draft
model's dense layer (``draft_layer``)."""
