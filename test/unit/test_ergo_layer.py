"""The Ergo layer launch's plans: every launch of a step checks, at both row counts, across its boundaries."""

import dataclasses

import pytest

from sgl_amd_mono.ergo.gfx950 import layer as L


@pytest.mark.parametrize("rows", L.ROWS)
def test_step_plans(rows):
    plans = L.step_plans(rows)
    assert sorted(plans) == list(range(L.FIRST_LAYER, L.TAIL + 1))
    names = {slot: [s.name for s in p.stages] for slot, p in plans.items()}
    # enter: no MoE tail; leave: the tail only
    assert names[L.FIRST_LAYER][0] == "qkv" and "moe_ar" not in names[L.FIRST_LAYER]
    assert names[L.TAIL] == [s.name for s in L.TAIL_STAGES]
    # the span: tail, attention, attention AR, block norm, front
    for slot in range(L.FIRST_LAYER + 1, L.TAIL):
        n = names[slot]
        assert n[: len(L.TAIL_STAGES)] == [s.name for s in L.TAIL_STAGES]
        assert n[-3:] == ["attn_ar", "block_norm", "front"]
    # both kind transitions occur inside the run (layer 3 is global, 4 sliding-window)
    kinds = [plans[s].kind for s in range(L.FIRST_LAYER, L.TAIL)]
    pairs = set(zip(kinds, kinds[1:]))
    assert (L.Kind.SWA, L.Kind.GLOBAL) in pairs and (L.Kind.GLOBAL, L.Kind.SWA) in pairs
    for p in plans.values():
        assert p.lds_words() > L.LDS_CU_WORDS // 2  # one workgroup a CU


def test_check_rejects_a_forward_wait():
    p = L.Plan(L.Kind.SWA, L.Boundary.LAYER, 7)
    p.stages[0] = dataclasses.replace(p.stages[0], waits_on=("front",))
    with pytest.raises(AssertionError, match="runs later"):
        p.check()


def test_check_rejects_an_lds_keep_across_another_owner():
    p = L.Plan(L.Kind.SWA, L.Boundary.LAYER, 14)
    i = [s.name for s in p.stages].index("route_sum")
    p.stages.insert(i, L.StageSpec("between", "another module", "prev"))
    with pytest.raises(AssertionError, match="another owner"):
        p.check()


def test_moe_stage_functions_named():
    import importlib.util

    for s in L.TAIL_STAGES[:2]:
        mod, fn = s.fn.split(":")
        assert (
            importlib.util.find_spec(mod) is not None
            and fn in open(importlib.util.find_spec(mod).origin).read()
        )


def test_global_attention_stage_named():
    import importlib.util

    s = L.ATTENTION_STAGES[L.Kind.GLOBAL][0]
    mod, fn = s.fn.split(":")
    spec = importlib.util.find_spec(mod)
    assert spec is not None and f"def {fn}(" in open(spec.origin).read()
    for rows in L.ROWS:
        assert (
            L.Plan(L.Kind.GLOBAL, L.Boundary.LAYER, rows).check().lds_words()
            >= s.lds_words
        )
