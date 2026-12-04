"""Agent-level regressions found by the independent code review.
Run: python -m fkc002.tests.test_agent
"""
from itertools import count
from unittest.mock import patch

import numpy as np

from fkc001.core.instances import make_prims
from fkc002.core.agent import Agent

COMM = ((0, 2, ("v", 0), ("v", 1)), (0, 2, ("v", 1), ("v", 0)))


def xor_agent(**cfg):
    k, prims = make_prims("XOR")
    return k, prims, Agent(k, prims, cfg=dict(snapshots=(), **cfg), seed=1)


def constant_concept(ag):
    """d = (x+y)+(x+y), constant 0 in XOR; returns (head, body)."""
    b = ag.bank
    xy = b.mk(0, (0, 1))
    body = b.mk(0, (xy, xy))
    ag._make_concept(body, 2, np.array([0]), 1.0, True)
    return ag.concepts[-1]["sym"], body


def test_folded_constant_has_no_false_countermodel():
    # E = {body(x,y) = d} proves body(x,y) = body(z,u): no model of E may violate it
    _, _, ag = xor_agent(concept_mode="fold")
    _, body = constant_concept(ag)
    other = ag.bank.subst(body, {0: 2, 1: 3})
    assert not ag._model_violates(body, other)
    print("folded constant OK")


def test_unfolded_constant_restores_and_probes_arity_one():
    k, prims, ag = xor_agent(concept_mode="unfold")
    sym, _ = constant_concept(ag)
    head = ag.bank.mk(sym, ())
    assert ag.bank.vmask[ag.th.expand(head)] <= 1        # only x0
    w = Agent.from_snapshot(k, prims, ag.snapshot(1.0), cfg=dict(snapshots=()), seed=2)
    w.probe_level(1, 0.3)
    print("unfolded constant OK")


def test_restored_agent_processes_library_and_runs():
    k, prims, ag = xor_agent()
    snap = ag.snapshot(1.0)
    assert snap["R_status"] == "COMPLETE"
    w = Agent.from_snapshot(k, prims, snap, cfg=dict(snapshots=(), library=[COMM]), seed=2)
    w.run(0.5)
    kb = w.th
    assert any(a.origin == "library" for a in kb.laws)
    if kb.cmp.complete:
        assert all(kb.cmp.joinable(a.l, a.r) for a in kb.laws)
    print("restore + library OK")


def test_unversioned_snapshot_certificate_is_not_trusted():
    # a pre-fix snapshot may carry an R labelled COMPLETE that does not follow from E
    k, prims, ag = xor_agent()
    b = ag.bank
    snap = ag.snapshot(1.0)
    del snap["cmp_version"]
    snap["R"] = [dict(lhs=b.to_nested(b.mk(0, (0, 1))), rhs=0, rule=True)]
    snap["R_status"] = "COMPLETE"
    w = Agent.from_snapshot(k, prims, snap, cfg=dict(snapshots=()), seed=2)
    wb = w.bank
    assert w.th.nf(wb.mk(0, (0, 1))) != w.th.nf(0)
    print("unversioned certificate rejected OK")


def test_compaction_respects_folded_constant():
    # E = {B(x,y) = d}: B(x,y) = B(z,u) follows, so no model of E may certify it independent
    _, _, ag = xor_agent(concept_mode="fold")
    _, body = constant_concept(ag)
    a = ag.add_law(body, ag.bank.subst(body, {0: 2, 1: 3}), "inst", 2)
    assert a is not None
    ag.compact(ag.elapsed() + 10.0)
    assert not a.indep
    print("compaction folded constant OK")


def test_sampled_streak_dies_with_completion_step():
    _, _, ag = xor_agent()
    b = ag.bank
    L = ag.levels[1]
    L.mode = "sample"
    L.zero_run = ag.cfg["sat_probes"]
    L.zv = ag._decider()
    assert ag._sampled(L)
    ag.add_law(b.mk(0, (0, 1)), b.mk(0, (1, 0)), "inst", 2)
    ag.th.cmp.run(budget_s=1.0)
    assert not ag._sampled(L)
    print("sampled streak invalidation OK")


def test_seen_normal_form_is_rechecked_after_procedure_change():
    # f(x,x) was seen under an earlier procedure; under the current one its class
    # representative no longer joins it, also when the change happens inside a slice
    _, _, ag = xor_agent(smax=1)
    b = ag.bank
    L = ag.levels[1]
    L.mode = "sample"
    c = b.mk(0, (0, 0))
    tb = ag.evaluator(1).ev(c).tobytes()
    L.seen.add(c)
    ag.th.add_bridge(b.mk(0, (0, 1)), b.mk(0, (1, 0)), 2, "memory")
    L.reps[tb] = b.mk(0, (c, c))
    L.zv = ag._decider()
    ag._sample(L, ag.elapsed() + 0.2)
    assert sum(L.g.values()) >= 1
    print("seen recheck OK")


def test_legacy_bridge_without_origin_is_memory():
    k, prims, ag = xor_agent()
    b = ag.bank
    snap = ag.snapshot(1.0)
    del snap["cmp_version"]
    snap["bridges"] = [dict(lhs=b.to_nested(b.mk(0, (0, 1))), rhs=b.to_nested(b.mk(0, (1, 0))))]
    w = Agent.from_snapshot(k, prims, snap, cfg=dict(snapshots=()), seed=2)
    assert w.th.n_bridges("memory") == 1
    print("legacy bridge OK")


def test_library_respects_test_cap_and_budget():
    assoc = ((0, 2, (0, 2, ("v", 0), ("v", 1)), ("v", 2)),
             (0, 2, ("v", 0), (0, 2, ("v", 1), ("v", 2))))
    _, _, ag = xor_agent(library=[COMM, assoc], library_max_tests=1)
    ag.library_transfer()
    assert ag.stats["library_tests"] == 1
    _, _, ag0 = xor_agent(library=[COMM, assoc])
    ag0.run(0)
    assert ag0.stats["library_tests"] == 0
    assert not any(a.origin == "library" for a in ag0.th.laws)
    print("library cap and budget OK")


def test_stagnation_continuation_resumes_probing():
    _, _, ag = xor_agent(stop_on_stagnation=False, m_max=1, cmp_slice=0.0,
                         final_cmp_s=0.0, abstraction=False, schemas=False)
    level = ag.levels[1]
    level.stagnant = 3
    level.pause_until = ag.epoch + 1
    ticks = count()
    with patch.object(ag, "elapsed", side_effect=lambda: next(ticks) / 1000):
        result = ag.run(0.1)
    assert result["first_exhausted"][1] == "STAGNATION_RECOGNIZED"
    assert result["levels"][1]["probes"] > result["probes_at_first_exhaustion"]
    assert result["stop_reason"] != "STAGNATION_RECOGNIZED"
    print("stagnation continuation OK")


if __name__ == "__main__":
    test_folded_constant_has_no_false_countermodel()
    test_unfolded_constant_restores_and_probes_arity_one()
    test_restored_agent_processes_library_and_runs()
    test_unversioned_snapshot_certificate_is_not_trusted()
    test_compaction_respects_folded_constant()
    test_sampled_streak_dies_with_completion_step()
    test_seen_normal_form_is_rechecked_after_procedure_change()
    test_legacy_bridge_without_origin_is_memory()
    test_library_respects_test_cap_and_budget()
    test_stagnation_continuation_resumes_probing()
