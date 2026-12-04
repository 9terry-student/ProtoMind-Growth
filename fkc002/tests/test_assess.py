"""Evaluator regressions found by the independent code review.
Run: python -m fkc002.tests.test_assess
"""
from fkc002.evaluator.assess import rediscovery
from fkc002.tests.test_agent import constant_concept, xor_agent


def test_rediscovery_ignores_later_definitions():
    # commutativity, then B(x,y) = B(z,u), then the fold d = B(x,y): when the second law
    # arrived only commutativity was known, and AND (commutative) refutes it
    _, _, ag = xor_agent(concept_mode="fold")
    b = ag.bank
    ag.add_law(b.mk(0, (0, 1)), b.mk(0, (1, 0)), "inst", 2)
    xy = b.mk(0, (0, 1))
    body = b.mk(0, (xy, xy))
    ag.add_law(body, b.subst(body, {0: 2, 1: 3}), "inst", 4)
    constant_concept(ag)
    out = rediscovery(ag.snapshot(1.0), "XOR", "FKC2")
    assert out["sampled"] == 1
    assert out["detail"][0]["status"] == "new_model"
    assert out["contradictions"] == 0
    print("rediscovery arrival order OK")


def test_rediscovery_follows_arrival_order_across_clock_reset():
    # commutativity, A: f(f(x,x),f(x,x)) = f(y,y), then (after a probe reset the clock)
    # B: f(x,x) = f(y,y), which implies A.  When A arrived only commutativity was known.
    _, _, ag = xor_agent()
    b = ag.bank
    xx = b.mk(0, (0, 0))
    yy = b.mk(0, (1, 1))
    ag.add_law(b.mk(0, (0, 1)), b.mk(0, (1, 0)), "inst", 2)
    ag.add_law(b.mk(0, (xx, xx)), yy, "inst", 2)
    ag.add_law(xx, yy, "inst", 2)
    snap = ag.snapshot(1.0)
    for L, t, cert in zip(snap["laws"], (0.0, 1.0, 0.0), (False, True, False)):
        L["t"], L["cert"], L["gap"] = t, cert, "none"
    out = rediscovery(snap, "XOR", "FKC2")
    first = [d for d in out["detail"] if d["i"] == 1]
    assert first and first[0]["status"] == "new_model"
    assert out["contradictions"] == 0
    print("rediscovery clock reset OK")


if __name__ == "__main__":
    test_rediscovery_ignores_later_definitions()
    test_rediscovery_follows_arrival_order_across_clock_reset()
