"""Experiment-path regressions found by the independent code review.
Run: python -m fkc002.tests.test_experiments
"""
from fkc001.core.instances import make_prims
from fkc002.core.agent import Agent
from fkc002.experiments import exp_e3


def test_e3_pc_before_measures_the_restored_agent():
    # saved with a basis of XOR (commutativity, associativity, x+x+y = y) still queued:
    # restoring completes it, so the warm agent starts exploring with a full decision procedure
    k, prims = make_prims("XOR")
    ag = Agent(k, prims, seed=1, cfg=dict(snapshots=()))
    b = ag.bank
    f = lambda x, y: b.mk(0, (x, y))
    ag.add_law(f(0, 1), f(1, 0), "inst", 2)
    ag.add_law(f(f(0, 1), 2), f(0, f(1, 2)), "inst", 3)
    ag.add_law(f(f(0, 0), 1), 1, "inst", 2)
    snap = ag.snapshot(1.0)
    assert snap["R_status"] != "COMPLETE"
    saved = exp_e3.e1_snapshot
    exp_e3.e1_snapshot = lambda world, agent, s: snap
    try:
        out = exp_e3.run(dict(world="XOR", agent="FKC2", state="warm", seed=2, e1_seed_idx=0, budget=0.5))
    finally:
        exp_e3.e1_snapshot = saved
    assert out["pc_before"] == 1.0
    print("e3 pc_before OK")


if __name__ == "__main__":
    test_e3_pc_before_measures_the_restored_agent()
