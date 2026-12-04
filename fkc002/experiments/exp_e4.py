"""E4 the saturation frontier beyond the experienced arities (k=3 instances, m_max = 3).
The FKC2 agent restored from its E1 final snapshot explores m=4 then m=5 (40 s each).
Records, per arity, whether new laws were needed, how their gaps were classified, the
certification time and the evaluator's PC at m=4 and m=5.  MURSKII is inherently
non-finitely based (EVALUATOR_ONLY knowledge): no finite arity bounds its new laws."""
import time

from fkc002.core.agent import Agent as Agent2
from fkc002.experiments.common import make_prims
from fkc002.experiments.exp_e3 import e1_snapshot, pc_at

WORLDS = ["T3_021210102", "T3_000001022", "T3_012120201", "T3_010112022"]
BUDGET = 40.0


def jobs():
    return [dict(id=f"e4_{w}_s{s}", world=w, seed=1104600 + 10 * i + s, e1_seed_idx=s,
                 budget=BUDGET, cost=2 * BUDGET)
            for i, w in enumerate(WORLDS) for s in range(3)]


def run(job):
    w = job["world"]
    k, prims = make_prims(w)
    snap = e1_snapshot(w, "FKC2", job["e1_seed_idx"])
    t0 = time.process_time()
    ag = Agent2.from_snapshot(k, prims, snap, seed=job["seed"])
    restore_cpu = round(time.process_time() - t0, 3)
    restored = ag.snapshot(0.0)
    out = dict(restore_cpu=restore_cpu, pc_before={m: pc_at(restored, w, "FKC2", m) for m in (4, 5)},
               steps=[])
    for m in (4, 5):
        n0 = len(ag.th.laws)
        pr = ag.probe_level(m, job["budget"])
        after = ag.snapshot(1.0)
        new = [L for L in after["laws"][n0:] if L["origin"] != "def"]
        out["steps"].append(dict(m=m, cert_t=pr["level"]["first_cert_t"], certified=pr["level"]["certified"],
                                 gaps=pr["gaps"], new_laws=len(new),
                                 new_law_gaps=[L["gap"] for L in new][:20],
                                 R_status=after["R_status"],
                                 pc_after={mm: pc_at(after, w, "FKC2", mm) for mm in (4, 5)}))
    return out
