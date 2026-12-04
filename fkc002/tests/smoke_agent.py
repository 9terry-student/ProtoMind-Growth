"""Development smoke run (not a result): python -m fkc002.tests.smoke_agent WORLD BUDGET"""
import json
import sys

from fkc001.core.instances import make_prims
from fkc002.core.agent import Agent

world = sys.argv[1]
budget = float(sys.argv[2])
k, prims = make_prims(world)
ag = Agent(k, prims, seed=1104999, cfg=dict(snapshots=(1.0,)))
s = ag.run(budget)
keep = ("t", "stop_reason", "axioms", "axioms_certified", "R", "R_status", "M", "concepts", "models")
print(world, json.dumps({x: s[x] for x in keep}))
print(" tstat", s["tstat"])
print(" gaps", {x: v for x, v in s["stats"].items() if x.startswith(("gap_", "concept_", "memory", "bridge"))})
for m, L in s["levels"].items():
    print("  m", m, L["mode"], L["classes"], "cert", L["certified"], L["state"], L["gaps_by_kind"], "memo", L["memo_only"])
print(" diaglog", s["diaglog"][:8])
for a in ag.th.independent()[:12]:
    print("   ", a.origin, a.gap, a.cert, ag.bank.show(a.l), "=", ag.bank.show(a.r))
print(" concepts", [(c["name"], c["mode"], ag.bank.show(ag.bank.from_nested(c["body"]))) for c in ag.concepts])
if len(sys.argv) > 3:
    warm = Agent.from_snapshot(k, prims, ag.snaps[-1], seed=1104998)
    pr = warm.probe_level(int(sys.argv[3]), 10.0)
    print(" warm probe", pr["level"]["certified"], pr["cert_t"], pr["gaps"], "R", warm.th.cmp.status(),
          "E", pr["axioms"], pr["tstat"])
