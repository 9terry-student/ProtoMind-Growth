"""Development probe (not a result): why does completion of the FKC-002 Z3 axioms stall?"""
from fkc002.core.completion import Completion
from fkc002.tests.test_completion import setup
from fkc001.evaluator import gt

k, prims, bank, w, symmap = setup("T3_012120201")
p = lambda s: gt.parse(s, bank, symmap)
AX = ["f(y,x)=f(x,y)", "f(y,f(y,x))=f(x,f(y,y))", "f(y,f(y,f(y,x)))=x",
      "f(f(x,f(x,y)),f(x,f(y,y)))=f(x,f(x,x))", "f(z,f(y,x))=f(x,f(y,z))"]
for gj in (5, 6):
    c = Completion(bank, gj_max_vars=gj)
    for i, s in enumerate(AX):
        l, r = s.split("=")
        c.add_axiom(p(l), p(r), i)
    for _ in range(6):
        st = c.run(budget_s=5)
        print("gj", gj, st, "active", len(c.active()), "passive", len(c.passive), "deferred", len(c.deferred),
              {x: c.stats[x] for x in ("activated", "ground_joinable", "redundant_active", "deferred_weight")})
        if st != "RUNNING":
            break
    for e in c.active()[:25]:
        print("   ", "R" if e.rule else "E", bank.show(e.l), "=", bank.show(e.r))
