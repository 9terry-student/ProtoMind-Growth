"""Reproduction of a non-scoring pilot-only probe. No mature data or learner mutations."""
from collections import Counter
from functools import lru_cache
from fkc045 import verify as V
from fkc053.verify import need
from fkc077.space import X
from fkc077.retrospective.splits import enter
from fkc080.coverage import assigned
from fkc080.future import sealed_bank
from fkc080.run import plan_for
from fkc080.schema import Archive,C


def pilot():
    p=plan_for("pilot");r=sealed_bank(p)["results"][1];need(r["seed"]==54007,"only the richer calibration history")
    _,cp,history=assigned(p,r["seed"]);book=Archive(p,cp,history)

    @lru_cache(None)
    def run(t):
        y,seq=C.rewrite_with_trace(V.J(t),book.native,max_steps=6,rule_index=book.index)
        u=t
        for h in seq:
            step=book.reference.step(u);need(step,"priority")
            u,i,path=step
            need(h["law_idx"]==i and tuple(h["path"])==path,"priority step")
        need(u==V.T(y),"output disagreement")
        return u

    s=Counter();truth=Counter()
    for h in r["cases"]:
        lhs=enter(V.T(h["D"]),V.T(h["E"]));truth[bool(h["all_spellings"]),run(lhs)==X]+=1
        for k,q in h["all_spellings"].items():
            s[tuple(run(V.T(h[role]))==run(V.T(q[role])) for role in ["D","E"])]+=1
    return s,truth


if __name__=="__main__":print(pilot())
