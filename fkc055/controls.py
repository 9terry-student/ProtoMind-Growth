"""Prespecified exact witness controls outside the autonomous learner."""
from copy import deepcopy
from collections import Counter
import argparse
from pathlib import Path
from random import Random

from fkc046.run import blob
from fkc047.observe import digest
from fkc053.live import pkey
from protomind_core.core import _ExperienceCoverage
from .coverage import Index
from .run import plan_for
from .source import operational, extend
from .verify import check, need, paired, source_roles


def fixtures():
    x = ["V",0]
    rules = [[[0,x],x], [[1,x],x], [[0,[0,x]],x], [[0,[1,x]],x], [[1,[0,x]],x]]
    # Distinct tool names stand for independent pure-S/K identity representations.
    # Ground equalities here are diagnostic fixtures, never learner observations.
    rng = Random(550133)
    answers = Counter()
    for _ in range(72):
        order=rng.sample(rules,len(rules))
        split=rng.randint(1,4)
        base=order[:split]
        unused=order[split]
        observations=[[[i,[j,k]],k] for i in range(2) for j in range(2) for k in range(3,6)]
        rng.shuffle(observations)
        n=rng.randint(1,4)
        idx=Index()
        for slot in range(len(base)):
            idx.bind(pkey(base[slot]),[base])
            witness=idx.factory(base,observations,n).contributes_remove(slot)
            need(witness == _ExperienceCoverage(base,observations,n).contributes_remove(slot),"active witness or first relation changed")
            answers["active_positive" if witness else "active_negative"]+=1
        for slot in range(len(base)+1):
            full=base[:slot]+[unused]+base[slot:]
            idx.bind(pkey(unused),[base])
            witness=idx.factory(full,observations,n).contributes_remove(slot)
            need(witness == _ExperienceCoverage(full,observations,n).contributes_remove(slot),"dormant insertion/removal duality failed")
            answers["dormant_positive" if witness else "dormant_negative"]+=1
        need(idx.counts["builds"]==1 and idx.counts["shared"]==idx.counts["queries"]-1,"incorrect index lifetime")
        changed=list(reversed(base))
        if changed!=base:
            idx.bind(pkey(changed[0]),[changed])
            need(idx.factory(changed, observations,n).contributes_remove(0) ==
                 _ExperienceCoverage(changed,observations,n).contributes_remove(0), "stale changing priority")
            need(idx.counts["builds"]==2,"reordered rule context reused")
        old=idx.counts["builds"]
        idx.bind(pkey(changed[0]),[changed])
        obs=list(reversed(observations))
        need(idx.factory(changed,obs,n).contributes_remove(0) ==
             _ExperienceCoverage(changed,obs,n).contributes_remove(0), "stale changing observation order")
        need(idx.counts["builds"]==old+1,"new observation ordering reused")
    need(all(answers[k]>0 for k in ("active_positive","active_negative","dormant_positive","dormant_negative")),
         "non-discriminating fixture")
    return dict(answers)


def controls(path):
    plan=plan_for("pilot")
    s=plan["seeds"][0]
    cp,sh=operational(plan,s); start=extend(cp,plan); tape=source_roles(cp)
    ident={"cohort":"pilot","seed":s,"plan_digest":digest(plan),"fkc054_checkpoint_sha256":sh}
    cold=check(path/str(s),ident,plan,"uncached",plan["comparison"],start,tape)
    hot=check(path/str(s),ident,plan,"shared",plan["comparison"],start,tape)
    paired(cold,hot)
    altered=deepcopy(hot)
    v=next(z for t in altered[1]["relations"].values() for z in t["visits"] if z["action"]=="MAINTAIN_EXPERIENCE")
    v["witness"]["experience"]["without_left_nf"]=v["witness"]["experience"]["without_right_nf"]
    try: paired(cold,altered)
    except ValueError as e: need("exact witness" in str(e),"malformed witness rejected for an unrelated reason")
    else: raise ValueError("accepted false experience difference")
    return {"exact_priority_and_observation_scope":"PASSED","coverage_cases":fixtures(),
            "malformed_exact_witness_parity":"REJECTED"}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    results=controls(a.folder)
    with a.out.open("xb") as f:f.write(blob(results)+b"\n")
    print(results,flush=True)
