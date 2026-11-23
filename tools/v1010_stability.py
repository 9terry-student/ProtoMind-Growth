"""Finite-horizon stress audit of coupled physics beyond the linear spectrum."""
import argparse
from itertools import product
from pathlib import Path
from statistics import median

import numpy as np

from tools.v1010_common import ROOT,atomic_record
from tools.v1010_design import CENSUS_SEEDS
from tools.v1010_world import STRENGTHS,CrossAxisDynamicsSpec,CrossAxisDynamicsWorld

HORIZON = 256
PERIODS = (2,3,4)


def stress(seed,spec,null):
    patterns = [p for n in PERIODS for p in product(range(5),repeat=n)
                if all(a!=b for a,b in zip(p,p[1:]+p[:1]))]
    world = CrossAxisDynamicsWorld("ABC",seed+900000,spec,null_world=null)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed),900000]))
    starts = rng.uniform(-.8,.8,size=(3,6)).astype(np.float32)
    num = len(patterns)
    states = np.repeat(starts,num,axis=0)
    fixed = np.tile(np.array([tuple(p[i % len(p)] for i in range(12)) for p in patterns]),(3,1))
    prev = np.full(len(states),-1,dtype=np.int64)
    maxima = np.max(np.abs(states),axis=1)
    early = None
    first_nonfinite = None
    for i in range(HORIZON):
        act = fixed[:,i % 12]
        with np.errstate(over="ignore",invalid="ignore"):
            states = world.transition(states,act,prev)
        if not np.isfinite(states).all():
            first_nonfinite = i+1
            break
        maxima = np.maximum(maxima,np.max(np.abs(states),axis=1))
        if i == 15:
            early = float(maxima.max())
        prev = act
    worst=int(np.argmax(maxima))
    return dict(states_simulated_per_step=len(states),finite_through=first_nonfinite-1 if first_nonfinite else HORIZON,
                nonfinite_at=first_nonfinite,first_16_max_abs=early,max_abs=float(maxima[worst]),
                paths_exceed_abs_5=int(np.sum(maxima>5)),paths_exceed_abs_20=int(np.sum(maxima>20)),
                max_path=list(patterns[worst % num]),max_path_start=starts[worst//num])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=ROOT/"results/v1010_development/physics_stress.json")
    args=p.parse_args()
    rows=[]
    for seed in CENSUS_SEEDS:
        state={reg:{kind:stress(seed,CrossAxisDynamicsSpec(seed,reg),null) for kind,null in (
                    ("relations_on",False),("null",True))} for reg in STRENGTHS}
        rows.append(dict(seed=seed,regimes=state))
    maxima={reg:{arm:dict(max=max(w["regimes"][reg][arm]["max_abs"] for w in rows),
                       worlds_exceed_20=sum(w["regimes"][reg][arm]["paths_exceed_abs_20"]>0 for w in rows),
                       worlds_nonfinite=sum(w["regimes"][reg][arm]["nonfinite_at"] is not None for w in rows))
                 for arm in ("relations_on","null")} for reg in STRENGTHS}
    atomic_record(args.out,dict(scope="Development-only 256-step repeating non-self action cycles, periods 2-4 and three starts per seed; excludes asymptotic guarantees for hinge switching.",
                                seed_count=len(rows),maxima=maxima,rows=rows))
    print(maxima,flush=True)


if __name__=="__main__":
    main()
