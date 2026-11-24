"""Post-panel read-only replay of acquired histories, without selecting new questions."""
from pathlib import Path
import sys
import numpy as np
from p18_discovery_core_h013.core import Warm, Learner, digest
from p18_discovery_core_h013.study import RPC, atomic
from p18_discovery_core_h013.audit import load


def main():
    raw=Path(sys.argv[1]); out=Path(sys.argv[2])
    out.mkdir(parents=True,exist_ok=False)
    files=load(raw/"cross/COMPLETE.json")["worlds"]
    result=[]
    for name in files:
        c=load(raw/"cross"/name)
        s=load(raw/"sequential"/name)
        cf=raw/"cross"/c["attempt"]
        sf=raw/"sequential"/s["attempt"]
        warm=Warm(load(cf/"WARM.json"))
        evidence=load(cf/"EVIDENCE.json")|load(sf/"EVIDENCE.json")
        ev=RPC(out/(name.removesuffix(".json")+".jsonl"))
        try:
            ev.call("open",family=c["family"],seed=c["seed"])
            hold=ev.call("hold",n=108)["inputs"]
            rows={}
            for arm in ("E_CORE","E_ENSEMBLE","E_RANDOM","BATCH_FULL","SEQUENTIAL_FEEDBACK_RESTORE"):
                m=Learner(warm)
                forecast=[]
                for k in range(9):
                    if k:
                        m.update(evidence[arm]["rows"][k-1])
                    mu,_,ys,support,_,_=m.forecast(hold)
                    forecast.append(ev.call("score",arm=arm,prefix=k,predict=mu.tolist())["mse"])
                assert m.seal()["sha256"]==evidence[arm]["after"]
                if arm=="E_CORE":
                    rivals={n:ev.call("score",arm="CANDIDATE:"+n,predict=z.tolist())["mse"] for n,z in zip(m.modes,ys)}
                    learned=[n for n in m.modes if n in m.regressions]
                    best=min(rivals,key=rivals.get)
                    posterior={n:float(v) for n,v in zip(m.modes,support)}
                    rare=float(posterior.get("retain_archived",0))
                epochs=[j for j in range(1,9) if max(forecast[j:])<=forecast[0]-.02]
                rows[arm]={"mse_prefix":forecast,"first_sustained_threshold":min(epochs) if epochs else None,
                           "evidence_sha256":evidence[arm]["evidence_sha256"]}
        finally:
            ev.close()
        result.append({"family":c["family"],"seed":c["seed"],"histories":rows,"evaluator_best_final":best,
                       "posterior_best_final":max(posterior,key=posterior.get),"rival_loss":rivals,
                       "posterior":posterior,"archived_posterior":rare})
    atomic(out/"RIVAL_AND_PREFIX_DIAGNOSTICS.json",result)
    print(len(result),"historical worlds rescored without new acquisitions")


if __name__=="__main__":
    main()
