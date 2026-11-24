
"""Known candidate transform family, selected only with observed outcomes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np
from wdg01a.common import check,digest,encode
from wdg_c2.run_successor import Evaluation
from wdg_c7.run import HERE,learner,read
from wdg_c7.world import World

CONDITIONS=("sensor","action","joint","law_change")
MAPS=("identity",*CONDITIONS[:3])
SOURCES=("recurrence","rare","overlap","alias")


def freeze():
    return {"sha":{n:sha256((HERE/n).read_bytes()).hexdigest() for n in (
        "alignment.py","ALIGNMENT_PREREGISTRATION_KO.md","frozen.json","design.json")},
            "sources":SOURCES,"conditions":CONDITIONS,"discovery":8,"validation":12,"holdout":40}


def apply_obs(xs, condition):
    return [[*x[:2],-x[2],-x[3]] for x in xs] if condition in ("sensor","joint") else xs


def apply_answers(vals, condition):
    return [[v[1],v[0]] for v in vals] if condition in ("action","joint") else vals


def physically(rows, condition):
    xs=apply_obs([r["obs"] for r in rows],condition)
    ys=apply_answers([r["y"] for r in rows],condition)
    means=apply_answers([r["mean"] for r in rows],condition)
    if condition=="law_change":
        for i,x in enumerate(xs):
            if x[0]>0:
                ys[i]=[ys[i][1]+.12*x[1],ys[i][0]-.12*x[1]]
                means[i]=[means[i][1]+.12*x[1],means[i][0]-.12*x[1]]
    return xs,ys,means


def metrics(values, reference):
    y=np.asarray(reference)
    p=np.asarray(values)
    indices=np.arange(len(y))
    score=y[indices,p.argmax(axis=1)]
    return {"mse":float(np.mean((p-y)**2)),"payoff":float(np.mean(score)),
            "regret":float(np.mean(y.max(axis=1)-score))}


def run(world,spec,root,stamped,out,raw):
    cpu=process_time()
    rows=[world.sample("test",n,0) for n in (8,12,40)]
    cost={}; result={}
    with learner(raw) as (call,cost):
        state_hash=sha256(raw.read_bytes()).hexdigest()
        rev=call("restore",sha256=state_hash)
        for c in CONDITIONS:
            folder=out/c;folder.mkdir()
            ev=Evaluation("edison",stamped,[spec["root"],c],folder)
            ev.evaluator_sha=stamped
            def evaluate(k,selected=None):
                x,y,expect=physically(rows[k],c)
                choices=MAPS if selected is None else (selected,"identity")
                proposals={m:apply_answers(call("predict",obs=apply_obs(x,m))["values"]["prospective"],m)
                           for m in choices}
                release=ev.lock({"revision":rev},{"obs":x,"predictions":proposals,"phase":k})
                fact=ev.release(release,lambda:y if k<2 else {"samples":y,"means":expect})
                return {m:metrics(p,fact if k<2 else fact["means"]) for m,p in proposals.items()}
            first=evaluate(0)
            best=min(MAPS,key=lambda m:(first[m]["mse"],MAPS.index(m)))
            second=evaluate(1,best)
            d=second[best]["payoff"]-second["identity"]["payoff"]
            dm=second["identity"]["mse"]-second[best]["mse"]
            accepted=best!="identity" and d>=.10 and dm>=.015
            name=best if accepted else "identity"
            held=evaluate(2,name)
            result[c]={"candidate":best,"approved":accepted,"applied":name,"discovery":first,"validation":second,
                       "holdout":held,"journal":ev.registry.history()}
    return {"root":spec["root"],"kind":spec["kind"],"source_state_sha256":state_hash,"conditions":result,
            "cost":{**cost,"eval_cpu":process_time()-cpu}}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",action="store_true")
    p.add_argument("--output",type=Path)
    p.add_argument("--source",type=Path)
    a=p.parse_args()
    f=freeze()
    if a.freeze:
        print(json.dumps(f,indent=2))
        return
    check(digest(f)==digest(read(HERE/"frozen_alignment.json")),"alignment freeze drift")
    a.output.mkdir(parents=True,exist_ok=False)
    cfg=read(HERE/"design.json")
    for kind in SOURCES:
        spec=next(s for s in cfg["roots"] if s["kind"]==kind)
        root=spec["root"]
        world=World(root,kind,spec["family"])
        world.rng=np.random.default_rng(np.random.SeedSequence([root,771131]))
        folder=a.output/str(root);folder.mkdir()
        raw=a.source/str(root)/"state.json"
        result=run(world,spec,root,digest(f),folder,raw)
        (folder/"result.json").write_bytes(encode(result)+b"\n")
        print(root,kind,"COMPLETED",flush=True)


if __name__=="__main__":
    main()
