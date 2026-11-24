
"""Independent behavioral test of a pinned Inquiry-016 component, not full-policy replay."""
import argparse
from hashlib import sha256
import json
from math import log
import os
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory

from wdg01a.common import check,digest,encode
from wdg_c2.run_successor import Evaluation,extract,git
from wdg_c7.run import launch,read
from wdg_c8.run import HERE

PIN="d2a71958becf181fda9ee658f3d18f203f72abb8"
FILES=("inquiry_010/core.py","inquiry_014/policy.py","inquiry_015/policy.py","inquiry_016/policy.py")
ROOTS=[1000027355401+43*i for i in range(12)]


def freeze():
    return {"commit":PIN,"roots":ROOTS,"blobs":{p:sha256(git("show",PIN+":"+p)).hexdigest() for p in FILES},
            "code":{p:sha256((HERE/p).read_bytes()).hexdigest() for p in (
                "native.py","native_worker.py","noise.py","SUPPLEMENT_PREREG_KO.md")}}


def trial(root,call,ev):
    rng=Random(root)
    context=list(range(64));rng.shuffle(context)
    held=sorted(context[:24])
    fit=sorted(context[24:])
    bits=list(range(6));rng.shuffle(bits)
    mode=("rescue" if root in ROOTS[:8] else "negative")
    old=lambda x:(x>>bits[0]&1)^(x>>bits[1]&1)
    second=lambda x:(x>>bits[2]&1)^(x>>bits[3]&1)
    narrow=lambda x:bool((x>>bits[4]&1) and (x>>bits[5]&1))
    def regional(x):
        if mode=="negative":
            return second(x)
        return old(x) if narrow(x) else int(not old(x))
    def draw(xs,rule,err):
        return [[x,int(rule(x))^int(rng.random()<err)] for x in xs]
    def receive(xs,p,law):
        return ev.release(ev.lock({"revision":len(ev.registry.history())},{"inputs":xs,"forecast":p}),law)
    a=receive(fit*3,{"cold_start":.5},lambda:draw(fit*3,old,.03))
    old_forecast=call("source_fit",rows=a)
    b=receive(fit*3,old_forecast,lambda:draw(fit*3,regional,.08))
    fitted=call("adapt",rows=b,seed=root+10)
    observed=receive(held,fitted["preds"],lambda:draw(held*8,regional,.08))
    expected=receive(held,fitted["preds"],lambda:[[x,regional(x)*.84+.08,int(narrow(x))] for x in held])
    metrics={}
    for arm,p in fitted["preds"].items():
        pred=lambda x:min(.9999,max(.0001,p[x]))
        score=lambda x,y:-(y*log(pred(x))+(1-y)*log(1-pred(x)))
        metrics[arm]={"expected_logloss":mean(score(x,y) for x,y,_ in expected),
                      "observed_logloss":mean(score(x,y) for x,y in observed),
                      "narrow_logloss":mean(score(x,y) for x,y,s in expected if s) if any(s for _,_,s in expected) else None}
    return {"kind":mode,"heldout_contexts":held,"source_adapt_disjoint_from_holdout":not(set(fit)&set(held)),
            "measure":metrics,"scope":fitted["metadata"],"globally_failed_in_adapt":fitted["global_failure"],
            "old_ll":fitted["old_ll"],"null_ll":fitted["null_ll"],"snapshot":fitted["snapshot"],
            "history":ev.registry.history()}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",action="store_true")
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    f=freeze()
    if a.freeze:
        print(json.dumps(f,indent=2));return
    check(f==read(HERE/"frozen_native_execution.json"),"native freeze drift")
    a.output.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory() as d:
        payload=Path(d)/"native"
        extract(PIN,FILES,payload)
        for root in ROOTS:
            out=a.output/str(root);out.mkdir()
            e=Evaluation("edison",digest(f),["q016",root],out)
            e.evaluator_sha=digest(f)
            try:
                with launch(("wdg_c8/native_worker.py",),"wdg_c8/native_worker.py",payload=payload) as (call,cost):
                    check(call("boundary")!=os.readlink("/proc/self/ns/mnt"),"shared mount")
                    res=trial(root,call,e)
                    row={"root":root,"status":"COMPLETED","result":res,"cost":cost}
            except Exception as err:
                row={"root":root,"status":"TECHNICAL_FAILURE","reason":str(err)}
            (out/"result.json").write_bytes(encode(row)+b"\n")
            print(root,row["status"],row.get("reason",""),flush=True)


if __name__=="__main__":
    main()
