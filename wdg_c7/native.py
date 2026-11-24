
"""Focused preregistered WDG panels using byte-exact pinned upstream Core modules."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np
from wdg01a.common import check,digest,encode
from wdg_c2.run_successor import Evaluation,extract,git
from wdg_c7.run import HERE,launch,read

SOURCES={
    "tb":("43e48e56a97dd96674d8a29222aab78a81a6e488","inquiry_010/core.py"),
    "h":("facd15c3052b960122840b802224c9e0932aae46","p18_wdg02_h010/core.py"),
}
PINNED_EXPERIMENTS={"tb":[1000027285001,1000027285039,1000027285077,1000027285115],
                    "h":[1000027286001,1000027286039,1000027286077,1000027286115]}
TB_ARMS=("DAG-REUSE","TABLE-REUSE","RAW-GROW","FIX-BIG-A","SHUFFLE-REUSE")


def freeze():
    return {"code":{f:sha256((HERE/f).read_bytes()).hexdigest() for f in (
            "native.py","native_worker.py","NATIVE_PREREGISTRATION_KO.md","run.py")},
            "source":{k:{"commit":ref,"path":p,"blob":sha256(git("show",ref+":"+p)).hexdigest()}
                      for k,(ref,p) in SOURCES.items()},
            "roots":PINNED_EXPERIMENTS,"runner_frozen_sha":sha256((HERE/"frozen.json").read_bytes()).hexdigest()}


def lock(ev,rev,x,p,outcome):
    return ev.release(ev.lock({"revision":rev},{"inputs":x,"forecasts":p}),outcome)


def tb_trial(root,call,ev):
    rng=Random(root)
    bits=list(range(5));rng.shuffle(bits)
    a,b,c,d=bits[:4]
    components=lambda x:((x>>a&1)^(x>>b&1),(x>>c&1)^(x>>d&1))
    test_unseen=[x for x in range(32,64) if components(x)==(1,1)]
    seen_candidates=[x for x in range(32,64) if components(x)!=(1,1)]
    rng.shuffle(seen_candidates)
    test_seen=seen_candidates[:9]
    target_fit=[x for x in range(32) if components(x)!=(1,1)]
    target_validate=seen_candidates[9:]
    lead=[x for x in range(64) if x not in test_unseen+test_seen]
    def repeat(xs,n):
        rows=(xs*(1+n//len(xs)))[:n]
        rng.shuffle(rows)
        return rows
    call("tb_init",arms=TB_ARMS,live=lead,gates={"source_log_margin":float(np.log(20)),
         "source_effect":.30,"target_log_gain":.02,"rewrite_tolerance":.005})
    native_events=[]
    for action in range(4):
        train=repeat(list(range(32)) if action<2 else target_fit,64 if action<2 else 72)
        valid=repeat([x for x in lead if x>=32] if action<2 else target_validate,48)
        for validation,xs in ((False,train),(True,valid)):
            p=call("tb_block",action=action,xs=xs,validation=validation)
            simulate=lambda:[components(x)[action] if action<2 else int(sum(components(x))==1) for x in xs]
            ys=lock(ev,len(native_events),xs,p,simulate)
            native_events.append(call("tb_feed",ys=ys,validation=validation))
    ordered=test_seen+test_unseen
    out=call("tb_predict",xs=ordered)
    # XOR and OR are different laws that have exactly the same learner exposure.
    y=lock(ev,len(native_events),ordered,out,lambda:{"xor":[int(sum(components(x))==1) for x in ordered],
                                  "or":[int(any(components(x))) for x in ordered]})
    result={}
    for arm,row in out.items():
        view=row["predictions"]["end"]["2"]
        p=np.asarray(view["main"])
        result[arm]={"dependencies":view["dependencies"],"predictions":p.tolist(),
             "seen_brier":float(np.mean((p[:len(test_seen)]-y["xor"][:len(test_seen)])**2)),
             "unseen_xor_brier":float(np.mean((p[len(test_seen):]-y["xor"][len(test_seen):])**2)),
             "unseen_or_brier":float(np.mean((p[len(test_seen):]-y["or"][len(test_seen):])**2)),
             "removed_seen_brier":float(np.mean((np.asarray(view["ablate"][:len(test_seen)])-y["xor"][:len(test_seen)])**2)),
             "storage":row["storage"]}
    return {"seen":len(test_seen),"unseen":len(test_unseen),"treatment":result,"events":native_events,"label_pair":y,
            "no_train_holdout_contexts":not(set(lead)&set(ordered)),"native_no_input_concepts":True}


def h_trial(root,call,ev):
    rng=np.random.default_rng(root)
    family="smooth" if root in PINNED_EXPERIMENTS["h"][:2] else "saturating"
    signs=rng.uniform(.85,1.15,4)
    def build(stage,n,shift=False):
        x=rng.uniform(-.95,.95,(n,4)); a=rng.integers(3,size=n)
        u,v,p,q=x.T
        au=signs[0]*(p+.24*u) if family=="smooth" else np.sin(3.6*p+.55*u)
        bu=signs[1]*(v-.39*q) if family=="smooth" else np.tanh(3.4*(v-q))
        cu=signs[2]*au*bu if family=="smooth" else np.sin(2.1*au*bu+.3*q)
        if shift:
            cu=-cu+.25*p
        du=signs[3]*cu*au+.1*a if family=="smooth" else np.tanh(2.8*cu*au)+.1*a
        y=np.column_stack((dict(A=au,B=bu,C=cu,D=du)[stage],.25*u-.13*q+.04*a))
        return {"xs":x.tolist(),"actions":a.tolist(),"ys":y.tolist(),
                "next":np.clip(x+.02*a[:,None],-1,1).tolist()}
    def fit_rows(d,ys):
        return [{"x":x,"a":a,"y":y,"x_next":n} for x,a,y,n in zip(d["xs"],d["actions"],ys,d["next"],strict=True)]
    def obtain(stage,n,shift=False):
        d=build(stage,n,shift)
        p=call("h_predict",stage=stage,xs=d["xs"],actions=d["actions"])
        y=lock(ev,len(ev.registry.history()),[d["xs"],d["actions"]],p,lambda:d["ys"])
        return d,p,y
    def losses(p,y):
        z=np.asarray(y)
        return {k:np.mean((np.asarray(v)-z)**2,axis=0).tolist() for k,v in p.items()}
    call("h_init",seed=root+171)
    learned={}
    for phase,n in zip("ABCD",(72,72,55,28),strict=True):
        d,_,ys=obtain(phase,n)
        learned[phase]=call("h_learn",stage=phase,rows=fit_rows(d,ys))
    hold,p0,y0=obtain("D",64)
    legacy=losses(p0,y0)
    before=call("h_states")
    a,_,ay=obtain("C",24,True)
    b,_,by=obtain("D",20,True)
    revision=call("h_revise",challenge=fit_rows(a,ay),downstream=fit_rows(b,by))
    after=call("h_states")
    _,p,y=obtain("D",64,True)
    return {"family":family,"learned":learned,"legacy":legacy,"revised":losses(p,y),"revision":revision,
            "flat_before_equal":p0["recursive"]==p0["flattened"],"flat_after_equal":p["recursive"]==p["flattened"],
            "parents":{k:v["parents"] for k,v in before["recursive"]["state"]["nodes"].items()},
            "unrelated_d_node_preserved":before["recursive"]["state"]["nodes"]["D.1"]==after["recursive"]["state"]["nodes"]["D.1"],
            "contained_bytes":{k:len(encode(v)) for k,v in after.items()},"states":after}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",action="store_true")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    f=freeze()
    if args.freeze:
        print(json.dumps(f,indent=2))
        return
    check(f==read(HERE/"frozen_native.json"),"native freeze drift")
    args.output.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory() as temp:
        for name,roots in PINNED_EXPERIMENTS.items():
            payload=Path(temp)/name
            ref,path=SOURCES[name]
            extract(ref,[path],payload)
            for root in roots:
                folder=args.output/f"{name}-{root}"
                folder.mkdir()
                ev=Evaluation("edison",digest(f),[name,root],folder)
                ev.evaluator_sha=digest(f)
                try:
                    with launch(("wdg_c7/native_worker.py",),"wdg_c7/native_worker.py",payload=payload) as (call,cost):
                        check(call("boundary")["no_evaluator_files"],"native evaluator leak")
                        val=(tb_trial if name=="tb" else h_trial)(root,call,ev)
                        result={"status":"COMPLETED", "study":name,"root":root,"result":val,
                                "journal":ev.registry.history(),"cost":cost.copy()}
                except Exception as exc:
                    result={"status":"TECHNICAL_FAILURE","study":name,"root":root,"reason":str(exc)}
                (folder/"result.json").write_bytes(encode(result)+b"\n")
                print(name,root,result["status"],result.get("reason",""),flush=True)


if __name__=="__main__":
    main()
