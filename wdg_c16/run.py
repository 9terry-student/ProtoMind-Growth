"""Actual transfer using source checkpoints and sealed independent target evaluation."""
import argparse
from dataclasses import asdict
from pathlib import Path
from time import monotonic,process_time

import numpy as np

from wdg01a.common import check,digest,encode
from wdg_c2.run_successor import Evaluation,rejected
from wdg_c4.runtime import ROOT,RUNTIME
from wdg_c7.run import launch,read
from wdg_c13.run import guard,h,save,seal
from wdg_c16.world import FAMILIES,PATHS,ROOTS,World,design,lineage


HERE = Path(__file__).resolve().parent
BINDS = ("wdg_c16/worker.py","wdg_c16/learner.py","wdg_c14/learner.py")


def freeze():
    files = (*BINDS,"wdg_c16/run.py","wdg_c16/world.py","wdg_c16/PREREGISTRATION_KO.md",
             "wdg_c13/run.py","wdg_c7/run.py","wdg01a/common.py","wdg01a/registry.py","wdg_c2/run_successor.py",
             "wdg01b/session.py","wdg_multicore/isolation.py","wdg_multicore/contract.py","wdg_c4/runtime.py")
    return {"source":{f:h((ROOT/f).read_bytes()) for f in files},"roots":ROOTS,"runtime":{
        "python":h((RUNTIME/"portable/bin/python3.13").read_bytes()),"numpy":np.__version__,
        "numpy_bin":h(Path(np._core._multiarray_umath.__file__).read_bytes()),"bwrap":h(Path("/usr/bin/bwrap").read_bytes())}}


def outcomes(ev,w,tag,stream,paths):
    starts = w.starts(stream,len(paths))
    signs = np.random.default_rng([w.root,stream,492]).choice((-1,1),len(paths)).tolist() if w.hidden else [1]*len(paths)
    return seal(ev,tag,{"sense_starts":[w.run(x,(),s)[0] for x,s in zip(starts,signs,strict=True)],"planned_actions":paths},
                lambda:[w.run(x,p,s) for x,p,s in zip(starts,paths,signs,strict=True)])


def singles(ev,w,tag,stream,actions):
    traces = outcomes(ev,w,tag,stream,[(t,) for t in actions])
    return [{"action":a,"start":t[0],"end":t[1]} for a,t in zip(actions,traces,strict=True)]


def evaluate(ev,w,tag,call,stage,cases):
    x,yg = cases
    starts,goals = [w.sense(s) for s in x],[w.sense(y) for y in yg]
    f = call("forecast",starts=starts,goals=goals,stage=stage)

    def observe():
        data = []
        for i,(s,y) in enumerate(zip(x,goals,strict=True)):
            signs = (-1,1) if w.hidden else (1,)
            ref = [[w.run(s,p,sign) for p in PATHS] for sign in signs]
            check(all(t[0]==starts[i] for alternatives in ref for t in alternatives),"observable alias or start")
            costs = np.array([np.mean((np.array([t[-1] for t in traces])-y)**2,axis=1) for traces in ref])
            best = int(costs.mean(axis=0).argmin())
            for j,(sign,reference) in enumerate(zip(signs,ref,strict=True)):
                actual = {}
                for k,o in f.items():
                    move = o["decision"][i]
                    trace = w.run(s,PATHS[move],sign)
                    check(trace==reference[move],"actual chosen action")
                    actual[k] = {"action":list(PATHS[move]),"trace":trace,"choice":move,
                                 "cost":float(costs[j,move]),"regret":float(costs[j,move]-costs[j,best])}
                data.append({"i":i,"sign":sign,"actual":actual,"alternatives":reference})
        return data

    got = seal(ev,tag,{"starts":starts,"goals":goals,"predictions":f},observe)
    result = {k:{"mse":float(np.mean([np.mean((np.array(o["terminal"][r["i"]])-
                                         np.array([t[-1] for t in r["alternatives"]]))**2) for r in got])),
                 "regret":float(np.mean([r["actual"][k]["regret"] for r in got])),
                 "cost":float(np.mean([r["actual"][k]["cost"] for r in got]))} for k,o in f.items()}
    floor = None
    if w.hidden:
        truth = np.array([[t[-1] for t in a["alternatives"]] for a in got])
        floor = float(np.mean((truth[::2]-truth[1::2])**2)/4)
        check(all(o["mse"]>=floor-1e-10 for o in result.values()),"alias lower bound")
    if stage in ("few","more"):
        check(f["relation"]==f["sham"]==f["restored"] and result["relation"]==result["sham"]==result["restored"],
              "same-state sham and restoration")
    changes = {k:sum(a!=b for a,b in zip(f["relation"]["decision"],f[k]["decision"],strict=True))
               for k in ("blocked","wrong")} if stage in ("few","more") else {}
    return result,f,floor,changes


def trial(i,output,code):
    spec = design(i)
    src,tgt = World(spec,False),World(spec,True)
    ev = Evaluation("sensory_transfer",code,asdict(spec),output)
    ev.evaluator_sha = code
    now,cpu = monotonic(),process_time()
    with launch(BINDS,BINDS[0]) as (call,cost):
        boundary = guard(call)
        call("init",seed=int(digest(["wdg-c16",spec.root])[:15],16))
        rows = singles(ev,src,"source_train",1021,[a for a in range(5) for _ in range(16)])
        chains = outcomes(ev,src,"source_probes",1022,[(a,)*6 for a in range(4)])
        source_sha = call("learn",rows=rows,probes=chains)
        base = call("state")
        source_ptr = save(output/"source.json",base)
        check(source_ptr["sha256"]==source_sha,"donor checkpoint digest")
        old_cases = (src.starts(1828,12),src.starts(1829,12))
        before = evaluate(ev,src,"source_before",call,"archive",old_cases)
        target_cases = (tgt.starts(1928,16),tgt.starts(1929,16))
        zero = evaluate(ev,tgt,"target_zero",call,"zero",target_cases)
        probes = outcomes(ev,tgt,"target_probes",1276,[(a,)*6 for a in range(4)])
        valid = singles(ev,tgt,"target_validation",1277,[a for a in range(4) for _ in range(3)])
        small = singles(ev,tgt,"target_few",1278,[a for a in range(4) for _ in range(3)])
        request = {"probes":probes,"rows":small,"validation":valid,"stage":"few"}
        first = call("adapt",**request)
        few = evaluate(ev,tgt,"target_few_eval",call,"few",target_cases)
        restore = None
        if i==0:
            with launch(BINDS,BINDS[0],state=output/"source.json") as (other,_):
                guard(other)
                bad = rejected(lambda:other("restore",stamp="0"*64),"checkpoint hash mismatch")
                check(bad and other("restore",stamp=source_sha)==source_sha and other("state")==base,"source restore")
                check(other("adapt",**request)==first and other("state")==call("state"),"next update or RNG")
                check(other("forecast",starts=[tgt.sense(x) for x in target_cases[0]],
                            goals=[tgt.sense(y) for y in target_cases[1]],stage="few")==few[1],"restore forecasts")
            restore = {"checkpoint":source_ptr,"bad_hash_rejected":bad,"original_identity":True,
                       "rng_order_next_update":True,"predictions_and_choices":True}
        extra = singles(ev,tgt,"target_extra",1279,[a for a in range(4) for _ in range(5)])
        second = call("adapt",probes=probes,rows=extra,validation=valid,stage="more")
        more = evaluate(ev,tgt,"target_more_eval",call,"more",target_cases)
        returned = evaluate(ev,src,"source_return",call,"archive",old_cases)
        state = call("state")
        check(before==returned and state["donor"]==base["donor"],"original actual behavior or source weights")
        ptr = save(output/"state.json",state)
        system = call("cost")
    check(monotonic()-now<90 and cost["rss"]<=256*1024 and max(ptr["bytes"],source_ptr["bytes"])<=1024**2,"resource ceiling")
    return {"root":spec.root,"index":i,"family":spec.family,"lineage":lineage(spec),"status":"COMPLETED",
            "source_world":src.stamp,"target_world":tgt.stamp,"source_state":source_ptr,"state":ptr,"restoration":restore,
            "source_weights_sha":digest(base["donor"]),"stages":{"zero":zero[0],"few":few[0],"more":more[0]},
            "adaptations":{"few":first,"more":second},"action_changes":{"few":few[3],"more":more[3]},
            "swap_non_equiv":few[1]["wrong"]["terminal"]!=few[1]["relation"]["terminal"],
            "source_before":before[0],"source_return":returned[0],"alias_floor":few[2],
            "physical_steps":{"source":src.steps,"target":tgt.steps},"boundary":boundary,
            "bad_receipt_rejected":ev.probes["bad_receipt_rejected"],"journal":ev.registry.history(),
            "telemetry":cost|{"evaluator_cpu":process_time()-cpu,"operations_cpu":system,"wall_s":monotonic()-now}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--freeze",action="store_true")
    p.add_argument("--family",choices=FAMILIES)
    p.add_argument("--output",type=Path)
    p.add_argument("--recover-from",type=Path)
    a = p.parse_args()
    frozen = freeze()
    if a.freeze:
        print(encode(frozen).decode())
        return
    check(digest(frozen)==digest(read(HERE/"frozen.json")),"frozen code mismatch")
    a.output.mkdir(parents=True,exist_ok=False)
    for i,root in enumerate(ROOTS):
        if design(i).family!=a.family:
            continue
        if a.recover_from:
            previous = a.recover_from/str(root)/"result.json"
            if previous.is_file() and read(previous)["status"]=="COMPLETED":
                continue
        out = a.output/str(root)
        out.mkdir()
        try:
            result = trial(i,out,digest(frozen))
        except Exception as exc:
            result = {"root":root,"index":i,"status":"TECHNICAL_FAILURE","error":type(exc).__name__+": "+str(exc)}
        save(out/"result.json",result)
        print(root,result["status"],result.get("error",""),flush=True)


if __name__=="__main__":
    main()
