"""World-paired development analysis and original artifact validation."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_pair(a,b,rng,n=4000):
    a,b=np.asarray(a),np.asarray(b)
    d=a-b
    effect=float(d.mean())
    low,high=np.quantile(rng.choice(d,(n,len(d)),replace=True).mean(axis=1),[.025,.975])
    return {"left":float(a.mean()),"right":float(b.mean()),"delta":effect,"n_worlds":len(d),
            "ci95":[float(low),float(high)],"p":float(wilcoxon(d).pvalue) if np.any(d) else 1.,
            "wins_left_lower":int(np.sum(d<0)),"ties":int(np.sum(d==0)),
            "d_z":None if d.std(ddof=1)==0 else float(effect/d.std(ddof=1))}


def validate(path, protocol):
    protocol_worlds={f"{family}_{seed}" for family,seeds in protocol["families"].items() for seed in seeds}
    phase1_worlds={v for v in protocol_worlds if v.startswith(("R1_","R2_"))}
    summary={}
    cases={}
    for i in (1,2,3):
        folder=path/f"phase{i}"
        info=read(folder/"COMPLETE.json")
        assert set(info["worlds"])==(phase1_worlds if i in (1,2) else protocol_worlds-phase1_worlds)
        counts=Counter()
        for name in info["worlds"]:
            receipt=read(folder/(name+".json"))
            assert receipt["fingerprint"]==info["fingerprint"]
            attempt=folder/receipt["attempt"]
            for n,hash_value in receipt["artifacts"].items():
                assert hashlib.sha256((attempt/n).read_bytes()).hexdigest()==hash_value
            state=receipt["result"]
            if i!=1:
                cases[name]=state
                assert set(state["arms"])==set(protocol["core_arms"])|set(protocol["rivals"])
            else:
                assert set(state["arms"])==set(protocol["core_arms"][:5])
            last=None
            locked_forecast_this_world=False
            actions={}
            old_hash=None
            for line in (attempt/"EXCHANGE.jsonl").read_text().splitlines():
                row=json.loads(line)
                event,d=row["event"],row["data"]
                counts[event]+=1
                if event in ("lock","request"):
                    assert last is None
                    req=d["request"]
                    can=json.dumps(req,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
                    assert d["sha256"]==hashlib.sha256(can).hexdigest()
                    assert (event=="lock")== (req["op"] in ("score","act"))
                    if req["op"]=="act":
                        verify=actions.get(req["id"])
                        if verify is not None:
                            assert req["decision"]["x"]==verify
                        counts["locked_actions"]+=1
                    if req["op"]=="stage" and req["stage"]=="D":
                        assert locked_forecast_this_world
                    if req["op"]=="score":
                        counts["locked_holdouts"]+=1
                        locked_forecast_this_world=True
                    last=(d["seq"],req)
                elif event=="response":
                    assert last and d["seq"]==last[0] and d["response"]["ok"]
                    if last[1]["op"]=="goal_start":
                        actions[last[1]["id"]]=d["response"]["data"]["x"]
                    if last[1]["op"]=="act":
                        actions[last[1]["id"]]=d["response"]["data"]["x"]
                    last=None
                elif event=="continuity":
                    if old_hash is not None:
                        assert old_hash==d["before"]
                    old_hash=d["after"]
            assert last is None
            if i in (1,3):
                assert old_hash==state["C_checkpoint"]
            else:
                prior=read(path/"phase1"/(name+".json"))["result"]
                assert state["C_checkpoint"]==prior["C_checkpoint"] and state["D_data"]==prior["D_data"]
                assert all(v==state["arms"][arm] for arm,v in prior["arms"].items())
            for arm in ("RECURSIVE_FULL","C_NODE_PRE_BLOCK","C_NODE_POST_BLOCK","C_NODE_RESTORE","ATOMIC_ONLY"):
                r=state["arms"][arm]
                assert r["fork"]==state["C_checkpoint"] and r["d_obs"]==state["D_data"]
            a=state["arms"]
            assert a["C_NODE_RESTORE"]["after"]==a["RECURSIVE_FULL"]["after"]
            assert a["C_NODE_RESTORE"]["mse"]==a["RECURSIVE_FULL"]["mse"]
            if i!=1:
                assert abs(a["FLATTENED_EQUIVALENT"]["mse"]-a["RECURSIVE_FULL"]["mse"])<1e-12
                assert a["FLATTENED_EQUIVALENT"]["action_traces"]==a["RECURSIVE_FULL"]["action_traces"]
        summary[str(i)]=dict(counts)
    return cases,summary


def main():
    p=argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("target",type=Path)
    args=p.parse_args()
    proto=read(args.target/"H010_PROTOCOL.json")
    cases,validation=validate(args.raw,proto)
    rng = np.random.default_rng(10010)
    tables={}
    contrasts={}
    all_records=[]
    for f in proto["families"]:
        worlds=[r for r in cases.values() if r["family"]==f]
        tables[f]={}
        contrasts[f]={}
        for a in worlds[0]["arms"]:
            records=[dict(r["arms"][a]) for r in worlds]
            for record in records:
                if "C_composed" in record:
                    record["shared_C_reference_composed"] = record.pop("C_composed")
                    record["arm_C_composed"] = (a != "STATIC_WITH_REVISION"
                                                  and record["shared_C_reference_composed"])
                    record["C_path_live"] = a != "C_NODE_POST_BLOCK" and record["C_used"]
            for world,r in zip(worlds,records):
                all_records.append({"family":f,"seed":world["seed"],"arm":a}|r)
            keys = ("mse","regret","success","oracle_success","cpu_s","wall_s","rss_bytes","params",
                    "model_bytes","C_used","arm_C_composed","C_path_live","held_identified","held_unidentified","within_cap")
            tables[f][a] = {k:float(np.mean([x[k] for x in records]))
                              for k in keys if all(x.get(k) is not None for x in records)}
            if a!="RECURSIVE_FULL":
                base=[r["arms"]["RECURSIVE_FULL"] for r in worlds]
                contrasts[f][a]={k:test_pair([x[k] for x in base],[x[k] for x in records],rng,proto["bootstrap"])
                                 for k in ("mse","success","regret")}
        controls=sorted([contrasts[f][r][k] for r in contrasts[f]
                         if r!="C_NODE_RESTORE" for k in ("mse","success","regret")],key=lambda v:v["p"])
        holm=0.
        for j,row in enumerate(controls):
            holm=max(holm,min(1.,(len(controls)-j)*row["p"]))
            row["holm_within_family"]=holm
    r1=contrasts["R1"]["C_NODE_PRE_BLOCK"]
    gate = (r1["mse"]["ci95"][1]<0 and -r1["mse"]["delta"]>proto["minimum_mean_mse_gain"]
            and r1["success"]["ci95"][0]>0 and r1["success"]["delta"]>proto["minimum_mean_goal_gain"]
            and tables["R1"]["RECURSIVE_FULL"]["C_used"]>=.5)
    revisions={}
    for f in ("R3","R4"):
        worlds=[r for r in cases.values() if r["family"]==f]
        revisions[f]={}
        for arm in ("RECURSIVE_FULL","STATIC_WITH_REVISION"):
            a=[w["revision"][arm+":selective"] for w in worlds]
            b=[w["revision"][arm+":unchanged"] for w in worlds]
            revisions[f][arm]={"mse":test_pair([r["mse"] for r in a],[r["mse"] for r in b],rng),
                               "aux":test_pair([r["aux_mse"] for r in a],[r["aux_mse"] for r in b],rng),
                               "detected":dict(Counter(k for v in a for k in v["detected"])),
                               "affected":dict(Counter(k for v in a for k in v["affected"])),
                               "worlds":[{"seed":w["seed"],**r} for w,r in zip(worlds,a)]}
    analysis={"roots":len(cases),"arms":len(all_records),"tables":tables,"paired":contrasts,"revision":revisions,
              "phase4_gate_passed":bool(gate),"validation":validation}
    (args.target/"evidence/DEVELOPMENT_ANALYSIS.json").write_text(json.dumps(analysis,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    fields=list(dict.fromkeys(k for row in all_records for k in row))
    with (args.target/"WORLD_METRICS.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in all_records)
    for key in tables:
        print(key,{k:{m:round(x[m],4) for m in ("mse","success","regret","cpu_s","C_used") if m in x} for k,x in tables[key].items()})
    print("phase4",bool(gate))
    print("revision",{f:{a:{k:v[k] for k in ("mse","detected","affected")} for a,v in q.items()} for f,q in revisions.items()})


if __name__=="__main__":
    main()
