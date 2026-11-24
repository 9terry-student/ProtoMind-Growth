"""Read-only reconstruction, randomization checks and paired world statistics."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import wilcoxon


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def canon(v):
    return json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def sha(v):
    return hashlib.sha256(v).hexdigest()


def pair(d,rng,ids=None):
    d=np.asarray(d,dtype=float)
    draws=rng.choice(d,(6000,len(d)),replace=True).mean(1)
    sig=d.std(ddof=1)
    return {"n":len(d),"delta":float(d.mean()),"ci95":np.quantile(draws,[.025,.975]).tolist(),
            "wilcoxon":float(wilcoxon(d).pvalue) if np.any(d) else 1.,
            "negative":int((d< -1e-12).sum()),"positive":int((d>1e-12).sum()),
            "ties":int((abs(d)<=1e-12).sum()),"d_z":float(d.mean()/sig) if sig>0 else None,
            "per_root":dict(zip(ids,d.tolist())) if ids is not None else None}


def validate(root,phase):
    p=root/phase
    complete=read(p/"COMPLETE.json")
    result={}
    recorded=Counter()
    for name in complete["worlds"]:
        x=read(p/name)
        fs=p/x["attempt"]
        assert x["fingerprint"]==complete["fingerprint"]
        for f,h in x["files"].items():
            assert sha((fs/f).read_bytes())==h
        evidence=read(fs/"EVIDENCE.json")
        warm=read(fs/"WARM.json")
        assert sha(canon(warm["model"]))==warm["sha256"]
        for key,v in evidence.items():
            assert sha(canon(v["rows"]))==v["evidence_sha256"]
            assert v["warm"]==warm["sha256"]
            assert len(set(v["ids"]))==len(v["ids"])==len(v["rows"])
            for k in ("start","after"):
                model=read(fs/"checkpoints"/(v[k]+".json"))
                assert sha(canon(model["model"]))==v[k]
            if key=="BATCH_FULL" or key=="SEQUENTIAL_FEEDBACK_BLOCK":
                assert len(set(t["selector_before"] for t in v["trace"]))==1
            if v["restore"] is not None:
                assert v["restore"]["matches_same_observations"]
                assert v["restore"]["after_replay"]==v["trace"][3]["actual_after"]
                assert sha(canon(v["rows"][:4]))==v["restore"]["observations_sha256"]
        for key in ("crossover","matched_cpu"):
            for src,algos in x.get(key,{}).items():
                assert all(z["evidence_sha256"]==evidence[src]["evidence_sha256"] for z in algos.values())
        for key in ("crossover","matched_cpu"):
            groups=x.get(key,{})
            for algo in next(iter(groups.values()),{}):
                assert len({o[algo]["receiver_initial"] for o in groups.values()})==1
        latest=None
        xs={}
        common={}
        for ln in (fs/"EXCHANGE.jsonl").read_text().splitlines():
            row=json.loads(ln); event,d=row["event"],row["data"]
            recorded[event]+=1
            if event in ("lock","request"):
                assert latest is None
                req=d["request"]
                assert sha(canon(req))==d["sha256"]
                assert (event=="lock")== (req["op"] in ("score","query","act"))
                latest=d["seq"],req
                if event=="lock":
                    recorded[req["op"]]+=1
                if req["op"]=="act":
                    assert req["decision"]["x"]==xs[req["id"]]
            elif event=="response":
                assert latest is not None and d["seq"]==latest[0] and d["response"]["ok"]
                r=latest[1]
                v=d["response"]["data"]
                if r["op"]=="query":
                    k=r["id"],r["repeat"]
                    assert common.setdefault(k,v)==v
                if r["op"] in ("goal_start","act"):
                    xs[r["id"]]=v["x"]
                latest=None
        assert latest is None
        result[x["seed"]]=x,evidence,warm["sha256"]
    return result,dict(recorded)


def out_json(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def out_jsonl(p,rows):
    with p.open("wb") as f:
        for r in rows:
            f.write(canon(r)+b"\n")


def holm(results):
    current=0.
    for i,x in enumerate(sorted(results,key=lambda r:r["wilcoxon"])):
        current=max(current,min(1.,(len(results)-i)*x["wilcoxon"]))
        x["holm"]=current
    return results


def main(raw,out):
    phases=("diagnostic","cross","sequential","memory")
    loaded={s:validate(raw,s) for s in phases}
    phase={s:loaded[s][0] for s in phases}
    cs,sq,mem=(phase[s] for s in phases[1:])
    ids=sorted(cs)
    assert ids==sorted(sq)==sorted(mem) and not set(ids)&set(phase["diagnostic"])
    for i in ids:
        assert len({x[i][2] for x in (cs,sq,mem)})==1
    rng=np.random.default_rng(131373)
    cvs=lambda root,source,user:cs[root][0]["crossover"][source][user]["mse"]
    a,b="CORE_REVISION","GENERAL_REVISION"
    ec,eg,er="E_CORE","E_ENSEMBLE","E_RANDOM"
    pairs=[]
    def add(name,d,roots):
        pairs.append({"name":name}|pair(d,rng,roots))
    add("A_acquisition_core_vs_general",[(cvs(i,ec,a)+cvs(i,ec,b)-cvs(i,eg,a)-cvs(i,eg,b))/2 for i in ids],ids)
    add("A_acquisition_core_vs_random",[(cvs(i,ec,a)+cvs(i,ec,b)-cvs(i,er,a)-cvs(i,er,b))/2 for i in ids],ids)
    add("B_same_evidence_core_vs_general",[np.mean([cvs(i,k,a)-cvs(i,k,b) for k in cs[i][0]["crossover"]]) for i in ids],ids)
    add("C_interaction_general_source",[(cvs(i,ec,a)-cvs(i,eg,a))-(cvs(i,ec,b)-cvs(i,eg,b)) for i in ids],ids)
    add("C_interaction_random_source",[(cvs(i,ec,a)-cvs(i,er,a))-(cvs(i,ec,b)-cvs(i,er,b)) for i in ids],ids)
    sfull="SEQUENTIAL_FULL"
    sv=lambda i,arm,m:sq[i][0]["sequential"][arm][m]
    for arm in ("BATCH_FULL","SEQUENTIAL_GENERIC_ACTIVE","SEQUENTIAL_RANDOM","SEQUENTIAL_FEEDBACK_BLOCK",
                "SEQUENTIAL_FEEDBACK_RESTORE","SEQUENTIAL_RIVAL_CONTENT_SWAP"):
        for metric in ("mse","success","regret"):
            add("D_"+arm+"_"+metric,[sv(i,sfull,metric)-sv(i,arm,metric) for i in ids],ids)
    mv=lambda i,arm,m:mem[i][0]["memory"][arm][m]
    for arm in mem[ids[0]][0]["memory"]:
        if arm=="DISCOVERY_MEMORY_FULL":
            continue
        for metric in ("mse","regret"):
            add("E_"+arm+"_"+metric,[mv(i,"DISCOVERY_MEMORY_FULL",metric)-mv(i,arm,metric) for i in ids],ids)
    primary=holm(pairs)
    branches=[i for i in ids if cs[i][0]["family"]=="BRANCH"]
    gate_checks={}
    for arm in ("BATCH_FULL","SEQUENTIAL_GENERIC_ACTIVE"):
        d=pair([sv(i,sfull,"mse")-sv(i,arm,"mse") for i in branches],rng,branches)
        d["success_difference"]=float(np.mean([sv(i,sfull,"success")-sv(i,arm,"success") for i in branches]))
        gate_checks[arm]=d
    gate={"passed":all(r["delta"]<=-.02 and r["ci95"][1]<0 and r["success_difference"]>=0 for r in gate_checks.values()) and
          any(r["delta"]<=-.02 and r["ci95"][1]<0 for r in (primary[0],primary[2])),
          "branch_contrasts":gate_checks,
          "crossover_condition":any(r["delta"]<=-.02 and r["ci95"][1]<0 for r in (primary[0],primary[2]))}
    acquisitions=[]; step_trace=[]; competing=[]; dependencies=[]; failures=[]; worlds=[]; flat=[]
    n_diff=Counter()
    restores=Counter()
    for i in ids:
        c,ce,_=cs[i]; s,se,_=sq[i]; m,me,_=mem[i]
        f=c["family"]
        baseline=c["baseline"]["mse"]
        if sv(i,sfull,"mse")>sv(i,"SEQUENTIAL_RANDOM","mse")+.02 or sv(i,sfull,"mse")>baseline+.02:
            failures.append({"seed":i,"family":f,"full_mse":sv(i,sfull,"mse"),"random_mse":sv(i,"SEQUENTIAL_RANDOM","mse"),"baseline":baseline,
                 "full_ids":ce["E_CORE"]["ids"],"random_ids":ce["E_RANDOM"]["ids"]})
        for block in (ce,se,me):
            for arm,o in block.items():
                offset={"seed":i,"family":f,"arm":arm}
                if arm in ce:
                    acquisitions.append(offset|{k:v for k,v in o.items() if k!="trace"})
                for row in o["trace"]:
                    step_trace.append(offset|{k:v for k,v in row.items() if k!="reason"})
                    competing.append(offset|{"step":row["step"],"candidate_id":row["id"],**row["reason"]})
                n_diff[arm]+=int(o["ids"]!=ce["E_CORE"]["ids"])
                if o["restore"]:
                    restores[arm]+=1
        for arm,o in m["memory"].items():
            dependencies.append({"seed":i,"family":f,"arm":arm,"mse":o["mse"],"regret":o["regret"],
                                 "evidence_sha256":o["evidence"],"learned_state":o.get("final_model")},
                                 )
        world={"family":f,"seed":i,"baseline":baseline,"crossover":c["crossover"],"matched_cpu":c["matched_cpu"],
               "sequential":s["sequential"],"memory":m["memory"],"warm_cost":c["warm_cost"],
               "design":c["design_audit"],"evaluator_cpu_s":sum(rec["evaluator"]["evaluator_cpu_s"] for rec in (c,s,m))}
        worlds.append(world)
        for src,cells in c["crossover"].items():
            for algo,x in cells.items():
                flat.append({"seed":i,"family":f,"panel":"cross","arm":src+"/"+algo,"mse":x["mse"],"cpu_s":x["cpu_s"],"success":"","regret":""})
        for label,group in (("sequential",s["sequential"]),("memory",m["memory"])):
            for arm,x in group.items():
                flat.append({"seed":i,"family":f,"panel":label,"arm":arm,"mse":x["mse"],"cpu_s":x["cpu_s"],"success":x["success"],"regret":x["regret"]})
    out_jsonl(out/"EVIDENCE_ACQUISITION_LOG.jsonl",acquisitions)
    out_jsonl(out/"SEQUENTIAL_DISCOVERY_TRACE.jsonl",step_trace)
    out_jsonl(out/"COMPETING_HYPOTHESIS_TRACE.jsonl",competing)
    out_jsonl(out/"CONCEPT_DEPENDENCY_TRACE.jsonl",dependencies)
    out_json(out/"EVIDENCE_CROSSOVER_RESULTS.json",{"primary":primary[:5],"worlds":[
         {k:w[k] for k in ("family","seed","baseline","crossover","matched_cpu","design","warm_cost")} for w in worlds]})
    out_json(out/"FEEDBACK_CAUSAL_ABLATIONS.json",{"primary":primary[5:],"query_sequences_differing_from_full":dict(n_diff),
         "verified_replay_restores":dict(restores),"phase4_gate":gate,
         "worlds":[{k:w[k] for k in ("family","seed","sequential","memory","evaluator_cpu_s")} for w in worlds]})
    out_json(out/"DISCOVERY_FAILURE_CASES.json",failures)
    out_json(out/"evidence/VALIDATION.json",{"phase_locks":{s:loaded[s][1] for s in phases},
           "number_of_evaluation_worlds":len(ids),"number_of_diagnostic_worlds":len(phase["diagnostic"]),
           "phase4_gate":gate,"harmful_case_count":len(failures),"restores":dict(restores)})
    with (out/"WORLD_METRICS.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)
    print(len(ids),len(failures),gate,{s:loaded[s][1] for s in phases})


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
