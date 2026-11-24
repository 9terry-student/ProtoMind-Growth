"""Paired world estimates, integrity checks and raw reconstruction for H012."""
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


def mean(a):
    return float(np.mean(a))


def stat(a,b,rng):
    x,y=np.asarray(a),np.asarray(b)
    d=x-y
    boot=rng.choice(d,(4000,len(d)),replace=True).mean(1)
    return {"n":len(d),"left":mean(x),"right":mean(y),"delta":mean(d),
            "ci95":np.quantile(boot,[.025,.975]).tolist(),
            "wilcoxon":float(wilcoxon(d).pvalue) if np.any(d) else 1.,
            "left_less":int((d<0).sum()),"ties":int((d==0).sum())}


def valid(folder):
    meta=read(folder/"COMPLETE.json")
    counts=Counter()
    records=[]
    for name in meta["worlds"]:
        rec=read(folder/name)
        assert rec["fingerprint"]==meta["fingerprint"]
        root=folder/rec["attempt"]
        for file,h in rec["files"].items():
            assert hashlib.sha256((root/file).read_bytes()).hexdigest()==h
        last=None
        common={}
        actual={}
        oracle=[]
        for ln in (root/"EXCHANGE.jsonl").read_text().splitlines():
            r=json.loads(ln)
            event,d=r["event"],r["data"]
            counts[event]+=1
            if event in ("lock","request"):
                assert last is None
                req=d["request"]
                encoded=json.dumps(req,allow_nan=False,sort_keys=True,separators=(",",":")).encode()
                assert hashlib.sha256(encoded).hexdigest()==d["sha256"]
                assert (event=="lock")== (req["op"] in ("query","score","act"))
                last=(d["seq"],req)
                if event=="lock":
                    counts[req["op"]]+=1
                if req["op"]=="act":
                    assert actual[req["id"]]==req["x"]
            if event=="response":
                assert last is not None and d["seq"]==last[0] and d["response"]["ok"]
                req=last[1]
                rsp=d["response"]["data"]
                if req["op"]=="query":
                    key=(req["window"],req["i"],req["repeat"])
                    assert common.setdefault(key,rsp)==rsp
                if req["op"] in ("goal_start","act"):
                    actual[req["id"]]=rsp["x"]
                if req["op"]=="oracle_change":
                    oracle.append((req["window"],rsp["changed"]))
                last=None
        assert last is None
        rec["oracle_change_diagnostic"]=oracle
        records.append(rec)
    return records,dict(counts)


def collect_integrated(integ):
    flat=[]
    for world in integ:
        for arm,a in world["arms"].items():
            final=a["windows"][-1]["post"]
            r={"seed":world["seed"],"family":world["family"],"arm":arm,
               "pre_window1_mse":a["windows"][0]["pre"]["mse"],
               "final_mse":final["mse"],"transition_mse":final["transition_mse"],
               "observation_mse":final["observation_mse"],
               "mse_during_windows":mean([w["post"]["mse"] for w in a["windows"]]),
               "adapt_gain":mean([w["pre"]["mse"]-w["post"]["mse"] for w in a["windows"]]),
               "prior_mse":a["prior"]["mse"],"prior_drift_ch0":a["prior"]["functional_drift"][0],
               "prior_drift_ch1":a["prior"]["functional_drift"][1],
               "success":a["goal"]["success"],"regret":a["goal"]["regret"],"goal_cost":a["goal"]["cost"],
               "cpu_s":a["process_cpu_s"],"warm_cpu_s":a["base_resources"]["process_cpu_s"],
               "rss_end_bytes":a["worker_rss_at_end_bytes"],"peak_worker_wset":a["worker_lifetime_peak_wset_bytes"],
               "parameters":a["parameters"],"snapshot_bytes":a["snapshot_bytes"],
               "restores":a["archive_restores"],"selected_copies":sum(len(w["event"]["slots"]) for w in a["windows"]),
               "detected_windows":sum(bool(w["event"]["changed"]) for w in a["windows"]),
               "queries":sum(len(w["queries"]) for w in a["windows"]),
               "held_actions":sum(int(t["held"]) for g in a["goal"]["goals"] for t in g["actions"]),
               "hold_unident":final["hold_unident"],"hold_ident":final["hold_ident"],
               "mean_pi0":final["mean_interval90_by_output"][0],"mean_pi1":final["mean_interval90_by_output"][1],
               "obs_pi0":final["observation_interval90_by_output"][0],"obs_pi1":final["observation_interval90_by_output"][1]}
            truth_windows=[i for i,changed in world["oracle_change_diagnostic"] if changed]
            detected=[w["window"] for w in a["windows"] if w["event"]["changed"]]
            r["unmatched_alerts"]=len(set(detected)-set(truth_windows))
            r["first_delay"]=(next((i-truth_windows[0] for i in detected if i>=truth_windows[0]),None)
                              if truth_windows else None)
            flat.append(r)
    return flat


def groups(rows,group):
    result={}
    for g in sorted(set(r[group] for r in rows)):
        data=[r for r in rows if r[group]==g]
        result[g]={key:mean([r[key] for r in data if r.get(key) is not None])
                   for key in data[0] if key not in ("seed","arm","family","prior_metric")
                   and any(isinstance(r.get(key),(int,float)) for r in data)}
    return result


def main(root,out):
    audit={}
    diag,audit["diagnostic"]=valid(root/"diagnostic")
    rep,audit["representation"]=valid(root/"representation")
    assert set(x["seed"] for x in rep).isdisjoint(x["seed"] for x in diag)
    data={"validation":audit,"gate":read(root/"REPRESENTATION_GATE.json")}
    plain=[]
    for r in rep:
        for a,u in r["arms"].items():
            plain.append({k:v for k,v in ({"seed":r["seed"],"family":r["family"],"arm":a}|u).items() if not isinstance(v,(list,dict))})
    data["representation"]=groups(plain,"arm")
    rng=np.random.default_rng(12081)
    vals={(row["seed"],row["arm"]):row for row in plain}
    roots=sorted(set(r["seed"] for r in plain))
    def check(rows,seeds,first,second,metric):
        m={(r["seed"],r["arm"]):r for r in rows}
        return stat([m[s,first][metric] for s in seeds],[m[s,second][metric] for s in seeds],rng)
    data["representation_pairs"]={name:check(plain,roots,"COADAPTIVE_MODULES",name,"mse") for name in data["representation"] if name!="COADAPTIVE_MODULES"}
    factor=[]
    for seed in roots:
        f,c,g,gc=[vals[seed,key]["mse"] for key in ("FIXED_FROZEN","FIXED_COADAPTIVE","GROWTH_FROZEN","GROWTH_COADAPTIVE")]
        factor.append([(c-f+gc-g)/2,(g-f+gc-c)/2,(gc-g)-(c-f)])
    data["factorial"]={name:stat(np.asarray(factor)[:,i],np.zeros(len(factor)),rng)
                    for i,name in enumerate(("coadaptation","growth","interaction"))}
    flat=[]
    if (root/"integrated/COMPLETE.json").exists():
        integ,audit["integrated"]=valid(root/"integrated")
        assert set(r["seed"] for r in integ).isdisjoint(roots)
        flat=collect_integrated(integ)
        data["worlds"]=len(rep)+len(integ)
        data["integrated"]=groups(flat,"arm")
        data["integrated_families"]={f:groups([r for r in flat if r["family"]==f],"arm")
                                     for f in sorted(set(r["family"] for r in flat))}
        seeds=sorted({r["seed"] for r in flat})
        comparisons=[]
        for a,b in (("MODULE_COW_LEARNED_DEP","MODULE_FREEZE"),
                    ("MODULE_COW_LEARNED_DEP","MODULE_COW_RANDOM"),
                    ("MODULE_COW_LEARNED_DEP","DENSE_SELECTIVE_HEAD_REVISION"),
                    ("UNIFIED_FULL","DENSE_ALL_CAPABILITIES"),
                    ("UNIFIED_FULL","SEPARATE_COMPONENTS"),("UNIFIED_FULL","RANDOM_QUERY"),
                    ("UNIFIED_FULL","CONCEPT_REUSE_BLOCK"),("UNIFIED_FULL","REVISION_PATH_BLOCK"),
                    ("UNIFIED_FULL","VERSION_MEMORY_BLOCK"),("UNIFIED_FULL","CONTENT_SWAP"),
                    ("UNIFIED_FULL","INDEPENDENT_TRANSITION"),("UNIFIED_FULL","SELECTED_TRANSITION"),
                    ("UNIFIED_FULL","RESTORE_ORIGINAL"),("UNIFIED_FULL","RISK_GATED")):
            for metric in ("final_mse","prior_drift_ch1","success","regret"):
                comparisons.append({"a":a,"b":b,"metric":metric}|check(flat,seeds,a,b,metric))
        running=0.
        for i,rec in enumerate(sorted(comparisons,key=lambda r:r["wilcoxon"])):
            running=max(running,min(1.,(len(comparisons)-i)*rec["wilcoxon"]))
            rec["holm"]=running
        data["pairs"]=comparisons
    (out/"evidence/ANALYSIS.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    for path,rows in ((out/"REPRESENTATION_METRICS.csv",plain),(out/"INTEGRATED_METRICS.csv",flat)):
        if rows:
            with path.open("w",newline="",encoding="utf-8") as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    print(data["gate"],data.get("worlds"),data["validation"])


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
