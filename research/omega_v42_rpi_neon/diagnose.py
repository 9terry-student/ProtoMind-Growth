"""Read-only decomposition of structure gates, apertures and costs."""
import argparse
import csv
from pathlib import Path

from runner import digest,put,read
from growth import filter_trace,fit,audit_panel
from state import direct,window,mse
from world import masked_inputs
import numpy as np


def diagnose(data):
    out={}
    for name,g in data["growth"].items():
        x=np.array(g["continuous"]["sensor"])
        a=np.array(g["continuous"]["action"])
        y=np.array(g["continuous"]["y"])
        b=filter_trace(x)
        rows=[]
        for i,v in enumerate(g["arms"]["grow"]):
            u=g["heldout"][i]
            px,pa,py=map(np.array,(u["obs"],u["act"],u["y"]))
            panel=(px[60:],pa[60:],py[60:],filter_trace(px)[60:])
            train=np.array(v["train"])
            axes=[(k,np.array(w)) for k,w in v["proposal"]]
            coeff=fit(x[train],a[train],b[train],y[train],axes)
            force=audit_panel(panel,axes,coeff)
            active=g["arms"]["wide"][i]
            rows.append({"start":v["start"],"regime_eval":v["regime_evaluator"],"accepted":v["accepted"],
                         "source_floor_to_validation":v["val_base"],"v_gain":v["val_base"]-v["val_new"],
                         "grow_risk":v["risk"],"forced_risk":force,"wide_risk":active["risk"],
                         "selected_time_constant":[int(j) for j,_ in axes]})
        out[name]=rows
    return out


def action_factorial(raw):
    out={}
    for family,d in raw["state"].items():
        def sample(row):
            x,a,y=[np.array(row[k]) for k in ("sensor","action","y")]
            return masked_inputs((x,a,y,None,None),actions=False)
        src=[sample(row) for row in d["source"]]
        ex=[sample(row) for row in d["test"][24:]]
        training=np.array([row["y"][-1] for row in d["source"]])
        f=np.array([row["y"][-1] for row in d["test"][24:]])
        head,_,_=direct(src,training,"window32")
        out[family]={"window32_action":d["arms"]["window32"]["pair_risk"],
                     "window32_observation":mse(window(ex,32)@head,f),
                     "recurrent_action":d["arms"]["learned"]["pair_risk"],
                     "recurrent_observation":d["arms"]["observation_only"]["pair_risk"]}
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument("run",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    allrows={}
    factorial={}
    curves={}
    for path in sorted(a.run.glob("root-*.json.gz")):
        raw=read(path)
        allrows[raw["root"]]=diagnose(raw)
        factorial[raw["root"]]=action_factorial(raw)
        for family,value in raw["state"].items():
            for arm,r in value["arms"].items():
                key=("state",family,arm,64)
                curves.setdefault(key,[]).append((r["risk"],r["source_cpu"],r.get("live_bytes",r.get("parameter_bytes_estimate",r.get("parameter_bytes",0)))))
        for family,value in raw["growth"].items():
            for arm,trace in value["arms"].items():
                cost=value["source_cpu"]
                for r in trace:
                    cost+=r["cpu"]
                    key=("growth",family,arm,r["start"]+108)
                    curves.setdefault(key,[]).append((r["risk"],cost,r["parameters"]*8))
        for family,value in raw["transfer"].items():
            for n,arms in value["results"].items():
                for arm,r in arms.items():
                    key=("transfer",family,arm,int(n))
                    curves.setdefault(key,[]).append((r["long"],value["source_cpu"]+r["core_cpu"],np.asarray(r["ops"]).nbytes))
    summary={}
    for name in next(iter(allrows.values())):
        data=[r for v in allrows.values() for r in v[name] if r["start"]>=216]
        summary[name]={q:float(np.mean([z[q] for z in data])) for q in
                       ("grow_risk","forced_risk","wide_risk","accepted","v_gain")}
        rejected=[z for z in data if not z["accepted"]]
        summary[name]["force_gain_if_rejected"]=float(np.mean([z["grow_risk"]-z["forced_risk"] for z in rejected])) if rejected else None
    factorial_mean={f:{k:float(np.mean([r[f][k] for r in factorial.values()])) for k in v}
                    for f,v in next(iter(factorial.values())).items()}
    put(a.output,{"id":"rpiDiagnostic001","source_sha256":digest(a.run/"COMPLETE.json"),"summary":summary,"roots":allrows,"action_factorial_descriptive":factorial_mean,"action_factorial_by_root":factorial})
    with a.output.with_name("RPI_COST_CURVES.csv").open("x",newline="",encoding="utf8") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["track","world","arm","observation_or_snapshot","mean_risk","mean_core_ns","recorded_state_or_parameter_bytes"])
        for key,value in sorted(curves.items()):
            writer.writerow([*key,*np.mean(value,axis=0)])


if __name__=="__main__":
    main()
