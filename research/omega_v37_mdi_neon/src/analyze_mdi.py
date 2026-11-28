"""Root-level registered analyses and independent readback of raw checkpoints."""
import argparse
from collections import Counter
import csv
from itertools import combinations
import json
from pathlib import Path

from scipy.stats import beta

from common_mdi import DEV, SPEC, STUDY, np, roots, sha, write_json
from world_mdi import CELLS


def average(values):
    return float(np.mean(list(values)))


def paired(values):
    x = np.asarray(list(values),dtype=float)
    rng = np.random.default_rng(370491)
    bootstrap = rng.integers(0,len(x),(SPEC["analysis"]["bootstrap"],len(x)))
    lows, high = np.quantile(x[bootstrap].mean(axis=1),[.025,.975])
    if len(x) <= 15:
        patterns = np.arange(1<<len(x))[:,None]
        signs = 2*((patterns >> np.arange(len(x))) & 1)-1
        p = float(np.mean(signs @ x >= x.sum()-1e-12))
    else:
        signs = rng.choice(np.array([-1,1],dtype=np.int8),(SPEC["analysis"]["sign_flip"],len(x)))
        p = float((1+np.count_nonzero(signs @ x>=x.sum()-1e-12))/(1+len(signs)))
    return {"n":len(x),"mean":float(x.mean()),"ci95":[float(lows),float(high)],"p":p,
            "sd":float(x.std(ddof=1)) if len(x)>1 else 0.}


def upper(success,n):
    return 1. if success==n else float(beta.ppf(.95,success+1,n-success))


def alarm(row, key):
    after = DEV["change"]
    return next((t for t,bits in row["bits"] if t>=after and bits[key] is True), None)


def aware_alarm(row):
    return any(DEV["change"]<=e["detected_at"]<=DEV["change"]+96 for e in row["aware_splits"])


def final_bits(row):
    return dict(row["bits"])[DEV["change"]+96]


def null_mean_error(row):
    return any(b["M"] is True for _,b in row["bits"])


def difference(rows, rr, families, field, a,b):
    return {r:average(rows[f,r][field][a]-rows[f,r][field][b] for f in families) for r in rr}


def factorial(rows, rr):
    result = {}
    root_data = {}
    for r in rr:
        actual = np.array([list(map(int,c)) for c in CELLS],dtype=bool)
        bits = np.array([[final_bits(rows[c,r])[a] for a in "MVX"] for c in CELLS])
        positive = bits==True
        negative = bits==False
        aci = np.array([aware_alarm(rows[c,r]) for c in CELLS])[:,None]
        root_data[r] = {
            "sensitivity": (positive & actual).sum(axis=0)/4,
            "specificity": (negative & ~actual).sum(axis=0)/4,
            "aware_ba": ((aci==actual).sum(axis=0)/8).mean(),
        }
    sens = np.mean([s["sensitivity"] for s in root_data.values()],axis=0)
    spec = np.mean([s["specificity"] for s in root_data.values()],axis=0)
    effect = paired((s["sensitivity"]+s["specificity"]).mean()/2-s["aware_ba"] for s in root_data.values())
    nfalse = sum(null_mean_error(rows["000",r]) for r in rr)
    changed = [c for c in CELLS if c[0]=="1"]
    new_recall = average((alarm(rows[f,r],"M") or 9999)<=DEV["change"]+96 for f in changed for r in rr)
    old_recall = average(aware_alarm(rows[f,r]) for f in changed for r in rr)
    for family in CELLS:
        selected = [rows[family,r] for r in rr]
        result[family] = {
            "axis_true":{a:sum(final_bits(o)[a] is True for o in selected) for a in "MVX"},
            "axis_unresolved":{a:sum(final_bits(o)[a] is None for o in selected) for a in "MVX"},
            "aware_any":sum(map(aware_alarm,selected)),
            "pre_first_alarm":sum(bool(o["alarm"]) and o["alarm"][0]["at"]<DEV["change"] for o in selected),
            "mean_alert_by_96":sum((alarm(o,"M") or 9999)<=DEV["change"]+96 for o in selected),
            "function_alarm_any_lifetime":sum(map(null_mean_error,selected)),
            "function_alarm_upper95":upper(sum(map(null_mean_error,selected)),len(rr)),
            "mean_96_panel":{k:average(o["first96_panel"][k] for o in selected) for k in selected[0]["first96_panel"]},
        }
    contrasts={}
    factors=np.array([list(map(int,c)) for c in CELLS])
    for order in (1,2,3):
        for combo in combinations(range(3),order):
            weights=np.prod(2*factors[:,combo]-1,axis=1)/4
            key="".join("MVX"[i] for i in combo)
            contrasts[key] = {a:paired(sum(w*rows[c,r]["first96_panel"][a] for c,w in zip(CELLS,weights)) for r in rr)
                              for a in ("mdi","window","SoftMemory")}
    return {"cells":result,"sensitivity":dict(zip("MVX",sens.tolist())),"specificity":dict(zip("MVX",spec.tolist())),
            "mean_balanced_accuracy":float((sens+spec).mean()/2),"gain_against_one_bit":effect,
            "stationary_false_life":[nfalse,len(rr),upper(nfalse,len(rr))],"mean_alarm_by_96":[new_recall,old_recall],
            "contrasts_panel":contrasts,
            "margin_pass":bool((sens+spec).mean()/2>=.8 and min(sens)>=.70 and min(spec)>=.8
                               and upper(nfalse,len(rr))<.20 and new_recall>=old_recall-.15 and effect["mean"]>=.10)}


def calibration(rows, rr):
    tab={}
    for key in ("frozen","adapted","shared","joint"):
        keys=("correct_memory","crps","nll","coverage","sd","mean_mse")
        tab[key]={r:dict(zip(keys,np.asarray([[v[2]==0,*v[3:]] for v in rows["return",r]["calibration"] if v[1]==key]).mean(axis=0))) for r in rr}
    means = {a:{k:average(t[k] for t in d.values()) for k in d[rr[0]]} for a,d in tab.items()}
    gain=paired(tab["frozen"][r]["crps"]-tab["adapted"][r]["crps"] for r in rr)
    prob=means["adapted"]["correct_memory"]-means["frozen"]["correct_memory"]
    harm=abs(means["adapted"]["coverage"]-.9)-abs(means["frozen"]["coverage"]-.9)
    return {"values":means,"paired_crps_gain":gain,"identity_gain":prob,"coverage_error_change":harm,
            "margin_pass":bool(prob>=.10 and gain["mean"]>=.003 and harm<=0.)}


def response(rows, rr):
    positive=[c for c in CELLS if c[0]=="1"]
    negative=[c for c in CELLS if c[0]=="0"]
    baseline=("window","SoftMemory")
    advantages={k:paired(difference(rows,rr,positive,"first96_panel",k,"mdi").values()) for k in baseline}
    harms={k:paired(difference(rows,rr,negative,"first96_actual","mdi",k).values()) for k in baseline}
    curves={}
    for f in (*CELLS,*DEV["stress"]):
        records=[rows[f,r] for r in rr]
        triggered=[o for o in records if o["response_only_cum96"] is not None]
        b_oracle=[]; fixed_regret=[]
        for o in triggered:
            p=o["response_only_cum96"]
            b_oracle.append(p["mdi"]-p["oracle"])
            fixed_regret.append(p["mdi"]-min(p[k] for k in ("hold","memory","fresh","anchor","trial","window")))
        curves[f]={"alarms":len(triggered),
                   "triggered_cum96" : {k:average(o["response_only_cum96"][k] for o in triggered)
                                        for k in triggered[0]["response_only_cum96"]} if triggered else {},
                   "operational_vs_evaluator_oracle":average(b_oracle) if triggered else None,
                   "operational_vs_best_fixed_in_hindsight":average(fixed_regret) if triggered else None,
                   "events":dict(Counter(v["event"] for o in records for v in o["events"])),
                   "selections_96":dict(Counter(k for o in records for k in o["selections"][66:78])),
                   "unsupported_at_96":sum(final_bits(o)["unsupported"] for o in records),
                   "first_mean_delay_median":float(np.median([alarm(o,"M")-DEV["change"] for o in records if alarm(o,"M") is not None]))
                     if any(alarm(o,"M") is not None for o in records) else None,
                   "wrong_memory_packets_96":sum(o["wrong_memory_packets"] for o in records)}
    return {"paired_panel_gain":advantages,"paired_raw_harm":harms,"family_effects":curves,
            "margin_pass":all(v["mean"]>=.004 for v in advantages.values()) and all(v["mean"]<=.003 for v in harms.values())}


def revision(rows, rr):
    targets=("partial","partialReturn")
    scenarios={}
    for f in (*targets,"dense","gradual","misspecified","actionAlias","noSupport","relapse","clipped"):
        methods=rows[f,rr[0]]["revision"]["order"]
        values={}
        for method in methods:
            ms=[rows[f,r]["revision"]["metrics"][method] for r in rr]
            values[method]={k:average(x[k] for x in ms if x[k] is not None) if any(x[k] is not None for x in ms) else None
                            for k in ms[0]}
        revs=[rows[f,r]["revision"] for r in rr]
        scenarios[f]={"methods":values,"mask_selected":sum(v["selected"] is not None for v in revs),
                      "mask_matches_world_local":sum(rows[f,r]["revision"]["selected"]==rows[f,r]["parameters_evaluator_only"]["changed_action"]
                                                    for r in rr) if f in (*targets,"relapse","gradual") else None,
                      "immutable_witness":sum(v["witness_exact"] for v in revs),
                      "held_action_4_mse":average(v["held_action_4_mse"] for v in revs),
                      "held_action_4_parent_mse":average(v["held_action_4_parent_mse"] for v in revs)}
    def root_values(base,target,key):
        return [average(rows[f,r]["revision"]["metrics"][base][key]-rows[f,r]["revision"]["metrics"][target][key]
                        for f in targets) for r in rr]
    gains={k:paired(root_values(k,"selective","changed")) for k in ("windowLive","removeStructure","parent","random","ridge24","anchorAll")}
    harm=paired(root_values("selective","parent","unchanged"))
    return {"scenarios":scenarios,"paired_changed_gain":gains,"unchanged_harm":harm,
            "margin_pass":gains["windowLive"]["mean"]>=.003 and gains["removeStructure"]["mean"]>=.002 and harm["mean"]<=.002}


def adequacy(folder,rr):
    families=("sustained","stationary","noInfo","bothWrong")
    methods=("Persistent","Scheduled")
    summary={}
    flags={}
    for f in families:
        data=[json.loads((folder/f"adequacy_{f}__{r}.json").read_bytes()) for r in rr]
        flags[f]={}
        for k in methods:
            first=[v["monitors"][k]["first"] for v in data]
            target=[v["changes"][0] if v["changes"] else None for v in data]
            correct=[t is not None and (c is None or c<=t<c+96) for t,c in zip(first,target)]
            flags[f][k]=np.array(correct,dtype=int)
            summary.setdefault(f,{})[k]={"withdrawals_in_window":sum(correct),"before":sum(t is not None and c is not None and t<c for t,c in zip(first,target)),
                                         "undetected":sum(t is None for t in first),
                                         "median_cost":float(np.median([len(v["monitors"][k]["trace"]) for v in data])),
                                         "median_delay":float(np.median([t-c for t,c,good in zip(first,target,correct) if good and c is not None]))
                                          if any(good and c is not None for c,good in zip(target,correct)) else None}
    effect=paired(flags["sustained"]["Scheduled"]-flags["sustained"]["Persistent"])
    harm=paired((flags["stationary"]["Scheduled"]-flags["stationary"]["Persistent"]+
                 flags["noInfo"]["Scheduled"]-flags["noInfo"]["Persistent"])/2)
    return {"families":summary,"paired_gain":effect,"false_harm":harm,
            "margin_pass":effect["mean"]>=.25 and harm["mean"]<=.10}


def history(folder,reread):
    groups={}
    for p in sorted(folder.glob("v36_revision_*.json")):
        o=json.loads(p.read_bytes())
        assert sha(p.with_suffix(".npz"))==o["hash"]
        groups.setdefault(o["family"],[]).append(o)
    revision={}
    for f,items in groups.items():
        valid=[v["counterfactual"] for v in items if v["counterfactual"] is not None]
        revision[f]={"roots":len(items),"with_evaluable_withdrawal":len(valid),"crossed":sum(v["crossed_change"] for v in valid),
                     "panel":{k:{q:average(v["panel"][k][q] for v in valid) for q in ("new","old_witness")}
                              for k in valid[0]["panel"]} if valid else {}}
    groups={}
    for p in sorted(folder.glob("aci_*.json")):
        o=json.loads(p.read_bytes())
        assert sha(p.with_suffix(".npz"))==o["hash"]
        groups.setdefault(o["family"],[]).append(o)
    aci={}
    for f,items in groups.items():
        aci[f]={k:{"panel":average(v["arms"][k]["panel"] for v in items),"cpu":average(v["arms"][k]["cpu"] for v in items)}
                for k in ("Direct","SoftMemory","AwareHard","Reinvest")}
        aci[f]["binned_diagnostic_any"]={k:sum(any(b[k] is True for _,b in v["arms"]["binned_moment_diagnostic"]) for v in items)
                                       for k in ("M","V","X","unsupported")}
    return {"inquiry_revision":revision,"legacy_14":aci}


def readback(folder, rr, families, rows):
    total, exact, memory_exact = 0,0,0
    witness_max_error=0.
    for f in families:
        prefixes={}
        for r in rr:
            row=rows[f,r]
            p=folder/f"{f}__{r}.npz"
            assert sha(p)==row["checkpoint_sha256"]
            with np.load(p,allow_pickle=False) as d:
                preds=d["actual_prediction"]
                end=DEV["change"]+96
                start=DEV["change"]
                order=d["order"].tolist()
                actual=((preds[start:end]-d["outcomes"][start:end,None])**2).mean(axis=0)
                expected=np.array([row["first96_actual"][k] for k in order])
                assert np.array_equal(actual,expected)
                assert len(preds)==DEV["n"] and np.isfinite(preds).all()
                if row["alarm"]:
                    a=row["alarm"][0]
                    metric=float(np.max(abs(d["bank"][-1]-a["witness"])))
                    witness_max_error=max(witness_max_error,metric)
                    assert metric==0 and a["shared_prefix_rows"]==a["at"]
                    k=a["at"]
                    assert np.array_equal(preds[:k,3],preds[:k,4])
                    assert np.array_equal(preds[:k,3],preds[:k,-1])
                    exact+=1
                if f in CELLS:
                    memory_exact+=1
                total+=1
    return {"checkpoints":total,"shared_alarm_clone":exact,"bank_witness_max_error":witness_max_error,
            "factorial_shared_prefix_checkpoints":memory_exact}


def cost_curves(folder,rr,output):
    order=None
    costs=[]
    actual=[]
    panels=[]
    for f in CELLS:
        for r in rr:
            with np.load(folder/f"{f}__{r}.npz",allow_pickle=False) as d:
                order=d["order"].tolist()
                actual.append(np.cumsum((d["actual_prediction"]-d["outcomes"][:,None])**2,axis=0))
                panels.append(((d["panel_prediction"]-d["panel_truth"][::8,:,None])**2).mean(axis=1))
                costs.append(d["cpu_curve"][:,1:]/1e9)
    a=np.mean(actual,axis=0)
    p=np.mean(panels,axis=0)
    c=np.mean(costs,axis=0)
    with output.open("x",encoding="utf-8",newline="") as fp:
        writer=csv.writer(fp)
        writer.writerow(["observations_before_prediction",*[f"cumulative_actual_mse_sum_{k}" for k in order],
                         *[f"panel_mse_{k}" for k in order],
                         "cumulative_cpu_Direct","cumulative_cpu_SoftMemory","cumulative_cpu_AwareHard",
                         "cumulative_cpu_window","cumulative_cpu_mdi"])
        for i,t in enumerate(range(0,len(a),8)):
            writer.writerow([t,*a[t],*p[i],*c[i]])
    return dict(zip(("Direct","SoftMemory","AwareHard","window","mdi"),c[-1].tolist()))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    folder=STUDY/"runs"/args.run
    assert json.loads((folder/"completion.json").read_bytes())["status"]=="complete"
    provenance=json.loads((folder/"provenance.json").read_bytes())
    stage=provenance["stage"]
    rr=list(roots(stage))
    assert provenance["roots"]==rr
    f=CELLS if stage=="calibration" else (*CELLS,*DEV["stress"])
    rows={(k,r):json.loads((folder/f"{k}__{r}.json").read_bytes()) for k in f for r in rr}
    results={"id":args.run,"stage":stage,"roots":rr,"readback":readback(folder,rr,f,rows),
             "MechanismSeparation":factorial(rows,rr)}
    if stage!="calibration":
        results.update(ConditionalCalibration=calibration(rows,rr),AdaptiveResponse=response(rows,rr),SelectiveRevision=revision(rows,rr))
    if stage=="replication":
        results.update(ContinuousAdequacy=adequacy(folder,rr),history=history(folder,rr))
        tests=[results["MechanismSeparation"]["gain_against_one_bit"],
               results["ConditionalCalibration"]["paired_crps_gain"],
               *results["AdaptiveResponse"]["paired_panel_gain"].values(),
               *(results["SelectiveRevision"]["paired_changed_gain"][k] for k in ("windowLive","removeStructure")),
               results["ContinuousAdequacy"]["paired_gain"]]
        corrected=0.
        for i,test in enumerate(sorted(tests,key=lambda x:x["p"])):
            corrected=max(corrected,min(1.,(len(tests)-i)*test["p"]))
            test["p_holm"]=corrected
        keys=("MechanismSeparation","ConditionalCalibration","AdaptiveResponse","SelectiveRevision","ContinuousAdequacy")
        for key,j in zip(keys,([0],[1],[2,3],[4,5],[6])):
            results[key]["registered_gate"] = results[key]["margin_pass"] and all(tests[i]["p_holm"]<=.05 for i in j)
        pending=all(results[k]["registered_gate"] for k in ("AdaptiveResponse","SelectiveRevision"))
        results["DiscriminativeInquiry"]={"integrated":False,"entry_gate":pending}
        results["CumulativeLearning"]={"integrated":False,"entry_gate":pending}
        results["mean_cpu_seconds"]=cost_curves(folder,rr,args.output.with_name("CPU_EXPERIENCE_CURVES.csv"))
    write_json(args.output,results)
    print({k:v.get("registered_gate",v.get("margin_pass")) for k,v in results.items() if isinstance(v,dict)},flush=True)


if __name__=="__main__":
    main()
