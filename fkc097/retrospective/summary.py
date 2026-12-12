from pathlib import Path
from collections import Counter
import json
from time import process_time,perf_counter
from resource import getrusage,RUSAGE_SELF
from hashlib import sha256
from fkc097.archive import put_atomic
from fkc046.run import blob

def analyze():
    start=process_time();wall=perf_counter()
    p=Path("fkc097")
    q=json.loads((p/"results/confirmatory_verification.json").read_bytes())
    assert not q["complete"] and q["records_complete"] and q["status"]=="INCOMPLETE"
    assert all(s=="INCOMPLETE"for s in q["decisions"].values())
    counts={m:Counter()for m in "FXT"}
    group={m:Counter()for m in "FXT"}
    primary={m:Counter()for m in "FXT"}
    local=[];launch=[]
    votes={k:[]for k in q["thresholds"]}
    all_lineages=q["lineages"]
    retro=0;elapsed=0;peak=0
    for seed in all_lineages:
        s=seed["seed"];row=json.loads((p/f"retrospective/history_{s}.json").read_bytes())
        assert row["hashes"]["assessment"]==sha256(blob(seed)+b"\n").hexdigest()
        retro+=row["process"]["cpu_s"];elapsed+=row["process"]["wall_s"]
        peak=max(peak,row["process"]["peak_kib"])
        arms={x["mode"]:x for x in row["history"]}
        chart={"seed":s,"status":seed["status"]}
        for m in "FXT":
            detail=seed["outcome"]["details"][m];hist=arms[m];r=hist["sensitivity"]
            measures=Counter(detail["metrics"]);counter=Counter(r["counts"])
            assert measures["successful_differences"]==counter["contrasts"] and len(hist["groups"])==measures["distinct_success"]
            counter["distinct"]=len(r["retained"])
            counter["paired_keys"]=len({k for k,a,b in r["pairings"]})
            counter["joint"]=len(r["joint"]);counter["used"]=sum(int(z[2])for z in r["joint"])
            for g in hist["groups"]:
                kind=g["exploratory_class"]
                if g["literal"]in r["retained"]:counter["remains_"+kind]+=1
                if g["pairings"]:counter["paired_raw_"+kind]+=1
                if kind=="UNEQUAL_OPEN_NORMAL_FORMS":counter["wrong_open"]+=1
                if g["literal_counter_after_first_success"]:counter["actual_counter"]+=1
                if g["recorded_birth"]and g["recorded_birth"]["consequential"]:
                    counter["joint_original_"+kind]+=1
                    counter["original_later_opportunities"]+=int(g["recorded_birth"]["period"]<128)
                    counter["original_held"]=counter["original_held"]+bool(g["recorded_birth"]["held"])
                    counter["same_review_birth_total"]+=len(g["ordered_children_same_review"])
                if m=="X":
                    trial=[e for e in g["new_contrasts"]if e["absent_in_F"]]
                    if trial:
                        key=g["literal"];f=seed["outcome"]["details"]["F"]
                        roles=next((z["observations"]for z in detail["formations"]if z["key"]==key),[])
                        local.append({"seed":s,"key":key,"rows":[x["row"]for x in trial],
                              "F_also_succeeded":key in f["strict_contrasts"],
                              "open":kind,"as_roles":[y["row"] for y in roles if y["row"]in {z["row"]for z in trial}]})
            chart[m]=[measures["successful_differences"],measures["distinct_success"],counter["residual"],counter["distinct"]]
            counts[m].update(counter);group[m].update(hist["counts"])
            if seed["status"]=="PASSED":primary[m].update(counter)
        launch.append(chart)
        R={m:arms[m]["sensitivity"]for m in arms}
        v={"exposure":bool(set(R["F"]["exposure"])-set(R["T"]["retained"])),
           "choice":bool(R["X"]["counts"].get("local_choice")),
           "gain":len(R["X"]["retained"])>max(len(R[m]["retained"])for m in "FT")}
        for m in "FX":
            v["paired_"+m]=bool(R[m]["pairings"])
            v["joint_"+m]=bool(R[m]["joint"])
            v["use_"+m]=any(u[2]for u in R[m]["joint"])
        for k,yes in v.items():
            if yes:votes[k].append(s)
    return {"warning":"Exploratory. Includes 92153 separate proof. Primary audit incomplete; no substituted decisions.",
            "activity":launch,"totals":counts,"direct_subset":primary,"semantic_counts":group,
            "descriptive_sensitivity":votes,"local":local,
            "resource":{"semantic_audit_cpu_s":retro,"semantic_audit_wall_s_sum":elapsed,
                        "semantic_audit_peak_kib":peak,"summary_cpu_s":process_time()-start,
                        "summary_wall_s":perf_counter()-wall,"summary_peak_kib":getrusage(RUSAGE_SELF).ru_maxrss}}

if __name__=="__main__":
    out=analyze()
    put_atomic(Path("fkc097/retrospective/summary.json"),blob(out)+b"\n")
    print(out["activity"]);print(out["descriptive_sensitivity"]);print(out["totals"])
