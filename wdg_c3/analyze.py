"""Verify receipts, summarize all registered roots, and preserve raw failures and replay."""
import argparse
import gzip
import json
from math import sqrt
from pathlib import Path
import sqlite3

from wdg01a.common import check, digest, encode
from wdg_multicore.isolation import verify_evaluator_receipt


def read(path):
    return json.loads(path.read_bytes())


def physics_bound(value, low, high):
    return max(low,min(value,high))


def wilson(n, total):
    if total == 0:
        return None
    p, z = n/total, 1.959963984540054
    denominator = 1+z*z/total
    mid=(p+z*z/(2*total))/denominator
    span=z*sqrt(p*(1-p)/total+z*z/(4*total**2))/denominator
    return [physics_bound(mid-span,0,1),physics_bound(mid+span,0,1)]


def normalize_journal(rows, key=None):
    seq, old = 0,"0"*64
    stable=[]
    for e in rows:
        seq+=1
        body={k:v for k,v in e.items() if k not in {"seq","sha"}}
        check(e["seq"]==seq and e["sha"]==digest([seq,old,body]),"broken evidence chain")
        old=e["sha"]
        payload=e["payload"]
        expected=("LOCK","STARTED","RESULT")[(seq-1)%3]
        check(e["kind"]==expected,"prediction disrupted")
        if expected=="LOCK":
            lock=payload["lock"]
            h=payload["lock_sha256"]
            check(digest(lock)==h,"sealed forecast changed")
        elif expected=="STARTED":
            check(h==payload["lock_sha256"],"mismatched lock")
            attempt=payload["attempt"]
        else:
            receipt=payload["receipt"]
            result=verify_evaluator_receipt(receipt,key) if key else receipt["result"]
            check((result["lock_sha256"],result["attempt"])==(h,attempt)
                  and result["evaluated_at"]>=lock["fixed_at"]
                  and digest(result)==payload["result_sha256"],"mismatched result")
            for k in ("world_seal","evaluator_sha256"):
                check(result[k]==lock["prediction"][k],f"wrong {k}")
            stable.append([lock["prediction"],{k:v for k,v in result.items()
                            if k not in {"attempt","evaluated_at","lock_sha256"}}])
    check(seq%3==0,"unfinished sealed journal")
    return stable


def clean(item):
    if isinstance(item,dict):
        # Only non-scientific identity, runtime and authentication fields.
        return {k:clean(v) for k,v in item.items()
                if k not in {"token","warm_start_cpu","neural_pretrain_cpu","learn_cpu",
                             "evaluator_sha256","world_seal"}}
    if isinstance(item,list):
        return [clean(x) for x in item]
    return item


def tb_science(row, folder):
    key=(folder/"key").read_bytes()
    return clean({"training":row["training"],"learning_trace":row["learning_trace"],
                  "checkpoint":row["checkpoint"]["state"],"slots":row["checkpoint"]["slots"],
                  "direct":row["native_direct_sha256"],"public":row["public"],
                  "predictions_results":normalize_journal(row["journal"],key),"tests":row["tests"]})


def p18_science(row):
    views={}
    for name,v in row["views"].items():
        views[name] = {k:v[k] for k in ("before","after","retention","learner","update_trace","alignment","gate","a_delta","b_gain_vs_fresh")}
        views[name]["target_journal"]=normalize_journal(v["journal"])
        views[name]["actual"]={k:{**{i:j for i,j in g.items() if i!="journal"},
                                  "actual_goal_journal":normalize_journal(g["journal"])}
                               for k,g in v["actual"].items()}
    return clean({"initial":row["archive_before"],"source_history":row["source_trace"],
                  "source_journal":normalize_journal(row["source_journal"]),
                  "integration":row["integration"],"views":views})


def tb_summary(row):
    if row["status"]!="COMPLETED":
        return row
    metrics=row["planning"]["native"]["metrics"]
    proof=row["private"]["physics"]
    slot=proof["goals"]["RELATION_REQUIRED"]["task"]["required_slot"]
    learned=row["checkpoint"]["slots"]
    intact=metrics["native"]["goals"]
    required="relation_required"
    found=slot in learned
    others=[s for s in learned if s!=slot]
    treated=metrics[f"slot:{slot}"]["goals"] if found else None
    irrelevant=metrics[f"slot:{min(others)}"]["goals"] if others else None
    loss=bool(found and intact[required]["success"] and not treated[required]["success"])
    no_collateral=bool(found and all(not intact[g]["success"] or treated[g]["success"]
                                       for g in ("base_sufficient","null") if g in intact))
    unrelated_ok=bool(others and irrelevant[required]["success"])
    artifact=not row["planning"]["native"]["metrics"]["sham"]["goals"][required]["success"]
    counts={}
    errors={}
    harms={}
    for view,r in row["planning"].items():
        scores=r["metrics"]
        counts[view]={arm:{g:int(n["success"]) for g,n in value["goals"].items()}
                      for arm,value in scores.items()}
        errors[view]={arm:{g:[m["error"],m["regret"],m["first_action_oracle_rank"]]
                           for g,m in value["goals"].items()} for arm,value in scores.items()}
        masks=[arm for arm in scores if arm.startswith("slot:")]
        harms[view]={g:{"no_slot_rescue":scores["no_slot"]["goals"][g]["success"],
                        "specific_slot_rescue":[a for a in masks if scores[a]["goals"][g]["success"]],
                        "fresh_succeeds":scores["fresh"]["goals"][g]["success"]}
                     for g,x in scores["native"]["goals"].items() if not x["success"]
                     and g in ("base_sufficient","null","wrong_relation","false_context")
                     and any(scores[a]["goals"][g]["success"] for a in ["no_slot","fresh",*masks])}
    return {"root":row["seed"],"status":"COMPLETED","required_slot":slot,"learned":learned,
            "required_found":found,"intact_goal":intact[required]["success"],
            "targeted_goal_lost":loss,"unrelated_slot":min(others) if others else None,
            "unrelated_success":unrelated_ok,"no_collateral":no_collateral,
            "strict":bool(loss and unrelated_ok and no_collateral and not artifact),
            "success_by_view":counts,"error_regret_rank_by_view":errors,"false_transfer":harms}


def p18_summary(row):
    if row["status"]!="COMPLETED":
        return row
    return {name:{"pre":{k:v["mse"] for k,v in view["before"].items()},
                  "post":{k:v["mse"] for k,v in view["after"].items()},
                  "retention":view["retention"],"route":view["learner"]["route"],
                  "alignment":{k:v for k,v in view["alignment"].items()
                               if k in {"action_accuracy","sensor_error_fro","physical_claim_applicable","same_sensor_distinct_behavior"}},
                  "goal_success":{k:v["score"] for k,v in view["actual"].items()},
                  "regret":{k:v["regret"] for k,v in view["actual"].items()},
                  "goal_actions":{k:v["actions"] for k,v in view["actual"].items()},
                  "gate":view["gate"],"a_delta":view["a_delta"],"b_gain_vs_fresh":view["b_gain_vs_fresh"],
                  "causal_goal_pair":{
                    "gate_prevented_harm":sum(a["success"] and not b["success"] for a,b in
                      zip(view["actual"]["H006_NATIVE"]["records"],view["actual"]["H006_GATE_DISABLED"]["records"],strict=True)),
                    "gate_opportunity_cost":sum(not a["success"] and b["success"] for a,b in
                      zip(view["actual"]["H006_NATIVE"]["records"],view["actual"]["H006_GATE_DISABLED"]["records"],strict=True)),
                    "reuse_helped":sum(a["success"] and not b["success"] for a,b in
                      zip(view["actual"]["H006_NATIVE"]["records"],view["actual"]["H006_REUSE_BLOCKED"]["records"],strict=True)),
                    "reuse_harmed":sum(not a["success"] and b["success"] for a,b in
                      zip(view["actual"]["H006_NATIVE"]["records"],view["actual"]["H006_REUSE_BLOCKED"]["records"],strict=True)),
                  }} for name,view in row["views"].items()}


def run_data(folder):
    return {p.name:read(p/"result.json") for p in sorted(folder.iterdir()) if (p/"result.json").is_file()}


def failed_journals(path):
    found={}
    for db in path.rglob("journal.sqlite"):
        try:
            with sqlite3.connect(db.as_uri()+"?mode=ro",uri=True) as conn:
                found[db.relative_to(path).as_posix()]=[
                    [x,y,z,json.loads(body)] for x,y,z,body in conn.execute("select seq, previous, sha, body from journal order by seq")]
        except sqlite3.Error as exc:
            found[db.relative_to(path).as_posix()]={"read_error":str(exc)}
    return found


def main():
    ap=argparse.ArgumentParser()
    for n in ("tb-primary","tb-replay","p18-primary","p18-replay","output"):
        ap.add_argument("--"+n,type=Path,required=True)
    ap.add_argument("--prior",type=Path,action="append",default=[])
    a=ap.parse_args()
    a.output.mkdir(exist_ok=True)
    def save(label,data):
        with (a.output/(label+".json.gz")).open("xb") as f:
            f.write(gzip.compress(encode(data),mtime=0))
    out={}
    for t in ("tb","p18"):
        rp,rr=(getattr(a,f"{t}_{k}") for k in ("primary","replay"))
        p,r=run_data(rp),run_data(rr)
        expected=13 if t=="tb" else 2
        check(len(p)==len(r)==expected and p.keys()==r.keys(),"missing registered root")
        science=tb_science if t=="tb" else lambda row,folder:p18_science(row)
        match={}
        resources={}
        for label,rows in (("primary",p),("replay",r)):
            costs=([c for row in rows.values() for c in row.get("costs",{}).values()] if t=="tb"
                   else [row[x] for row in rows.values() if row["status"]=="COMPLETED"
                         for x in ("learner_cost","cost")])
            resources[label]={"cpu_seconds":sum(x["cpu_seconds"] for x in costs),
                              "peak_rss_kib":max((x["peak_rss_kib"] for x in costs),default=None),
                              "max_root_wall":max((x.get("seconds",x.get("wall",0)) for x in rows.values()),default=None)}
        for k,x in p.items():
            y=r[k]
            if x["status"]==y["status"]=="COMPLETED":
                match[k]=(science(x,rp/k)==science(y,rr/k))
            else:
                match[k]="TECHNICAL_HOLD"
        save(t+"_primary",p)
        save(t+"_replay",r)
        summarize=tb_summary if t=="tb" else p18_summary
        summary={k:summarize(v) for k,v in p.items()}
        out[t]={"matched":match,"resources":resources,"roots":summary}
        if t=="tb":
            counts={c:sum(bool(v.get(c)) for v in summary.values())
                    for c in ("required_found","intact_goal","targeted_goal_lost","strict")}
            out[t]["pool_counts"]={"eligible":len(p),**counts,
                                   "technical_failures":sum(x=="TECHNICAL_HOLD" for x in match.values()),
                                   "strict_wilson_interval_descriptive":wilson(counts["strict"],len(p))}
    for path in a.prior:
        old=run_data(path)
        if old:
            save(path.name,{"results":old,"failed_journal_prefixes":
                             {k:failed_journals(path/k) for k,x in old.items() if x["status"]=="TECHNICAL_FAILURE"}})
    with (a.output/"summary.json").open("x",encoding="utf8") as h:
        json.dump(out,h,indent=2,allow_nan=False)
        h.write("\n")
    print(json.dumps({t:{k:v for k,v in out[t].items() if k!="roots"} for t in out},indent=2))


if __name__=="__main__":
    main()
