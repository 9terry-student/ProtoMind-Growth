"""Preserve matching roles and test separate memory and future-experience hypotheses."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np

from wdg01a.common import check,digest,encode
from wdg_c3.analyze import normalize_journal
from wdg_c13.learner import CHANNELS,MEMORY,POLICIES
from wdg_c13.world import FAMILIES,ROOTS,design

BASE=Path.home()/".local/state"
OUT=Path(__file__).resolve().parent/"evidence"


def read(path):
    return json.loads(path.read_bytes())


def write(path,data):
    with path.open("xb") as f:
        f.write(data)


def zip_out(path,data):
    write(path,gzip.compress(data,mtime=0))


def checked(path,receipt):
    raw=path.read_bytes()
    check(len(raw)==receipt["bytes"] and sha256(raw).hexdigest()==receipt["sha256"],"state snapshot")
    return raw


def preserve(family,retries):
    states=OUT/(family+"_states")
    states.mkdir()
    records,all_digest,failed,cost={},{},{},{}
    for side in ("primary","replay"):
        rows=[]
        marks=[]
        failures=[]
        for index,r in enumerate(ROOTS):
            if design(r,index).family!=family:
                continue
            root=BASE/f"wdg-c13-{family}-{side}-v1"/str(r)
            row=read(root/"result.json")
            for retry in retries:
                patch=BASE/f"wdg-c13-{family}-{side}-{retry}"/str(r)
                if row["status"]=="COMPLETED" or not (patch/"result.json").exists():
                    continue
                failures.append(row)
                for p in ("journal.sqlite","checkpoint.json","state.json"):
                    if (root/p).exists():
                        zip_out(states/f"failed_{side}_{r}_{retry}_{p}.gz",(root/p).read_bytes())
                root=patch
                row=read(root/"result.json")
            rows.append(row)
            check(row["root"]==r,"root identity")
            if row["status"]!="COMPLETED":
                marks.append(None)
                for p in ("journal.sqlite","checkpoint.json","state.json"):
                    if (root/p).exists():
                        zip_out(states/f"failed_unrecovered_{side}_{r}_{p}.gz",(root/p).read_bytes())
                continue
            check(row["bad_receipt_rejected"] and all(row["boundary"][k] for k in
                  ("private_input_rejected","no_world","no_network")),"isolation proof")
            raw=checked(root/"state.json",row["state"])
            z=json.loads(raw)
            check(len(z["warm"])==32 and all(len(x)==24 for x in z["data"].values()),"actual source budget")
            check(set(z["receivers"])=={"four","twelve"} and set(z["memories"])=={"current","future"},"state completeness")
            check(z["revision"]==12,"update order")
            check(row["B"]["source_route_counts"]["coverage"]==[6]*4 and
                  min(row["B"]["source_route_counts"]["mixed"])>=3,"coverage treatment")
            original=z["data"]["coverage"]
            changed=[{**x} for x in original]
            for x,y in z["source"]["shuffle"]["pairs"]:
                check(original[x]["route"]==original[y]["route"],"content mismatch")
                changed[x]["aux"]=original[y]["aux"]
            check(digest(changed)==z["source"]["shuffle"]["shuffled_sha"]!=z["source"]["shuffle"]["baseline_sha"],
                  "invalid content intervention")
            zip_out(states/f"{side}_{r}.json.gz",raw)
            ck=row["B"]["restoration"]
            if ck:
                check(all(ck[k] for k in ("damaged_hash_rejected","same_rng_and_source_state",
                                          "same_next_update","same_prediction_and_action")),"restore evidence")
                initial=checked(root/"checkpoint.json",ck["checkpoint"])
                check("shuffle" not in json.loads(initial)["source"],"checkpoint order")
                zip_out(states/f"{side}_{r}_checkpoint.json.gz",initial)
            journal=normalize_journal(row["journal"])
            check(len(journal)==28,"missing seals")
            regime=next(f["predictions"]["inputs"] for f,o in journal
                        if f["predictions"]["event"]=="B_new_label_routes")
            check(row["B"]["withheld_future_calibration_route"] not in regime["routes"]["cal"],"unseen goal-route exposed")
            marks.append(digest([{k:v for k,v in row.items() if k not in ("journal","telemetry","boundary")},journal]))
        good=[r for r in rows if r["status"]=="COMPLETED"]
        zip_out(OUT/f"{family}_{side}.json.gz",encode(rows))
        records[side]=good
        all_digest[side]=marks
        failed[side]=failures
        cost[side]={"learner_cpu":sum(r["telemetry"]["cpu"] for r in good),
                    "evaluator_cpu":sum(r["telemetry"]["evaluator_cpu"] for r in good),
                    "rss_peak_kib":max((r["telemetry"]["rss"] for r in good),default=0),
                    "final_state_bytes":sum(r["state"]["bytes"] for r in good),
                    "cpu_by_operation":{k:sum(r["telemetry"]["operations_cpu"].get(k,0) for r in good)
                                        for k in (good[0]["telemetry"]["operations_cpu"] if good else {})}}
    parity=sum(a is not None and a==b for a,b in zip(all_digest["primary"],all_digest["replay"],strict=True))
    out={"family":family,"total_roots":len(all_digest["primary"]),"valid_primary":len(records["primary"]),
         "parity":parity,"matched_science_signatures":all_digest,"historical_failures":failed,"resources":cost}
    write(OUT/f"{family}_receipt.json",encode(out)+b"\n")
    print(family,out["valid_primary"],parity)


def source_measure(rows):
    return {p:mean(mean(q["error"] for b in r["B"]["acquisition"] for q in b["scores"][p]) for r in rows)
            for p in POLICIES}


def future(rows,stage="twelve",withheld=False):
    axes=("brier","ridge_brier","error")
    result={}
    for k in CHANNELS:
        result[k]={m:mean(mean(q[m] for q in r["B"]["future_holdout"][stage][k]
                               if not withheld or q["route"]==r["B"]["withheld_future_calibration_route"]) for r in rows)
                   for m in axes}
    return result


def memory(rows,goal):
    return {a:{m:mean(mean(v[m] for v in r["A"][goal]["holdout"][a]) for r in rows)
               for m in ("error","brier")} for a in MEMORY}


def relative(rows,stage,x,y,m):
    root_scores=[]
    for r in rows:
        q=r["B"]["future_holdout"][stage]
        root_scores.append(mean(v[m] for v in q[y])-mean(v[m] for v in q[x]))
    a=np.asarray(root_scores)
    rng=np.random.default_rng(310413)
    dist=a[rng.integers(len(a),size=(4000,len(a)))].mean(axis=1)
    return {"mean":float(a.mean()),"root_resampling_descriptive_95":np.quantile(dist,[.025,.975]).tolist()}


def verdict(items):
    return "SUPPORTED_DEV" if all(items.values()) else "FALSIFIED_DEV"


def study_b(rows,null):
    now=source_measure(rows)
    out=future(rows)
    neg=future(null)
    delta=lambda i,j,m:out[j][m]-out[i][m]
    coverage={m:delta("coverage","focused",m)>=(.025 if m=="error" else .012) for m in ("brier","ridge_brier","error")}
    non_equiv=sum(any(a["p"]!=b["p"] for a,b in zip(r["B"]["future_holdout"]["twelve"]["coverage"],
                                                  r["B"]["future_holdout"]["twelve"]["coverage_shuffled"],strict=True))
                     for r in rows)
    content={m:delta("coverage","coverage_shuffled",m)>=.01 for m in ("brier","ridge_brier")}
    content["non_equivalent"]=non_equiv>=16
    mixed={m:delta("mixed","focused",m)>=(.025 if m=="error" else .01) for m in ("brier","ridge_brier","error")}
    mixed|={"current_safety":now["mixed"]-now["focused"]<=.06,
            "null_safety":neg["mixed"]["error"]-neg["focused"]["error"]<=.05,
            "no_worse_than_variance":all(delta("mixed","variance",m)>=-.01 for m in ("brier","ridge_brier","error"))}
    return {"current_error":now,"future_12":out,"future_4":future(rows,"four"),
            "withheld_goal_route_12":future(rows,withheld=True),"null_future":neg,
            "coverage":{"criteria":coverage,"status":verdict(coverage)},
            "mixed_joint":{"criteria":mixed,"status":verdict(mixed)},
            "content":{"criteria":content,"non_equivalent_roots":non_equiv,"status":verdict(content)},
            "coverage_vs_focused":{m:relative(rows,"twelve","coverage","focused",m) for m in ("brier","ridge_brier","error")},
            "source_route_counts":{p:[sum(r["B"]["source_route_counts"][p][i] for r in rows) for i in range(4)] for p in POLICIES}}


def study_a(rows,null):
    scores=memory(rows,"future")
    diff=lambda k,m:scores[k][m]-scores["selected"][m]
    best={k:diff(k,"brier")>=(.025 if k=="fixed_last" else .010)
          for k in ("fixed_last","fixed_full","general_rff")}
    changed=sum(r["A"]["future"]["changed_predictions"]>0 for r in rows)
    replacement={"non_equivalent_roots":changed>=16,"brier":diff("replaced","brier")>=.02,
                 "error":diff("replaced","error")>=.04}
    block={"brier":diff("blocked","brier")>=.02,"error":diff("blocked","error")>=.05,
           "sham_and_restore":scores["sham"]==scores["restored"]==scores["selected"]}
    switches=[{k:d["selected"]["slot"]!=d["previous"] for k,d in r["A"]["future"]["memory"]["memory"].items()} for r in rows]
    switches_null=[{k:d["selected"]["slot"]!=d["previous"] for k,d in r["A"]["future"]["memory"]["memory"].items()} for r in null]
    return {"future":scores,"current":memory(rows,"current"),"null":memory(null,"future"),
            "automatic_joint":{"criteria":best,"status":verdict(best)},
            "replacement":{"criteria":replacement,"non_equivalent_roots":changed,"status":verdict(replacement)},
            "blocked":{"criteria":block,"status":verdict(block)},
            "changed_future_slots":sum(sum(v.values()) for v in switches),"positive_slots":len(rows)*4,
            "changed_null_slots":sum(sum(v.values()) for v in switches_null),"null_slots":len(null)*4,
            "changed_future_actions":sum(r["A"]["future"]["changed_actions"] for r in rows),
            "changed_future_predictions":sum(r["A"]["future"]["changed_predictions"] for r in rows)}


def summary():
    receipts={f:read(OUT/f"{f}_receipt.json") for f in FAMILIES}
    if any(d["parity"]!=d["total_roots"] for d in receipts.values()):
        write(OUT/"summary.json",encode({"A":"INCONCLUSIVE","B":"INCONCLUSIVE","panel_receipts":receipts})+b"\n")
        return
    raw={f:json.loads(gzip.decompress((OUT/f"{f}_primary.json.gz").read_bytes())) for f in FAMILIES}
    rows=raw["latch"]+raw["irregular"]
    null=raw["null"]
    out={"roots":32,"positive_roots":24,"replay":sum(d["parity"] for d in receipts.values()),
         "A":study_a(rows,null),"B":study_b(rows,null),"resources":{f:x["resources"] for f,x in receipts.items()},
         "by_family":{f:{"future":future(raw[f]),"memory":memory(raw[f],"future")} for f in FAMILIES},
         "restore_roots":sum(r["B"]["restoration"] is not None for r in rows+null)}
    write(OUT/"summary.json",encode(out)+b"\n")
    print(json.dumps({k:v for k,v in out.items() if k!="by_family"},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("panel",choices=(*FAMILIES,"summary"))
    p.add_argument("retries",nargs="*")
    a=p.parse_args()
    if a.panel=="summary":
        summary()
    else:
        preserve(a.panel,a.retries)
