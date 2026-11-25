"""Preserve raw sealed panels, verify replay and evaluate the frozen gates."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from wdg01a.common import check,digest,encode
from wdg_c3.analyze import normalize_journal
from wdg_c10.world import STRUCTURE_ROOTS,POLICY_ROOTS

HERE=Path(__file__).resolve().parent
E=HERE/"evidence"
DIRECTORY=Path.home()/".local/state"


def avg(values):
    values=list(values)
    return float(np.mean(values)) if values else None


def read(path):
    return json.loads(path.read_bytes())


def save(path,data):
    with path.open("xb") as f:
        f.write(data)


def archive(path,data):
    save(path,gzip.compress(data,mtime=0))


def state_payload(path,expected):
    raw=path.read_bytes()
    check(len(raw)==expected["bytes"] and sha256(raw).hexdigest()==expected["sha256"],"state mismatch")
    return raw


def preserve(panel,runs):
    roots=STRUCTURE_ROOTS if panel=="structure" else POLICY_ROOTS
    store=E/f"{panel}_states"
    store.mkdir()
    results={}
    science={}
    failures={}
    costs={}
    for side in ("primary","replay"):
        rows=[]
        tags=[]
        seen=[]
        errors=[]
        for root in roots:
            folder=DIRECTORY/f"wdg-c10-{panel}-{side}-v1"/str(root)
            row=read(folder/"result.json")
            check(row["root"]==root,"missing registered root")
            for attempt in runs:
                fixed=DIRECTORY/f"wdg-c10-{panel}-{side}-{attempt}"/str(root)
                if row["status"]!="COMPLETED" and (fixed/"result.json").exists():
                    errors.append(row)
                    for name in ("state.json","checkpoint.json","journal.sqlite"):
                        if (folder/name).exists():
                            archive(store/f"failed_{side}_{root}_{attempt}_{name}.gz",(folder/name).read_bytes())
                    folder=fixed
                    row=read(folder/"result.json")
            rows.append(row)
            if row["status"]!="COMPLETED":
                tags.append(None)
                continue
            check(row["bad_receipt_rejected"] and all(row["boundary"].get(x) for x in ("no_evaluator_mount","no_network","secrets_blocked")),"isolation receipt")
            actual=state_payload(folder/"state.json",row["state"])
            archive(store/f"{side}_{root}.json.gz",actual)
            decoded=json.loads(actual)
            if panel=="structure":
                for i,record in enumerate(decoded["bank"]):
                    check(digest(record["expr"])==record["sha"] and all(p<i for p in record["parents"]),"structural lineage")
            restore=row["result"].get("restore")
            if restore:
                check(all(restore[k] for k in ("same_rng_and_next_state","wrong_hash_rejected","exact_predictions_and_actions")),"restoration")
                archive(store/f"{side}_{root}_checkpoint.json.gz",state_payload(folder/"checkpoint.json",restore["checkpoint"]))
            rowsig=digest([row["result"],row["state"],normalize_journal(row["journal"])])
            tags.append(rowsig)
            seen.append(row)
        archive(E/f"{panel}_{side}.json.gz",encode(rows))
        side_metrics={"learner_cpu":sum(r["cost"]["cpu"] for r in seen),"evaluator_cpu":sum(r["cost"]["evaluator_cpu"] for r in seen),
                      "rss_kib_peak":max((r["cost"]["rss"] for r in seen),default=0),"state_bytes":sum(r["state"]["bytes"] for r in seen)}
        costs[side]=side_metrics
        results[side]=seen
        science[side]=tags
        failures[side]=errors
    same=sum(a is not None and a==b for a,b in zip(science["primary"],science["replay"],strict=True))
    return results["primary"],{"registered":len(roots),"valid":len(results["primary"]),"parity":same,"parity_hashes":science,
                               "cost":costs,"recovered_attempts":failures}


def structure(rows):
    def collect(kinds,stages=(2,3)):
        return [(r["root"],p) for r in rows if r["result"]["kind"] in kinds
                for p in r["result"]["rounds"] if p["stage"] in stages]
    def scores(batch):
        return {arm:avg(q["scores"][arm]["regret"] for _,q in batch)
                for arm in ("bank","fresh","capacity","permuted","usage_blocked","restored","sham")}
    def experiments(batch):
        chosen=[(r,q) for r,q in batch if q["trace"]["changed_cells"]>0]
        check(all(q["scores"]["bank"]==q["scores"]["restored"]==q["scores"]["sham"] for _,q in batch),"unequal restore")
        return {"rows":len(chosen),"roots":len({r for r,_ in chosen}),
                "gain_of_true_over_permuted":avg(q["scores"]["permuted"]["regret"]-q["scores"]["bank"]["regret"] for _,q in chosen),
                "gain_of_true_over_usage_blocked":avg(q["scores"]["usage_blocked"]["regret"]-q["scores"]["bank"]["regret"] for _,q in chosen)}
    joint=collect(("shared","revision"))
    negative=collect(("unrelated","simple"))
    null=collect(("unrelated",))
    pos,neg=scores(joint),scores(negative)
    diagnostic=experiments(joint)
    approval=avg(q["trace"]["arms"]["bank"]["approved"] for _,q in null)
    gates={"fresh_gain":pos["fresh"]-pos["bank"]>=.04 if joint else False,
           "walsh_gain":pos["capacity"]-pos["bank"]>=.04 if joint else False,
           "functional_content":diagnostic["roots"]>=10 and diagnostic["gain_of_true_over_permuted"]>=.035,
           "null_growth":approval is not None and approval<=.35,
           "negative_regret":neg["bank"]-neg["fresh"]<=.03 if negative else False}
    def uses_c(row):
        ids={j for j,a in enumerate(row["state_model"]["bank"]) if a["epoch"]==2 and a["parents"]}
        refs=row["result"]["rounds"][3]["trace"]["arms"]["bank"]["used_prior_ids"]
        return bool(ids.intersection(refs))
    nested={k:sum(uses_c(r) for r in rows if r["result"]["kind"]==k)
            for k in ("shared","revision","unrelated","simple")}
    return {"positive":pos,"negative":neg,"by_kind":{k:scores(collect((k,))) for k in ("shared","revision","unrelated","simple")},
            "by_stage":{stage:scores(collect(("shared","revision"),(stage,))) for stage in range(4)},
            "content_intervention":diagnostic,"null_approval":approval,"d_consumes_composed_c":nested,"gates":gates,
            "candidate_evaluations":{m:sum(q["trace"]["arms"][m]["tested_compositions"] for r in rows for q in r["result"]["rounds"])
                                     for m in ("bank","fresh")}}


def policy(rows):
    cells={k:{a:avg(r["result"]["trace"][k]["scores"][a] for r in rows) for a in v["scores"]}
            for k,v in rows[0]["result"]["trace"].items()} if rows else {}
    def response(row,key,arm="f4"):
        return row["result"]["trace"][key]["scores"][arm]
    grid=[f"{i}-{n}-{u}-{q}" for i in ("same","shift") for n in (6,24)
          for u in ("goal","mse") for q in (8,16)]
    def contrast(axis,left,right):
        def per_root(row):
            return avg(response(row,k)-response(row,"-".join(right if i==axis else f
                       for i,f in enumerate(k.split("-")))) for k in grid if k.split("-")[axis]==left)
        return [per_root(r) for r in rows]
    rng=np.random.default_rng(4101003)
    effects={}
    if not rows:
        return {"gates":{},"status":"INCONCLUSIVE"}
    for axis,a,b in ((0,"shift","same"),(1,"6","24"),(2,"mse","goal"),(3,"8","16")):
        dif=np.array(contrast(axis,a,b))
        reps=dif[rng.integers(len(dif),size=(5000,len(dif)))].mean(1)
        effects[a+"_minus_"+b]={"mean":float(dif.mean()),"root_bootstrap_descriptive":np.quantile(reps,[.025,.975]).tolist()}
    main=[r["result"]["trace"][k+"-24-goal-16"] for r in rows for k in ("same","shift")]
    gains=[c["scores"]["equal_budget_current_only"]-c["scores"]["f5"] for c in main]
    opportunities=[c for c in main if c["f4"]=="reuse" and c["scores"]["equal_budget_current_only"]-c["scores"]["f4"]>=.025]
    hits=sum(c["f5"]=="reuse" for c in opportunities)
    shift=avg(response(r,"shift-24-goal-16","f5")-response(r,"shift-24-goal-16","equal_budget_current_only") for r in rows)
    gates={"whole_panel_improvement":avg(gains)>=.008,"shift_noninferiority":shift<=.010,
           "reuse_retention":hits/len(opportunities)>=2/3 if opportunities else None}
    return {"gates":gates,"all_cells":cells,"f4_effects_on_regret":effects,"primary_f5_gain_over_current":avg(gains),
            "primary_shift_excess_regret":shift,"f5_opportunities":len(opportunities),"f5_opportunities_used":hits,
            "main_gate_open":sum(c["gate"] for c in main),"main_decisions":len(main)}


def main():
    panel=sys.argv[1]
    rows,meta=preserve(panel,sys.argv[2:])
    if panel=="structure":
        for r in rows:
            r["state_model"]=json.loads(gzip.decompress((E/f"structure_states/primary_{r['root']}.json.gz").read_bytes()))
        report=structure(rows)
    else:
        report=policy(rows)
    gates=report["gates"]
    verdict="INCONCLUSIVE"
    if meta["registered"]==meta["valid"]==meta["parity"]:
        if any(x is False for x in gates.values()):
            verdict="FALSIFIED_DEV"
        elif gates and all(gates.values()):
            verdict="SUPPORTED_DEV"
    result=meta|report|{"status":verdict}
    save(E/f"{panel}_summary.json",encode(result)+b"\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("all_cells","parity_hashes")},indent=2))


if __name__=="__main__":
    main()
