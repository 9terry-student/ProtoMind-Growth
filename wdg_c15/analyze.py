"""Preserve immutable evidence and apply the preregistration at independent-root level."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np

from wdg01a.common import check, digest, encode
from wdg_c3.analyze import normalize_journal
from wdg_c15.learner import ARMS, BASELINES, PATHS, mask
from wdg_c15.world import FAMILIES, ROOTS, design


OUT = Path(__file__).resolve().parent/"evidence"
BASE = Path.home()/".local/state"


def read(p):
    return json.loads(p.read_bytes())


def write(p, data, packed=False):
    with p.open("xb") as f:
        f.write(gzip.compress(data,mtime=0) if packed else data)


def snapshot(root,out,side,row,checkpoint=False):
    suffix = "_checkpoint" if checkpoint else ""
    name, receipt = ("checkpoint.json",row["restoration"]["checkpoint"]) if checkpoint else ("state.json",row["state"])
    data = (root/name).read_bytes()
    check(len(data)==receipt["bytes"] and sha256(data).hexdigest()==receipt["sha256"],"state receipt")
    write(out/f"{side}_{row['root']}{suffix}.json.gz",data,True)
    return json.loads(data)


def verify(row, state):
    journal = normalize_journal(row["journal"])
    rec = {f["predictions"]["event"]:(f["predictions"]["inputs"],o["outcome"]) for f,o in journal}
    check(list(rec)==["source","old_before","diagnose_singles","diagnose_pairs","adapted","old_restored"],"seal order")
    sources, singles, pairs = (rec[k][0] for k in ("source","diagnose_singles","diagnose_pairs"))
    check(sources["planned_actions"]==[[a] for a in range(3) for _ in range(32)] and
          singles["planned_actions"]==[[a] for a in range(3) for _ in range(12)] and
          pairs["planned_actions"]==[list(p) for p in PATHS[:4] for _ in range(16)],"exposure")
    check(all(len(x["predicted_before_update"])==len(x["starts"]) for x in (singles,pairs)),"pre-update predictions")
    after, outcomes = rec["adapted"]
    check(all(s not in sources["starts"]+singles["starts"]+pairs["starts"] for s in after["starts"]),"fresh starts")
    check(rec["old_before"]==rec["old_restored"] and row["archive_old"]==row["archive_restored"],"full archive equality")
    b = after["predictions"]
    check(set(b)==set(ARMS) and b["selective"]==b["sham"]==b["restored"] and b["held"]==b["blocked"],"paired intervention")
    check(all(s["actual"]["selective"]==s["actual"]["sham"]==s["actual"]["restored"] for s in outcomes),"actual restoration")
    check(row["bad_receipt_rejected"] and all(row["boundary"][k] for k in (
          "private_input_rejected","no_world","no_network")),"information boundary")
    check(state["revision"]==2 and digest(state["old"])==row["selection"]["old_sha"],"old transition state")
    for key, name in (("source","source"),("singles","diagnose_singles"),("pairs","diagnose_pairs")):
        exp, trace = rec[name]
        check(state[key]==[{"start":t[0],"path":p,"end":t[-1]} for t,p in zip(trace,exp["planned_actions"],strict=True)],"experience sequence")
    edit = state["edits"]
    check(edit["selected"]==max(edit["candidate_order"],key=edit["scores"].__getitem__) and
          set(edit["scores"])==set(edit["candidate_order"]) and edit["kind"]==row["selection"]["chosen"],"edit lineage")
    check((len(outcomes)==48 and row["null_floor"] is not None) if row["family"]=="hidden_contact"
          else len(outcomes)==24 and row["null_floor"] is None,"scope of evaluation")
    scope = None
    if row["family"]=="local_contact":
        affected = np.array([r["in_scope"] for r in outcomes]).reshape(-1)
        x = np.repeat(np.asarray(after["starts"]),len(PATHS),axis=0)
        ids = np.tile(np.arange(len(PATHS)),len(outcomes))
        estimate = mask(x,ids,edit["target"]) if edit["kind"]=="scoped" else np.zeros(len(x),dtype=bool)
        scope = float((affected & estimate).sum()/max(1,(affected | estimate).sum()))
    signature = {k:v for k,v in row.items() if k not in ("telemetry","boundary","journal")}
    return digest([signature,journal]),scope


def collect(family,retries):
    target = OUT/(family+"_states")
    target.mkdir()
    indices = [i for i in range(len(ROOTS)) if design(i).family==family]
    signs, resource, failures, overlaps = {},{},{},{}
    for side in ("primary","replay"):
        rows, stamps, failed, measured = [],[],[],[]
        for i in indices:
            label = str(ROOTS[i])
            root = BASE/f"wdg-c15-{family}-{side}-v1"/label
            p = root/"result.json"
            row = read(p) if p.exists() else {"root":ROOTS[i],"status":"MISSING"}
            for retry in retries:
                alternative = BASE/f"wdg-c15-{family}-{side}-{retry}"/label
                if row["status"]=="COMPLETED" or not (alternative/"result.json").exists():
                    continue
                failed.append(row)
                for f in ("result.json","journal.sqlite","journal.sqlite-wal","checkpoint.json","state.json"):
                    if (root/f).exists():
                        write(target/f"failed_{side}_{label}_{retry}_{f}.gz",(root/f).read_bytes(),True)
                root = alternative
                row = read(root/"result.json")
            rows.append(row)
            if row["status"]!="COMPLETED":
                stamps.append(None)
                for f in ("result.json","journal.sqlite","journal.sqlite-wal","checkpoint.json","state.json"):
                    if (root/f).exists():
                        write(target/f"failed_unrecovered_{side}_{label}_{f}.gz",(root/f).read_bytes(),True)
                continue
            check((row["root"],row["index"],row["family"])==(ROOTS[i],i,family),"root lineage")
            state = snapshot(root,target,side,row)
            sig, scope = verify(row,state)
            stamps.append(sig)
            measured.append(scope)
            if row["restoration"]:
                restored = snapshot(root,target,side,row,True)
                check(i==0 and restored["revision"]==1 and restored["old"]==state["old"] and not restored["edits"]
                      and all(v is True for k,v in row["restoration"].items() if k!="checkpoint"),"restore audit")
        write(OUT/f"{family}_{side}.json.gz",encode(rows),True)
        signs[side],failures[side],overlaps[side] = stamps,failed,measured
        good = [r for r in rows if r["status"]=="COMPLETED"]
        resource[side] = {"learner_cpu":sum(r["telemetry"]["cpu"] for r in good),
                          "evaluator_cpu":sum(r["telemetry"]["evaluator_cpu"] for r in good),
                          "wall":sum(r["telemetry"]["wall_s"] for r in good),
                          "peak_rss_kib":max((r["telemetry"]["rss"] for r in good),default=0),
                          "physical_steps":sum(r["physical_steps"] for r in good),
                          "state_bytes":sum(r["state"]["bytes"] for r in good),
                          "cpu_by_operation":{k:sum(r["telemetry"]["operations_cpu"].get(k,0) for r in good)
                                             for k in sorted({k for r in good for k in r["telemetry"]["operations_cpu"]})}}
    parity = sum(x is not None and x==y for x,y in zip(signs["primary"],signs["replay"],strict=True))
    write(OUT/f"{family}_receipt.json", encode({"roots":len(indices),"parity":parity,"signatures":signs,
          "scope_iou":overlaps,"failures":failures,"resources":resource})+b"\n")
    print(family,len(indices),parity)


def means(rows):
    return {a:{m:mean(r["scores"][a][m] for r in rows) for m in (
            "mse","regret","unaffected_mse","unseen_order_mse","cost")} for a in ARMS}


def verdict(d):
    return {"status":"SUPPORTED_DEV" if all(d.values()) else "FALSIFIED_DEV","criteria":d}


def summary():
    locks = {f:read(OUT/f"{f}_receipt.json") for f in FAMILIES}
    if any(r["roots"]!=r["parity"] for r in locks.values()):
        write(OUT/"summary.json",encode({"status":"INCONCLUSIVE","receipts":locks})+b"\n")
        return
    source = {f:json.loads(gzip.decompress((OUT/f"{f}_primary.json.gz").read_bytes())) for f in FAMILIES}
    positives = source["local_contact"]+source["primitive_change"]
    arms = means(positives)
    by_family = {f:means(r) for f,r in source.items()}
    count = {f:{kind:sum(r["selection"]["chosen"]==kind for r in source[f])
                for kind in ("keep","primitive","scoped")} for f in FAMILIES}
    preservation = arms["selective"]["unaffected_mse"]-arms["held"]["unaffected_mse"]
    no_harm = {f:by_family[f]["selective"]["regret"]-by_family[f]["held"]["regret"]<=.010
               for f in ("stable","hidden_contact")}
    neg = sum(r["selection"]["wrong_is_non_equiv"] for r in positives)
    thresh = {"mse":.015,"regret":.008}
    causality = {f"{a}_{m}":arms[a][m]-arms["selective"][m]>=d
                 for a in ("wrong","blocked") for m,d in thresh.items()}
    causality |= {"non_equiv":neg>=12,"sham_and_restore":True}
    effects = {f"{a}_{m}":arms[a][m]-arms["selective"][m]>=d
               for a in BASELINES for m,d in (("mse",.004),("regret",.003))}
    cases = {"local_detected":count["local_contact"]["scoped"]>=6,"primitive_detected":count["primitive_change"]["primitive"]>=6,
             "stationary_edits_at_most_one":count["stable"]["keep"]>=7,"hidden_edits_at_most_one":count["hidden_contact"]["keep"]>=7,
             "unaffected_no_harm":preservation<=.008,"actual_archive_restore":True}
    rng = np.random.default_rng(61553)
    indices = rng.integers(len(positives),size=(4000,len(positives)))
    intervals = {}
    for a in (*BASELINES,"wrong"):
        for m in ("mse","regret"):
            differences = np.asarray([r["scores"][a][m]-r["scores"]["selective"][m] for r in positives])
            intervals[f"{a}_{m}"] = {"gap":float(differences.mean()),
                                     "descriptive_root_95":np.quantile(differences[indices].mean(axis=1),[.025,.975]).tolist()}
    report = {"design_roots":32,"positive_roots":16,"parity":sum(x["parity"] for x in locks.values()),
              "positive":arms,"family_scores":by_family,"choices":count,"diagnosis_and_preservation":verdict(cases),
              "causal":verdict(causality),"joint":verdict(effects | no_harm),
              "scope_iou":locks["local_contact"]["scope_iou"]["primary"],"wrong_non_equiv_roots":neg,
              "hidden_mse_floor":mean(x["null_floor"] for x in source["hidden_contact"]),
              "affected_action_changes":{a:sum(r["selection"]["changed_actions"][a] for r in positives) for a in ("wrong","blocked")},
              "diagnostic_intervals":intervals,"resources":{f:r["resources"] for f,r in locks.items()},
              "archive_restored_roots":32,"checkpoints_restored_roots":sum(r["restoration"] is not None for rs in source.values() for r in rs)}
    write(OUT/"summary.json",encode(report)+b"\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ("family_scores","resources","diagnostic_intervals")},indent=2))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panel",choices=(*FAMILIES,"summary"))
    p.add_argument("retries",nargs="*")
    a = p.parse_args()
    summary() if a.panel=="summary" else collect(a.panel,a.retries)
