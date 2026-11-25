"""Verify raw ordered experience, governance seals, states and root-level results."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np

from wdg01a.common import check, digest, encode
from wdg_c3.analyze import normalize_journal
from wdg_c14.learner import ADAPT, ARMS, ORDERS
from wdg_c14.world import FAMILIES, ROOTS, design


OUT = Path(__file__).resolve().parent/"evidence"
STATE = Path.home()/".local/state"


def read(p):
    return json.loads(p.read_bytes())


def write(p, raw, packed=False):
    with p.open("xb") as out:
        out.write(gzip.compress(raw, mtime=0) if packed else raw)


def preserve_state(root, states, side, row, checkpoint):
    ptr, src = (row["restoration"]["checkpoint"], "checkpoint") if checkpoint else (row["state"], "state")
    path = root/(src+".json")
    raw = path.read_bytes()
    check(len(raw) == ptr["bytes"] and sha256(raw).hexdigest() == ptr["sha256"], "state receipt mismatch")
    name = f"{side}_{row['root']}" + ("_checkpoint" if checkpoint else "")
    write(states/(name+".json.gz"), raw, True)
    return json.loads(raw)


def audit(row, state):
    journal = normalize_journal(row["journal"])
    check(len(journal) == 4, "seal count")
    events = [(f["predictions"]["event"], f["predictions"]["inputs"], o) for f,o in journal]
    check([label for label, _, _ in events] == ["source_single", "zero_shot", "new_pairs", "few_shot"], "seal order")
    before, zero, extra, few = [x[1] for x in events]
    check(before["planned_actions"] == [[j] for j in range(3) for _ in range(24)],"source single only")
    check(extra["planned_actions"] == [list(p) for p in ORDERS for _ in range(4)],"pair label budget")
    check(zero["starts"] == few["starts"] and zero["goals"] == few["goals"] and
          all(x not in extra["starts"] for x in zero["starts"]), "controlled scenarios and untouched evaluation")
    check(set(zero["predictions"]) == set(ARMS) and set(few["predictions"]) == set(ADAPT), "arm coverage")
    check(zero["predictions"]["graph"] == zero["predictions"]["restored"] == zero["predictions"]["sham"],
          "sham and original replay")
    check(row["zero"]["graph"] == row["zero"]["restored"] == row["zero"]["sham"], "physical restoration")
    check(row["boundary"]["private_input_rejected"] and row["boundary"]["no_world"] and row["boundary"]["no_network"]
          and row["bad_receipt_rejected"], "isolation seal evidence")
    check(state["revision"] == 2 and list(state["pairs"]) == sorted(ADAPT), "state version")
    check(len(state["orders"]) == 16 and row["graph"]["supports"] ==
          [[n["parents"] for n in g["nodes"]] for g in state["graphs"]], "graph state")
    check([r["path"] for r in state["source"]] == before["planned_actions"] and
          [r["path"] for r in state["calibration"]] == extra["planned_actions"], "experience provenance")
    for a, g in enumerate(state["graphs"]):
        check(g["source_sha256"] == digest([r for r in state["source"] if r["path"] == [a]]), "source graph digest")
        for n in g["nodes"]:
            check(n["chosen"] == min(range(16), key=n["score"].__getitem__) and
                  n["parents"] == state["orders"][n["chosen"]], "graph selection receipt")
    if row["family"] == "interaction_null":
        lo = mean(k["twin_forecast_mse_floor"] for k in row["analysis_audit"])
        check(all(k["source_equivalence"] for k in row["analysis_audit"]) and
              all(x["mse"] >= lo-1e-9 for x in row["zero"].values()), "paired identifiability bound")
    else:
        check(all(k["different_orders"] for k in row["analysis_audit"]), "noncommutativity")
    signature = {k: v for k, v in row.items() if k not in ("journal", "telemetry", "boundary")}
    return digest([signature, journal])


def collect(family, retries):
    target = OUT/(family+"_states")
    target.mkdir()
    indices = [i for i in range(len(ROOTS)) if design(i).family == family]
    signs, failed, resources = {}, {}, {}
    for side in ("primary", "replay"):
        rows, marks, failures = [], [], []
        for i in indices:
            top = STATE/f"wdg-c14-{family}-{side}-v1"
            label = str(ROOTS[i])
            root = top/label
            p = root/"result.json"
            row = read(p) if p.exists() else {"root":ROOTS[i],"status":"MISSING"}
            for retry in retries:
                candidate = STATE/f"wdg-c14-{family}-{side}-{retry}"/label
                if row["status"] == "COMPLETED" or not (candidate/"result.json").exists():
                    continue
                failures.append(row)
                for f in ("result.json","journal.sqlite","journal.sqlite-wal","checkpoint.json","state.json"):
                    if (root/f).exists():
                        write(target/f"failed_{side}_{label}_{retry}_{f}.gz",(root/f).read_bytes(),True)
                root = candidate
                row = read(root/"result.json")
            rows.append(row)
            if row["status"] != "COMPLETED":
                marks.append(None)
                for f in ("result.json","journal.sqlite","journal.sqlite-wal","checkpoint.json","state.json"):
                    if (root/f).exists():
                        write(target/f"failed_unrecovered_{side}_{label}_{f}.gz",(root/f).read_bytes(),True)
                continue
            check(row["root"] == ROOTS[i] and row["index"] == i and row["family"] == family, "root identity")
            state = preserve_state(root,target,side,row,False)
            marks.append(audit(row,state))
            if row["restoration"]:
                restored = preserve_state(root,target,side,row,True)
                check(i == 0 and restored["revision"] == 1 and restored["calibration"] == [] and
                      restored["graphs"] == state["graphs"] and all(
                          x is True for k,x in row["restoration"].items() if k != "checkpoint"), "restoration scope")
        write(OUT/f"{family}_{side}.json.gz", encode(rows),True)
        good = [r for r in rows if r["status"] == "COMPLETED"]
        signs[side],failed[side] = marks,failures
        resources[side] = {"learner_cpu": sum(r["telemetry"]["cpu"] for r in good),
                           "evaluator_cpu": sum(r["telemetry"]["evaluator_cpu"] for r in good),
                           "rss_max_kib": max((r["telemetry"]["rss"] for r in good),default=0),
                           "wall_sum_seconds": sum(r["telemetry"]["wall_s"] for r in good),
                           "final_state_bytes": sum(r["state"]["bytes"] for r in good),
                           "physical_steps": sum(r["physical_steps"] for r in good),
                           "audit_steps": sum(r["audit_steps"] for r in good),
                           "learner_operations_cpu": {k: sum(r["telemetry"]["operations_cpu"].get(k,0) for r in good)
                                for k in sorted({k for r in good for k in r["telemetry"]["operations_cpu"]})}}
    parity = sum(a is not None and a == b for a,b in zip(signs["primary"],signs["replay"],strict=True))
    write(OUT/f"{family}_receipt.json",encode({"roots":len(indices),"parity":parity,"failure_history":failed,
          "science_signatures":signs,"resources":resources})+b"\n")
    print(family,len(indices),parity)


def status(criteria):
    return {"status":"SUPPORTED_DEV" if all(criteria.values()) else "FALSIFIED_DEV", "criteria":criteria}


def means(rows, phase):
    arms = ARMS if phase == "zero" else ADAPT
    return {k:{m:mean(r[phase][k][m] for r in rows) for m in ("mse","regret","cost")} for k in arms}


def summary():
    receipts = {f:read(OUT/f"{f}_receipt.json") for f in FAMILIES}
    if any(x["parity"] != x["roots"] for x in receipts.values()):
        write(OUT/"summary.json",encode({"status":"INCONCLUSIVE","receipts":receipts})+b"\n")
        return
    all_runs = {f:json.loads(gzip.decompress((OUT/f"{f}_primary.json.gz").read_bytes())) for f in FAMILIES}
    positive = all_runs["affine"] + all_runs["saturation"]
    zero, few = [means(positive,t) for t in ("zero","adapted")]
    fleet = {f:{t:means(r,t) for t in ("zero","adapted")} for f,r in all_runs.items()}
    metrics = ("mse","regret")
    actual_graph = sum(any(cols for g in r["graph"]["supports"] for cols in g) and
                       any(len(cols)<4 for g in r["graph"]["supports"] for cols in g) for r in positive)
    swap = sum(r["graph"]["swap_non_equivalent"] for r in positive)
    causal = {f"{a}_{m}":zero[a][m]-zero["graph"][m]>=d for a in ("blocked","swapped")
              for m,d in (("mse",.020),("regret",.015))}
    causal |= {"swap_non_equivalent":swap>=20, "all_sham_and_restore":True}
    joint = {f"{a}_{m}":zero[a][m]-zero["graph"][m]>=.004 for a in ADAPT[1:] for m in metrics}
    joint |= {f"{f}_{a}_nonharm":fleet[f]["zero"]["graph"]["regret"]-fleet[f]["zero"][a]["regret"]<=.015
              for f in FAMILIES[:2] for a in ("dense","rff_transition")}
    adapt = {f"{a}_{m}":few[a][m]-few["graph"][m]>=.004 for a in ADAPT[1:] for m in metrics}
    adapt |= {f"gain_{m}":zero["graph"][m]-few["graph"][m]>=.004 for m in metrics}
    rng = np.random.default_rng(41714)
    indices = rng.integers(len(positive),size=(4000,len(positive)))
    ci = {}
    for a in ("dense","rff_transition","raw_rff","swapped","blocked"):
        for m in metrics:
            dif = np.array([r["zero"][a][m]-r["zero"]["graph"][m] for r in positive])
            ci[a+"_"+m] = {"gap":float(dif.mean()),"root_resampling_95":np.quantile(dif[indices].mean(axis=1),[.025,.975]).tolist()}
    null = all_runs["interaction_null"]
    out = {"root_count":len(ROOTS),"positive_roots":len(positive),"parity":sum(x["parity"] for x in receipts.values()),
           "graph_formed":actual_graph,"graph_formation":status({"positive_count_at_least_18":actual_graph>=18}),
           "causal":status(causal),"zero_joint":status(joint),"adaptive_joint":status(adapt),
           "swap_non_equivalent_roots":swap,
           "decision_changes":{a:sum(r["graph"]["action_changes"][a] for r in positive) for a in ("blocked","swapped")},
           "positive":{"zero":zero,"adapted":few},"by_family":fleet,
           "null_mse_floor":mean(mean(x["twin_forecast_mse_floor"] for x in r["analysis_audit"]) for r in null),
           "noncommute_mean_separation":{f:mean(mean(x["order_difference_mse"] for x in r["analysis_audit"])
                                    for r in all_runs[f]) for f in FAMILIES[:2]},
           "root_resampling_contrasts":ci,
           "restore_roots":sum(r["restoration"] is not None for rs in all_runs.values() for r in rs),
           "resources":{f:r["resources"] for f,r in receipts.items()}}
    write(OUT/"summary.json",encode(out)+b"\n")
    print(json.dumps(out,indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panel",choices=(*FAMILIES,"summary"))
    p.add_argument("retries",nargs="*")
    args = p.parse_args()
    if args.panel == "summary":
        summary()
    else:
        collect(args.panel,args.retries)
