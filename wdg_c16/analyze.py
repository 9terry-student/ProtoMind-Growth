"""Audit donor identity, interaction budgets and independent target evidence."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np

from wdg01a.common import check,digest,encode
from wdg_c3.analyze import normalize_journal
from wdg_c16.learner import ARMS,BASES,PATHS,probes_to_rows
from wdg_c16.world import FAMILIES,ROOTS,design


OUT = Path(__file__).resolve().parent/"evidence"
BASE = Path.home()/".local/state"


def read(path):
    return json.loads(path.read_bytes())


def write(path,data,packed=False):
    with path.open("xb") as out:
        out.write(gzip.compress(data,mtime=0) if packed else data)


def snapshot(root,out,side,row,source=False):
    kind, name, key = ("_source","source.json","source_state") if source else ("","state.json","state")
    raw = (root/name).read_bytes()
    receipt = row[key]
    check(len(raw)==receipt["bytes"] and sha256(raw).hexdigest()==receipt["sha256"],"state receipt")
    write(out/f"{side}_{row['root']}{kind}.json.gz",raw,True)
    return json.loads(raw)


def logged_singles(inp,traces):
    return [{"action":p[0],"start":t[0],"end":t[1]} for p,t in zip(inp["planned_actions"],traces,strict=True)]


def audit(row,source,target):
    journal = normalize_journal(row["journal"])
    events = {f["predictions"]["event"]:(f["predictions"]["inputs"],o["outcome"]) for f,o in journal}
    order = ["source_train","source_probes","source_before","target_zero","target_probes","target_validation",
             "target_few","target_few_eval","target_extra","target_more_eval","source_return"]
    check(list(events)==order,"seal order and separation")
    check(row["source_world"]!=row["target_world"] and events["source_before"]==events["source_return"]
          and row["source_before"]==row["source_return"],"source real restoration")
    check(source["revision"]==1 and not source["stages"] and target["revision"]==3 and
          set(target["stages"])=={"few","more"},"source and target stage")
    check(digest(source["donor"])==digest(target["donor"])==row["source_weights_sha"]
          and all(p["source_sha"]==row["source_weights_sha"] for p in target["stages"].values()),"donor weights")
    probes = [[a]*6 for a in range(4)]
    check(events["source_train"][0]["planned_actions"]==[[a] for a in range(5) for _ in range(16)]
          and all(events[k][0]["planned_actions"]==probes for k in ("source_probes","target_probes")),"source and probes")
    check(events["source_probes"][0]["sense_starts"]!=events["target_probes"][0]["sense_starts"],
          "unexpected point correspondence")
    check(source["source"]==target["source"]==logged_singles(*events["source_train"]) and
          source["source_probes"]==target["source_probes"]==events["source_probes"][1],"source history")
    measured = {}
    for name,n in (("target_validation",3),("target_few",3),("target_extra",5)):
        inp, raw = events[name]
        check(inp["planned_actions"]==[[a] for a in range(4) for _ in range(n)],"target budget")
        measured[name] = logged_singles(inp,raw)
    pooled = probes_to_rows(events["target_probes"][1])+measured["target_few"]
    for stage,n in (("few",36),("more",56)):
        st = target["stages"][stage]
        used = pooled + (measured["target_extra"] if stage=="more" else [])
        check(len(used)==n and st["records"]==used and st["validation"]==measured["target_validation"],"adaptation provenance")
        check(st["candidate_order"]==["dense","relation"] and
              st["use_transfer"]==row["adaptations"][stage]["use_transfer"],"decision trail")
        hold, outcomes = events[f"target_{stage}_eval"]
        check(set(hold["predictions"])==set(ARMS) and hold["predictions"]["relation"]==hold["predictions"]["sham"]==
              hold["predictions"]["restored"] and all(r["actual"]["relation"]==r["actual"]["sham"]==
              r["actual"]["restored"] for r in outcomes),"functional restoration")
        check(hold["starts"]==events["target_zero"][0]["starts"] and hold["goals"]==events["target_zero"][0]["goals"],
              "controlled start-goal pairing")
        check(all(x not in [u["start"] for u in used+st["validation"]] for x in hold["starts"]),"held-out trajectory leakage")
        if row["family"]=="aliased":
            check(len(outcomes)==32 and row["alias_floor"]>0 and
                  all(r["mse"]>=row["alias_floor"]-1e-10 for r in row["stages"][stage].values()),"alias bound")
        else:
            check(len(outcomes)==16 and row["alias_floor"] is None,"evaluation count")
    if row["restoration"]:
        check(row["index"]==0 and row["restoration"]["checkpoint"]==row["source_state"] and
              all(v is True for k,v in row["restoration"].items() if k!="checkpoint"),"restore actual")
    check(row["bad_receipt_rejected"] and all(row["boundary"][k] for k in (
        "private_input_rejected","no_world","no_network")),"isolation")
    sig = {k:v for k,v in row.items() if k not in ("telemetry","boundary","journal")}
    return digest([sig,journal])


def collect(family,retries):
    out = OUT/(family+"_states")
    out.mkdir()
    indices = [i for i in range(len(ROOTS)) if design(i).family==family]
    signs, usage, failures = {},{},{}
    for side in ("primary","replay"):
        rows, marks, failed = [],[],[]
        for i in indices:
            label = str(ROOTS[i])
            root = BASE/f"wdg-c16-{family}-{side}-v1"/label
            p = root/"result.json"
            row = read(p) if p.exists() else {"root":ROOTS[i],"status":"MISSING"}
            for retry in retries:
                recovery = BASE/f"wdg-c16-{family}-{side}-{retry}"/label
                if row["status"]=="COMPLETED" or not (recovery/"result.json").exists():
                    continue
                failed.append(row)
                for f in ("result.json","source.json","state.json","journal.sqlite","journal.sqlite-wal"):
                    if (root/f).exists():
                        write(out/f"failed_{side}_{label}_{retry}_{f}.gz",(root/f).read_bytes(),True)
                root = recovery
                row = read(root/"result.json")
            rows.append(row)
            if row["status"]!="COMPLETED":
                marks.append(None)
                for f in ("result.json","source.json","state.json","journal.sqlite","journal.sqlite-wal"):
                    if (root/f).exists():
                        write(out/f"failed_unrecovered_{side}_{label}_{f}.gz",(root/f).read_bytes(),True)
                continue
            check((row["root"],row["index"],row["family"])==(ROOTS[i],i,family),"world lineage")
            source = snapshot(root,out,side,row,True)
            target = snapshot(root,out,side,row)
            marks.append(audit(row,source,target))
        write(OUT/f"{family}_{side}.json.gz",encode(rows),True)
        signs[side],failures[side] = marks,failed
        good = [r for r in rows if r["status"]=="COMPLETED"]
        operations = {k:sum(r["telemetry"]["operations_cpu"].get(k,0) for r in good)
                      for k in sorted({k for r in good for k in r["telemetry"]["operations_cpu"]})}
        usage[side] = {"learner_cpu":sum(r["telemetry"]["cpu"] for r in good),
                       "evaluator_cpu":sum(r["telemetry"]["evaluator_cpu"] for r in good),
                       "sum_wall":sum(r["telemetry"]["wall_s"] for r in good),
                       "peak_kib":max((r["telemetry"]["rss"] for r in good),default=0),
                       "source_state_bytes":sum(r["source_state"]["bytes"] for r in good),
                       "target_state_bytes":sum(r["state"]["bytes"] for r in good),
                       "steps":{k:sum(r["physical_steps"][k] for r in good) for k in ("source","target")},
                       "operations_cpu":operations}
    parity = sum(a is not None and a==b for a,b in zip(signs["primary"],signs["replay"],strict=True))
    write(OUT/f"{family}_receipt.json",encode({"roots":len(indices),"parity":parity,"signatures":signs,
                                               "failures":failures,"resources":usage})+b"\n")
    print(family,len(indices),parity)


def mean_scores(rows,stage):
    arms = ("raw_source","persistence") if stage=="zero" else ARMS
    return {a:{m:mean(r["stages"][stage][a][m] for r in rows) for m in ("mse","regret","cost")} for a in arms}


def verdict(criteria):
    return {"status":"SUPPORTED_DEV" if all(criteria.values()) else "FALSIFIED_DEV","criteria":criteria}


def summary():
    perf = {f:read(OUT/f"{f}_receipt.json") for f in FAMILIES}
    if any(r["roots"]!=r["parity"] for r in perf.values()):
        write(OUT/"summary.json",encode({"status":"INCONCLUSIVE","receipts":perf})+b"\n")
        return
    data = {f:json.loads(gzip.decompress((OUT/f"{f}_primary.json.gz").read_bytes())) for f in FAMILIES}
    by_family = {f:{s:mean_scores(rows,s) for s in ("zero","few","more")} for f,rows in data.items()}
    changed = data["shared_sensor"]
    early = by_family["shared_sensor"]["few"]
    criteria_cause = {a+"_"+m:early[a][m]-early["relation"][m]>=d for a in ("blocked","wrong")
                      for m,d in (("mse",.015),("regret",.008))}
    n = sum(r["swap_non_equiv"] for r in changed)
    criteria_cause |= {"non_equivalent":n>=6,"sham_and_restore":True}
    criteria_advantage = {a+"_"+m:early[a][m]-early["relation"][m]>=.002 for a in BASES for m in ("mse","regret")}
    accepted = {k:{s:sum(r["adaptations"][s]["use_transfer"] for r in v) for s in ("few","more")} for k,v in data.items()}
    criteria_safe = {"shared_sensor_accept":accepted["shared_sensor"]["few"]>=4}
    for f in ("changed_same","changed_sensor","aliased"):
        e = by_family[f]["few"]
        criteria_safe |= {f+"_rejected":accepted[f]["few"]<=2,
                          f+"_mse":e["validated"]["mse"]-e["dense"]["mse"]<=.015,
                          f+"_regret":e["validated"]["regret"]-e["dense"]["regret"]<=.010}
    hypothesis_intervals = {}
    rng = np.random.default_rng(15216)
    inds = rng.integers(8,size=(4000,8))
    for a in (*BASES,"blocked","wrong"):
        for m in ("mse","regret"):
            d = np.array([r["stages"]["few"][a][m]-r["stages"]["few"]["relation"][m] for r in changed])
            hypothesis_intervals[a+"_"+m] = {"difference":float(d.mean()),
                                            "descriptive_root_95":np.quantile(d[inds].mean(axis=1),[.025,.975]).tolist()}
    summary = {"world_pairs":40,"parity":sum(x["parity"] for x in perf.values()),"scope":by_family,
               "shared_sensor_subgroups":{key:{s:mean_scores(changed[start::2],s) for s in ("few","more")}
                          for key,start in (("linear",0),("nonlinear",1))},
               "causal":verdict(criteria_cause),"joint_advantage":verdict(criteria_advantage),
               "guarded_selection":verdict(criteria_safe),"acceptances":accepted,
               "wrong_non_equivalent":n,"source_restored_pairs":40,
               "independently_restored_pairs":sum(r["restoration"] is not None for rows in data.values() for r in rows),
               "action_changes":{a:sum(r["action_changes"]["few"][a] for r in changed) for a in ("blocked","wrong")},
               "aliases_mse_floor":mean(r["alias_floor"] for r in data["aliased"]),
               "descriptive_intervals":hypothesis_intervals,"resources":{f:p["resources"] for f,p in perf.items()}}
    write(OUT/"summary.json",encode(summary)+b"\n")
    print(json.dumps({k:v for k,v in summary.items() if k not in (
        "scope","resources","descriptive_intervals","shared_sensor_subgroups")},indent=2))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panel",choices=(*FAMILIES,"summary"))
    p.add_argument("retries",nargs="*")
    a = p.parse_args()
    summary() if a.panel=="summary" else collect(a.panel,a.retries)
