"""Describe frozen results beyond the registered incidence criteria."""
import argparse
from collections import Counter
import json
from pathlib import Path

from fkc046.run import blob
from fkc047.run import load
from fkc046.verify import raw_key, make_dag, ledger_for
from fkc048.assess import final_proofs


def describe(report, root):
    rows = report["lineages"]
    comparisons = {}
    for contrast in rows[0]["contrasts"]:
        comparisons[contrast] = {}
        for p in ("16","20","24"):
            cases = [r["contrasts"][contrast][p] for r in rows]
            comparisons[contrast][p] = {
                "exclusive_constructions": [sum(len(c[k]) for c in cases) for k in ("left","right")],
                "active_events": [sum(c["active_diff"][i] for c in cases) for i in (0,1)],
                "lineages_with_active_differences": sum(any(c["active_diff"]) for c in cases),
            }
    costs = {}
    for arm in rows[0]["administration"]:
        parts, times, exp = [], Counter(), Counter()
        for r in rows:
            record = load(root/str(r["seed"])/(arm+".json.gz"))
            times["step_cpu_s"] += sum(x["cpu_s"] for x in record["step_times"].values())
            times["setup_restore_cpu_s"] += record["setup"]["restore"]["cpu_s"]
            times["setup_reset_cpu_s"] += record["setup"].get("reset",{}).get("cpu_s",0)
            times["projection_cpu_s"] += sum(x["projection"]["cpu_s"] for x in record["exposure"].values())
            times["supplemental_cpu_s"] += sum(x["timing"]["cpu_s"] for a in record["linked"].values()
                                              for x in a["passes"])
            times["record_cpu_s"] += record["total"]["cpu_s"]
            times["monitor_callback_wall_s"] += sum(c["monitor_callback_wall_ns"]/1e9
                                                    for c in record["calls"].values())
            times["snapshot_measure_cpu_s"] += sum(s["snapshot"]["cpu_s"]+s["measurement"]["cpu_s"]
                                                   for s in record["sizes"].values())
            parts.append(record["sizes"]["24"])
            end = r["proofs_and_scope"][arm]["observations"]["24"]
            for field in end:
                exp[field] += end[field]
        fields = ("online_endo_state","online_theory","app_cache","id_key","policy_state")
        values = {"whole": [p["bytes"] for p in parts],
                  **{k:[p["parts"][k] for p in parts] for k in fields}}
        costs[arm] = {"timing":dict(times),"terminal_observation_totals":dict(exp),
                      "checkpoint_byte_ranges":{k:[min(v),max(v)] for k,v in values.items()}}
    all_extra, stops, scopes, witnesses, final_reconstruction = Counter(), Counter(), Counter(), [], Counter()
    for r in rows:
        raw = load(root/str(r["seed"])/"linked.json.gz")
        all_extra.update(r["proofs_and_scope"]["linked"]["extra_decisions"])
        for period, s in raw["linked"].items():
            stops[s["stop"]] += 1
            scopes["passes"] += len(s["passes"])
            scopes["slots"] += s["spent"]
            before = set(s["first_output"]["examined_keys_in"])
            scopes["assessed_recursive_passes"] += max(0,len(s["passes"])-1)
            queue = []
            for i, review in enumerate(s["passes"],1):
                for d in review["audit"]["decision_log"]:
                    if d["action"].startswith(("DELETE_","DORMANT_DELETE","MODIFY_","DEACTIVATE_","REACTIVATE_")):
                        key = raw_key(d["orig_lhs"],d["orig_rhs"])
                        witnesses.append({"seed":r["seed"],"period":int(period),"pass":i,
                                          "previously_examined":key in before,"event":d})
                        if d["action"] == "DELETE_ENTAILED_SHORT":
                            queue.append(witnesses[-1])
            if queue:
                cycle = raw["audit"][period]["cycle"]
                tools = cycle["tool_eids"]
                db = ledger_for(make_dag(raw["final_checkpoint"],tools),tools)
                final_proofs(queue,cycle,db)
                final_reconstruction.update(w["retained_active_proof"]["status"] for w in queue)
    paired = Counter()
    for r in rows:
        for side, laws in r["paired_p16_proofs"].items():
            for law in laws.values():
                paired[f"{side}_{law['retained_active_proof']['status']}"] += 1
    return {"pair_comparisons":comparisons,"cost_and_state":costs,"supplemental_actions":dict(all_extra),
            "supplemental_stops":dict(stops),"supplemental_scope":dict(scopes),"witnesses":witnesses,
            "bound_on_opposite_arm":dict(paired),
            "supplemental_short_deletions_final_proof":dict(final_reconstruction),
            "downstream_parent_records":sum(len(r["linked_parent_use"]) for r in rows)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    d = describe(json.loads(a.report.read_bytes()),a.raw)
    with a.out.open("xb") as f:
        f.write(blob(d)+b"\n")


if __name__ == "__main__":
    main()
