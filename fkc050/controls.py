"""Test relation semantics, malformed archives and untouched pilot continuation."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from fkc046.run import blob,config
from fkc046.verify import make_dag,ledger_for
from fkc047.run import load
from fkc048.controls import reject,strip_measurements
from fkc049.run import Recorder
from protomind_core.core import ProtoMindCore

from .relations import Relations,affected,demand,identity,inventory
from .run import plan_for
from .verify import completed,replay_arm


def structure():
    general = {"lhs":[4,["V",0]],"rhs":["V",0]}
    specific = {"lhs":[4,[5,["V",0]]],"rhs":[5,["V",0]],
                "parent_laws":[[general["lhs"],general["rhs"]]]}
    general_id,specific_id = identity(general),identity(specific)
    old = inventory(([general,specific],[],[],[]))
    store = Relations()
    evidence = store.update(old)
    assert evidence==demand(old)
    assert [e for e in evidence[specific_id] if e[0]=="specialization"]==[
        ["specialization",general_id,specific_id,[0,[(0,[5,["V",0]])]]]]
    assert affected(evidence,{}, {general_id},old)=={specific_id}
    assert affected(evidence,{}, {specific_id},old)=={general_id}
    changed = {**specific,"parent_laws":[]}
    no_evidence = inventory(([general,changed],[],[],[]))
    assert store.update(no_evidence)=={} and store.update(old)==evidence and store.update({})=={}
    return {"witnessed_specialization":"PASS","bidirectional_reconsideration":"PASS",
            "relationship_replacement_removal":"PASS"}


def observed(root):
    plan = plan_for("pilot")
    seed = plan["seeds"][0]
    folder = root/str(seed)
    prefix,native,proactive = [load(folder/(a+".json.gz")) for a in ("prefix","native","proactive")]
    result = structure()
    period = str(plan["boundary"]+4)
    original = proactive["linked"][period]
    cycle,rev = [proactive["audit"][period][k] for k in ("cycle","revision")]
    teids = cycle["tool_eids"]
    db = ledger_for(make_dag(proactive["final_checkpoint"],teids),teids)
    scopes = proactive["scopes"][period]

    def check(a):
        return completed(a,"proactive",rev,cycle,scopes,db,plan["visit_budget"],original["proactive_prior"])

    corrupt = deepcopy(original)
    row = next(p for p in corrupt["passes"] if p["relation_input"])
    graph = next(x for x in row["relation_input"] if x)
    found = next(iter(graph.values()))
    found[0][1] = "unjustified==premise"
    reject(result,"invented_relationship","incorrect relationship scope",lambda:check(corrupt))
    corrupt_finish = deepcopy(original)
    corrupt_finish["stop"] = "STABLE_BOUNDED_PASS" if original["stop"]!="STABLE_BOUNDED_PASS" else "DEFERRED_BUDGET"
    reject(result,"false_completeness","unsupported completion",lambda:check(corrupt_finish))
    wrong_scope = deepcopy(original)
    wrong_scope["passes"][0]["scope"] = ["excluded-without-evidence"]
    reject(result,"direction_assigned_action_scope","incorrect relationship scope",lambda:check(wrong_scope))
    bad_memory = deepcopy(original)
    bad_memory["examined_out"].append("unresolved==retained-as-proved")
    reject(result,"unresolved_promoted_to_completed","unsupported completion",lambda:check(bad_memory))
    reject(result,"foreign_arm_archive","incorrect run identity",lambda:replay_arm(native,seed,"whole",plan,prefix))
    intact = Recorder(ProtoMindCore(config(plan,seed,"ERE")),plan,"native",seed).series(plan["periods"],
                   {"seed":seed,"cohort":"pilot","plan_digest":native["plan_digest"]})
    assert intact["state_digest"]==native["state_digest"]
    for field in ("audit","scopes","calls"):
        tail = {p:v for p,v in intact[field].items() if p>plan["boundary"]}
        assert strip_measurements(json.loads(blob(tail)))==strip_measurements(native[field]),field
    result["untouched_restore"] = "MATCHED"
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot",type=Path)
    p.add_argument("report",type=Path)
    a=p.parse_args()
    r=observed(a.pilot)
    with a.report.open("xb") as f:
        f.write(blob(r)+b"\n")
    print(r)


if __name__=="__main__":
    main()
