"""Pre-lock controls for scope forgery, recursive outcomes and untouched restore parity."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

from fkc046.run import blob, config
from fkc046.verify import make_dag, ledger_for
from fkc047.provenance import replay
from fkc047.run import load
from fkc048.controls import reject, strip_measurements
from protomind_core.core import ProtoMindCore

from .run import Recorder, plan_for
from .verify import exposure_ok, linked_chain, scopes, setup_ok
from .intervention import Reconsider


def mechanics():
    pools = {"a":[{"lhs":[3,3],"rhs":3}], "b":[{"lhs":[4,4],"rhs":4}],
             "c":[{"lhs":[5,5],"rhs":5}]}
    outputs = {"active_balanced":[], "dormant_reducing":[], "dormant_balanced":[]}
    ledger = {"summary_counts":{}, "action_counts":{}, "revision_5key":{}, "verifier_calls_total":0,
              "verifier_db_ops_total":0, "verifier_db_steps_total":0, "deleted_count":0,
              "total_wall_sec":0, "reactivated_keys":[]}
    audit = b'{"summary_counts":{"phase2_deferred_budget":0}}'

    def run(transitions, slots):
        logged = []
        def stub(sr, bal, **kw):
            key = next(k for k,v in pools.items() if v == sr)
            mapped = transitions[key] if kw["phase2_max_cands"] is None else key
            return {"active_reducing":pools[mapped], **outputs}, audit, deepcopy(ledger)
        rule = Reconsider(stub, slots, logged.append)
        def tick(key="a", exp=()):
            rule(pools[key], [], dormant_sr=[], dormant_bal=[], examined_keys=set(),
                 phase2_max_cands=20, experience=exp)
            return logged[-1]
        return tick

    x = run({"a":"b","b":"c","c":"c"},3)
    a = x()
    assert a["stop"] == "STABLE" and len(a["passes"]) == 3
    assert x("c")["stop"] == "REUSED"
    assert x("c",[([1,2], 3)])["stop"] == "STABLE"
    assert run({"a":"b","b":"a"},3)()["stop"] == "REPEATED_CONTEXT"
    assert run({"a":"b","b":"c"},1)()["stop"] == "DEFERRED_BUDGET"
    return {"three_pass_stability":"PASS","exact_reuse_changed_evidence":"PASS",
            "oscillation_detected":"PASS","budget_deferral":"PASS"}


def run(root):
    plan = plan_for("pilot")
    seed = plan["seeds"][0]
    folder = root/str(seed)
    prefix, native, full, cut, linked = (load(folder/(a+".json.gz"))
                                         for a in ("prefix","native","full","cut","linked"))
    checks = mechanics()
    setup_ok(cut,prefix,"cut")
    exposure_ok(cut,prefix,len(prefix["final_checkpoint"]["app_cache"]))
    p = str(plan["boundary"]+4)
    bogus = deepcopy(cut)
    bogus["scopes"][p]["state_edges_sha256"] = full["scopes"][p]["state_edges_sha256"]
    reject(checks,"out_of_scope_experience","extractor state includes",
           lambda: exposure_ok(bogus,prefix,len(prefix["final_checkpoint"]["app_cache"])))
    bogus_setup = deepcopy(cut)
    bogus_setup["setup"]["delta"]["rng_state"] = {}
    reject(checks,"unrelated_state_mutation","setup changed unrelated",
           lambda: setup_ok(bogus_setup,prefix,"cut"))
    reject(checks,"swapped_arm_archive","incorrect run identity",
           lambda: scopes(full, plan, seed, "cut", prefix))
    call = deepcopy(cut["calls"][p])
    call["call"] = call["call"].replace("/cut/","/full/")
    reject(checks,"foreign_constructor_event","call context or arm binding changed",
           lambda: replay(call,f"{seed}/cut/{p}/return",None))
    bogus_link = deepcopy(linked["linked"][p])
    bogus_link["passes"][0]["output_context"] = "other"
    cycle, rev = (linked["audit"][p][k] for k in ("cycle","revision"))
    db = ledger_for(make_dag(linked["final_checkpoint"],cycle["tool_eids"]),cycle["tool_eids"])
    reject(checks,"false_collective_certificate","incorrect collective output fingerprint",
           lambda: linked_chain(bogus_link,rev,cycle,linked["scopes"][p],db,plan["closure_slots"],None,Counter()))

    live = Recorder(ProtoMindCore(config(plan,seed,"ERE")),plan,"native",seed)
    intact = live.series(plan["periods"],{"seed":seed,"cohort":"pilot","plan_digest":native["plan_digest"]})
    assert intact["state_digest"] == native["state_digest"]
    for field in ("audit","scopes","calls"):
        tail = {p:v for p,v in intact[field].items() if p > plan["boundary"]}
        assert strip_measurements(json.loads(blob(tail))) == strip_measurements(native[field]), field
    checks["untouched_restore"] = "IDENTICAL_OPERATIONAL_TRAJECTORY"
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    result = run(args.pilot)
    with args.out.open("xb") as file:
        file.write(blob(result) + b"\n")
    print(result)


if __name__ == "__main__":
    main()
