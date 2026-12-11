"""Validate intervention scope, mathematical admission and unperturbed restoration."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from fkc046.run import blob,config
from fkc046.verify import ledger_for,make_dag,raw_key
from fkc047.run import load
from fkc048.controls import reject,strip_measurements
from fkc049.run import Recorder
from protomind_core.core import ProtoMindCore

from .run import plan_for
from .verify import audit_arm,proposed_keys,verify_gate


def check(folder):
    plan=plan_for("pilot")
    seed=plan["seeds"][0]
    pre,native,shadow,live=(load(folder/str(seed)/(n+".json.gz")) for n in ("prefix","native","shadow","integrated"))
    period=next(p for p,z in live["interface"].items() if any(p in live["calls"] and
        raw_key(x["lhs"],x["rhs"]) in live["audit"][p]["cycle"]["expansion_input_keys"]
        for x in z["proposal"]["candidates"].values()))
    item=live["interface"][period]
    cy=live["audit"][period]["cycle"]
    call=live["calls"][period]
    teids=cy["tool_eids"]
    db=ledger_for(make_dag(live["final_checkpoint"],teids),teids)
    passed={}
    submitted=proposed_keys(item,cy,db,"integrated",plan,set())
    real=verify_gate(item,cy,call,submitted)
    assert any(v["expansion"] for v in real.values())
    corrupt=deepcopy(item)
    corrupt["proposal"]["origins"][next(iter(corrupt["proposal"]["origins"]))]=["external"]
    reject(passed,"external_bank_evidence","interface included out-of-scope",
           lambda:proposed_keys(corrupt,cy,db,"integrated",plan,set()))
    corrupt=deepcopy(item)
    next(iter(corrupt["proposal"]["acquired"].values()))["parent_proofs"][0]="foreign"
    reject(passed,"unsupported_parent","stale or cross-arm acquisition",
           lambda:proposed_keys(corrupt,cy,db,"integrated",plan,set()))
    corrupt=deepcopy(shadow["interface"][period])
    corrupt["submitted"]=sorted(corrupt["proposal"]["candidates"])
    reject(passed,"shadow_information_transfer","proposal leaked",
           lambda:proposed_keys(corrupt,shadow["audit"][period]["cycle"],db,"shadow",plan,set()))
    corrupt=deepcopy(cy)
    target=next(v for v in real.values() if v["expansion"])["submitted_as"]
    corrupt["base_gate"]=[x for x in corrupt["base_gate"] if raw_key(x["lhs"],x["rhs"])!=target]
    reject(passed,"bypassed_base_gate","base gate did not consider",
           lambda:verify_gate(item,corrupt,call,submitted))
    corrupt=deepcopy(cy)
    corrupt["expansion_input_keys"].remove(target)
    reject(passed,"admitted_proposal_omitted","admitted relation or ordinary base lost",
           lambda:verify_gate(item,corrupt,call,submitted))
    corrupt=deepcopy(live)
    witness=corrupt["interface"][period]["pre_checkpoint"]["online_endo_state"]["proved"]
    witness.pop()
    reject(passed,"stale_pre_gate_evidence","pre-gate native evidence is unbound or stale",
           lambda:audit_arm(corrupt,plan,seed,"integrated",pre))
    bare=Recorder(ProtoMindCore(config(plan,seed,"ERE")),plan,"native",seed)
    uninterrupted=bare.series(plan["periods"],{"seed":seed,"cohort":"pilot","plan_digest":native["plan_digest"]})
    assert uninterrupted["state_digest"]==native["state_digest"]
    for key in ("audit","calls","scopes"):
        tail={p:v for p,v in uninterrupted[key].items() if p>plan["boundary"]}
        assert strip_measurements(json.loads(blob(tail)))==strip_measurements(native[key]),key
    passed["untouched_restore"]="MATCHED"
    return passed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    c=check(a.pilot)
    with a.out.open("xb") as f:
        f.write(blob(c)+b"\n")
    print(c)


if __name__=="__main__":
    main()
