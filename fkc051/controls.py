"""Pre-lock negative controls on genuine pilot certificates."""
import argparse
from copy import deepcopy
from pathlib import Path

from fkc046.run import blob
from fkc046.verify import ledger_for,make_dag
from fkc047.run import load
from fkc048.controls import reject
from protomind_core.core import ProtoMindCore

from .derive import reconcile, synthesize
from .run import plan_for,unpack
from .verify import audit_acquired,replay_unary,tape_map


def controls(path):
    plan=plan_for("pilot")
    seen=[]
    for s in plan["seeds"]:
        for p in range(4,plan["periods"]+1,4):
            r=load(path/str(s)/f"P{p:02}.json.gz")
            native=r["native"]
            core=ProtoMindCore.from_checkpoint(native["final_checkpoint"])
            assert core.state_digest()==native["state_digest"], (s,p)
            rel=r["relationship"]
            if rel["acquired"]:
                seen.append((rel,native))
    assert len(seen)>=2
    rel,native=next((r,n) for r,n in seen if any(
        p<r["period"] for e in r["acquired"].values() for _,p in e["parents"]))
    bank=rel["bank"]
    key,e=next((k,e) for k,e in rel["acquired"].items() if any(p<rel["period"] for _,p in e["parents"]))
    source=bank[e["source"]]
    relations=tape_map(rel["retained_in"])
    tools=rel["tools"]
    db=ledger_for(make_dag(native["final_checkpoint"],tools),tools)
    out={"native_checkpoint_restore":"PASS"}
    audit_acquired({key:e},bank,relations,rel["period"],db)
    wrong=deepcopy(e["trace"])
    wrong[0][1]=-1
    reject(out,"invalid_orientation","invalid proof orientation or path",
           lambda:replay_unary(source,e["pair"],wrong))
    wrong=deepcopy(e["trace"])
    wrong[0][0]=[2]
    reject(out,"invalid_path","invalid proof orientation or path",
           lambda:replay_unary(source,e["pair"],wrong))
    wrong=deepcopy(e["trace"])
    wrong[0][2].append(deepcopy(wrong[0][2][0]))
    reject(out,"duplicate_substitution","unbound or duplicate substitution",
           lambda:replay_unary(source,e["pair"],wrong))
    wrong=deepcopy(e)
    wrong["parent_proofs"][0]="forged"
    reject(out,"foreign_parent_tape","stale or cross-arm acquisition witness",
           lambda:audit_acquired({key:wrong},bank,relations,rel["period"],db))
    wrong=deepcopy(e)
    wrong["instances"][0][1][0][1]=999
    reject(out,"inconsistent_specialization","inconsistent shared generalization substitution",
           lambda:audit_acquired({key:wrong},bank,relations,rel["period"],db))

    retained=unpack(rel["retained_in"])
    k=next(iter(retained))[0]
    retained_only,new=reconcile(retained,{n:pair for n,pair in bank.items() if n!=k},{},rel["period"]+4)
    assert all(k not in a for a in retained_only) and new["retired"]>0
    out["missing_endpoint_retires_relation"]="PASS"
    fresh,ledger=synthesize({},retained,0,lambda q:False)
    assert not fresh and ledger["attempts"]==0 and ledger["deferred"]==ledger["possible"]>0
    out["genuine_pair_work_deferred"]="PASS"
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    r=controls(a.pilot)
    with a.out.open("xb") as stream:
        stream.write(blob(r)+b"\n")
    print(r)


if __name__=="__main__":
    main()
