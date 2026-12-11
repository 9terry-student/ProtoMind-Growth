"""Descriptive examination of positive no-factor controls; not a registered endpoint."""
import argparse,json
from collections import Counter
from pathlib import Path

from fkc046.run import blob
from fkc047.run import load
from fkc053 import lambda_check as L
from fkc053.verify import equation,need
from fkc059.verify import fill,test
from .run import plan_for
from .source import learned


def read(root,report,cohort):
    need(report["status"]=="PASSED" and report["complete"],"descriptive reader needs complete independent verification")
    p=plan_for(cohort);out=[]
    for x in report["lineages"]:
        seed=x["seed"];d,_,_=learned(p,seed)
        raw=load(root/str(seed)/f"shared-P{p['periods']:02d}.checkpoint.json.gz")["final_checkpoint"]
        vs=L.tool_terms(raw,raw["online_theory"]["teids"])
        by={(g["scope_sha256"],c["result"]):c for g in d for c in g["outputs"]}
        counts=Counter();rows=[]
        for e in x["verified_matched_comparators"]:
            if e["independent_verdict"]!="PROVED":continue
            c=by[(e["source_scope"],e["old_proof"])]
            gt=e["target_action"];ends=c["base_endpoints"]
            roots=[test(fill(equation(k),gt),vs)[0] for k in c["source_roles"]]
            inner=fill(ends,gt)
            st,_=test(inner,vs)
            counts["inner_"+st.lower()]+=1
            counts["old_source_premises_both_true_here"]+=int(roots==["PROVED","PROVED"])
            wit=None
            if st=="REFUTED":
                for i in range(len(vs)):
                    if test(fill(inner,i),vs)[0]=="REFUTED":
                        wit=i;break
                counts["inner_closed_witness"]+=int(wit is not None)
            rows.append({"source_scope":e["source_scope"],"target_scope":e["scope"],"prior_proof":e["old_proof"],
                         "guard":gt,"previous_inner_expressions":ends,"inner_test":st,
                         "prior_premises_on_target":roots,"closed_witness_if_any":wit})
        out.append({"seed":seed,"counts":counts,"actual_positive_comparators":rows})
    return {"analysis":"POSTLOCK_DESCRIPTIVE_ONLY","lineages":out}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort");a.add_argument("raw",type=Path)
    a.add_argument("verified",type=Path);a.add_argument("output",type=Path);p=a.parse_args()
    z=read(p.raw,json.loads(p.verified.read_bytes()),p.cohort)
    with p.output.open("xb") as f:f.write(blob(z)+b"\n")
    print([(x["seed"],dict(x["counts"])) for x in z["lineages"]],flush=True)
