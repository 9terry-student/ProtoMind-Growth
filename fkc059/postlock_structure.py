"""Explain actual resulting domain structure without contributing to the locked verdict."""
import argparse,json
from collections import Counter,defaultdict
from pathlib import Path

from fkc046.run import blob
from fkc053.verify import need


def describe(z):
    need(z["status"]=="PASSED" and z["complete"],"analyze only a verified complete cohort")
    rows=[]
    for r in z["lineages"]:
        sc=r["detached_search"]
        domains=defaultdict(dict); per=[]
        new=[]
        for src in sc["sources"]:
            mk=Counter()
            for proof in src["cases"]:
                mk["ordered_positive"]+=1
                if proof["already_observed_exact_result"]:
                    mk["existing_exact_forms"]+=1
                else:
                    mk["new_forms_occurrences"]+=1
                    new.append((src,proof))
                    domains[proof["domain_normal_form_sha256"]].setdefault(src["key"],proof)
                if proof["reversed_closed_counterexample"] is not None:
                    mk["closed_reverse_counterexamples"]+=1
            per.append({"source":src["key"],"actual_support":src["support"],"source_counterexample":src["base_counterexample"],
                        "new_counts":mk,"constructed_counts":src["counts"]})
        shared={d:v for d,v in domains.items() if len(v)>1}
        common=[]
        for d,v in sorted(shared.items(),key=lambda q:(-len(q[1]),q[0])):
            common.append({"domain_sha256":d,"verified_distinct_sources":len(v),"equations":[{"source":s,"proof":x} for s,x in sorted(v.items())]})
        example=None
        if new:
            src,proof=min(new,key=lambda q:(len(q[1]["result"]),len(q[0]["key"]),q[1]["result"],q[1]["ordered_actions"]))
            example={"source":src["key"],"actual_support":src["support"],"source_counterexample":src["base_counterexample"],
                     "proof":proof}
        rows.append({"seed":r["seed"],"registered_period":r["verified_end"],"per_source":per,"short_exact_example":example,
                     "distinct_nonconstant_actions_for_new_proofs":len(domains),"overlapping_source_domains":len(shared),
                     "max_distinct_sources_sharing_a_domain":max((len(x) for x in domains.values()),default=0),
                     "examples_of_shared_domains":common[:3]})
    return {"scope":"DESCRIPTIVE_POSTLOCK_ONLY","cohort":z["cohort"],"rows":rows}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("verified",type=Path);a.add_argument("output",type=Path)
    p=a.parse_args();r=describe(json.loads(p.verified.read_bytes()))
    with p.output.open("xb") as out:out.write(blob(r)+b"\n")
    print([(z["seed"],z["distinct_nonconstant_actions_for_new_proofs"],z["overlapping_source_domains"],
            z["max_distinct_sources_sharing_a_domain"]) for z in r["rows"]],flush=True)
