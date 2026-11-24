
"""Worlds are evaluator-only and sampled after the independent proposals are sealed."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean

from wdg01a.common import check,encode
from wdg_c8.researchers import TASKS,VIEWS

ROOTS={"dependence": [1000027358801,1000027358839,1000027358877],
       "scope": [1000027359001,1000027359039,1000027359077]}
MEANS={"dependence":{"adjacent":(.44,.48),"reset":(.0,.46),"redraw":(.43,.46),"drift":(.28,.44)},
        "scope":{"current":(.05,.05),"earlier":(.0,.46),"probe":(.0,.65),"shuffled":(.08,.08)}}


def trial(task,intervention,root):
    r=Random(root)
    means=MEANS[task][intervention]
    return [[r.gauss(m,.23) for _ in range(24)] for m in means]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    assessments={}
    sealed={}
    for task in TASKS:
        for view in VIEWS:
            f=a.input/f"{task}-{view}"/"receipt.json"
            blob=f.read_bytes()
            record=json.loads(blob)
            check(record["task"]==task and record["view"]==view,"receipt crossed")
            key=f"{task}-{view}"
            sealed[key]=sha256(blob).hexdigest()
            if record["status"]!="SEALED_OUTPUT":
                assessments[key]=record|{"grade":"TECHNICAL_HOLD"}
                continue
            reply=record["proposal"]
            i=reply["intervention"]
            if i not in MEANS[task]:
                assessments[key]=record|{"grade":"INVALID_INTERVENTION"}
                continue
            outcomes=[trial(task,i,r) for r in ROOTS[task]]
            labels=[["positive" if mean(v)>=.20 else "near_zero" for v in trial] for trial in outcomes]
            x=[reply["h1"],reply["h2"]]
            assessments[key]=record|{"grade":"GRADED","truth":labels,"outcomes":outcomes,
                 "correct_cells":sum(u==v for qs in labels for u,v in zip(qs,x,strict=True)),
                 "separable_and_correct":sum(q==x and q[0]!=q[1] for q in labels)}
    with a.output.open("xb") as f:
        f.write(encode({"roots":ROOTS,"proposal_sha_before_evaluation":sealed,
                       "records":assessments,"independent_task_count":2,"generalization":"UNVERIFIED"})+b"\n")


if __name__=="__main__":
    main()
