"""Test the loss decision lattice and preselected input pairing outside the learner."""
from collections import Counter
from copy import deepcopy
from itertools import product
import json
from fkc053.verify import need
from fkc058.run import write
from fkc077.control import validate as original_controls
from .choice import path,get
from .combine import decide,verdict,KINDS
from .source import ROOT
from .run import plan_for


def preselected(z):
    ingredients=z["participants"];targets=z["ordered_targets"];arms=z["conditions"]
    need(arms[0]=={"label":"baseline","omitted":None} and len(arms)==1+2*len(ingredients) and
         len({r["omitted"] for r in arms})==len(arms) and len({r["key"] for r in targets})==len(targets)
         and set(ingredients)=={k for r in targets for k in (r["new_key"],r["old_key"])},"condition completeness")
    need(all(t["new_source"]=="shared_abs" and t["old_origin"][0]<z["period"] for t in targets),"target age")
    for i,key in enumerate(ingredients):
        a,b=arms[2*i+1:2*i+3];m=b["match"]
        need(a["label"]==f"minus_{i}" and b["label"]==f"sham_{i}" and a["omitted"]==m["participant"]==key
             and b["omitted"]==m["key"] and b["omitted"] not in ingredients
             and all(a[k]==m[k] for k in ("processed","carried","group")) and
             (a["age"][0]<z["period"])==(m["proof"][0]<z["period"])
             and m["shape_gap"]==[abs(x-y) for x,y in zip(a["profile"],m["profile"],strict=True)],
             "wrong sham exposure class")


def controls():
    p=plan_for("pilot");cfg=get(p,54001)
    for c in ("pilot","confirmatory"):
        for z in json.loads(path(c).read_bytes())["lineages"]:preselected(z)
    counts=Counter()
    for x in product(sorted(KINDS),repeat=4):
        status=decide(list(x[:2]),list(x[2:]))
        expected=all(v=="ABSENT_CERTIFIED" for v in x[:2]) and all(v.startswith("DIRECT_") for v in x[2:])
        need((status=="TWO_FUNCTIONAL_LOSSES")==expected,"wrong loss lattice")
        counts[status]+=1
    need(sum(counts.values())==625 and counts["TWO_FUNCTIONAL_LOSSES"]==4,"unexpected coverage")
    f=ROOT/"results"/"pilot_54001_contrasts.json"
    o=json.loads(f.read_bytes());fail=[]
    for mode in ["dropped_condition","false_removal","wrong_order","baseline_alias","sham_matches_participant","processing_mismatch"]:
        spec=deepcopy(cfg);runs=deepcopy(o["runs"])
        if mode=="dropped_condition":runs.pop("minus_1")
        if mode=="false_removal":runs["minus_1"]["omitted"]=None
        if mode=="wrong_order":runs["sham_0"]["targets"].reverse()
        if mode=="baseline_alias":runs["baseline"]["targets"][0]["status"]="DIRECT_ALIAS"
        if mode=="sham_matches_participant":spec["conditions"][2]["omitted"]=spec["participants"][0]
        if mode=="processing_mismatch":spec["conditions"][2]["match"]["processed"]=not spec["conditions"][2]["match"]["processed"]
        try:
            preselected(spec);verdict(spec,runs)
        except ValueError:fail.append(mode)
        else:raise ValueError("bad control accepted: "+mode)
    need(o["runs"]["minus_1"]["targets"][0]["status"]=="DIRECT_ALIAS"
         and not o["runs"]["minus_1"]["targets"][0]["exact"] and o["decisions"][0]["decision"]=="OTHER_WHOLE_PROOF",
         "pilot alias failed to veto a superficial key loss")
    return {"verdict_counts":dict(counts),"rejected_changes":fail,"natural_alias_prevents_false_positive":True,
            "synthetic_semantic_guards":original_controls()}


if __name__=="__main__":
    z=controls();write(ROOT/"results"/"pilot_controls.json",z);print(z["verdict_counts"],z["rejected_changes"],flush=True)
