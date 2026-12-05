"""Extract reusable implications from native full-field obstructions."""
import argparse
import json
from pathlib import Path

from fkc004.lineage import dump
from fkc016.learner import measure
from fkc018.run import setup

from .graph import Representation
from .run import scopes
from .source import source


def infer(graph,scenarios,answers):
    retained = {}
    attempts = 0
    for i,(row,trace) in enumerate(zip(scenarios,answers,strict=True)):
        changed = row["values"].copy()
        changed[row["mutated"]] = row["changed"]
        failure = trace["full_variant"]
        if failure["status"]!="nonmember":
            continue
        for head,reason,target in failure["objections"]:
            if reason!="forced_nonzero":
                continue
            bounds = [graph.fiber[a] for a in graph.columns[head]]
            live = [j for j,v in enumerate(changed) if v!=bounds[j][0]]
            for point in live.copy():
                remaining = [p for p in live if p!=point]
                result = graph.query(remaining+[target],[bounds[p][1] for p in remaining]+[bounds[target][0]],
                                     heads=[head])
                attempts += 1
                if result["status"]=="nonmember":
                    live = remaining
            retained.setdefault((head,tuple(live),target),i)
    return [{"head":h,"premises":p,"target":t,"source":v} for (h,p,t),v in retained.items()],attempts


def apply(graph,rules,values):
    compatible,excluded = [],{}
    for h in range(len(graph.columns)):
        bounds = [graph.fiber[a] for a in graph.columns[h]]
        if any(v not in bound for v,bound in zip(values,bounds,strict=True)):
            continue
        compatible.append(h)
        for j,r in enumerate(rules):
            if (r["head"]==h and values[r["target"]]==bounds[r["target"]][0] and
                all(values[p]!=bounds[p][0] for p in r["premises"])):
                excluded[str(h)] = j
                break
    return {"compatible":compatible,"excluded":excluded,"decided_nonmember":len(excluded)==len(compatible)}


def run(out):
    timing = {}
    k,_,primitive = setup()
    before = source()
    native = json.loads((out/"native.json").read_bytes())
    law = next(p for p in native["prior"] if p["status"]=="certified_conjunction")
    field,_ = scopes(k,before)
    graph = Representation(k,primitive,field,law)
    rules,attempts = measure(timing,"infer",lambda: infer(graph,native["scenarios"][:32],native["queries"]["raw"][:32]))

    def evaluation():
        learned = []
        for base in native["scenarios"][32:]:
            edited = base["values"].copy()
            edited[base["mutated"]] = base["changed"]
            learned.append({"original":apply(graph,rules,base["values"]),"variant":apply(graph,rules,edited)})
        return learned

    held = measure(timing,"held_out_application",evaluation)
    dump(out/"implications.json",{"rules":rules,"attempts":attempts,"held":held,"timing":timing})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    run(parser.parse_args().out)
