"""Learn the second law, generate challenges, and freeze native answers."""
import argparse
from itertools import product
import json
from pathlib import Path
from random import Random

from fkc004.lineage import dump
from fkc016.learner import measure
from fkc018.run import repeat,setup
from fkc022.actions import enumerate_actions,semantic_digest
from fkc022.learn import anchor,discover,oriented
from fkc022.packed import columns,control,operation,pack

from .graph import Representation
from .learn import induce
from .source import P,source


def hypotheses(k,primitive,actions):
    return [induce(k,primitive,a) for a in actions]


def scopes(k,old):
    grid = list(product(range(k),repeat=P["rank"]))
    field = old["field"]
    pool = field["pools"][field["chosen"]]["points"]
    return grid,[grid[i] for i in pool[:P["calibration_width"]]]


def term_syntax(rng,rank,inner):
    if inner==0:
        return rng.randrange(rank)
    a = rng.randrange(inner)
    return [0,term_syntax(rng,rank,a),term_syntax(rng,rank,inner-1-a)]


def table_of(term,root,primitive):
    if isinstance(term,int):
        return root[term]
    _,a,b = term
    return primitive(table_of(a,root,primitive),table_of(b,root,primitive))


def challenges(k,primitive,grid,proof):
    rng = Random(P["seed"])
    roots = columns(k,grid)
    run = operation(k,primitive,(1<<len(grid))-1)
    accepted = []
    seen = set()
    side = proof["side"]
    for _ in range(P["attempt_cap"]):
        term = term_syntax(rng,P["rank"],rng.randint(P["term_nodes_min"],P["term_nodes_max"]))
        head = anchor(term,side)
        row = table_of(term,roots,run)
        values = [next(j for j,plane in enumerate(row) if plane&(1<<p)) for p in range(len(grid))]
        anchors = [point[head] for point in grid]
        live = [p for p,(a,v) in enumerate(zip(anchors,values,strict=True)) if v!=proof["bounds"][a][0]]
        options = [p for p,a in enumerate(anchors) if proof["bounds"][a][0]!=proof["bounds"][a][1]]
        if not live or row in seen:
            continue
        seen.add(row)
        m = rng.choice(options)
        remaining = [p for p in range(len(grid)) if p!=m]
        sample = sorted([m]+rng.sample(remaining,P["partial_width"]-1))
        lo,hi = proof["bounds"][anchors[m]]
        accepted.append({"term":term,"head":head,"values":values,"mutated":m,
                         "changed":hi if values[m]==lo else lo,"partial":sample})
        if len(accepted)==P["scenarios"]:
            return accepted
    raise ValueError("Native scenario budget exhausted")


def cases(row,width):
    changed = row["values"].copy()
    changed[row["mutated"]] = row["changed"]
    all_points = list(range(width))
    return {"full_original":(all_points,row["values"]),
            "full_variant":(all_points,changed),
            "partial_original":(row["partial"],[row["values"][p] for p in row["partial"]]),
            "partial_variant":(row["partial"],[changed[p] for p in row["partial"]])}


def discover_run(out):
    t = {}
    k,_,primitive = setup()
    old = measure(t,"authenticate_previous",source)
    prior = measure(t,"inherited_second_law",lambda: hypotheses(k,primitive,old["native"]))
    rebuild = measure(t,"reconstruct_first_law",lambda: discover(k,primitive))
    fresh = measure(t,"reconstructed_second_law",lambda: hypotheses(k,primitive,rebuild))
    projection = measure(t,"projection_control",lambda: hypotheses(k,primitive,discover(k,primitive,empty=True)))
    proof = next((p for p in prior if p["status"]=="certified_conjunction"),None)
    if proof is None:
        raise ValueError("No candidate gave a verified generative representation")
    if proof not in fresh:
        raise ValueError("Primitive reconstruction learned another law")
    grid,tiny = scopes(k,old)
    family = measure(t,"full_representation",lambda: Representation(k,primitive,grid,proof))
    raw = measure(t,"generate_challenges",lambda: challenges(k,primitive,grid,proof))

    def trial():
        d = {}
        out = measure(d,"queries",lambda: [{name:family.query(*spec) for name,spec in cases(row,len(grid)).items()}
                                           for row in raw])
        return out,d

    def calibration():
        family_tiny = Representation(k,primitive,tiny,proof)
        return [i for i,v in enumerate(product(range(k),repeat=len(tiny)))
                if family_tiny.query(range(len(tiny)),v)["status"]=="member"]

    witness = repeat(trial)
    calibrated = measure(t,"calibration_queries",calibration)
    representation_work = {"edge_masks":len(family.edges),
            "bit_payload_bytes":(len(family.edges)+len(family.available))*((len(grid)+7)//8),
            "stored_family_members":0}
    out.mkdir(parents=True,exist_ok=False)
    dump(out/"native.json",{"prior":prior,"primitive":fresh,"projection":projection,"field_width":len(grid),
        "scenarios":raw,"queries":witness,"calibration":calibrated,
        "representation":representation_work,"timing":t})


def controls(out):
    k,_,primitive = setup()
    old = source()
    raw = json.loads((out/"native.json").read_bytes())
    grid,tiny = scopes(k,old)
    t = {}
    stored = {}
    for name,points in (("calibration",tiny),("full",grid)):
        root = columns(k,points)
        op = operation(k,primitive,(1<<len(points))-1)
        rows,work,stop = measure(t,name+"_primitive",lambda: control(root,op,P["full_work_cap"],P["full_state_cap"]))
        stored[name] = {"states":len(rows),"work":work,"status":stop,"digest":semantic_digest(rows,len(points))}
    direct_full = set(rows)
    action = next(a for a in old["native"] if a["proof"]["reason"]=="certified")
    side = action["anchor_side"]
    universe = (1<<len(grid))-1
    merge = operation(k,[x if x is not None else 0 for x in action["proof"]["merge"]],universe)
    factored,ref = measure(t,"full_factored",lambda: enumerate_actions(columns(k,grid),
             operation(k,oriented(k,primitive,side),universe),merge,side,P["full_work_cap"],P["full_state_cap"]))
    stored["factored"] = factored
    stored["factored"]["digest"] = semantic_digest(ref,len(grid))
    probes = []
    for row in raw["scenarios"]:
        answers = {}
        for name,(positions,values) in cases(row,len(grid)).items():
            if len(positions)==len(grid):
                packed = pack(k,values)
                answers[name] = {"direct":packed in direct_full,"factored":packed in ref}
                continue
            field = [grid[i] for i in positions]
            apply = operation(k,primitive,(1<<len(field))-1)
            tiny_space,n,why = control(columns(k,field),apply,P["full_work_cap"],P["full_state_cap"])
            answers[name] = {"member":pack(k,values) in tiny_space,"work":n,"status":why,"states":len(tiny_space)}
        probes.append(answers)
    stored["queries"] = probes
    dump(out/"controls.json",{"raw":stored,"timing":t})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",choices=("learn","controls"))
    p.add_argument("out",type=Path)
    a = p.parse_args()
    {"learn":discover_run,"controls":controls}[a.arm](a.out)
