"""Exercise the completion rule on distinct heads with the same live support."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from fkc004.lineage import dump
from fkc016.learner import measure
from fkc018.run import setup

from .completion import BinaryModel
from .run import tables
from .theory import compare,compile_term,reachable,rebuild,structure


def one_pin(model,i,j):
    default = model.complete({})
    if default[i]!=default[j]:
        return default,0
    used = 0
    for at in (i,j):
        for u in sorted(model.domains[at]):
            if u==default[at]:
                continue
            possible = model.complete({at:u})
            used += 1
            if possible is not None and possible[i]!=possible[j]:
                return possible,used
    return None,used


def run(directory):
    t = {}
    k,_,primitive = setup()
    n = json.loads((directory/"native.json").read_bytes())
    theory = n["model"]
    side = theory["side"]
    probes = {}
    for r,scope in n["scopes"].items():
        rank = int(r)
        grid = measure(t,r+"_grid",lambda: np.indices((k,)*rank,dtype=np.intp).reshape(rank,-1))
        fixture = []
        for index,pair in enumerate(scope["pairs"]):
            root,edges = structure(pair["left"],side)
            used = {root}|{x for e in edges for x in e}
            for h in sorted(used-{root}):
                if set(reachable(h,edges))==used:
                    fixture.append((index,h,rebuild(h,edges,side)))

        def structural():
            records = []
            for i,h,right in fixture:
                left = scope["pairs"][i]["left"]
                root,m = compile_term(left,rank,k,theory)
                witness,pins = one_pin(m,root,h)
                check = compare({"left":left,"right":right},rank,k,theory)
                if check["equal"]!=(witness is None) or not check["left_implies_right"] or not check["right_implies_left"]:
                    raise ValueError("The one-pin comparison disagrees with the exact symbolic program")
                records.append({"source":i,"head":h,"term":right,"one_pin":witness,"pin_calls":pins})
            return records

        def exact():
            answers = []
            for i,_,right in fixture:
                left = scope["pairs"][i]["left"]
                x,y = tables(left,grid,primitive,k),tables(right,grid,primitive,k)
                answers.append({"same_support":bool(np.array_equal(x!=theory["bottom"],y!=theory["bottom"])),
                                "equal":bool(np.array_equal(x,y))})
            return answers

        probes[r] = {"structural":measure(t,r+"_one_pin",structural),"direct":measure(t,r+"_exact",exact)}

    def residual():
        records = {}
        for row in n["extensional"]:
            m = row["result"]
            if not m["certified_completion"]:
                continue
            model = BinaryModel([set(d) for d in m["domains"]],
                                {(i,j):{tuple(p) for p in edges} for i,j,edges in m["relations"]})
            records[row["type"]] = [[i,j,one_pin(model,i,j)[0]] for i,j in combinations(range(4),2)]
        return records

    dump(directory/"heads.json",{"rerooted":probes,"extensional":measure(t,"native_extensional_one_pin",residual),
                                 "timing":t})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    run(p.parse_args().out)
