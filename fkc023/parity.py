"""Time reusable exact closure on each requested observation field."""
import argparse
import json
from pathlib import Path

from fkc004.lineage import dump
from fkc016.learner import measure
from fkc018.run import repeat,setup
from fkc022.packed import columns,control,operation,pack

from .graph import Representation
from .run import cases,scopes
from .source import P,source


def run(directory):
    k,_,primitive = setup()
    old = source()
    grid,_ = scopes(k,old)
    native = json.loads((directory/"native.json").read_bytes())
    direct = json.loads((directory/"controls.json").read_bytes())["raw"]["queries"]
    proof = next(x for x in native["prior"] if x["status"]=="certified_conjunction")
    cases_by_field = []
    for row in native["scenarios"]:
        specs = cases(row,len(grid))
        a,b = specs["partial_original"],specs["partial_variant"]
        if a[0]!=b[0]:
            raise ValueError("Paired queries have different fields")
        cases_by_field.append((a,b))

    def replic():
        timing = {}
        graph = measure(timing,"graph_setup",lambda: Representation(k,primitive,grid,proof))

        def via_graph():
            return [[graph.query(*a),graph.query(*b)] for a,b in cases_by_field]

        def via_closure():
            done = []
            for a,b in cases_by_field:
                field = [grid[i] for i in a[0]]
                apply = operation(k,primitive,(1<<len(field))-1)
                family,work,status = control(columns(k,field),apply,P["full_work_cap"],P["full_state_cap"])
                members = set(family)
                done.append([{"member":pack(k,q[1]) in members,"states":len(family),
                              "work":work,"status":status} for q in (a,b)])
            return done

        g = measure(timing,"paired_graph_queries",via_graph)
        d = measure(timing,"per_field_closure_and_lookups",via_closure)
        for j,(gn,dn) in enumerate(zip(g,d,strict=True)):
            for i,name in enumerate(("partial_original","partial_variant")):
                if gn[i]!=native["queries"]["raw"][j][name] or dn[i]!=direct[j][name]:
                    raise ValueError("The paired timing changed the earlier outcome")
        return {"cases":len(g),"organized_fields":len(d),"scope_cost":sum(pair[0]["work"] for pair in d)},timing

    dump(directory/"parity.json",repeat(replic))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    run(parser.parse_args().directory)
