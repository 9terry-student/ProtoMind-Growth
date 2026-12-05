"""Extend the already measured direct control to exact closure when feasible."""
import argparse
import json
from pathlib import Path

from fkc004.lineage import dump
from fkc016.learner import measure
from fkc018.run import setup

from .actions import semantic_digest
from .packed import columns,control,operation
from .run import SETTINGS,define_scopes


def run(directory):
    k,_,primitive = setup()
    found = json.loads((directory/"learning.json").read_bytes())
    scopes = define_scopes(k,found)
    results = {}
    for scope in ("full5","generated6"):
        assignments = scopes[scope]
        stages = {}
        roots = measure(stages,"packing",lambda: columns(k,assignments))
        apply = measure(stages,"primitive",lambda: operation(k,primitive,(1<<len(assignments))-1))
        rows, work, status = measure(stages,"closure",lambda: control(roots,apply,70000000,SETTINGS["state_cap"]))
        digest = measure(stages,"hash",lambda: semantic_digest(rows,len(assignments)))
        results[scope] = {"states":len(rows),"work":work,"status":status,"digest":digest,"timing":stages}
    dump(directory/"extended.json",results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    run(parser.parse_args().directory)
