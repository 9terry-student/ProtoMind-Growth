"""Prospective scale and representational pilot, with no E1 or E2 verdicts."""
import argparse
from pathlib import Path
from time import process_time_ns

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc015.closure import native_closure

from .minors import compatible,slots
from .source import WORLD,inherited


def pilot():
    k,p=make_prims(WORLD)
    old,_=inherited()
    domains=[x["table"] for x in old["operators"]]
    _,s=slots(k,3,4)
    t=process_time_ns()
    compat,q,complete=compatible(domains,s,24000)
    after=process_time_ns()
    high=native_closure(k,p,4,1200)
    return {"source_tables":len(domains),"views":len(s),"argument_coverage":len(set().union(*map(set,s))),
            "compatible_count":len(compat),"compatible_complete":complete,"search_nodes":q,
            "structural_cpu_ns":after-t,"direct_layers":high["counts"],"direct_complete":high["stable"],
            "direct_compositions":high["compositions"],"direct_cpu_ns":process_time_ns()-after}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    dump(a.out,pilot())
