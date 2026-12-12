"""Verify only newly acquired blocks. Previously verified claims are not replayed."""
import argparse
from pathlib import Path
from fkc055.source import extend
from fkc055.verify import source_roles
from fkc063.replay import attest
from .run import identity,plan_for
from .source import operational


def checked(dest,p,s):
    source,h=operational(p,s);cp=extend(source,p);tape=source_roles(source)
    ident=identity(p,s,h);end=p["periods"]
    folder=dest/str(s);replay=dest.with_name(dest.name+"-replay")/str(s)
    cp,trace,_,_,_,elapsed,sha=attest(folder,ident,p,end,cp,tape,replay)
    record={"period":end,"verified_replay_file_sha256":sha,"actual_state":cp["state_digest"],"cpu_s":elapsed}
    return source,h,cp,trace,record


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort");a.add_argument("dest",type=Path)
    a.add_argument("seed",type=int);x=a.parse_args();p=plan_for(x.cohort)
    if x.seed not in p["seeds"]:raise ValueError("unregistered seed")
    print(x.seed,checked(x.dest,p,x.seed)[-1],flush=True)
