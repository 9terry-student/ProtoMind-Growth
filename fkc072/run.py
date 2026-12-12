"""Continue the unchanged pure-S/K Core, retaining native execution and ground provenance."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import process_time, perf_counter

from fkc046.run import blob, elapsed
from fkc047.observe import digest
from fkc053.verify import kpair
from fkc054.run import block,checksum
from fkc055.coverage import rebind
from fkc055.run import acquire
from fkc055.source import extend
from fkc056.run import ArchiveInput
from fkc057.review import Repaired
from .source import BASE, ROOT, operational

MECHANISMS=("cached_shortcut","uncached_rewrite_exec")
OPS=("ground_law_overlap_reduce","ground_law_overlap_expand")


class Provenance(ArchiveInput):
    """Capture by value. Never replace a Core result or give observations back to it."""
    def __init__(self,*a):
        super().__init__(*a)
        self.periods={}; self.feedback={}; self.snapshots={}; self.ground_support={}
        self.begin_feedback_totals=self.totals()
        if (s:=self.core.online_law_snapshot) is not None:
            self.snapshots[self.core.online_law_snapshot_count-1]=deepcopy(s)

    def totals(self):
        q=self.core
        return [q.online_law_evals_saved,q.online_uncached_rewrite_execs,q.online_law_hits]

    def capture(self,kind,period,raw):
        super().capture(kind,period,raw)
        if kind=="snapshot":
            i=self.core.online_law_snapshot_count-1
            if i in self.snapshots:raise ValueError("native active snapshot reused its absolute identity")
            self.snapshots[i]=json.loads(raw)
        if kind=="trace":
            if period in self.feedback:raise ValueError("native application traces duplicated")
            self.feedback[period]=json.loads(raw)

    def expand(self,red,bal,**kw):
        t=self.core.completed_periods+1
        receipt_size=len(self.core.app_cache)
        state=self.core._online_endo_state
        actual=super().expand(red,bal,**kw)
        used={kpair(x["evidence"]["parent_ground"]) for x in self.calls[t]["events"] if x["source"] in OPS}
        if used:
            active={kpair(state.gk_pair[k]):k for k in state.gk_refcount}
            ids={active[k]:k for k in used}
            supports={k:[] for k in sorted(used)}
            for e,k in state.edge_to_gk.items():
                if k in ids:supports[ids[k]].append(list(e))
            for k in used:
                supports[k].sort()
                if not supports[k] or len(supports[k])!=state.gk_refcount[active[k]]:
                    raise ValueError("live ground attribution was incomplete")
        else:
            supports={}
        self.ground_support[t]={"cache_prefix_at_constructor_entry":receipt_size,"active_exact_raw_support":supports}
        return actual

    def series(self,end,identity):
        cpu,wall=process_time(),perf_counter()
        schedule={}
        for period in range(self.core.completed_periods+1,end+1):
            c=self.core
            a,n,counts=len(c.app_cache),len(c.id_key),self.totals()
            _,schedule[period]=elapsed(c.step_period)
            self.periods[period]={"app":[a,len(c.app_cache)],"bank":[n,len(c.id_key)],
                                  "counter_delta":[m-k for m,k in zip(self.totals(),counts,strict=True)]}
            if period%4==0:
                cp,timing=elapsed(c.checkpoint)
                parts,measuring=elapsed(lambda:{n:len(blob(v)) for n,v in cp.items()})
                self.sizes[period]={"parts":parts,"bytes":len(blob(cp)),"snapshot":timing,"measurement":measuring}
        checkpoint,last=elapsed(self.core.checkpoint)
        science=self.record(checkpoint,identity)
        science.update(arm=self.arm_name,exposure=self.exposure,linked=self.reconsider,
                       scopes=self.scopes,begin=self.core_begin,setup=self.setup,step_times=schedule,
                       terminal_snapshot=last,total={"cpu_s":process_time()-cpu,"wall_s":perf_counter()-wall},
                       law_provenance={"schema":"FKC072_NATIVE_LAW_RW_1","periods":self.periods,
                                       "feedback":self.feedback,"snapshots":self.snapshots,"ground_support":self.ground_support,
                                       "start_feedback_counters":self.begin_feedback_totals,"end_feedback_counters":self.totals()})
        return science


def plan_for(cohort):
    if cohort not in ("pilot","confirmatory"):raise ValueError("unknown cohort")
    file=ROOT/"registry"/(cohort.upper()+".json")
    p=json.loads(file.read_bytes());b=p["boundary"]
    if (p["cohort"]!=cohort or p["parent"]!=BASE or len(set(p["seeds"]))!=len(p["seeds"])
            or p["blocks"]!=list(range(b+4,b+13,4)) or p["periods"]!=b+12 or p["review_stride"]!=4
            or p["visits"]!=96 or p["allocs_per_period"]!=22500 or p["probe_periods"] or p["fork_period"]
            or p["positive_seed_min"]!=2):
        raise ValueError("unexpected unchanged native schedule")
    if cohort=="confirmatory":
        if (p["status"]!="PREREGISTERED_CONFIRMATORY" or not p["code_sha256"]
                or set(p["seeds"])&set(plan_for("pilot")["seeds"])):
            raise ValueError("unlocked or overlapping scope")
        for f,h in p["code_sha256"].items():
            if sha256((ROOT.parent/f).read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=h:
                raise ValueError("registered source has changed: "+f)
    return p


def identity(p,s,h):
    return {"cohort":p["cohort"],"seed":s,"plan_digest":digest(p),"fkc071_checkpoint_sha256":h}


def engine(observer):
    return rebind(block,acquire=rebind(acquire,SharedScheduled=Repaired,Recorder=observer))


def run(p,root,s):
    if s not in p["seeds"]:raise ValueError("unregistered seed")
    if p["cohort"]=="confirmatory":
        f=ROOT/"registry"/"CONFIRMATORY.json"
        if subprocess.check_output(["git","show","HEAD:fkc072/registry/CONFIRMATORY.json"],cwd=ROOT.parent)!=f.read_bytes():
            raise ValueError("registration was not committed before mature acquisition")
    origin,h=operational(p,s); ident=identity(p,s,h)
    folder=root/str(s);folder.mkdir(parents=True,exist_ok=True)
    go=engine(Provenance);q=extend(origin,p)
    for end in p["blocks"]:
        q=go(folder,ident,p,"shared",q,end)
    return q


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort",choices=("pilot","confirmatory"))
    a.add_argument("out",type=Path);a.add_argument("seeds",type=int,nargs="*");x=a.parse_args()
    if sys.version_info[:2]!=(3,13) or os.getenv("PYTHONHASHSEED")!="0":
        a.error("Python 3.13 and PYTHONHASHSEED=0 required")
    p=plan_for(x.cohort)
    for s in x.seeds or p["seeds"]:
        run(p,x.out,s)
