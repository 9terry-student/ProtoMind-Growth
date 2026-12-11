"""Continuous pure S/K observation plus a live proof-relationship learner."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from fkc046.run import blob, config, elapsed
from fkc047.observe import digest
from fkc047.run import load, save
from fkc049.run import Recorder
from protomind_core.core import ProtoMindCore
from protomind_core.verifier import VerifyStatus, verify_open_equiv_db, verify_sk_dag_nodes

from .derive import direct, json_terms, orient, reconcile, synthesize, terms, tuple_term

ROOT = Path(__file__).parent


def plan_for(cohort):
    spec=json.loads((ROOT/"registry"/(cohort.upper()+".json")).read_bytes())
    for name,checked in spec.get("code_sha256",{}).items():
        actual=sha256((ROOT.parent/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
        if actual!=checked:
            raise ValueError(f"Frozen source differs: {name}")
    return spec


def entries(model):
    bank, origin = {}, {}
    t=model.online_theory
    partitions=(("active",t.active_red+t.active_bal),("dormant",t.dormant_red+t.dormant_bal),
                ("endogenous",[{"lhs":l,"rhs":r} for l,r,*_ in model._online_endo_state.proved.values()]))
    for name,laws in partitions:
        for law in laws:
            key,pair,*_=orient(terms((law["lhs"],law["rhs"])))
            bank[key]=pair
            origin.setdefault(key,set()).add(name)
    return bank,origin


def pack(relations):
    return [[a,b,r] for (a,b),r in sorted(relations.items())]


def unpack(rows):
    return {(a,b):{"period":r["period"],"trace":tuple_term(r["trace"])} for a,b,r in rows}


def advance(core,period,prior,budget):
    (bank,origins), interface = elapsed(lambda:entries(core))
    old = prior["end_learned"] if prior else {}
    learned = {}
    for key,item in sorted(old.items(),key=lambda kv:(kv[1]["birth"],kv[0])):
        if item["source"] in bank and key not in bank:
            bank[key]=terms(item["pair"])
            origins[key]={"constructed"}
            learned[key]=item
    acquisition = unpack(prior["end_relations"]) if prior else {}
    (fresh,counts), acquire_time = elapsed(lambda:direct(bank))
    (live,maintenance), maintain_time = elapsed(lambda:reconcile(acquisition,bank,fresh,period))
    (cold,_), cold_time = elapsed(lambda:reconcile({},bank,fresh,period))
    tools=list(core.promoted_tool_eids)
    dag=core.export_minimal_dag(tools)
    (db,ref,invalid,unknown), db_time = elapsed(lambda:verify_sk_dag_nodes(dag))
    if ref or invalid or unknown:
        raise ValueError("tool DAG failed exact verification")
    lemma=[db[e] for e in tools]
    meters={}
    def learn(relations,label):
        jobs={}
        time=[0.0,0.0]
        def check(pair):
            (status,_),cost=elapsed(lambda:verify_open_equiv_db(*json_terms(pair),lemma,
                                    max_steps=6000,max_depth=512,max_ops=500000,stats=jobs))
            time[0]+=cost["cpu_s"]
            time[1]+=cost["wall_s"]
            return status==VerifyStatus.PROVED
        outcome,total=elapsed(lambda:synthesize(bank,relations,budget,check))
        meters[label]={"total":total,"semantic":{"cpu_s":time[0],"wall_s":time[1]},"db_ops":jobs.get("db_ops",0)}
        return outcome
    new,work_live=learn(live,"retained")
    rebuilt,work_cold=learn(cold,"cold")
    # Snapshot queried relations before admitting outputs to the next refresh.
    used=pack(live)
    for k,record in new.items():
        learned[k]={"pair":record["pair"],"source":record["source"],"birth":period}
        live[(record["source"],k)]={"trace":record["trace"],"period":period}
    store=pack(live)
    return {"period":period,"tools":tools,"bank":bank,"origins":{k:sorted(v) for k,v in origins.items()},
            "direct":pack(cold),"retained_in":used,"acquired":new,"cold_acquired":rebuilt,
            "end_learned":learned,"end_relations":store,"ended_laws":sorted(old.keys()-learned.keys()),
            "direct_work":counts,"work":{"retained":work_live,"cold":work_cold},"maintenance":maintenance,
            "relation_bytes":len(blob([store,learned])),
            "cost":{"interface":interface,"direct":acquire_time,"retained_setup":maintain_time,
                    "cold_setup":cold_time,"tool_proof":db_time,**meters}}


def run(cohort,folder,seed):
    plan=plan_for(cohort)
    if seed not in plan["seeds"]:
        raise ValueError("Seed outside registered cohort")
    root=folder/str(seed)
    root.mkdir(exist_ok=True,parents=True)
    job={"seed":seed,"cohort":cohort,"plan_digest":digest(plan)}
    previous, core, track = None,None,None
    times={}
    for period in range(4,plan["periods"]+1,4):
        path=root/f"P{period:02}.json.gz"
        if path.exists():
            snapshot=load(path)
            if any(snapshot["native"].get(k)!=v for k,v in job.items()) or snapshot["relationship"]["period"]!=period:
                raise ValueError("Checkpoint identity changed")
            prior = snapshot["native"]
            times = {int(p): v for p,v in prior["step_times"].items()}
            previous=snapshot["relationship"]
            core,track=None,None
            continue
        if core is None:
            if previous is None:
                core=ProtoMindCore(config(plan,seed,"ERE"))
                track=Recorder(core,plan,"native",seed)
            else:
                saved=prior["final_checkpoint"]
                core=ProtoMindCore.from_checkpoint(saved)
                if core.state_digest()!=prior["state_digest"]:
                    raise ValueError("Native prefix parity failed")
                track=Recorder(core,plan,"native",seed)
                for field in ("frames","audit","calls","sizes","scopes"):
                    setattr(track,field,{int(p): v for p,v in prior[field].items()})
                track.seen={tuple(r) for r in saved["app_cache"] if r[2] is not None}
        native=track.series(period,job)
        begin=core.state_digest()
        relationship=advance(core,period,previous,plan["pair_budget"])
        if core.state_digest()!=begin:
            raise ValueError("Relationship evaluator changed native Core")
        times.update(native["step_times"])
        native["step_times"]=dict(times)
        save(path,{"native":native,"relationship":relationship})
        previous=load(path)["relationship"]
        print(seed,period,len(relationship["bank"]),len(relationship["direct"]),
              len(relationship["acquired"]),len(relationship["cold_acquired"]),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort",choices=("pilot","confirmatory"))
    p.add_argument("folder",type=Path)
    p.add_argument("seeds",type=int,nargs="*")
    a=p.parse_args()
    for s in a.seeds or plan_for(a.cohort)["seeds"]:
        run(a.cohort,a.folder,s)


if __name__=="__main__":
    main()
