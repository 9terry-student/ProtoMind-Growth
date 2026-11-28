"""CPU operational lives and separately held structure interventions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from statistics import median
import time

from common_csi import SPEC, STUDY, array_hash, dump, roots, run_path, seed, sha
import numpy as np

from core_csi import Core, Frame, flat, mse
from world_csi import World, ORDINARY

ARMS=SPEC["continuous"]["treatment"]
FAMILIES=SPEC["continuous"]["hidden_families"]
TARGETS=STUDY/"TARGETS_FROZEN.json"


def structure_assay(world,first,last):
    final=last or first
    base={"Removal":None,"First":first,"Final":final}
    if final is not None:
        rng=np.random.default_rng(seed("csi-structures-ablation",world.root,world.family))
        dense=np.linalg.qr(rng.normal(size=(len(final.basis),len(final.basis))))[0]
        row_order=rng.permutation(len(final.basis))
        base["Random"]=Frame(final.kind,dense[:,:final.rank],-1,None)
        base["Destroyed"]=Frame(final.kind,final.basis[row_order,:],-2,None)
        u=World("independent",world.root)
        train_x,train_y=u.panel(81,5,64)
        # A disjoint, unrelated source fit supplies same-width directions.
        from world_csi import design
        from core_csi import reg
        z=design(train_x,final.kind)
        columns=[reg(z[:16],train_y[:16],.25)]
        for j in range(1,final.rank):
            x,y=u.panel(81+j,5+j%6,64)
            columns.append(reg(design(x,final.kind),y,.25))
        base["Unrelated"]=Frame(final.kind,np.linalg.qr(np.stack(columns,axis=1))[0],-3,None)
        base["Restored"]=final
    results={}
    for j in range(13,18):
        tr,target=world.panel(101+j,j,24)
        valid,yv=world.panel(204+j,j,100)
        q,y=world.panel(311+j,j,128,True)
        rows={}
        for label,f in base.items():
            rows[label]={}
            for n in (4,8,16,24):
                # Remove and later restore on exactly the same accumulated observations.
                active=None if label=="Restored" and n<=4 else f
                k=final.kind if final is not None else "nonlinear"
                s=flat(tr[:n],target[:n],q,k) if active is None else active.predict(tr[:n],target[:n],q)
                h=flat(tr[:n],target[:n],valid,k) if active is None else active.predict(tr[:n],target[:n],valid)
                rows[label][n]={"ordinary":mse(h,yv),"intervention":mse(s,y),"hash":array_hash([s])}
        if final is not None:
            assert rows["Restored"][4]==rows["Removal"][4]
            assert all(rows["Restored"][n]==rows["Final"][n] for n in (8,16,24))
        results[j]=rows
    return results


def boundary_metrics(est,actual):
    pool=list(int(k) for k in actual)
    matched=[]
    for last in est:
        if not pool:
            break
        other=min(pool,key=lambda b:abs(b-last))
        if abs(other-last)<=32:
            pool.remove(other)
            matched.append(last-other)
    return {"matches":len(matched),"estimate":len(est),"truth":len(actual),
            "precision":len(matched)/len(est) if est else 0.0,
            "recall":len(matched)/len(actual),"timing_error":matched}


def study_job(stage,world_type,root,out,tau):
    if root not in roots(stage) or world_type not in FAMILIES:
        raise ValueError("Unregistered study unit")
    world=World(world_type,root)
    cores={a:Core(a) for a in (ARMS if stage!="calibration" else ["Direct","CovReplay","Pooled"])}
    curves={a:[] for a in cores}
    held_action={a:[] for a in cores}
    target_loss={a:[] for a in cores}
    generator_begin=time.process_time()
    stream=list(world.packet())
    x=np.stack([a for a,b in stream]); y=np.array([b for a,b in stream])
    generation=time.process_time()-generator_begin
    # Repeat execution of the alias partner only for evaluator information-boundary verification.
    alias=None
    if world_type=="alias":
        alt=World(world_type,root,1)
        alt_life=list(alt.packet())
        paired=np.array_equal(y,np.array([b for a,b in alt_life]))
        u,w=world.panel(1620,13,100,True)
        u2,w2=alt.panel(1620,13,100,True)
        alias={"same_ordinary_history":bool(paired),"same_held_action_context":bool(np.array_equal(u,u2)),
               "held_out_law_mse":mse(w,w2)}
        assert paired and alias["same_held_action_context"]
    tick=time.process_time()
    last_oracle=0
    for start in range(0,len(y),8):
        XX,YY=x[start:start+8],y[start:start+8]
        edge=max(int(t) for t in world.edges if t<=start)
        truth=edge if edge>last_oracle else None
        last_oracle=edge
        k=world.schedule[sum(start>=b for b in world.edges[1:])][1]
        eval_time=(start%32==0)
        if eval_time:
            q,dy=world.panel(1600+start,k,64,True)
            inline,real=world.panel(2600+start,k,64)
        for arm,c in cores.items():
            if eval_time:
                held_action[arm].append({"seen":start,"mse":mse(c.predict(q),dy),
                                      "ordinary":mse(c.predict(inline),real)})
            risk=c.observe(XX,YY,truth if arm=="OracleBoundary" else None)
            curves[arm].append({"seen":c.seen,"mse":risk,"cpu":float(sum(c.cpu.values()))})
    full_elapsed=time.process_time()-tick
    arrays={"stream_x":x,"stream_y":y}
    out_arms={}
    first=cores.get("Recursive")
    for label,c in cores.items():
        witness=[]
        for j,frame in enumerate(c.archive):
            # Immediate deterministic witness with fixed input, stored prior definition and output.
            wx,wy=world.panel(700+j,13,8)
            q,_=world.panel(990+j,13,24,True)
            p=frame.predict(wx,wy,q)
            key=f"{label}/frame{j}"
            arrays[key+"/basis"]=frame.basis
            arrays[key+"/fit_x"]=wx; arrays[key+"/fit_y"]=wy; arrays[key+"/query"]=q; arrays[key+"/prediction"]=p
            witness.append({"key":frame.key,"parent":frame.parent,"seen":frame.created,"kind":frame.kind,
                            "rank":frame.rank,"basis_sha":array_hash([frame.basis]),"prediction_sha":array_hash([p]),
                            "scope":c.scope[j]})
        arrays[f"{label}/final_fit_x"],arrays[f"{label}/final_fit_y"]=c.local()
        out_arms[label]={"curve":curves[label],"held":held_action[label],"events":c.events,"witnesses":witness,
                         "bytes":c.peak_bytes,"cpu_categories":dict(c.cpu),
                         "boundaries":boundary_metrics(c.boundaries,world.edges[1:-1]),
                         "structure_accepted":len(c.archive),
                         "censored_targets":target_cost(held_action[label],world.edges,tau)}
    causal={}
    if first is not None:
        saved=first.signature()
        for arm in ("Recursive","First","Flat"):
            core=cores[arm]
            causal[arm]=structure_assay(world,core.archive[0] if core.archive else None,core.live)
        assert saved==first.signature()
    saved=None
    if stage!="calibration":
        f=out/f"{world_type}__{root}.npz"
        np.savez_compressed(f,**arrays)
        saved={"file":f.name,"sha256":sha(f.read_bytes())}
    result={"family":world_type,"root":root,"stage":stage,"observations":len(y),"train_sha":array_hash([x,y]),
            "true_boundaries":world.edges.tolist(),"arms":out_arms,"causal":causal,"alias":alias,"checkpoint":saved,
            "generator_cpu":generation,"lifetime_and_external_eval_cpu":full_elapsed}
    dump(out/f"{world_type}__{root}.json",result)
    return (world_type,root)


def target_cost(rows,edges,tau):
    if tau is None:
        return []
    data=[]
    for a,b in zip(edges[:-1],edges[1:]):
        here=[r for r in rows if a<=r["seen"]<b]
        hit=next((r["seen"] for r in here if r["ordinary"]<=tau),None)
        data.append({"transitions":int(b-a if hit is None else hit-a),"censored":hit is None})
    return data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("calibration","exploration","replication"))
    parser.add_argument("id")
    parser.add_argument("--workers",type=int,default=7)
    a=parser.parse_args()
    sources=[] if a.stage=="calibration" else [TARGETS]
    out=run_path(a.id,a.stage,["common_csi.py","core_csi.py","world_csi.py","life_csi.py"],sources)
    thresholds={} if a.stage=="calibration" else json.loads(TARGETS.read_bytes())["thresholds"]
    tasks=[(a.stage,w,r,out,thresholds.get(w)) for r,w in product(roots(a.stage),FAMILIES)]
    tick=time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futures=[ex.submit(study_job,*t) for t in tasks]
        for f in futures:
            print(*f.result(),flush=True)
    dump(out/"completion.json",{"jobs":len(tasks),"failed":0,"elapsed":time.perf_counter()-tick})
    if a.stage=="calibration":
        assert not TARGETS.exists()
        records=[json.loads(p.read_bytes()) for p in out.glob("*__*.json")]
        frozen={w:median(r["ordinary"] for s in records if s["family"]==w for r in
                    s["arms"]["Direct"]["held"] if r["seen"]>=128) for w in FAMILIES}
        dump(TARGETS,{"thresholds":frozen,"source":sha((out/"provenance.json").read_bytes())})


if __name__=="__main__":
    main()
