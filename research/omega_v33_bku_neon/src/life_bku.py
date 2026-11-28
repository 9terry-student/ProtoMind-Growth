"""Run the fixed LUK stream and two budget-reinvestment controls on DEV roots."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
import json
from statistics import median
import time

from common_bku import LUK, SPEC, STUDY, check, dump, provenance, roots, sha
import numpy as np

from core_bku import build
from core_luk import BatchGraph
from nn_np import Child, gain, predict, scores, weights_hash
from utility_bku import assay
from world_luk import EPISODES, LIFE, PHASE, READ, STEPS, byte_hash, counterfactual, make

TARGETS=STUDY/"TARGETS_FROZEN.json"
ARMS={"calibration":("GRU20","Window32"),"exploration":tuple(SPEC["arms"]),"replication":tuple(SPEC["arms"]),
      "null":("Window32","Window32Full","Window32BKU")}


def exposure(r):
    return r["train_transitions"]+r["selection_transitions"]+r["validation_transitions"]


def reinvest_exp(core,current,previous,batches):
    for k,fetch in batches:
        n=current[k]-previous.get(k,0)
        if n:
            sample=fetch()
            if n!=len(sample[0])*STEPS:
                raise RuntimeError("Yoked experience mismatch")
            t=time.process_time()
            core.base_train(sample,3)
            core.resources[k]+=n
            core.resources["replay_updates"]+=3
            dt=time.process_time()-t
            core.resources["cpu"]+=dt
            core.costs["replay"]+=dt


def reinvest_cpu(core,target,item):
    n=0
    while core.resources["cpu"] < target and n<96:
        t=time.process_time()
        core.base_train(item,2)
        dt=time.process_time()-t
        core.resources["cpu"]+=dt
        core.costs["replay"]+=dt
        n+=2
    core.resources["replay_updates"]+=n


def root_job(stage,family,root,folder,frozen):
    check(stage,root,family)
    started=time.perf_counter()
    core={a:build(root,a) for a in ARMS[stage]}
    curves={a:[] for a in core}
    inter={a:[] for a in core}
    data_hashes=[]
    eval_cpu=0.
    data_cpu=0.
    profile={}
    for b in range(LIFE):
        @lru_cache(maxsize=4)
        def item(stream):
            return make(family,root,stream,b,EPISODES["certification" if stream=="validation" else stream])
        t=time.process_time()
        tr,ho=item("train"),item("heldout")
        data_hashes.append(byte_hash(tr[:2]))
        data_cpu+=time.process_time()-t
        for arm,c in core.items():
            pre=dict(c.resources)
            tick=time.process_time()
            sc=scores(c.predict(ho),ho[0])
            eval_cpu+=time.process_time()-tick
            sel,val=lambda:item("selection"),lambda:item("validation")
            row,_,_=c.step(tr,sel,val)
            if arm=="Window32BKU":
                profile={"previous":profile.get("current",{}),"current":dict(c.resources)}
            elif arm=="Window32Exp":
                reinvest_exp(c,profile["current"],profile["previous"],(("selection_transitions",sel),("validation_transitions",val)))
                if exposure(c.resources)!=exposure(profile["current"]):
                    raise RuntimeError("Experience differs at a matched block")
            elif arm=="Window32CPU":
                reinvest_cpu(c,profile["current"]["cpu"],tr)
            r=c.resources
            curves[arm].append({"block":b,"heldout":sc,"predict_before_update_cpu":pre["cpu"],
                                "prequential_mse":row["online_prequential"],"cpu":r["cpu"],"exposure":exposure(r),
                                "resources":dict(r),"route":c.route,"validation":row.get("validation")})
        if stage!="calibration" and (b+1)%PHASE==0:
            t=time.process_time()
            lo,hi,actual=counterfactual(family,root,b)
            for arm,c in core.items():
                effect=(c.predict(hi)-c.predict(lo))[:,READ[0]]
                inter[arm].append(float(np.square(effect-actual).mean()))
            eval_cpu+=time.process_time()-t

    notes={}
    if stage=="replication":
        tick=time.process_time()
        c=core["Window32Full"]
        snap=c.expired
        if snap is not None:
            original=(weights_hash(c.base),[e.copy() for e in c.events])
            earlier=make(family,root,"independent",snap.birth,48,sid=3893)
            infer=make(family,root,"independent",110,48,phase="related3",sid=3901)
            notes["expired"]={"birth":snap.birth,"expiry":snap.expiry,"parent":snap.parent,"kind":snap.model.kind,
                  "birth_prediction_gain":gain(predict(snap.anchor,earlier),snap.prediction(earlier),earlier),
                  "late_prediction_gain":gain(predict(c.base,infer),snap.prediction(infer),infer),
                  "fresh_child":assay(family,root,"related3",snap,arms=("Real","Blocked","Random","Permuted"),
                                       kind="window",stream=3917)}
            assert original==(weights_hash(c.base),c.events)
        else:
            notes["expired"]=None
        eval_cpu+=time.process_time()-tick

    all_arms={}
    arrays={}
    for arm,c in core.items():
        ancestry=[]
        for i,record in enumerate(c.bank.values()):
            witness=record.witness
            parent_bus=BatchGraph(c.bank,witness).bus(record.parent)
            o=record.model.forward(witness,parent_bus)[0]
            if byte_hash([o,parent_bus] if parent_bus is not None else [o])!=record.witness_hash:
                raise RuntimeError("Archived Revision changed")
            ar={"key":record.key,"parent":record.parent,"depth":record.depth,"birth":record.birth,
                "certified":record.certified,"kind":record.model.kind,"seed":record.model.initial_seed,
                "anchor_kind":record.anchor.kind,"witness":record.witness_hash,"meta":record.meta}
            ancestry.append(ar)
            for prefix,m in (("model",record.model),("anchor",record.anchor)):
                arrays.update({f"{arm}/rev{i}/{prefix}/{n}":v for n,v in m.p.items()})
            for j,v in enumerate(witness):
                arrays[f"{arm}/rev{i}/witness/{j}"]=v
        for prefix,params in (("base",c.base.p),("adam_m",c.base_opt.m),("adam_v",c.base_opt.v)):
            arrays.update({f"{arm}/{prefix}/{k}":v for k,v in params.items()})
        arrays[f"{arm}/adam_step"]=np.asarray(c.base_opt.t)
        if c.live is not None:
            arrays.update({f"{arm}/live/model/{k}":v for k,v in c.live.model.p.items()})
            arrays.update({f"{arm}/live/adam_m/{k}":v for k,v in c.live.optimizer.m.items()})
            arrays.update({f"{arm}/live/adam_v/{k}":v for k,v in c.live.optimizer.v.items()})
            arrays[f"{arm}/live/adam_step"]=np.asarray(c.live.optimizer.t)
        if getattr(c,"expired",None) is not None:
            candidate=c.expired
            arrays.update({f"{arm}/expired/model/{k}":v for k,v in candidate.model.p.items()})
            arrays.update({f"{arm}/expired/anchor/{k}":v for k,v in candidate.anchor.p.items()})
        curve=curves[arm]
        all_arms[arm]={"curve":curve,"costs":c.costs,"resources":c.resources,"revisions":ancestry,
            "events":c.events,"action_effect_mse":inter[arm],"fit_memory_bytes":sum(p.nbytes for p in c.base.p.values()),
            "bank_bytes":sum(p.nbytes for v in c.bank.values() for m in (v.model,v.anchor) for p in m.p.values()),
            "bank_witness_bytes":sum(t.nbytes for v in c.bank.values() for t in v.witness),
            "restricted":cost_threshold(curve,frozen[family]) if frozen else [],
            "candidate_fates":getattr(c,"fate",{}),"learning_certificate":getattr(c,"learning_receipt",None),
            "learning_censored":bool(getattr(c,"assay",None))}
    destination=folder/f"{family}__{root}"
    if stage!="calibration":
        np.savez_compressed(destination.with_suffix(".npz"),**arrays)
        notes["checkpoint"]={"file":destination.with_suffix(".npz").name,
                             "sha256":sha(destination.with_suffix(".npz").read_bytes())}
    result={"stage":stage,"root":root,"family":family,"arms":all_arms,"train_sha256":data_hashes,"notes":notes,
           "generator_shared_cpu":data_cpu,"evaluator_cpu":eval_cpu,"elapsed":time.perf_counter()-started}
    dump(destination.with_suffix(".json"),result)
    return result if stage=="calibration" else (family,root)


def cost_threshold(curve,frozen):
    ans=[]
    for phase,v in enumerate(frozen):
        start=phase*PHASE
        end=start+PHASE
        target=v["target"]
        hit=next((i for i in range(start+1,end) if target is not None and max(
            curve[i-1]["heldout"]["nll"],curve[i]["heldout"]["nll"])<=target),None)
        stop=hit or end
        prior=curve[start-1] if start else {"cpu":0.,"exposure":0}
        ans.append({"available":target is not None,"censored":hit is None,"blocks":stop-start,
                    "cpu":curve[stop-1]["cpu"]-prior["cpu"],"exposure":curve[stop-1]["exposure"]-prior["exposure"]})
    return ans


def freeze(folder,records):
    out={}
    for f in SPEC["families"]:
        group=[r["arms"] for r in records if r["family"]==f]
        out[f]=[]
        for b in range(0,LIFE,PHASE):
            a,after=(median(row["Window32"]["curve"][i]["heldout"]["nll"] for row in group) for i in (b,b+8))
            out[f].append({"b0":a,"b8":after,"target":(a+after)/2 if after<a else None})
    if TARGETS.exists():
        raise FileExistsError(TARGETS)
    dump(TARGETS,{"calibration_receipt":sha((folder/"provenance.json").read_bytes()),"thresholds":out})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=ARMS)
    parser.add_argument("run_id")
    parser.add_argument("--workers",type=int,default=7)
    args=parser.parse_args()
    if not args.run_id.isalnum():
        raise ValueError("Invalid run ID")
    p=STUDY/"runs"/args.run_id
    p.mkdir(parents=True,exist_ok=False)
    files=[STUDY/"src"/f for f in ("life_bku.py","common_bku.py","core_bku.py","utility_bku.py","evidence_bku.py")]
    files.extend(LUK/"src"/f for f in ("world_luk.py","nn_np.py","core_luk.py","cost_luk.py","policies_luk.py","oracle_luk.py"))
    target=json.loads(TARGETS.read_bytes())["thresholds"] if args.stage in ("exploration","replication") else {}
    if target:
        files.append(TARGETS)
    dump(p/"provenance.json",provenance(args.run_id,args.stage,files))
    families=("SFK_strict_null_dev","SFK_mixed_dev") if args.stage=="null" else SPEC["families"]
    tasks=[(args.stage,f,r,p,target) for f in families for r in roots(args.stage)]
    done,failed=[],[]
    t=time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(root_job,*row):row[1:3] for row in tasks}
        for out in as_completed(futures):
            try:
                got=out.result()
                done.append(got)
                print(*futures[out],"OK",flush=True)
            except Exception as e:
                failed.append([*futures[out],repr(e)])
                print(*futures[out],repr(e),flush=True)
    dump(p/"completion.json",{"jobs":len(tasks),"done":len(done),"errors":failed,"elapsed":time.perf_counter()-t})
    if failed:
        raise SystemExit(1)
    if args.stage=="calibration":
        freeze(p,done)


if __name__=="__main__":
    main()
