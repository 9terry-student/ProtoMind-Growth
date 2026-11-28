"""Matched diagnostic of candidate update density, replay and anchor drift."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import time
import torch

from core_rsl import Core, duplicate, gain, opt_hash, predict, train, weights_hash
from run_rsl import EPISODES, PathSrc
from run_sfk import atomic_write_json, sha256_file
from world_rsl import CONTRACT, LIFE, PHASE, REPO, SFK, SPEC, STEPS, STUDY, make

PATH = STUDY/"BOTTLENECK_CONTRACT.json"
DESIGN = json.loads(PATH.read_bytes())
RUN = "rslBottleneck002"


def trial(family,root,directory,provenance):
    torch.set_num_threads(1)
    lo,hi = DESIGN["root_range"]
    if family not in DESIGN["worlds"] or not lo<=root<=hi or any(a<=root<=b for a,b in SPEC["roots"]["sealed"]):
        raise ValueError("Unregistered bottleneck task")
    start=time.process_time()
    core=Core(root,"RSL")
    recent=[]
    birth=None
    for block in range(LIFE):
        tr=make(family,root,"train",block,EPISODES["train"])
        row,birth,_=core.step(tr,lambda:make(family,root,"selection",block,EPISODES["selection"]),
                             lambda:make(family,root,"validation",block,EPISODES["certification"]))
        recent=(recent+[tr])[-6:]
        if birth is not None:
            break
    row={"family":family,"root":root,"stage":"bottleneck","birth":None if birth is None else birth.birth,
         "lead_events":core.events,"startup_resources":core.resources,"provenance":provenance}
    dest=directory/f"{family}__{root}.json"
    if birth is None:
        row["process_cpu"]=time.process_time()-start
        atomic_write_json(dest,row)
        return family,root
    if birth.parent is not None:
        raise AssertionError("First candidate cannot have a certified parent")
    arms={mode:duplicate(birth) for mode in DESIGN["arms"]}
    receipts={a: (weights_hash(c.model),opt_hash(c.optimizer)) for a,c in arms.items()}
    assert len(set(receipts.values()))==1
    anchor=birth.anchor
    results={k:{"rows":[],"streak_anchor":0,"streak_native":0,"first":None,"first_native":None,
                "updates":0,"training_cpu":0.} for k in arms}
    seen_train=0
    seen_validation=0
    for age in range(1,min(12,LIFE-1-birth.birth)+1):
        block=birth.birth+age
        tr=make(family,root,"train",block,EPISODES["train"])
        val=make(family,root,"validation",block,EPISODES["certification"])
        seen_train+=tr[1].shape[0]*STEPS
        seen_validation+=val[1].shape[0]*STEPS
        train(core.base,core.base_opt,tr,0.,None,3)
        for kind,c in arms.items():
            tick=time.process_time()
            moving=kind.startswith("Moving")
            bg=core.base if moving else anchor
            updates=3 if kind[-1]=="3" or kind=="Recent9" else 9
            train(c.model,c.optimizer,tr,predict(bg,tr),None,updates)
            if kind=="Recent9":
                for sample in recent[-2:]:
                    train(c.model,c.optimizer,sample,predict(bg,sample),None,3)
                updates+=3*len(recent[-2:])
            r=results[kind]
            r["training_cpu"]+=time.process_time()-tick
            r["updates"]+=updates
            value=predict(c.model,val)
            fixed_value=gain(predict(anchor,val),value,val)
            current_value=gain(predict(core.base,val),value,val)
            native_value=current_value if moving else fixed_value
            r["streak_anchor"]=r["streak_anchor"]+1 if fixed_value>=0.012 else 0
            r["streak_native"]=r["streak_native"]+1 if native_value>=0.012 else 0
            if r["streak_anchor"]>=3 and current_value>0 and r["first"] is None:
                r["first"]=age
            if r["streak_native"]>=3 and current_value>0 and r["first_native"] is None:
                r["first_native"]=age
            r["rows"].append({"age":age,"block":block,"anchor":fixed_value,"current":current_value})
        recent=(recent+[tr])[-6:]
    after=min(birth.birth+12,LIFE-1)
    independent=make(family,root,"independent",after,48)
    for kind,c in arms.items():
        value=predict(c.model,independent)
        results[kind]["final_anchor_gain"]=gain(predict(anchor,independent),value,independent)
        results[kind]["final_current_gain"]=gain(predict(core.base,independent),value,independent)
    file=directory/f"{family}__{root}.pt"
    torch.save({"birth":birth.model.state_dict(),"anchor":anchor.state_dict(),
                "birth_adam":birth.optimizer.state_dict(),"ending_backbone":core.base.state_dict(),
                "ending_backbone_adam":core.base_opt.state_dict(),
                "clone_endings":{a:{"weights":c.model.state_dict(),"adam":c.optimizer.state_dict()} for a,c in arms.items()}},file)
    row.update({"clone_hashes":receipts,"arms":results,"train":seen_train,"validation":seen_validation,
                "crossed_context":birth.birth//PHASE!=after//PHASE,"process_cpu":time.process_time()-start,
                "checkpoint":{"file":file.name,"sha256":sha256_file(file)}})
    atomic_write_json(dest,row)
    return family,root


def main():
    d=STUDY/"runs"/RUN
    d.mkdir(exist_ok=False)
    inputs=[*PathSrc(),CONTRACT,PATH,STUDY/"src/bottleneck_rsl.py",SFK/"core_sfk.py",SFK/"world_sfk.py",SFK/"run_sfk.py",
            REPO/"research/omega_v26/krc001_neon/src/infra_v26.py"]
    p={"id":RUN,"stage":"bottleneck","device":"cpu","torch":str(torch.__version__),
       "inputs":{x.relative_to(REPO).as_posix():sha256_file(x) for x in inputs}}
    atomic_write_json(d/"provenance.json",p)
    lo,hi=DESIGN["root_range"]
    jobs=[(f,r) for f in DESIGN["worlds"] for r in range(lo,hi+1)]
    started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=5) as pool:
        for f in as_completed([pool.submit(trial,a,b,d,p) for a,b in jobs]):
            print(*f.result(),flush=True)
    atomic_write_json(d/"completion.json",{"stage":"bottleneck","jobs":len(jobs),"completed":len(jobs),"failed":[],
                                          "wall_seconds":time.perf_counter()-started})


if __name__=="__main__":
    main()
