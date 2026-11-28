"""Matched strong baseline runs for the natural-composition ranking cohort."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import time
import torch

from core_rsl import Core
from core_sfk import scores
from rank_rsl import RANK, SETUP as RANK_SETUP
from run_rsl import EPISODES, PathSrc, TARGETS, threshold_cost
from run_sfk import atomic_write_json, byte_hash, sha256_file
from world_rsl import CONTRACT, LIFE, PHASE, READ, REPO, SFK, SPEC, STUDY, counterfactual, make

SETUP=STUDY/"RANK_COST_CONTRACT.json"
PLAN=json.loads(SETUP.read_bytes())
RUN="rslRankCost006"
SOURCE=STUDY/"runs/rslRank004"


def job(path,directory,provenance):
    torch.set_num_threads(1)
    original=json.loads(path.read_bytes())
    f,r=original["family"],original["root"]
    lower,upper=RANK["root_range"]
    if f not in RANK["families"] or not lower<=r<=upper or any(a<=r<=b for a,b in SPEC["roots"]["sealed"]):
        raise ValueError("Unregistered task")
    start=time.perf_counter()
    cores={k:Core(r,k) for k in PLAN["arms"]}
    curves={k:[] for k in cores}
    actions={k:[] for k in cores}
    for b in range(LIFE):
        tr=make(f,r,"train",b,EPISODES["train"])
        if byte_hash(tr[:2])!=original["training_hashes"][b]:
            raise RuntimeError("Experience mismatched")
        heldout=make(f,r,"heldout",b,EPISODES["heldout"])
        for name,core in cores.items():
            pre=scores(core.predict(heldout),heldout[0])
            row,_,_=core.step(tr,None,None)
            row["heldout"]=pre
            curves[name].append(row)
        if b%PHASE==PHASE-1:
            low,high,actual=counterfactual(f,r,b)
            for name,core in cores.items():
                delta=(core.predict(high)-core.predict(low))[:,READ[0]]
                actions[name].append({"block":b,"effect_mse":float((delta-actual).square().mean())})
    targets=json.loads(TARGETS.read_bytes())["thresholds"][f]
    arms={a:{"curve":curves[a],"threshold_cost":threshold_cost(curves[a],targets),"intervention":actions[a],
             "resources":c.resources} for a,c in cores.items()}
    dest=directory/path.name
    ck=dest.with_suffix(".pt")
    torch.save({"arms":{k:c.checkpoint() for k,c in cores.items()},"edges":{},"source_receipt":sha256_file(path)},ck)
    atomic_write_json(dest,{"family":f,"root":r,"stage":"rank_cost","source_sha256":sha256_file(path),
                            "arms":arms,"provenance":provenance,"wall_seconds":time.perf_counter()-start,
                            "checkpoint":{"file":ck.name,"sha256":sha256_file(ck)}})
    return f,r


def main():
    status=json.loads((SOURCE/"completion.json").read_bytes())
    if status["failed"] or status["completed"]!=status["jobs"]:
        raise RuntimeError("Source cohort not complete")
    d=STUDY/"runs"/RUN
    d.mkdir(exist_ok=False)
    files=[*PathSrc(),CONTRACT,SETUP,RANK_SETUP,TARGETS,STUDY/"src/rank_rsl.py",STUDY/"src/rank_cost_rsl.py",
         SFK/"core_sfk.py",SFK/"world_sfk.py",SFK/"run_sfk.py",
         REPO/"research/omega_v26/krc001_neon/src/infra_v26.py"]
    p={"id":RUN,"stage":"rank_cost","device":"cpu","torch":str(torch.__version__),
       "inputs":{x.relative_to(REPO).as_posix():sha256_file(x) for x in files}}
    atomic_write_json(d/"provenance.json",p)
    jobs=sorted(SOURCE.glob("*__*.json"))
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=7) as pool:
        for task in as_completed([pool.submit(job,j,d,p) for j in jobs]):
            print(*task.result(),flush=True)
    atomic_write_json(d/"completion.json",{"stage":"rank_cost","jobs":len(jobs),"completed":len(jobs),"failed":[],
                                          "wall_seconds":time.perf_counter()-start})


if __name__=="__main__":
    main()
