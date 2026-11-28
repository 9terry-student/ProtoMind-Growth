"""Replay natural higher-depth births and branch before live learning."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
import time
import torch

from core_rsl import BatchGraph, gain, predict
from edge_rsl import Edge, HORIZON
from rank_rsl import RankCore, RANK, SETUP as RANK_SETUP
from run_rsl import EPISODES, PathSrc
from run_sfk import atomic_write_json, byte_hash, sha256_file
from world_rsl import CONTRACT, LIFE, PHASE, READ, REPO, SFK, SPEC, STUDY, counterfactual, make

RUN="rslDeep005"
SETUP=STUDY/"DEEP_EDGE_CONTRACT.json"
SOURCE=STUDY/"runs/rslRank004"


@torch.no_grad()
def out_of_phase(core,item):
    route=core.route
    return {"route":route,"deep": [{
        "key":r.key,"depth":r.depth,"its_birth_anchor_gain":gain(predict(r.anchor,item),BatchGraph(core.bank,item).run(r.key)[0],item),
        "current_background_gain":gain(predict(core.base,item),BatchGraph(core.bank,item).run(r.key)[0],item)}
        for r in core.bank.values() if r.depth>=2 and r.certified<(core.clock-1)//PHASE*PHASE]}


@torch.no_grad()
def action_assay(edge,lo,hi,target):
    a=edge.routes(lo,edge.alpha,"lo")
    b=edge.routes(hi,edge.alpha,"hi")
    t=READ[0]
    base=(predict(edge.arms["Real"].anchor,hi)-predict(edge.arms["Real"].anchor,lo))[:,t]
    return {k:float((base+(predict(c.model,hi,b[k])-predict(c.model,lo,a[k]))[:,t]-target).square().mean())
            for k,c in edge.arms.items()}


def replay(path,directory,provenance):
    torch.set_num_threads(1)
    origin=json.loads(path.read_bytes())
    f,r=origin["family"],origin["root"]
    lower,upper=RANK["root_range"]
    if f not in RANK["families"] or not lower<=r<=upper or any(a<=r<=b for a,b in SPEC["roots"]["sealed"]):
        raise ValueError("Unregistered task")
    tick=time.perf_counter()
    core=RankCore(r,True)
    edges,open_check,checked_keys,edge_action={},{},set(),{}
    for b in range(LIFE):
        @lru_cache(maxsize=None)
        def item(stream):
            return make(f,r,stream,b,EPISODES["certification" if stream=="validation" else stream])
        tr=item("train")
        if byte_hash(tr[:2])!=origin["training_hashes"][b]:
            raise RuntimeError("Replay data diverged")
        _,born,overlap=core.step(tr,lambda:item("selection"),lambda:item("validation"))
        for k,edge in edges.items():
            if edge.alpha<HORIZON:
                edge.advance(tr,item("validation"),item("heldout"),overlap,core.base)
                if edge.alpha==HORIZON or b==LIFE-1:
                    edge_action[k]=action_assay(edge,*counterfactual(f,r,b))
        if born is not None and born.parent is not None:
            depth=core.bank[born.parent].depth
            bucket="depth1_parent" if depth==1 else "depth2plus_parent" if depth>1 else None
            if bucket is not None and bucket not in edges:
                edges[bucket]=Edge(r,f,core.bank,born,item("heldout"))
        if b%PHASE==0 and b>0:
            row=out_of_phase(core,item("heldout"))
            row["deep"]=[x for x in row["deep"] if x["key"] not in checked_keys]
            if row["deep"]:
                open_check[b]=row
                checked_keys.update(x["key"] for x in row["deep"])

    if core.events!=origin["arms"]["LateRank"]["events"]:
        raise RuntimeError("Natural late-rank lineage diverged")
    result={"family":f,"root":r,"stage":"deep","source_sha256":sha256_file(path),"natural_replayed_exact":True,
            "edges":{k:v.result() for k,v in edges.items()},"branch_action_mse":edge_action,
            "first_later_phase_use":open_check,"provenance":provenance,"wall_seconds":time.perf_counter()-tick}
    if edges:
        out=directory/path.with_suffix(".pt").name
        torch.save({"edges":{k:v.checkpoint() for k,v in edges.items()},
                    "final_natural_core":core.checkpoint()},out)
        result["checkpoint"]={"file":out.name,"sha256":sha256_file(out)}
    atomic_write_json(directory/path.name,result)
    return f,r


def main():
    receipt=json.loads((SOURCE/"completion.json").read_bytes())
    if receipt["failed"] or receipt["completed"]!=receipt["jobs"]:
        raise RuntimeError("Incomplete source cohort")
    d=STUDY/"runs"/RUN
    d.mkdir(exist_ok=False)
    src=[*PathSrc(),CONTRACT,SETUP,RANK_SETUP,STUDY/"src/rank_rsl.py",STUDY/"src/deep_rsl.py",
         SFK/"core_sfk.py",SFK/"world_sfk.py",SFK/"run_sfk.py",
         REPO/"research/omega_v26/krc001_neon/src/infra_v26.py"]
    p={"id":RUN,"stage":"deep","device":"cpu","torch":str(torch.__version__),
       "inputs":{x.relative_to(REPO).as_posix():sha256_file(x) for x in src}}
    atomic_write_json(d/"provenance.json",p)
    jobs=sorted(SOURCE.glob("*__*.json"))
    tick=time.perf_counter()
    with ProcessPoolExecutor(max_workers=8) as pool:
        for task in as_completed([pool.submit(replay,j,d,p) for j in jobs]):
            print(*task.result(),flush=True)
    atomic_write_json(d/"completion.json",{"stage":"deep","jobs":len(jobs),"completed":len(jobs),"failed":[],
                                          "wall_seconds":time.perf_counter()-tick})


if __name__=="__main__":
    main()
