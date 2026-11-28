"""Reconstruct the first natural parent opportunity and compare pre-selection shadow learners."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
import time
import torch

from core_rsl import Candidate, Core, StatefulChild, frozen, predict, train
from edge_rsl import Edge, HORIZON
from run_rsl import EPISODES, PathSrc
from run_sfk import atomic_write_json, sha256_file
from world_rsl import CONTRACT, LIFE, REPO, SFK, STUDY, check_dev, make, seed

SETUP=STUDY/"SELECTION_CONTRACT.json"
SOURCE=STUDY/"runs/rslRep001"
RUN="rslSelection003"


def assay(path,output,provenance):
    torch.set_num_threads(1)
    original=json.loads(path.read_bytes())
    f,r=original["family"],original["root"]
    check_dev(f,r,"replication")
    event=next((e for e in original["arms"]["RSL"]["events"] if e["event"]=="proposal" and
                any(k["parent"] is not None for k in e["trials"])),None)
    result={"family":f,"root":r,"source_receipt_sha256":sha256_file(path),"stage":"selection","eligible":bool(event),
            "provenance":provenance}
    path=output/path.name
    if not event:
        atomic_write_json(path,result)
        return f,r
    start=time.process_time()
    b=event["block"]
    core=Core(r,"RSL")
    for i in range(b+1):
        tr=make(f,r,"train",i,EPISODES["train"])
        core.step(tr,lambda:make(f,r,"selection",i,EPISODES["selection"]),
                     lambda:make(f,r,"validation",i,EPISODES["certification"]))
    if core.events[-1]!=event:
        raise RuntimeError("First parent opportunity was not reconstructed exactly")
    parent=next(t["parent"] for t in event["trials"] if t["parent"] is not None)
    c=StatefulChild("state",seed("rsl-candidate",r,b))
    candidate=Candidate(c,torch.optim.Adam(c.parameters(),lr=0.009),frozen(core.base),parent,b)
    heldout=make(f,r,"heldout",b,EPISODES["heldout"])
    edge=Edge(r,f,core.bank,candidate,heldout)
    edge.arms.pop("Ancestor",None)
    train_bus=edge.routes(tr,0,"selection_training")
    for arm,child in edge.arms.items():
        train(child.model,child.optimizer,tr,predict(candidate.anchor,tr),train_bus[arm],4)
    for i in range(b+1,min(LIFE,b+HORIZON+1)):
        tr=make(f,r,"train",i,EPISODES["train"])
        val=make(f,r,"validation",i,EPISODES["certification"])
        test=make(f,r,"heldout",i,EPISODES["heldout"])
        train(core.base,core.base_opt,tr,0.,None,3)
        edge.advance(tr,val,test,None,core.base)
    ck=path.with_suffix(".pt")
    torch.save({"edge":edge.checkpoint(),"parent_revisions":[rev.receipt() for rev in core.bank.values()]},ck)
    result.update({"edge":edge.result(),"natural_ranking":event,"clock":b,"wall_process_cpu":time.process_time()-start,
                   "checkpoint":{"file":ck.name,"sha256":sha256_file(ck)}})
    atomic_write_json(path,result)
    return f,r


def main():
    completion=json.loads((SOURCE/"completion.json").read_bytes())
    if completion["failed"] or completion["jobs"]!=completion["completed"]:
        raise RuntimeError("Source reproduction was incomplete")
    d=STUDY/"runs"/RUN
    d.mkdir(exist_ok=False)
    inputs=[*PathSrc(),CONTRACT,SETUP,STUDY/"src/selection_rsl.py",SFK/"core_sfk.py",SFK/"world_sfk.py",
              SFK/"run_sfk.py",REPO/"research/omega_v26/krc001_neon/src/infra_v26.py"]
    p={"id":RUN,"stage":"selection","device":"cpu","torch":str(torch.__version__),
       "inputs":{x.relative_to(REPO).as_posix():sha256_file(x) for x in inputs}}
    atomic_write_json(d/"provenance.json",p)
    sources=sorted(SOURCE.glob("*__*.json"))
    started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=6) as pool:
        for f in as_completed([pool.submit(assay,s,d,p) for s in sources]):
            print(*f.result(),flush=True)
    atomic_write_json(d/"completion.json",{"stage":"selection","jobs":len(sources),"completed":len(sources),"failed":[],
                                          "wall_seconds":time.perf_counter()-started})


if __name__=="__main__":
    main()
