"""Same-cost ranking-time ablation on separate CPU DEV roots."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
import time
import torch

from core_rsl import BatchGraph, Candidate, Core, StatefulChild, frozen, gain, opt_hash, predict, train, weights_hash
from edge_rsl import Edge, HORIZON
from run_rsl import EPISODES, PathSrc, summarize_revisions
from run_sfk import atomic_write_json, byte_hash, sha256_file
from core_sfk import scores
from world_rsl import CONTRACT, LIFE, REPO, SFK, SPEC, STUDY, make, seed

SETUP=STUDY/"RANK_CONTRACT.json"
RANK=json.loads(SETUP.read_bytes())
RUN="rslRank004"


class RankCore(Core):
    def __init__(self,root,late):
        super().__init__(root,"RSL")
        self.late=late
        self.previous=None

    def step(self,tr,selection_batch,validation_batch):
        result=super().step(tr,selection_batch,validation_batch)
        self.previous=tr
        return result

    def proposal(self,i,tr,selection):
        if not self.bank:
            return super().proposal(i,tr,selection)
        if self.previous is None:
            raise RuntimeError("Parent trial cannot precede a training observation")
        graph=BatchGraph(self.bank,tr,self.resources)
        prior=BatchGraph(self.bank,self.previous,self.resources)
        val=BatchGraph(self.bank,selection,self.resources)
        anchor=frozen(self.base)
        tr_bg,prior_bg,val_bg=(predict(anchor,it) for it in (tr,self.previous,selection))
        parents=list(reversed(list(self.bank)[-3:]))
        candidates,trials=[],[]
        for kind,parent in [("state",None),("trace",None)]+[("state",k) for k in parents]:
            model=StatefulChild(kind,seed("rsl-candidate",self.root,i))
            optimizer=torch.optim.Adam(model.parameters(),lr=0.009)
            tr_bus,val_bus=graph.bus(parent),val.bus(parent)
            train(model,optimizer,tr,tr_bg,tr_bus,4)
            early=gain(val_bg,predict(model,selection,val_bus),selection)
            train(model,optimizer,self.previous,prior_bg,prior.bus(parent),4)
            train(model,optimizer,tr,tr_bg,tr_bus,4)
            late=gain(val_bg,predict(model,selection,val_bus),selection)
            depth=0 if parent is None else self.bank[parent].depth+1
            self.resources["trial_updates"]+=12
            trials.append({"kind":kind,"parent":parent,"depth":depth,"gain":late,"early":early,
                           "score":(late if self.late else early)-0.001*depth})
            candidates.append(Candidate(model,optimizer,anchor,parent,i))
        winner=max(range(len(trials)),key=lambda k:trials[k]["score"])
        accepted=trials[winner]["gain"]>=0.004
        event={"event":"proposal","block":i,"trials":trials,"winner":winner,"accepted":accepted}
        c=candidates[winner]
        if accepted:
            event.update({"birth_weights":weights_hash(c.model),"birth_adam":opt_hash(c.optimizer)})
        self.events.append(event)
        return c if accepted else None


def job(family,root,directory,provenance):
    torch.set_num_threads(1)
    lo,hi=RANK["root_range"]
    if not lo<=root<=hi or family not in RANK["families"] or any(a<=root<=b for a,b in SPEC["roots"]["sealed"]):
        raise ValueError("Unregistered ranking task")
    tick=time.perf_counter()
    cores={k:RankCore(root,k=="LateRank") for k in RANK["arms"]}
    curves={k:[] for k in cores}
    edges={}
    train_hash=[]
    for b in range(LIFE):
        @lru_cache(maxsize=None)
        def batch(stream):
            return make(family,root,stream,b,EPISODES["certification" if stream=="validation" else stream])
        tr,heldout=batch("train"),batch("heldout")
        train_hash.append(byte_hash(tr[:2]))
        for arm,c in cores.items():
            pre=scores(c.predict(heldout),heldout[0])
            row,born,overlap=c.step(tr,lambda:batch("selection"),lambda:batch("validation"))
            row["heldout"]=pre
            curves[arm].append(row)
            if arm in edges and edges[arm].alpha<HORIZON:
                edges[arm].advance(tr,batch("validation"),heldout,overlap,c.base)
            if born is not None and born.parent is not None and arm not in edges:
                edges[arm]=Edge(root,family,c.bank,born,heldout)
    arms={k:{"curve":curves[k],"events":c.events,"revisions":summarize_revisions(c,family,root),"resources":c.resources}
          for k,c in cores.items()}
    file=directory/f"{family}__{root}.pt"
    torch.save({"arms":{k:c.checkpoint() for k,c in cores.items()},
                "edges":{k:e.checkpoint() for k,e in edges.items()}},file)
    atomic_write_json(file.with_suffix(".json"),{"root":root,"family":family,"stage":"ranking","arms":arms,
                "edges":{k:e.result() for k,e in edges.items()},"training_hashes":train_hash,"provenance":provenance,
                "checkpoint":{"file":file.name,"sha256":sha256_file(file)},"wall_seconds":time.perf_counter()-tick})
    return family,root


def main():
    d=STUDY/"runs"/RUN
    d.mkdir(exist_ok=False)
    src=[*PathSrc(),CONTRACT,SETUP,STUDY/"src/rank_rsl.py",SFK/"core_sfk.py",SFK/"world_sfk.py",
         SFK/"run_sfk.py",REPO/"research/omega_v26/krc001_neon/src/infra_v26.py"]
    p={"id":RUN,"stage":"ranking","device":"cpu","torch":str(torch.__version__),
       "inputs":{x.relative_to(REPO).as_posix():sha256_file(x) for x in src}}
    atomic_write_json(d/"provenance.json",p)
    lo,hi=RANK["root_range"]
    tasks=[(f,r) for f in RANK["families"] for r in range(lo,hi+1)]
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=8) as pool:
        for task in as_completed([pool.submit(job,f,r,d,p) for f,r in tasks]):
            print(*task.result(),flush=True)
    atomic_write_json(d/"completion.json",{"stage":"ranking","jobs":len(tasks),"completed":len(tasks),"failed":[],
                                          "wall_seconds":time.perf_counter()-start})


if __name__=="__main__":
    main()
