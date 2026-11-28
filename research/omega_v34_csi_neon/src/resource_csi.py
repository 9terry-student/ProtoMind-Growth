"""Same-stream direct CPU reinvestment with strictly past validation."""
from concurrent.futures import ProcessPoolExecutor
import json
import time

from common_csi import SPEC, STUDY, array_hash, dump, roots, run_path, sha
import numpy as np

from core_csi import Core, mse, reg
from world_csi import KINDS, World, design

SETUP=STUDY/"RESOURCE_CONTRACT.json"
CHOICES=(("linear",24,.25),("nonlinear",24,1.5),("dynamic",24,1.5),
         ("linear",44,.25),("nonlinear",44,.8),("dynamic",44,.8),
         ("linear",80,.75),("nonlinear",80,.75),("dynamic",80,.75),
         ("linear",160,.5),("nonlinear",160,1.),("dynamic",160,1.),
         ("nonlinear",88,2.5),("dynamic",88,2.5))


class Reinvestment(Core):
    def __init__(self):
        super().__init__("Direct")
        self.pick=None
        self.evaluated=0

    def train_at(self,z,query,hold=False):
        k,w,p=z
        x,y=self.x[-w:],self.y[-w:]
        if hold:
            x,y=x[:-12],y[:-12]
        if not len(y):
            return np.zeros(len(query))
        beta=reg(design(x,k),y,p)
        return design(query,k)@beta

    def direct(self,q):
        if self.pick is None:
            return super().direct(q)
        return self.train_at(self.pick,q)

    def invest(self,budget):
        if len(self.y)<36 or sum(self.cpu.values())>=budget:
            return
        ranking=[]
        q,t=self.x[-12:],self.y[-12:]
        for candidate in CHOICES:
            start=time.process_time()
            pred=self.train_at(candidate,q,True)
            ranking.append((mse(pred,t),candidate))
            self.cpu["extra_search"]+=time.process_time()-start
            self.evaluated+=1
            if sum(self.cpu.values())>=budget:
                break
        self.pick=min(ranking)[1]


def job(path):
    record=json.loads(path.read_bytes())
    f,r=record["family"],record["root"]
    if r not in roots("replication"):
        raise ValueError("Replay root outside scope")
    ck=path.with_suffix(".npz")
    assert sha(ck.read_bytes())==record["checkpoint"]["sha256"]
    with np.load(ck,allow_pickle=False) as z:
        x,y=z["stream_x"],z["stream_y"]
    assert array_hash([x,y])==record["train_sha"]
    world=World(f,r)
    baseline=Reinvestment()
    original=record["arms"]["Recursive"]["curve"]
    hold,online=[],[]
    for j,i in enumerate(range(0,len(y),8)):
        oracle_index=None
        if i%32==0:
            k=world.schedule[sum(i>=b for b in world.edges[1:])][1]
            q,h=world.panel(1600+i,k,64,True)
            u,v=world.panel(2600+i,k,64)
            hold.append({"seen":i,"mse":mse(baseline.predict(q),h),"ordinary":mse(baseline.predict(u),v)})
        online.append(baseline.observe(x[i:i+8],y[i:i+8],oracle_index))
        baseline.invest(.95*original[j]["cpu"])
    return {"family":f,"root":r,"cpu_categories":dict(baseline.cpu),"cpu_target":original[-1]["cpu"],
            "memory":baseline.peak_bytes,"observations":baseline.seen,"train_sha":record["train_sha"],
            "held":hold,"online":online,"extra_candidates":baseline.evaluated,"source_sha":sha(path.read_bytes())}


if __name__=="__main__":
    src=STUDY/"runs/csiRep001"
    assert not json.loads((src/"completion.json").read_bytes())["failed"]
    out=run_path("csiResource005","same life CPU reinvestment",[
          "common_csi.py","core_csi.py","world_csi.py","resource_csi.py"],[SETUP])
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows=list(pool.map(job,sorted(src.glob("*__*.json")),chunksize=1))
    dump(out/"raw.json",rows)
    print(len(rows))
