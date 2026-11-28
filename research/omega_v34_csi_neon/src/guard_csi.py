"""Distinguish reusable orientation from generic shrinkage in independent DEV."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import time

from common_csi import SPEC, STUDY, array_hash, dump, run_path, seed, sha
import numpy as np

from core_csi import Core, Frame, flat, mse
from life_csi import FAMILIES, boundary_metrics
from world_csi import World, design

SETUP=STUDY/"GUARD_CONTRACT.json"
ROOTS=range(108501,108509)


def matched_iso(frame,x,y,q,report=False):
    if not len(y):
        return (np.zeros(len(q)),0.,0.) if report else np.zeros(len(q))
    z=design(x,frame.kind)
    gram=z.T@z
    p=frame.basis@frame.basis.T
    P=6*(np.eye(len(p))-p)+.15*p
    df=float(np.trace(np.linalg.solve(gram+P,gram)))
    v=np.maximum(0,np.linalg.eigvalsh(gram))
    low,high=1e-8,1e5
    for _ in range(32):
        middle=np.sqrt(low*high)
        guess=float(np.sum(v/(v+middle)))
        if guess>df:
            low=middle
        else:
            high=middle
    ridge=np.sqrt(low*high)
    w=np.linalg.solve(gram+ridge*np.eye(len(p)),z.T@y)
    h=design(q,frame.kind)@w
    return (h,df,float(np.sum(v/(v+ridge)))) if report else h


class Iso(Core):
    def predict(self,query):
        x,y=self.local()
        return self.direct(query) if self.live is None else matched_iso(self.live,x,y,query)


class Guard(Core):
    def __init__(self):
        super().__init__("Recursive")
        self._shadow_busy=False

    def try_structure(self):
        if self._shadow_busy:
            return
        before=self.pending
        super().try_structure()
        if before is not None or self.pending is None:
            return
        tick=time.process_time()
        new,_=self.pending
        ds=[]
        for s in self.segments[-2:]:
            x,y=s["x"],s["y"]
            ds.append(mse(matched_iso(new,x[:8],y[:8],x[-16:]),y[-16:])-
                      mse(new.predict(x[:8],y[:8],x[-16:]),y[-16:]))
        passed=np.mean(ds)>0
        self.events.append({"event":"orientation_gate","seen":self.seen,"key":new.key,
                            "held_prior_segment_deltas":ds,"passed":bool(passed)})
        if not passed:
            self.pending=None
        self.cpu["oriented_gate"]+=time.process_time()-tick

    def observe(self,x,y,oracle=None):
        current=self.pending
        if current is None:
            return super().observe(x,y,oracle)
        tick=time.process_time()
        frame,ds=current
        u,v=self.local()
        benefit=mse(matched_iso(frame,u,v,x),y)-mse(frame.predict(u,v,x),y)
        ds.append(benefit)
        self.cpu["oriented_gate"]+=time.process_time()-tick
        self.pending=None
        self._shadow_busy=True
        score=super().observe(x,y,oracle)
        self._shadow_busy=False
        if len(ds)<6:
            self.pending=(frame,ds)
        else:
            chosen=np.mean(ds)>.002 and sum(v>0 for v in ds)>=4
            self.events.append({"event":"commit" if chosen else "reject","seen":self.seen,"key":frame.key,
                               "kind":frame.kind,"rank":frame.rank,"parent":frame.parent,"packet_gains":ds})
            if chosen:
                self.archive.append(frame)
                self.live=frame
                self.scope.append(tuple(sorted(self.current_support)))
        return score


def independent_assay(world,frame):
    if frame is None:
        return None
    g=np.random.default_rng(seed("guard-random-frame",world.root,world.family))
    qb=np.linalg.qr(g.normal(size=(len(frame.basis),frame.rank)))[0]
    rnd=Frame(frame.kind,qb,0,None)
    cases=[]
    for p in range(13,18):
        tr,y=world.panel(881+p,p,16)
        q,t=world.panel(919+p,p,128,True)
        d={}
        for n in (4,8,16):
            a,df,equal=matched_iso(frame,tr[:n],y[:n],q,True)
            r=frame.predict(tr[:n],y[:n],q)
            b=flat(tr[:n],y[:n],q,frame.kind)
            loaded=Frame(frame.kind,frame.basis.copy(),frame.created,frame.parent)
            assert np.array_equal(r,loaded.predict(tr[:n],y[:n],q))
            assert abs(df-equal)<1e-5,(df,equal)
            d[n]={"learned":mse(r,t),"iso":mse(a,t),"raw":mse(b,t),
                  "random":mse(rnd.predict(tr[:n],y[:n],q),t),
                  "restored":mse(b if n<=4 else r,t),"effective_df":df}
        cases.append(d)
    return cases


def experiment(f,root,out):
    if root not in ROOTS or any(a<=root<=b for a,b in SPEC["roots"]["sealed"]):
        raise ValueError("Invalid root for independent guard")
    world=World(f,root)
    xx,yy=zip(*world.packet())
    x,y=np.stack(xx),np.asarray(yy)
    cores={"Recursive":Core("Recursive"),"Guard":Guard(),"Iso":Iso("Iso")}
    curves={k:[] for k in cores}
    leave={k:[] for k in cores}
    for i in range(0,len(y),8):
        if i%32==0:
            k=world.schedule[sum(i>=b for b in world.edges[1:])][1]
            q,tr=world.panel(i+1418,k,80,True)
            for name,c in cores.items():
                leave[name].append(mse(c.predict(q),tr))
        for name,c in cores.items():
            curve=c.observe(x[i:i+8],y[i:i+8])
            curves[name].append([c.seen,curve])
    result={"family":f,"root":root,"train_sha":array_hash([x,y]),"observations":len(y),"arms":{}}
    matrices={"stream_x":x,"stream_y":y}
    for name,c in cores.items():
        frames=[]
        for i,frame in enumerate(c.archive):
            wx,wy=world.panel(8791+i,13,8)
            q,_=world.panel(8901+i,13,20,True)
            fx=frame.predict(wx,wy,q)
            prefix=f"{name}/frame{i}"
            for key,payload in (("basis",frame.basis),("fit_x",wx),("fit_y",wy),("query",q),("prediction",fx)):
                matrices[f"{prefix}/{key}"]=payload
            frames.append({"key":frame.key,"kind":frame.kind,"seen":frame.created,"parent":frame.parent,
                           "prediction_sha":array_hash([fx]),"scope":c.scope[i]})
        result["arms"][name]={"commits":len(c.archive),"events":c.events,"curve":curves[name],
                              "held":leave[name],"cpu":dict(c.cpu),"bytes":c.peak_bytes,"witnesses":frames,
                              "assay":independent_assay(world,c.archive[0] if c.archive else None)}
    dest=out/f"{f}__{root}.npz"
    np.savez_compressed(dest,**matrices)
    result["checkpoint"]={"file":dest.name,"sha256":sha(dest.read_bytes())}
    dump(dest.with_suffix(".json"),result)
    return f,root


def birth_replay():
    out=[]
    base=STUDY/"runs/csiRep001"
    for path in sorted(base.glob("*__*.json")):
        r=json.loads(path.read_bytes())
        lineage=r["arms"]["Recursive"]["witnesses"]
        frame=None
        if lineage:
            ck=path.with_suffix(".npz")
            assert sha(ck.read_bytes())==r["checkpoint"]["sha256"]
            v=lineage[0]
            with np.load(ck,allow_pickle=False) as z:
                frame=Frame(v["kind"],z["Recursive/frame0/basis"],v["seen"],v["parent"])
                assert frame.key==v["key"]
        world=World(r["family"],r["root"])
        out.append({"family":r["family"],"root":r["root"],"first":None if frame is None else frame.key,
                    "results":independent_assay(world,frame)})
    return out


if __name__=="__main__":
    out=run_path("csiGuard003","independent orientation and historic born-frame replay",
         ["common_csi.py","world_csi.py","core_csi.py","life_csi.py","guard_csi.py"],[SETUP])
    todo=[(f,r,out) for f,r in product(FAMILIES,ROOTS)]
    with ProcessPoolExecutor(max_workers=8) as ex:
        for item in ex.map(experiment,*zip(*todo),chunksize=1):
            print(*item,flush=True)
    dump(out/"birth_replay.json",birth_replay())
    dump(out/"completion.json",{"jobs":len(todo),"failed":0})
