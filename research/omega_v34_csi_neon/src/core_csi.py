"""Anonymous change detection, compact-space proposals and immutable structural lineage."""
from dataclasses import dataclass
from collections import Counter
import time

from common_csi import array_hash
import numpy as np
from world_csi import KINDS, ORDINARY, design, dims


def mse(pred,y):
    return float(np.square(pred-y).mean())


def reg(x,y,penalty):
    p=np.eye(x.shape[1])*penalty if np.isscalar(penalty) else penalty
    return np.linalg.solve(x.T@x+p,x.T@y)


def flat(x,y,q,kind="linear"):
    if not len(y):
        return np.zeros(len(q))
    return design(q,kind)@reg(design(x,kind),y,.25)


def choose_kind(x,y):
    if len(y)<32:
        return "linear"
    cut=len(y)-12
    return min(KINDS,key=lambda kind:mse(flat(x[:cut],y[:cut],x[cut:],kind),y[cut:])+.00004*dims(kind))


@dataclass(frozen=True)
class Frame:
    kind: str
    basis: np.ndarray
    created: int
    parent: str | None

    @property
    def rank(self):
        return self.basis.shape[1]

    @property
    def key(self):
        return f"{self.created}-{self.kind}-{array_hash([self.basis])[:20]}"

    def predict(self,x,y,q):
        if not len(y):
            return np.zeros(len(q))
        train=design(x,self.kind)
        test=design(q,self.kind)
        p=self.basis@self.basis.T
        precision=6*(np.eye(p.shape[0])-p)+.15*p
        return test@reg(train,y,precision)


class Core:
    def __init__(self,arm,change_floor=.003):
        self.arm=arm
        self.change_floor=change_floor
        self.x=np.empty((0,11))
        self.y=np.empty(0)
        self.segments=[]
        self.live=None
        self.archive=[]
        self.pending=None
        self.events=[]
        self.scope=[]  # operation never claims unobserved actions
        self.seen=0
        self.cut=0
        self.last_attempt=0
        self.streak=0
        self.forecast_kind="linear"
        self.cpu=Counter()
        self.boundaries=[]
        self.peak_bytes=0
        self.segment_count=0
        self.current_support=set()

    def local(self):
        if self.arm in ("Pooled","NoSeg"):
            return self.x[-96:],self.y[-96:]
        return self.x[max(self.cut,len(self.y)-88):],self.y[max(self.cut,len(self.y)-88):]

    def direct(self,query):
        x,y=self.local()
        return flat(x,y,query,self.forecast_kind)

    def covariance(self,query):
        x,y=self.local()
        k=self.forecast_kind
        rec=[s["fits"][k] for s in self.segments]
        if len(rec)<3 or not len(y):
            return self.direct(query)
        z=np.stack(rec)
        mu=z.mean(0); c=(z-mu).T@(z-mu)/(len(z)-1)
        precision=.010*np.linalg.inv(c+.012*np.eye(len(mu)))
        df=design(x,k)
        w=np.linalg.solve(df.T@df+precision,df.T@y+precision@mu)
        return design(query,k)@w

    def predict(self,query):
        if self.arm=="CovReplay":
            return self.covariance(query)
        x,y=self.local()
        if self.live is None:
            return self.direct(query)
        return self.live.predict(x,y,query)

    def end_segment(self,point):
        if point-self.cut<32:
            return
        x,y=self.x[self.cut:point].copy(),self.y[self.cut:point].copy()
        fits={}
        representations={}
        for k in KINDS:
            z=design(x,k)
            fits[k]=reg(z,y,.25)
            if self.live is not None and self.live.kind==k:
                p=self.live.basis@self.live.basis.T
                representations[k]=reg(z,y,2*(np.eye(len(p))-p)+.20*p)
            else:
                representations[k]=fits[k]
        self.segments.append({"x":x,"y":y,"fits":fits,"assisted":representations,
               "lineage":self.live.key if self.live is not None else None})
        self.segment_count+=1
        self.segments=self.segments[-14:]
        self.boundaries.append(point)
        self.events.append({"event":"boundary","seen":self.seen,"inferred":point})
        self.cut=point
        self.streak=0

    def detect(self,query,target,oracle=None):
        if self.arm=="OracleBoundary":
            if oracle:
                self.end_segment(oracle)
            return
        if self.arm=="Pooled":
            return
        if self.arm=="NoSeg":
            if self.seen-self.cut>=88:
                self.end_segment(self.seen)
            return
        n=self.seen-self.cut
        if n<64:
            return
        k=self.forecast_kind
        x,y=self.local()
        older=flat(x[:-32],y[:-32],query,k)
        recent=flat(x[-32:],y[-32:],query,k)
        e0,e1=mse(older,target),mse(recent,target)
        self.streak=self.streak+1 if e0-e1>max(self.change_floor,.24*e0) else 0
        if self.streak>=2:
            self.end_segment(self.seen-28)

    def try_structure(self):
        if self.arm in ("Direct","Pooled","CovReplay") or self.pending is not None or (self.arm=="First" and self.live):
            return
        if len(self.segments)<5 or self.segment_count-self.last_attempt<3:
            return
        self.last_attempt=self.segment_count
        started=time.process_time()
        refs,hold=self.segments[:-2],self.segments[-2:]
        proposals=[]
        for k in KINDS:
            prior="assisted" if self.arm=="Recursive" else "fits"
            m=np.stack([p[prior][k] for p in refs])
            basis=np.linalg.svd(m,full_matrices=False)[2].T
            has_parent=self.arm=="Recursive" and self.live is not None and self.live.kind==k and any(
                          s["lineage"]==self.live.key for s in refs)
            for r in (1,2,4,8):
                if r>basis.shape[1]:
                    continue
                frozen=basis[:,:r].copy()
                frozen.flags.writeable=False
                frame=Frame(k,frozen,self.seen,self.live.key if has_parent else None)
                ds=[]
                for s in hold:
                    x,y=s["x"],s["y"]
                    ds.append(mse(flat(x[:8],y[:8],x[-16:],k),y[-16:])-
                              mse(frame.predict(x[:8],y[:8],x[-16:]),y[-16:]))
                score=float(np.mean(ds))-.0002*r-.00002*dims(k)
                proposals.append((score,frame,ds))
        val,frame,deltas=max(proposals,key=lambda v:v[0])
        self.events.append({"event":"proposal","seen":self.seen,"candidates":len(proposals),
                            "winner":frame.key,"kind":frame.kind,"rank":frame.rank,
                            "cross_fit":val,"hold_deltas":deltas,"parent":frame.parent,"admitted":val>.0008})
        if val>.0008:
            self.pending=(frame,[])
        self.cpu["structure"]+=time.process_time()-started

    def observe(self,x,y,oracle=None):
        tick=time.process_time()
        train,target=self.local()
        prior=self.predict(x)
        if self.pending is not None:
            frame,delta=self.pending
            after=frame.predict(train,target,x)
            delta.append(mse(prior,y)-mse(after,y))
            if len(delta)==4:
                value=float(np.mean(delta))
                passed=value>.0010 and sum(v>0 for v in delta)>=2
                self.events.append({"event":"commit" if passed else "reject","seen":self.seen+len(y),
                                    "key":frame.key,"rank":frame.rank,"kind":frame.kind,"parent":frame.parent,
                                    "packet_gains":delta[:],"scope":sorted(self.current_support)})
                if passed:
                    self.live=frame
                    self.archive.append(frame)
                    self.scope.append(tuple(sorted(self.current_support)))
                self.pending=None
        self.cpu["fit_predict"]+=time.process_time()-tick

        tick=time.process_time()
        self.detect(x,y,oracle)
        self.x=np.vstack((self.x,x))
        self.y=np.r_[self.y,y]
        self.seen+=len(y)
        self.current_support.update(float(a) for a in x[:,4])
        a,b=self.local()
        self.forecast_kind=choose_kind(a,b)
        self.cpu["segmentation_and_history"]+=time.process_time()-tick
        self.try_structure()
        bank=sum(a.basis.nbytes for a in self.archive)
        memory=self.x.nbytes+self.y.nbytes+sum(s["x"].nbytes+s["y"].nbytes+
                       sum(v.nbytes for v in s["fits"].values())+sum(v.nbytes for v in s["assisted"].values()) for s in self.segments)
        self.peak_bytes=max(self.peak_bytes,memory+bank)
        return mse(prior,y)

    def signature(self):
        frames=[fr.basis for fr in self.archive]
        return array_hash([self.x,self.y,*frames])
