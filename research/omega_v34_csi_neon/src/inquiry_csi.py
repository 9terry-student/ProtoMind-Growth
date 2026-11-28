"""Endogenous explanations and actual-stop action comparisons over a fixed target."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import time

from common_csi import BKU, STUDY, dump, roots, run_path, seed
import numpy as np

from evidence_bku import Bet, risk
from core_csi import reg

A=5
Q=np.full(A,1/A)
MODES=("Switch","Persistent","BothWrong","NoDifference")
POLICIES=("Inquiry","Random","Fixed","Disagreement","NoQuestion")
CAP=768


class Sensor:
    def __init__(self,root,stream):
        self.rng=np.random.default_rng(seed("csi-probe-world",root,stream))
        g=np.random.default_rng(seed("csi-probe-mechanism",root))
        self.pivot=int(g.integers(A))
        self.shift=g.uniform(.78,.95)
        self.calls=0

    def context(self):
        return self.rng.uniform(-1,1,2)

    def mean(self,x,a,mode):
        if mode=="BothWrong":
            return .92*np.where(x[...,1]>=0,1.,-1.)
        phase=1 if mode=="Switch" else -1
        return .065*x[...,0]-.05*x[...,1]+phase*self.shift*(a==self.pivot)

    def observe(self,x,a,mode,h0=None,h1=None):
        self.calls+=1
        mu=(h0+h1)/2 if mode=="NoDifference" else self.mean(x,a,mode)
        return float(np.clip(mu+self.rng.uniform(-.035,.035),-1,1))


def fit(x,a,y):
    z=np.column_stack((np.ones(len(y)),x))
    return np.stack([reg(z[a==k],y[a==k],.12) for k in range(A)])


def pred(model,x):
    z=np.concatenate((np.ones((*x.shape[:-1],1)),x),axis=-1)
    return np.clip(z@model.T,-1,1)


def source(root):
    sensor=Sensor(root,"source")
    g=np.random.default_rng(seed("csi-probe-source-actions",root))
    archive=[]
    X,C,Y=[],[],[]
    start=0
    prior_hits=0
    for i in range(576):
        x=sensor.context(); a=int(g.integers(A))
        # External changes are evaluator-side. Fitted models receive only x,a,y.
        law="Switch" if 192<=i<384 else "Persistent"
        y=sensor.observe(x,a,law)
        X.append(x);C.append(a);Y.append(y)
        if (i+1)%8==0 and i+1-start>=96:
            u=np.asarray(X); c=np.asarray(C); v=np.asarray(Y)
            older=fit(u[start:i-40],c[start:i-40],v[start:i-40])
            newer=fit(u[i-40:i-8],c[i-40:i-8],v[i-40:i-8])
            before=pred(older,u[i-8:i+1])[np.arange(9),c[i-8:i+1]]
            after=pred(newer,u[i-8:i+1])[np.arange(9),c[i-8:i+1]]
            gain=float(np.mean((before-v[i-8:i+1])**2-(after-v[i-8:i+1])**2))
            prior_hits=prior_hits+1 if gain>.035 else 0
            if prior_hits>=2:
                point=i-30
                archive.append((point,fit(u[start:point],c[start:point],v[start:point])))
                start=point
                prior_hits=0
    x=np.asarray(X);a=np.asarray(C);y=np.asarray(Y)
    current=fit(x[-152:],a[-152:],y[-152:])
    if not archive:
        return current,None,archive,sensor.calls
    span=x[-152:]
    def dis(m):
        return np.mean(np.square(pred(m,span)-pred(current,span)))
    rival=max((m for _,m in archive),key=dis)
    return current,(rival if dis(rival)>=.012 else None),archive,sensor.calls


def allocation(first,second,label):
    amplitudes=np.minimum(2.,np.sum(np.abs(first-second),axis=1))
    if label=="Random":
        return Q.copy()
    p=.20*Q
    if label=="Fixed":
        p[-1]+=.8
    elif label=="Disagreement":
        p[int(np.argmax(amplitudes))]+=.8
    else:
        signal=amplitudes**2+.002
        p+=.80*signal/signal.sum()
    return p


def question(sensor,first,second,policy,mode,rng):
    p=allocation(first,second,policy)
    amp=np.minimum(2.,np.sum(np.abs(first-second),axis=1))
    bound=max(.01,.50*(Q@amp+max((Q/p)*amp)))
    bet=Bet(80)
    raw=[]
    for i in range(CAP):
        x=sensor.context()
        a=int(rng.choice(A,p=p))
        u,v=pred(first,x),pred(second,x)
        y=sensor.observe(x,a,mode,u[a],v[a])
        dc=(u*u-v*v)/4
        d=float(risk(y,u[a])-risk(y,v[a]))
        z=(Q@dc+(Q[a]/p[a])*(d-dc[a]))/bound
        bet.update(float(z))
        raw.append({"x":x.tolist(),"action":a,"y":y,"d":d,"score":float(z)})
        if bet.decision:
            break
    return {"decision":bet.decision,"observations":len(raw),"probabilities":p.tolist(),"bound":bound,
            "wealth":bet.wealth.tolist(),"query":raw}


def assess(root,mode,champ,rival):
    sensor=Sensor(root,"evaluator-"+mode)
    rng=np.random.default_rng(seed("csi-probe-held",root,mode))
    x=rng.uniform(-1,1,(1024,2))
    a=np.broadcast_to(np.arange(A),(len(x),A))
    u,v=pred(champ,x),pred(rival,x)
    mean=(u+v)/2 if mode=="NoDifference" else sensor.mean(x[:,None,:],a,mode)
    mean=np.broadcast_to(mean,a.shape)
    y=np.clip(mean+rng.uniform(-.035,.035,mean.shape),-1,1)
    return float((risk(y,u)-risk(y,v)).mean()),mse(u,y),mse(v,y),x,y


def mse(a,b):
    return float(np.mean(np.square(a-b)))


def job(root,mode,policy):
    if root not in roots("inquiry"):
        raise ValueError("Unregistered probe")
    started=time.process_time()
    first,other,archive,source_obs=source(root)
    result={"root":root,"mode":mode,"policy":policy,"source":source_obs,"inferred_segments":[t for t,_ in archive],
            "eligible":other is not None,"queries":0,"adequacy":0,"installed":False,"reverted":False}
    if other is None or policy=="NoQuestion":
        return result|{"cpu":time.process_time()-started}
    mask=np.sum(np.abs(first-other),axis=1)>=.22
    second=first.copy()
    second[mask]=other[mask]
    assert np.array_equal(first[~mask],second[~mask])
    result.update({"mask":mask.tolist(),"first":first.tolist(),"proposed":second.tolist()})
    sensor=Sensor(root,"query-"+mode)
    g=np.random.default_rng(seed("csi-query-actions",root,mode))
    start=sensor.calls
    test=question(sensor,first,second,policy,mode,g)
    assert test["observations"]==sensor.calls-start
    result["queries"]=test["observations"]
    result["first_question"]=test
    if test["decision"]==1:
        # The proposal and region are frozen before the independent adequacy observations.
        fixed=Sensor(root,"absolute-"+mode)
        losses=[]
        for _ in range(256):
            x=fixed.context();a=int(g.integers(A))
            u,v=pred(first,x),pred(second,x)
            y=fixed.observe(x,a,mode,u[a],v[a])
            losses.append(float(risk(y,v[a])))
        upper=float(np.mean(losses)+np.sqrt(np.log(40)/(2*len(losses))))
        result.update({"adequacy":fixed.calls,"absolute_upper":upper,"absolute_losses":losses,"installed":upper<.10})
    if result["installed"] and mode in ("Switch","Persistent"):
        # A recurrence occurs in the simulator. The controller reevaluates without a regime ID.
        later=Sensor(root,"revisit-"+mode)
        replay=question(later,second,first,policy,"Persistent",g)
        result["revisit"]=replay
        result["reverted"]=replay["decision"]==1
    result["cpu"]=time.process_time()-started
    truth,old,new,x,y=assess(root,mode,first,second)
    old_truth,_,_,_,_=assess(root,"Persistent",first,second)
    fit0,fit1=pred(first,x),pred(second,x)
    dd=y[:,4]-y[:,0]
    after=mse(fit0[:,4]-fit0[:,0],dd)-mse(fit1[:,4]-fit1[:,0],dd)
    result.update({"true_relative":truth,"heldout_gain":old-new,"heldout_old_law_gain":4*old_truth,
          "outside_max_change":float(np.max(np.abs(fit0[:,~mask]-fit1[:,~mask]))) if not all(mask) else 0.,
          "paired_effect_gain":after,"evaluator_contexts":2048})
    return result


if __name__=="__main__":
    out=run_path("csiInquiry002R","new inquiry families",
                 ["common_csi.py","world_csi.py","core_csi.py","inquiry_csi.py"],
                 [STUDY/"INQUIRY_CONTRACT.json",BKU/"src/evidence_bku.py"])
    jobs=list(product(roots("inquiry"),MODES,POLICIES))
    with ProcessPoolExecutor(max_workers=6) as ex:
        result=list(ex.map(job,*zip(*jobs),chunksize=2))
    dump(out/"raw.json",result)
    print(len(result))
