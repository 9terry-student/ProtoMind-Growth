"""Fixed-target sequential tests and a learned closed-loop inquiry controller."""
from dataclasses import dataclass
import time

import numpy as np
from common_bku import LUK, STUDY, check, dump, provenance, roots
from evidence_bku import Bet, risk
from nn_np import seed

DIR=STUDY/"runs/inquiry001"
A=np.linspace(-1,1,5)
Q=np.repeat(.2,5)
POLICIES=("Inquiry","Random","Fixed","Disagree","NoQuestion","NoRival")
WORLDS=("Shifted","Local","Unchanged","BothWrong")
N=384


def null_stress():
    n,t=1024,256
    rng=np.random.default_rng(107311)
    sampled={}
    for case,bound in (("symmetric",1),("skew",9),("rare",99),("heterogeneous",18),("serial",18)):
        u=rng.random((n,t))
        scale=np.ones_like(u)
        if case=="heterogeneous":
            scale[:,::2]=2
        if case=="serial":
            scale[:,1:]=1+(u[:,:-1]<.5)
        prob,negative=(.5,1) if case=="symmetric" else (.99,99) if case=="rare" else (.9,9)
        x=np.where(u<prob,1,-negative)*scale
        total=np.zeros(n); squares=np.zeros(n); cutoff=np.zeros(n)
        old=np.ones((2,n))
        mix=np.ones((2,5,n))
        stakes=np.array([.08,.2,.4,.65,.85])[:,None]
        reject=np.zeros((2,n),bool)
        for i in range(t):
            d=x[:,i]
            if i:
                mean=total/i
                v=np.maximum(squares/i-mean**2,0)
                lp=np.clip(mean/(v+mean**2+1e-12),0,.5)
                lm=np.clip(-mean/(v+mean**2+1e-12),0,.5)
                z=np.clip(d/np.maximum(2*cutoff,1e-12),-1,1)
                old*=1+np.stack((lp*z,-lm*z))
                reject[0]|=np.max(old,axis=0)>=40
            mix*=1+np.stack((stakes*d/bound,-stakes*d/bound))
            reject[1]|=np.max(mix.mean(1),axis=0)>=40
            total+=d
            squares+=d**2
            cutoff=np.maximum(cutoff,np.abs(d))
        sampled[case]={"n":n,"conditional_raw_mean":0.,"scale_bound":bound,
                       "old_clipped_reject":int(reject[0].sum()),"fixed_bound_reject":int(reject[1].sum())}
    return sampled


def features(x,a):
    return np.stack((np.ones_like(a),x[...,0],x[...,1],a,x[...,0]*a,x[...,1]*a,a*a,np.sin(2*a)),axis=-1)


def contexts(rng,n):
    return rng.uniform(-1,1,(n,2))


def truth(x,a,mode):
    old=.46*x[...,0]+.26*x[...,1]-.43*a
    new=.46*x[...,0]+.26*x[...,1]+.48*a+.13
    if mode=="Local":
        y=np.where(a>0,new,old)
    elif mode=="BothWrong":
        y=np.where(x[...,1]>0,.94,-.94)
    elif mode=="Shifted":
        y=new
    else:
        y=old
    bump=.04*x[...,0]*a
    return np.clip(y+bump,-.98,.98)


def make_bank(root):
    rng=np.random.default_rng(seed("bku-inquiry-source",root))
    ps=[]
    for stage in ("Unchanged","Shifted","Tilted","Wide"):
        x=contexts(rng,160)
        a=rng.choice(A,len(x))
        y=truth(x,a,stage)+rng.uniform(-.06,.06,len(x))
        if stage=="Tilted":
            y=y+.25*x[:,1]*a+.14
        if stage=="Wide":
            y=.34*x[:,1]+.26*x[:,0]*a+rng.uniform(-.06,.06,len(x))
        f=features(x,a)
        ps.append(fit(f,np.clip(y,-1,1)))
    return ps


def fit(f,y,prior=None):
    prior=np.zeros(f.shape[-1]) if prior is None else prior
    return np.linalg.solve(f.T@f+.15*np.eye(f.shape[1]),f.T@y+.15*prior)


def table(x):
    return features(np.repeat(x[:,None,:],len(A),axis=1),np.broadcast_to(A,(len(x),len(A))))


def distribution(policy,h0,h1,sample_counts,avg_delta):
    if policy in ("Random","NoQuestion","NoRival"):
        return Q.copy()
    if policy=="Fixed":
        p=.40*Q
        p[-1]+=.60
        return p
    d=np.abs(h0-h1)
    if policy=="Inquiry":
        # Allocate more where the observations are informative and group evidence is sparse.
        d=d*(1+.5/(1+sample_counts)**.5)+.15*np.abs(avg_delta)
        p=.40*Q+.60*(d+.04)/sum(d+.04)
        return p
    p=.40*Q
    p[int(np.argmax(d))]+=.60
    return p


@dataclass
class Explanation:
    coef: np.ndarray
    region: tuple | None = None
    delta: np.ndarray | None = None

    def predict(self,f):
        out=f@self.coef
        if self.region is not None:
            u=(f[...,3]>=self.region[0]) & (f[...,3]<=self.region[1])
            out=out+u*(f@self.delta)
        return np.clip(out,-1,1)


def local_candidate(model,trials):
    action=np.array([r[1] for r in trials])
    if len(action)<20:
        return None
    f=np.stack([r[0] for r in trials]); y=np.array([r[2] for r in trials])
    pred=model.predict(f)
    valid=[]
    for low,high in ((-1,-.5),(0,1),(.5,1),(-1,0)):
        mask=(action>=low)&(action<=high)
        if mask.sum()>=12:
            valid.append((float(np.mean(np.square(y[mask]-pred[mask]))),low,high,mask))
    if not valid:
        return None
    _,lo,hi,mask=max(valid,key=lambda z:z[0])
    correction=fit(f[mask],y[mask]-pred[mask])
    return Explanation(model.coef,(lo,hi),correction)


def test_pair(first,second,pf,y):
    a,b=first.predict(pf),second.predict(pf)
    da,db=risk(y,a),risk(y,b)
    return float((da-db).mean()),float(da.mean()),float(db.mean())


def run(root,mode,policy):
    check("inquiry",root)
    tick=time.process_time()
    bank=[Explanation(v) for v in make_bank(root)]
    champion=bank[0]
    rng=np.random.default_rng(seed("bku-inquiry-world",root,mode))
    all_context=contexts(rng,24+2*N)
    ff=table(all_context)
    actual=truth(np.broadcast_to(all_context[:,None],(len(all_context),len(A),2)),
                 np.broadcast_to(A,(len(all_context),len(A))),mode)
    actual=np.clip(actual+rng.uniform(-.06,.06,actual.shape),-1,1)
    hrng=np.random.default_rng(seed("bku-inquiry-holdout",root,mode))
    hx=contexts(hrng,1024); hf=table(hx)
    xx=np.broadcast_to(hx[:,None],(len(hx),len(A),2))
    he=truth(xx,np.broadcast_to(A,(len(hx),len(A))),mode)
    ho=truth(xx,np.broadcast_to(A,(len(hx),len(A))),"Unchanged")
    u=np.random.default_rng(seed("bku-inquiry-randomized",root,mode)).uniform(size=24+2*N)
    logs=[]
    pilot=[]
    for t in range(24):
        a=min(int(u[t]*len(A)),len(A)-1)
        pilot.append((ff[t,a],A[a],actual[t,a]))
    px=np.stack([i[0] for i in pilot]); py=np.array([i[2] for i in pilot])
    if policy=="Random":
        partner=1+int(np.random.default_rng(seed("bku-question",root,mode)).integers(len(bank)-1))
    else:
        dist=lambda b:float(np.mean(np.square(b.predict(px)-champion.predict(px))))
        impro=lambda b:float((risk(py,champion.predict(px))-risk(py,b.predict(px))).mean())
        partner=max(range(1,len(bank)),key=lambda j:dist(bank[j]) if policy=="Disagree" else impro(bank[j])+.10*dist(bank[j]))
    rival=bank[partner] if policy not in ("NoQuestion","NoRival") else None
    questions=[]
    selected_after_first=champion
    for round_index in range(2):
        offset=24+round_index*N
        evidence=Bet(80)
        cs=np.zeros(len(A))
        ds=np.zeros(len(A))
        trials=[]
        comparison=champion if round_index==0 else selected_after_first
        old_rival=rival
        if rival is not None:
            dtrue,abs_a,abs_b=test_pair(comparison,rival,hf,he)
        else:
            dtrue=abs_a=abs_b=None
        trace=[]
        for i in range(N):
            t=offset+i
            if rival is None:
                p=Q
                pre=alt=comparison.predict(ff[t])
            else:
                pre,alt=comparison.predict(ff[t]),rival.predict(ff[t])
                p=distribution(policy,pre,alt,cs,ds/np.maximum(cs,1))
            index=min(int(np.searchsorted(np.cumsum(p),u[t],side="right")),len(A)-1)
            y=actual[t,index]
            d=float(risk(y,pre[index])-risk(y,alt[index]))
            trials.append((ff[t,index],A[index],y))
            cs[index]+=1; ds[index]+=d
            if rival is not None:
                control=(pre**2-alt**2)/4
                z=float((Q@control+Q[index]/p[index]*(d-control[index]))/2.75)
                if not evidence.decision:
                    evidence.update(z)
                trace.append({"a":index,"p":p.tolist(),"risk_difference":d,"z":z})
        q={"round":round_index,"rival":partner if round_index==0 else None,"truth":dtrue,
           "absolute":None if dtrue is None else [abs_a,abs_b],"action_hist":cs.tolist(),
           "decision":evidence.decision,"stop":evidence.stopping,"wealth":evidence.wealth.tolist(),"path":trace}
        if round_index==0 and old_rival is not None:
            if evidence.decision==1:
                selected_after_first=old_rival
            if evidence.decision:
                rival=local_candidate(selected_after_first,trials)
            else:
                rival=None
            q["followup_formed"]=rival is not None
        elif round_index==1 and rival is not None:
            dnew,_,_=test_pair(comparison,rival,hf,he)
            dold,_,_=test_pair(comparison,rival,hf,ho)
            ids=[j for j,a in enumerate(A) if not(rival.region[0]<=a<=rival.region[1])]
            direction=float(np.square((comparison.predict(hf)[:,4]-comparison.predict(hf)[:,0])-
                                      (he[:,4]-he[:,0])).mean()-np.square((rival.predict(hf)[:,4]-rival.predict(hf)[:,0])-
                                      (he[:,4]-he[:,0])).mean())
            q["regional_proposal"]={"bounds":rival.region,"new_mse_gain":4*dnew,"old_mse_gain":4*dold,
                 "outside_prediction_exact":bool(np.array_equal(comparison.predict(hf)[:,ids],rival.predict(hf)[:,ids])),
                 "intervention_contrast_gain":direction,"installed":evidence.decision==1,"delta":rival.delta.tolist()}
        questions.append(q)
    return {"root":root,"mode":mode,"policy":policy,"source_observations":640,"pilot":24,"query_observations":2*N,
            "models":[b.coef.tolist() for b in bank],"questions":questions,"process_cpu":time.process_time()-tick}


if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    from itertools import product
    records=[]
    jobs=list(product(roots("inquiry"),WORLDS,POLICIES))
    with ProcessPoolExecutor(max_workers=5) as pool:
        records=list(pool.map(run,*zip(*jobs),chunksize=4))
    dump(DIR/"raw.json",records)
    dump(DIR/"stress.json",null_stress())
    dump(DIR/"provenance.json",provenance("inquiry001","independent",[
       STUDY/"src/inquiry_bku.py",STUDY/"src/evidence_bku.py",STUDY/"src/common_bku.py",LUK/"src/nn_np.py"]))
    print(len(records))
