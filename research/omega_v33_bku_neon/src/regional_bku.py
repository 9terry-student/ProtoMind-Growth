"""Prospective region selection and independent absolute adequacy gate."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import time

from common_bku import LUK, SPEC, STUDY, dump, provenance
import numpy as np

from evidence_bku import Bet, risk
from inquiry_bku import A, Explanation, contexts, fit, make_bank, table, truth
from nn_np import seed

SETUP=STUDY/"REGIONAL_INQUIRY_CONTRACT.json"
DIR=STUDY/"runs/inquiryRegional002"
ROOTS=range(106601,106617)
MODES=("Local","Unchanged","BothWrong")
ARMS=("Inquiry","Random","Fixed","Disagree","NoRival")


def observe(f,mode,rng):
    x=f[:,0,1:3]
    a=f[:,:,3]
    y=truth(np.broadcast_to(x[:,None,:],(*a.shape,2)),a,mode)
    return np.clip(y+rng.uniform(-.06,.06,y.shape),-1,1)


def run(root,mode,policy):
    if root not in ROOTS or any(lo<=root<=hi for lo,hi in SPEC["roots"]["sealed"]):
        raise ValueError("Unregistered inquiry root")
    started=time.process_time()
    model=Explanation(make_bank(root)[0])
    rng=np.random.default_rng(seed("bku-regional",root,mode))
    pilot=table(contexts(rng,96))
    sample=rng.integers(len(A),size=96)
    fi=pilot[np.arange(96),sample]
    y=observe(pilot,mode,rng)[np.arange(96),sample]
    residual=y-model.predict(fi)
    regions=((0,1),(3,4))
    losses=[float(np.square(residual[np.isin(sample,g)]).mean()) for g in regions]
    region=regions[int(np.argmax(losses))]
    inside=np.isin(sample,region)
    proposal=Explanation(model.coef,(A[region[0]],A[region[1]]),fit(fi[inside],residual[inside]))
    q=np.isin(np.arange(len(A)),region).astype(float)/len(region)
    query=table(contexts(rng,512))
    observed=observe(query,mode,rng)
    u=rng.uniform(size=len(query))
    evidence=Bet(80)
    paths=[]
    hist=np.zeros(len(A))
    residual_estimate=np.zeros(len(A))
    for i,(x,obs) in enumerate(zip(query,observed)):
        a,b=model.predict(x),proposal.predict(x)
        p=q.copy()
        if policy=="Fixed":
            p=.5*q
            p[region[-1]]+=.5
        elif policy=="Disagree":
            p=.5*q
            p[region[int(np.argmax(np.abs(a[list(region)]-b[list(region)])))]]+=.5
        elif policy=="Inquiry":
            body=(np.abs(a-b)+.05)*(1+np.abs(residual_estimate/np.maximum(hist,1))) * (1+.30/(1+hist)**.5)
            body*=q>0
            p=.5*q+.5*body/body.sum()
        selected=min(int(np.searchsorted(np.cumsum(p),u[i],side="right")),len(A)-1)
        if p[selected]<=0:
            raise RuntimeError("Action support mismatch")
        y=obs[selected]
        d=float(risk(y,a[selected])-risk(y,b[selected]))
        baseline=(a*a-b*b)/4
        z=float((q@baseline+q[selected]/p[selected]*(d-baseline[selected]))/2.25)
        if not evidence.decision and policy!="NoRival":
            evidence.update(z)
        hist[selected]+=1
        residual_estimate[selected]+=d
        paths.append({"i":i,"selection":selected,"p":p.tolist(),"difference":d,"z":z})
    absolute=table(contexts(rng,1024))
    u=rng.choice(region,1024)
    outcomes=observe(absolute,mode,rng)[np.arange(len(u)),u]
    estimate=float(risk(outcomes,proposal.predict(absolute)[np.arange(len(u)),u]).mean())
    upper=estimate+float(np.sqrt(np.log(40)/(2*len(u))))
    deployed=bool(evidence.decision==1 and upper<.06)
    hold=table(contexts(rng,1024))
    new=observe(hold,mode,rng)
    old=observe(hold,"Unchanged",rng)
    a,b=model.predict(hold),proposal.predict(hold)
    outside=[k for k in range(len(A)) if k not in region]
    new_gain=(a-new)**2-(b-new)**2
    old_gain=(a-old)**2-(b-old)**2
    eff=(new[:,region[-1]]-new[:,region[0]])
    effect_gain=float(np.mean(((a[:,region[-1]]-a[:,region[0]])-eff)**2-
                              ((b[:,region[-1]]-b[:,region[0]])-eff)**2))
    assert np.array_equal(a[:,outside],b[:,outside])
    return {"root":root,"mode":mode,"policy":policy,"observations":96+512+1024,"source_observations":640,
            "region":region,"pilot_mse":losses,"relative_decision":evidence.decision,
            "stop":evidence.stopping,"wealth":evidence.wealth.tolist(),"absolute_risk":estimate,"absolute_upper":upper,
            "installed":deployed,"independent_new_gain":float(new_gain[:,region].mean()),
            "independent_old_gain":float(old_gain[:,region].mean()),
            "outside_gain":float(new_gain[:,outside].mean()),"effect_gain":effect_gain,"path":paths,
            "champion":model.coef.tolist(),"delta":proposal.delta.tolist(),"cpu":time.process_time()-started}


if __name__=="__main__":
    items=list(product(ROOTS,MODES,ARMS))
    with ProcessPoolExecutor(max_workers=5) as pool:
        results=list(pool.map(run,*zip(*items),chunksize=4))
    dump(DIR/"raw.json",results)
    dump(DIR/"provenance.json",provenance("inquiryRegional002","new independent region DEV",[
      SETUP,STUDY/"src/regional_bku.py",STUDY/"src/inquiry_bku.py",STUDY/"src/evidence_bku.py",
      STUDY/"src/common_bku.py",LUK/"src/nn_np.py"]))
    print(len(results))
