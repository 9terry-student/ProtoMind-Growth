"""Unmarked continuous state births and matched causal structure proposals."""
from time import process_time_ns

import numpy as np

from state import POLES, bias, mse, ridge

KINDS=("needed","partial","noise","stable","recurrent","nonshared")
METHODS=("grow","wide","unconditional","shuffle","retain","update_only","random_expand")
TRAIN=72
VALID=36
BLOCK=108


def plant(seed,n,kind,segment=None):
    rng=np.random.default_rng(seed)
    a=rng.choice(4,n,p=[.2,.2,.3,.3])
    x=rng.normal(0,.055,(n,3))
    keep=rng.uniform(size=(n,2)) < .16
    x[:,:2]+=keep*rng.normal(0,.48,(n,2))
    x[:,2]+=rng.normal(0,.15,n)
    noise=rng.normal(0,.045,n)
    y=np.zeros(n)
    alpha,beta=0.,0.
    cut=[167,348,545]
    for t in range(n):
        phase=int(np.searchsorted(cut,t,side="right")) if segment is None else segment
        alpha=.91*alpha+x[t,0]
        pole=.993 if kind!="nonshared" else [.78,.97,.45,.993][phase]
        channel=x[t,1] if kind!="nonshared" or phase%2 else x[t,2]
        beta=pole*beta+channel
        use=phase>0 and kind in ("needed","partial","nonshared","recurrent")
        if kind=="recurrent" and phase==2:
            use=False
        if kind=="partial" and phase==2:
            use=False
        sign=1 if a[t]==2 else -1
        z=.45*alpha + (.20*x[t,2] if a[t]==1 else 0.)
        if use and a[t]>=2:
            z+=sign*.78*beta
        if kind=="noise" and phase>0:
            z+=noise[t]*3
        y[t]=z+noise[t]
    return x,a,y,cut


def filter_trace(x):
    running=np.zeros((len(POLES),x.shape[-1]))
    data=[]
    for row in x:
        running=POLES[:,None]*running+row
        data.append(running.copy())
    return np.array(data)


def features(x,a,bank,states):
    memory=[bank[:,p]@w for p,w in states]
    data=bias(np.c_[x, *memory])
    return (np.eye(4)[a,:,None]*data[:,None,:]).reshape(len(x),-1)


def propose(b,a,r,exclude=()):
    target=np.eye(4)[a]*r[:,None]
    scores={}
    for i,basis in enumerate(b.transpose(1,0,2)):
        if i in exclude:
            continue
        scale=np.sqrt((basis*basis).mean()+.03)
        cov=(basis/scale).T @ target
        u,s,_=np.linalg.svd(cov,full_matrices=False)
        scores[i]=(s[0],u[:,0])
    winner=max(scores,key=lambda i:scores[i][0])
    return winner,scores[winner][1]


def fit(x,a,b,y,states):
    d=features(x,a,b,states)
    return ridge(d,y,.60)


def score(x,a,b,y,states,w):
    return mse(features(x,a,b,states)@w,y)


def predict_gap(data, axes):
    x,a,y,b=data
    return score(x,a,b,y,axes,fit(x,a,b,y,axes))


def audit_panel(panel, axes, coef):
    x,a,y,b=panel
    d=features(x,a,b,axes)
    return mse(d@coef,y)


def serial_states(axes):
    return [[int(q),v.tolist()] for q,v in axes]


def outcome(root,kind):
    seq=np.random.SeedSequence([root,KINDS.index(kind),4205])
    schedule,eval_seed,independent,perm,sub=seq.spawn(5)
    tick=process_time_ns()
    x,a,y,actual_boundaries=plant(schedule,756,kind)
    env_cpu=process_time_ns()-tick
    tick=process_time_ns()
    b=filter_trace(x)
    j=np.arange(108)
    old=propose(b[j],a[j],y[j])
    source_fit=fit(x[j],a[j],b[j],y[j],[old])
    old_risk=mse(features(x[j],a[j],b[j],[old])@source_fit,y[j])
    source_cpu=process_time_ns()-tick
    states={"grow":[old],"shuffle":[old],"unconditional":[old],"random_expand":[old]}
    candidates={k:[] for k in METHODS}
    accepted_vectors=[]
    archive=[]
    for start, eval_key in zip(range(108,756,BLOCK),eval_seed.spawn(6)):
        part=np.arange(start,start+TRAIN)
        hold=np.arange(start+TRAIN,start+BLOCK)
        regime=int(np.searchsorted(actual_boundaries,hold[-1],side="right"))
        xx,aa,yy,_=plant(eval_key,160,kind,segment=regime)
        panel=xx[60:],aa[60:],yy[60:],filter_trace(xx)[60:]
        archive.append({"start":start,"obs":xx.tolist(),"act":aa.tolist(),"y":yy.tolist()})
        fitting=(x[part],a[part],b[part],y[part])
        testing=(x[hold],a[hold],b[hold],y[hold])
        random=np.random.default_rng(np.random.SeedSequence([root,start,4206]))
        for mode in METHODS:
            tick=process_time_ns()
            retained=[old]
            base=fit(*fitting,retained)
            residual=y[part]-features(x[part],a[part],b[part],retained)@base
            if mode=="shuffle":
                residual=residual.copy()
                for action in range(4):
                    q=np.flatnonzero(a[part]==action)
                    residual[q]=residual[random.permutation(q)]
            alternative=propose(b[part],a[part], residual, exclude=(old[0],)) if mode!="random_expand" else (
                        int(random.integers(len(POLES))),random.normal(size=3)/np.sqrt(3))
            if mode=="wide":
                # Full fixed two-state supervised budget uses the same training
                # and can update both learned slots from the beginning.
                first=propose(b[part],a[part],y[part])
                error=y[part]-features(x[part],a[part],b[part],[first])@fit(*fitting,[first])
                second=propose(b[part],a[part],error,exclude=(first[0],))
                proposal=[first,second]
            elif mode=="update_only":
                proposal=[propose(b[part],a[part],y[part])]
            elif mode=="retain":
                proposal=[old]
            else:
                proposal=[old,alternative]
            candidate=fit(*fitting,proposal)
            v0=score(*testing,retained,base)
            v1=score(*testing,proposal,candidate)
            trigger=v0>old_risk+.045
            accepted=mode in ("wide","unconditional","update_only") or (mode not in ("retain",) and trigger and v0-v1>.035)
            active=proposal if accepted else retained
            weights=candidate if accepted else base
            lifecycle="retain"
            if mode in states:
                if len(active)>len(states[mode]):
                    lifecycle="birth"
                elif len(active)<len(states[mode]):
                    lifecycle="withdraw"
                elif len(active)==2:
                    lifecycle="revision"
                states[mode]=active
            if mode=="grow" and accepted:
                accepted_vectors.append((alternative,part))
            cpu=process_time_ns()-tick
            tick=process_time_ns()
            actual=audit_panel(panel,active,weights)
            if mode=="grow":
                # Split after a genuine overwrite and reconstruct the exact
                # candidate state before further independent forecasting.
                live={"axes":serial_states(active),"coef":weights.tolist()}
                ablated=retained
                removed=audit_panel(panel,ablated,base)
                back=[(p,np.array(v)) for p,v in live["axes"]]
                restored=audit_panel(panel,back,np.array(live["coef"]))
                assert actual==restored
            else:
                removed,restored=None,None
            candidates[mode].append({"start":start,"train":part.tolist(),"validation_rows":hold.tolist(),"trigger":trigger,
                                     "accepted":bool(accepted),"event":lifecycle,"risk":actual,"val_base":v0,"val_new":v1,
                                     "proposal":serial_states(proposal),"active":serial_states(active),"coef":weights.tolist(),
                                     "parameters":int(len(weights)),"cpu":cpu,"eval_cpu":process_time_ns()-tick,
                                     "ablated":removed,"restored":restored,"regime_evaluator":regime})
    # Learn whether the same proposed process improves independent factual
    # feedback in multiple windows. Acceptance never uses evaluator truth.
    xx,aa,yy,_=plant(independent,240,kind,segment=3)
    bb=filter_trace(xx)
    zone=[np.arange(35,85),np.arange(85,140),np.arange(145,240)]
    tx,va,te=[(xx[i],aa[i],bb[i],yy[i]) for i in zone]
    t_eval=(te[0],te[1],te[3],te[2])
    t_val=(va[0],va[1],va[3],va[2])
    tick=process_time_ns()
    learned=None
    if len(accepted_vectors)>=2:
        # Choose the candidate minimizing factual held validation loss across
        # other source windows. Each source window has its own fitted head.
        possible=[q for q,_ in accepted_vectors]
        cross=[]
        for q in possible:
            costs=[]
            for _,indices in accepted_vectors:
                h=indices[:48]
                v=indices[48:]
                coef=fit(x[h],a[h],b[h],y[h],[old,q])
                costs.append(score(x[v],a[v],b[v],y[v],[old,q],coef))
            cross.append(float(np.mean(costs)))
        learned=possible[int(np.argmin(cross))]
    idx=np.arange(108,756)
    base=fit(*tx,[old])
    pooled=propose(b[idx],a[idx],y[idx]-features(x[idx],a[idx],b[idx],[old])@source_fit,exclude=(old[0],))
    svd=np.linalg.svd(b[idx,-1,:],full_matrices=False)[2][0]
    active=[old] if learned is None else [old,learned]
    candidate=fit(*tx,active)
    gate=learned is not None and audit_panel(t_val,[old],base)-audit_panel(t_val,active,candidate)>.025
    if not gate:
        active=[old]
    options={"induced":active,"pool":[old,pooled],"covariance":[old,(len(POLES)-1,svd)],"direct":[old]}
    heads={k:fit(*tx,axes) for k,axes in options.items()}
    common_cpu=process_time_ns()-tick
    common={k:{"risk":audit_panel(t_eval,v,heads[k]),"axes":serial_states(v)} for k,v in options.items()}
    return {"continuous":{"sensor":x.tolist(),"action":a.tolist(),"y":y.tolist(),"boundaries_eval":actual_boundaries},
            "heldout":archive,"arms":candidates,"common":{"arms":common,"selected":bool(gate),"formed_count":len(accepted_vectors),
            "cpu":common_cpu,"actual_obs":xx.tolist(),"actual_act":aa.tolist(),"actual_y":yy.tolist()},
            "source_cpu":source_cpu,"environment_cpu":env_cpu,"source_state":serial_states([old])}


def battery(root):
    return {k:outcome(root,k) for k in KINDS}
