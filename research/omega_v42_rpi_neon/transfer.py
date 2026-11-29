"""Persistent sensor remapping and real function interventions, with flat witnesses."""
import importlib.util
from pathlib import Path
import sys
from time import process_time_ns

import numpy as np

from state import bias, ridge

CASES=("same","remap","shift","both","unsupported")
A=4
OMIT={(0,2),(2,1),(3,3)}
VAR=.12


def afi_module():
    path=Path(__file__).resolve().parents[1]/"omega_v41_afi_neon"/"core.py"
    spec=importlib.util.spec_from_file_location("frozen_afi_core_rpi",path)
    m=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=m
    spec.loader.exec_module(m)
    return m


def environment(rng,dyn,sensor,n,force=None,start=None,anchor_vector=None):
    mat,offset=dyn
    m=rng.uniform(size=n+1)>.32
    m[0]=True
    y=[]
    signal=[]
    cal=[]
    a=[]
    z=rng.normal(0,.48,2) if start is None else start.copy()
    priv=np.eye(2)[np.arange(A)%2] if anchor_vector is None else anchor_vector
    prev=-1
    for t in range(n+1):
        measurement=z @ sensor + rng.normal(0,.028,2)
        y.append(measurement if m[t] else np.zeros(2))
        signal.append(z@sensor)
        if t==n:
            break
        allowed=[v for v in range(A) if (prev,v) not in OMIT]
        prev=int(rng.choice(allowed)) if force is None else int(force[t])
        a.append(prev)
        cal.append(priv[prev] @ sensor + rng.normal(0,.055,2))
        z=z@mat[prev]+offset[prev]+rng.normal(0,.014,2)
    return (np.array(y),m,np.array(a),np.array(cal),np.array(signal))


def plant(seed,case):
    rng=np.random.default_rng(seed)
    base=rng.normal(size=(A,2,2))
    base=.52*np.eye(2)+.35*base/np.linalg.svd(base,compute_uv=False)[:,0,None,None]
    off=rng.normal(0,.24,(A,2))
    alt=(base+rng.normal(0,.055,base.shape),off+rng.normal(0,.115,off.shape)) if case in ("shift","both") else (base,off)
    sensor=np.linalg.qr(rng.normal(size=(2,2)))[0] if case in ("remap","both","unsupported") else np.eye(2)
    anchor=rng.normal(0,.8,(A,2))
    if case=="unsupported":
        anchor[:,1]=0
    source=environment(rng,(base,off),np.eye(2),380,anchor_vector=anchor)
    target=environment(rng,alt,sensor,84,anchor_vector=anchor)
    probes=[]
    for i in range(18):
        prefix=[]
        prev=-1
        for _ in range(9):
            prev=int(rng.choice([a for a in range(A) if (prev,a) not in OMIT]))
            prefix.append(prev)
        withheld=sorted(OMIT)[i%3]
        suffix=np.r_[withheld,rng.integers(A,size=6)]
        probes.append(environment(rng,alt,sensor,17,force=np.r_[prefix,suffix],anchor_vector=anchor))
    return source,target,probes


def anchors(source,target):
    common=np.intersect1d(source[2],target[2])
    if len(common)<2:
        return np.eye(2),False,np.zeros(2)

    def conditional(data):
        _,_,a,b,_=data
        return np.array([b[a==i].mean(axis=0) for i in common])

    s,t=conditional(source),conditional(target)
    u,sigma,v=np.linalg.svd(t.T@s)
    if sigma[-1] < .11*max(sigma[0],.05):
        return np.eye(2),False,sigma
    return u@v,True,sigma


def ops(data,alignment=None):
    y,m,a,_,_=data
    if alignment is not None:
        y=y @ alignment
    ok=m[:-1]&m[1:]
    xx=bias(y[:-1])
    pool=ridge(xx[ok],y[1:][ok],.15)
    w=np.array([ridge(xx[ok & (a==k)],y[1:][ok & (a==k)],.35,pool) for k in range(A)])
    return w


def scan(y,mask,act,maps,gain):
    state=y[0].copy()
    trajectory=[state.copy()]
    for i,a in enumerate(act):
        prediction=np.r_[1,state]@maps[a]
        state=prediction+gain*(y[i+1]-prediction) if mask[i+1] else prediction
        trajectory.append(state.copy())
    return np.array(trajectory)


def learn_gain(source,w):
    y,m,a,_,_=source
    mask=m.copy()
    candidate=np.arange(3,len(y)-1,7)
    hidden=candidate[mask[candidate]]
    mask[hidden]=False
    measures=[]
    for g in (.35,.65,.85,1.):
        states=scan(y,mask,a,w,g)
        ix=hidden+1
        ok=m[ix]
        pred=np.array([np.r_[1,states[t-1]]@w[a[t-1]] for t in ix[ok]])
        measures.append(np.mean((pred-y[ix[ok]])**2))
    return (.35,.65,.85,1.)[int(np.argmin(measures))]


def fit_target(data,alignment,prior,n,gain):
    y,valid,ac,_,_=data
    aligned=y[:n+1]@alignment
    ctx=scan(aligned,valid[:n+1],ac[:n],prior,gain)
    x=bias(ctx[:-1])
    mask=valid[1:n+1]
    out=np.array([ridge(x[mask&(ac[:n]==i)],aligned[1:][mask&(ac[:n]==i)],.72,prior[i]) for i in range(A)])
    return out-prior


def open_loop(sample,maps,trans,gain,state_maps=None,functions=None):
    y,m,a,_,_=sample
    initial=scan(y[:10]@trans,m[:10],a[:9],maps if state_maps is None else state_maps,gain)[-1]
    result=[]
    for move in a[9:]:
        h=np.r_[1,initial]
        initial=(h@maps[move] if functions is None else h@functions[0][move]+h@functions[1][move])
        result.append(initial @ trans.T)
    return np.array(result)


def direct_features(data,n,h):
    y,m,a,_,_=data
    positions=np.arange(9,n-h+1,2)
    x=[]
    for i in positions:
        past=np.r_[y[i-5:i+1].ravel(),m[i-5:i+1].astype(float)]
        action=a[i:i+h]
        oh=np.eye(4)[action]
        c=.65**np.arange(h-1,-1,-1)
        fut=np.r_[oh[-1],c@oh,oh[0]]
        x.append(np.r_[1,past,fut,np.outer(past[-8:-6],fut).ravel(),.09*h])
    width=1+18+12+24+1
    return np.array(x).reshape(-1,width),y[positions+h],m[positions+h]


def direct_fit(source,target,n):
    pairs=[]
    for h in range(1,9):
        x,y,m=direct_features(source,len(source[2]),h)
        tx,ty,tm=direct_features(target,n,h)
        x,z=x[m],y[m]
        base=ridge(x,z,.35)
        new=ridge(tx[tm],ty[tm],1.8,base)
        pairs.append(new)
    return np.stack(pairs)


def direct_predict(data,pairs):
    o,m,a,_,_=data
    past=np.r_[o[4:10].ravel(),m[4:10].astype(float)]
    forecast=[]
    for h,w in enumerate(pairs,1):
        oh=np.eye(4)[a[9:9+h]]
        fut=np.r_[oh[-1],(.65**np.arange(h-1,-1,-1))@oh,oh[0]]
        design=np.r_[1,past,fut,np.outer(past[-8:-6],fut).ravel(),.09*h]
        forecast.append(design@w)
    return np.array(forecast)


def afifit(source,target,n):
    afi=afi_module()
    o,m,a,_,_=source
    si=np.c_[o,m]
    enc,center,g=afi.rollout_prior(si,a,"predict")
    model=afi.Rollout(enc,center,g,flat=False)
    yo,ym,ya,_,_=target
    z=np.c_[yo,ym]
    for i in range(2,n):
        model.feed(z[i-2:i+1],ya[i],z[i-1:i+2])
    model.adapt()
    return model


def afipredict(data,model):
    y,m,a,_,_=data
    hist=np.c_[y,m][7:10]
    return model.forecast(hist[None],a[None,9:])[0,:,:2]


def pack(dat):
    o,m,a,c,_=dat
    return {"sensor":o.tolist(),"visible":m.tolist(),"action":a.tolist(),"actuator_signal":c.tolist()}


def outcome(root,case):
    tick=process_time_ns()
    src,tar,probes=plant(np.random.SeedSequence([root,CASES.index(case),4207]),case)
    env_cpu=process_time_ns()-tick
    assert not set(zip(src[2],src[2][1:]))&OMIT and not set(zip(tar[2],tar[2][1:]))&OMIT
    tick=process_time_ns()
    parent=ops(src)
    default=np.tile(np.r_[np.zeros((1,2)),.4*np.eye(2)],(A,1,1))
    gain=learn_gain(src,parent)
    source_cpu=process_time_ns()-tick
    truth=np.array([q[4][10:] for q in probes])
    tab={}
    for n in (24,72):
        tab[str(n)]={}
        witness={}
        for arm in ("aligned","naive","sham","scratch","training_blanked","infer_block",
                    "no_adapt","restored","flat","afi","history_direct"):
            tick=process_time_ns()
            trans,has_anchor,sing=anchors(src,(tar[0][:n+1],tar[1][:n+1],tar[2][:n],tar[3][:n],None))
            if arm in ("naive","scratch","afi","history_direct"):
                trans=np.eye(2)
            if arm=="sham":
                trans=np.roll(trans,1,axis=1)
                if not has_anchor:
                    trans=np.eye(2)
            orig=parent if arm not in ("scratch","training_blanked") else default
            delta=fit_target(tar,trans,orig,n,gain)
            op=orig+delta
            if arm=="infer_block":
                op=delta
            if arm=="no_adapt":
                op=orig
            direct=direct_fit(src,tar,n) if arm=="history_direct" else None
            previous=afifit(src,tar,n) if arm=="afi" else None
            fn=(orig.copy(),delta.copy()) if arm in ("aligned","restored") else None
            if arm=="restored":
                parent_state=fn[0].tolist()
                fn[0][:]=0
                fn=(np.array(parent_state),fn[1])
            core_cpu=process_time_ns()-tick
            tick=process_time_ns()
            zs=[]
            for p in probes:
                if direct is not None:
                    guess=direct_predict(p,direct)
                elif previous is not None:
                    guess=afipredict(p,previous)
                elif arm=="flat":
                    guess=open_loop(p,(orig+delta).copy(),trans,gain)
                else:
                    guess=open_loop(p,op,trans,gain,orig+delta if arm=="infer_block" else None,fn)
                zs.append(guess)
            pred=np.array(zs)
            if arm in ("aligned","restored","flat"):
                witness[arm]=pred
            err=(pred-truth)**2/VAR
            tab[str(n)][arm]={"short":float(err[:,:2].mean()),"long":float(err.mean()),"terminal":float(err[:,-1].mean()),
                              "estimate":pred[:2].tolist(),"prediction_hash":__import__("hashlib").sha256(pred.tobytes()).hexdigest(),
                              "transform":trans.tolist(),"rank_accepted":has_anchor,"spectrum":sing.tolist(),
                              "ops":op.tolist(),"delta":delta.tolist(),"core_cpu":core_cpu,
                              "eval_cpu":process_time_ns()-tick}
        assert np.array_equal(witness["aligned"],witness["restored"])
        assert np.allclose(witness["aligned"],witness["flat"],atol=1e-12,rtol=0)
    return {"source":pack(src),"target":pack(tar),"test":[pack(p) for p in probes],"true_heldout_evaluator":truth.tolist(),
            "results":tab,"environment_cpu":env_cpu,"source_cpu":source_cpu,"gain":gain,"pair_withheld":sorted(OMIT)}


def battery(root):
    return {case:outcome(root,case) for case in CASES}
