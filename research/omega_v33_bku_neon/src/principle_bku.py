"""Minimal unlabeled shared-function hypothesis, using only observed effects."""
import time
import numpy as np
from common_bku import LUK, STUDY, check, dump, provenance, roots
from nn_np import seed

PATH=STUDY/"runs/principle001"
D=8


def ridge(x,y,decay=.15):
    return np.linalg.solve(x.T@x+decay*np.eye(x.shape[1]),x.T@y)


def data(rng,beta,n,intervention=False):
    x=rng.normal(0,.7,(n,D))
    if intervention:
        x[:,-2:]=rng.choice([-1.25,1.25],(n,2))
    return x,x@beta+rng.normal(0,.07,n)


def core_proposal(fits,validation,rng):
    matrix=np.stack(fits)
    _,s,vt=np.linalg.svd(matrix,full_matrices=False)
    losses={}
    for k in (1,2,4,8):
        basis=vt[:k].T
        err=[]
        for fit,(x,y) in zip(fits,validation):
            err.append(float(np.square(x@basis@basis.T@fit-y).mean()))
        losses[k]=float(np.mean(err))+.005*k
    rank=min(losses,key=losses.get)
    return vt[:rank].T,rank,losses,s


def experiment(root,shared):
    check("principle",root)
    start=time.process_time()
    rng=np.random.default_rng(seed("bku-principle-world",root,shared))
    directions=np.linalg.qr(rng.normal(size=(D,D)))[0]
    def mechanism():
        n = 2 if shared else D
        return directions[:,:n]@rng.normal(0,1/np.sqrt(n),n)
    fits=[]; verify=[]
    for i in range(10):
        b=mechanism()
        x,y=data(rng,b,24)
        fits.append(ridge(x,y))
        verify.append(data(rng,b,24))
    learner=np.random.default_rng(seed("bku-principle-core",root))
    basis,rank,losses,s=core_proposal(fits,verify,learner)
    random=np.linalg.qr(learner.normal(size=(D,D)))[0][:,:rank]
    prior=np.mean(fits,axis=0)
    observations={}
    for budget in (4,8,16):
        observations[budget]=[]
    for problem in range(8):
        b=mechanism()
        x,y=data(rng,b,16)
        v,z=data(rng,b,96)
        u,w=data(rng,b,96,True)
        for budget in observations:
            tx,ty=x[:budget],y[:budget]
            models={"Raw":ridge(tx,ty),"Shared":basis@ridge(tx@basis,ty),
                    "Random":random@ridge(tx@random,ty),"Prior":prior+ridge(tx,ty-tx@prior)}
            observations[budget].append({k:{"new":float(np.square(v@c-z).mean()),"intervention":float(np.square(u@c-w).mean())}
                                           for k,c in models.items()})
    return {"root":root,"shared":shared,"chosen_rank":rank,"source_selection_losses":losses,"singular_values":s.tolist(),
            "basis":basis.tolist(),"source_observations":480,"target_curves":observations,
            "cpu":time.process_time()-start}


if __name__=="__main__":
    records=[experiment(r,s) for r in roots("principle") for s in (False,True)]
    dump(PATH/"raw.json",records)
    dump(PATH/"provenance.json",provenance("principle001","separate", [STUDY/"src/principle_bku.py",STUDY/"src/common_bku.py",LUK/"src/nn_np.py"]))
    print(len(records))
