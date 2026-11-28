"""Factual-only selector. No evaluation means, targets, family, generation or law labels."""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import t

POOL = ("o_last","zero","BL1","K1","K2","Mix")
REG = 0.001


def disagreement(x):
    return np.ptp(x[...,3:],axis=-1)


def stack(x,y,w):
    row = w>0
    x,y,w = x[row],y[row],w[row]
    w = w/w.sum()
    H = x.T @ (w[:,None]*x)
    h = x.T @ (w*y)
    prior = np.full(x.shape[1],1/x.shape[1])
    def loss(b):
        d=b-prior
        return b@H@b-2*h@b+REG*(d@d)
    def grad(b): return 2*(H@b-h+REG*(b-prior))
    one = np.ones_like(prior)
    m=minimize(loss,prior,jac=grad,bounds=[(0.,1.)]*len(prior),
               constraints=({"type":"eq","fun":lambda b:b.sum()-1,"jac":lambda b:one},),
               method="SLSQP",options={"ftol":1e-12,"maxiter":300})
    if not m.success or abs(m.x.sum()-1)>1e-10:
        raise ArithmeticError(m.message)
    return m.x, int(m.nit)


def force_check(loss,w,mask):
    J=loss.shape[-1]
    ww=w*mask
    wrapped=ww[...,None]*loss
    global_r=wrapped.reshape(-1,J).sum(0)
    choice=int(3+np.argmin(global_r[3:]))
    by_root=wrapped.reshape((len(w),-1,J)).sum(1)
    Z=ww.reshape(len(w),-1).sum(1)
    n=int(np.count_nonzero(Z))
    if n!=len(w) or n<2:
        return choice,False,None,None,n
    un=by_root/Z[:,None]
    diff=un[:,choice]-un[:,2]
    upper=float(diff.mean()+t.ppf(1-.10/((J-3)*2),n-1)*diff.std(ddof=1)/np.sqrt(n))
    allowed=-.01*float(un[:,2].mean())
    return choice,upper<allowed,upper,allowed,n


def fit(x,y,w):
    assert x.shape[:-1]==y.shape==w.shape and x.shape[-1]==len(POOL)
    loss=(x-y[...,None])**2
    choice=int(np.argmin((w[...,None]*loss).reshape(-1,x.shape[-1]).sum(0)))
    z=disagreement(x)
    threshold=float(np.median(z))
    split=z>threshold
    gx,gn=stack(x.reshape(-1,x.shape[-1]),y.ravel(),w.ravel())
    cells=[]
    for i in range(2):
        mask=split==i
        beta,nit=stack(x[mask],y[mask],w[mask]) if w[mask].sum()>0 else (gx,0)
        selected,accept,upper,gate,n=force_check(loss,w,mask)
        cells.append(dict(beta=beta.tolist(),nit=nit,forced=selected,accepted=accept,
                          upper=upper,accept_cutoff=gate,valid_roots=n,training_views=int(mask.sum())))
    return dict(global_choice=choice,global_beta=gx.tolist(),global_nit=gn,threshold=threshold,cells=cells)


def apply(x,state):
    group=disagreement(x)>state["threshold"]
    ci=np.array([c["forced"] for c in state["cells"]])
    accept=np.array([c["accepted"] for c in state["cells"]])[group.astype(int)]
    force=np.take_along_axis(x,ci[group.astype(int),None],axis=-1)[...,0]
    context=(x*np.array([c["beta"] for c in state["cells"]])[group.astype(int)]).sum(-1)
    values={name:x[...,i] for i,name in enumerate(POOL)}
    values.update(uniform=x.mean(-1),hard=x[...,state["global_choice"]],stack=x@state["global_beta"],
                  contextual=context,forced_internal=force,defer=np.where(accept,force,x[...,2]))
    return values,group,accept
