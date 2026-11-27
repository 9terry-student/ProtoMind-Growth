"""FP64 algebra for the Unified K1 branch. No evaluator or seed dependency."""
import math

import torch
from pm_astra_next.rev3 import Rev3
from pm_astra_next.core import dot
from pm_astra_next.baselines import make


class StableK1(Rev3):
    def sufficient(self, phi, y):
        # Preserve the support design through the immediate EBOF solve.
        return phi, y

    def posterior(self, state, active):
        phi, y = state
        a0, b0, s, b, bt, op = self.get_nig_hypers()
        specs = [(list(range(6)), s.expand(6))]
        specs += [(list(range(18)), torch.cat((s.expand(6), p.expand(12))))
                  for p in (b, bt)]
        probs = [1/3]*3
        if active:
            specs += [(list(range(6))+list(range(18,22)), torch.cat((s.expand(6),op.expand(4)))),
                      (list(range(22)),torch.cat((s.expand(6),bt.expand(12),op.expand(4))))]
            probs = [1/6,1/3,1/6,1/6,1/6]
        parts = [self._component(phi,y,idx,p,a0,b0) for idx,p in specs]
        L,W,S,V = [torch.stack(x,dim=1) for x in zip(*parts)]
        pi = (L+phi.new_tensor(probs).log()).softmax(1)
        w = (pi[:,:,None]*W).sum(1)
        delta = W-w[:,None,:]
        cov = (pi[:,:,None,None]*(S+delta[:,:,:,None]*delta[:,:,None,:])).sum(1)
        return w,(cov+cov.mT)*.5,(pi*V).sum(1),pi,L

    def _component(self, phi, y, idx, precision, a0, b0):
        ids = torch.tensor(idx,device=phi.device)
        x = phi.index_select(-1,ids)
        lam = precision+self.eps_chol
        eye = torch.eye(len(idx),device=phi.device,dtype=phi.dtype)
        penalty = (eye*lam.sqrt()).expand(len(phi),-1,-1)
        design = torch.cat((x,penalty),1)
        target = torch.cat((y,y.new_zeros(len(y),len(idx))),1)
        q,r = torch.linalg.qr(design,mode="reduced")
        w = torch.linalg.solve_triangular(r,q.mT@target[...,None],upper=True)[...,0]
        ri = torch.linalg.solve_triangular(r,eye.expand_as(r),upper=True)
        residual = target-(design@w[...,None])[...,0]
        an = a0 + .5*y.size(1)
        bn = b0 + .5*dot(residual,residual)
        scale = bn/(an-1)
        logdet = lam.log().sum()-2*r.diagonal(dim1=-2,dim2=-1).abs().log().sum(-1)
        score = (.5*logdet+a0*b0.log()-an*bn.log()+torch.lgamma(an)-torch.lgamma(a0)
                 -.5*y.size(1)*math.log(2*math.pi))
        basis = torch.eye(phi.size(-1),device=phi.device,dtype=phi.dtype).index_select(1,ids)
        cov = (basis@ri)
        return score,w@basis.T,(cov@cov.mT)*scale[:,None,None],scale


def make_unified_k1():
    """Initialize with native Rev31 theta and preserve the native RNG sequence."""
    native = make("N1_Rev31_EBOF",torch.float64)
    with torch.random.fork_rng(devices=[]):
        m = StableK1(dtype=torch.float64,eb_steps=native.eb_steps)
    m.load_state_dict(native.state_dict())
    return m
