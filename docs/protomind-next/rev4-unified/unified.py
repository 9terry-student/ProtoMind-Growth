"""CPU reference. Import after the authenticated Rev31 Stage B source is on sys.path."""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn.functional import logsigmoid
from pm_astra_next.baselines import make as old_make
from pm_astra_next.core import encode, nll

K1 = "N1_Rev31_EBOF"
R4 = "Rev4_LCEBOF"
KINDS = ("null", "transition", "base", "operator", "joint")
PRI1 = ((1/3, 1/3, 1/3), (1/6, 1/3, 1/6, 1/6, 1/6))
COARSE = (0, 1, 2, 4)


@dataclass(frozen=True)
class Parents:
    k1: dict
    k2_w: torch.Tensor  # [B,17]
    k2_rms: torch.Tensor  # [B]


@dataclass(frozen=True)
class Bundle:
    parent: Parents
    k2_state: torch.Tensor  # [B,M,3]
    k2_operator: torch.Tensor  # [B,M,17]
    k2_var: torch.Tensor  # [B,M]
    log_weights: torch.Tensor  # [B,J+M], J in {0,1}
    log_weights2: torch.Tensor  # [B,M]
    kinds: tuple
    has_k1: bool


def gaussian(mu, var, y):
    return -.5 * (math.log(2*math.pi) + var.log() + (y-mu).square()/var)


def log_filter(log_t, emission, open_loop=False, smooth=False):
    """Shapes [...,T,2,2]. Returns one-step log scores, past-only beliefs, xi."""
    potentials = log_t + emission
    alpha = torch.full_like(potentials[..., 0, 0, :], -math.log(2))
    alphas, scores = [alpha], []
    for step in potentials.unbind(-3):
        nxt = torch.logsumexp(alpha[..., :, None] + step, -2)
        z = torch.logsumexp(nxt, -1)
        scores.append(z)
        alpha = alphas[0] if open_loop else nxt - z[..., None]
        alphas.append(alpha)
    past = torch.stack(alphas[:-1], -2)
    if not smooth:
        return torch.stack(scores, -1), past, None
    beta = torch.zeros_like(alpha)
    xis = []
    for t in reversed(range(len(scores))):
        step = potentials[..., t, :, :] + beta[..., None, :]
        joint = alphas[t][..., :, None] + step
        norm = torch.logsumexp(joint.flatten(-2), -1)
        xis.append((joint-norm[..., None, None]).exp())
        beta = torch.log_softmax(torch.logsumexp(step, -1), -1)
    return torch.stack(scores, -1), past, torch.stack(xis[::-1], -3)


def qr_solve(design, target):
    q, r = torch.linalg.qr(design, mode="reduced")
    return torch.linalg.solve_triangular(r, q.mT @ target[..., None], upper=True)[..., 0], r


def canonical(w, rms):
    """Projective sign with scale-normalized forward representatives."""
    v = w / rms[:, None]
    scale = v.abs().amax(-1, keepdim=True)
    # First significant coefficient. Coefficients near this pivot or rounding
    # boundary still require an empirical strict gauge test.
    pivot = (v.abs() > scale * .5).to(torch.int64).argmax(-1, keepdim=True)
    v = torch.where(v.gather(-1, pivot) < 0, -v, v)
    return torch.round(v * 2**32) / 2**32


class LC(nn.Module):
    def __init__(self):
        super().__init__()
        dtype = torch.float64
        self.trans = nn.Sequential(nn.Linear(2, 8, dtype=dtype), nn.Tanh(), nn.Linear(8, 2, dtype=dtype))
        with torch.no_grad():
            for mod, gain in ((self.trans[0], .8), (self.trans[2], .5)):
                nn.init.xavier_uniform_(mod.weight, gain=gain)
                mod.bias.zero_()

        def parameter(x):
            return nn.Parameter(torch.tensor(x, dtype=dtype))
        self.gamma = parameter(0.)
        self.d = parameter([[-.12, -.12], [.12, .12]])
        self.m = parameter([[-.50, .50], [-.50, .50]])
        self.center = parameter([0., .5, 0.])
        self.log_freq = parameter([math.log(v) for v in (1.25, 2.2, 2.8, 4.2)])
        self.log_sigma = parameter(math.log(.025))
        self.log_lam = parameter([math.log(v) for v in (.5, .15, .06)])

    def link(self, x):
        g = self.gamma.sigmoid()
        t = x.tanh()
        return (1-g)*x+g*t, (1-g)+g*(1-t.square())

    def transition(self, o, a, strict=False):
        a = torch.zeros_like(a) if strict else a
        x = self.trans(torch.stack((o, a), -1))
        same, flip = logsigmoid(-x), logsigmoid(x)
        return torch.stack((torch.stack((same[...,0], flip[...,0]), -1),
                            torch.stack((flip[...,1], same[...,1]), -1)), -2)

    @staticmethod
    def state(o):
        return torch.stack((torch.ones_like(o), o, o.tanh()), -1)

    def basis(self, a):
        w = self.log_freq.clamp(-.5, 2.2).exp()
        t = (w[0]*a).tanh()
        return torch.stack((torch.ones_like(a), a, t, (w[1]*a).tanh(), t.square(),
                            (w[2]*a).sin(), (w[2]*a).cos(),
                            (w[3]*a).sin(), (w[3]*a).cos()), -1)

    @staticmethod
    def compile_basis(a):
        f = [torch.ones_like(a), a, a.square(), a**3]
        for k in range(1,7):
            x = k * math.pi/2 * a
            f.extend((x.sin(), x.cos()))
        return torch.stack([*f, (2.5*a).tanh()], -1)

    def features(self, a, op, kind):
        cols = []
        if kind in ("base","joint"):
            cols.append(self.basis(a))
        if kind in ("operator","joint"):
            u = 3 * ((self.compile_basis(a) * op[:,None,:]).sum(-1)/3).tanh()
            cols.append(torch.stack((torch.ones_like(a), u, (2*u).tanh(), u.square(), u*a), -1))
        return torch.cat(cols,-1) if cols else a[...,None][:,:,:0]

    def fit(self, s, op, kind, steps, no_smooth):
        o,a,y = s.unbind(-1)
        x = torch.cat((self.state(o), self.features(a,op,kind)), -1)
        precision = self.log_lam.clamp(-6,3).exp()
        nb = 9 if kind in ("base","joint") else 0
        no = 5 if kind in ("operator","joint") else 0
        # Derivative-envelope weights on the fixed action domain [-1,1].
        w = self.log_freq.clamp(-.5,2.2).exp()
        mult = 1 + torch.stack((w[0]*0, w[0]*0+1, w[0], w[1], 2*w[0], w[2], w[2], w[3], w[3])).square()
        lam = torch.cat((precision[0].expand(3), precision[1]*mult[:nb], precision[2].expand(no)))
        if no_smooth:
            lam = torch.cat((precision[0].expand(3), precision[1].expand(nb), precision[2].expand(no)))
        center = torch.cat((self.center, x.new_zeros(nb+no)))
        start = center.new_zeros((4 if nb+no else 1, len(center)))
        if nb+no:
            linear = 3+(2 if nb else 1)
            square = 3+(4 if nb else 3)
            start[0,linear], start[1,linear] = .8,-.8
            start[2,square], start[3,square] = .8,-.8
            start[2,3], start[3,3] = -.4,.4
        weights = (center+start[:,None,:]).expand(-1,len(s),-1)
        residual_var = self.log_sigma.clamp(math.log(.015),math.log(.045)).exp().square()
        lt = self.transition(o,a,kind=="null")
        def pieces(z, beta, var):
            main = (z[None,:,:,:3]*beta[...,None,:3]).sum(-1)
            signal = (z[None,:,:,3:]*beta[...,None,3:]).sum(-1)
            mu,gp = self.link(main[...,None,None] + self.d + self.m*signal[...,None,None])
            res = y[...,None,None]-mu
            ll, _, xi = log_filter(lt, gaussian(mu,var,y[...,None,None]), smooth=True)
            # Factorized weighted rows preserve the exact Gauss–Newton equations.
            f0 = z[...,None,None,:3].expand(*z.shape[:2],2,2,3)
            f1 = z[...,None,None,3:]*self.m[...,None]
            jf = torch.cat((f0,f1),-1)
            scale = (xi / var).clamp_min(1e-300).sqrt()
            design = (jf * (scale*gp)[...,None]).flatten(-4,-2)
            target = (scale * res).flatten(-3)
            return ll, xi, res, design, target

        for t in range(steps):
            idx = list(range(3))
            idx += ([3+i for i in COARSE] if not no_smooth and t < steps//2 else list(range(3,3+nb))) if nb else []
            idx += list(range(3+nb,3+nb+no))
            z = x[...,idx]
            beta = weights[...,idx]
            selected = lam[idx]
            vit = residual_var * (4 if t==0 else 2 if t==1 else 1)
            _,_,_,design,target = pieces(z,beta,vit)
            penalty = torch.diag(selected.sqrt()).expand(*beta.shape[:-1],-1,-1)
            step,_ = qr_solve(torch.cat((design,penalty),-2),
                              torch.cat((target,(center[idx]-beta)*selected.sqrt()),-1))
            weights = torch.zeros_like(weights).index_copy(-1,torch.tensor(idx,device=s.device),beta+.85*step)

        _,xi,res,_,_ = pieces(x,weights,residual_var)
        var = residual_var + (xi*res.square()).sum((-1,-2)).mean(-1)
        ll,_,_,design,_ = pieces(x,weights,var[...,None,None,None])
        penalty = torch.diag(lam.sqrt()).expand(*weights.shape[:-1],-1,-1)
        _, r = torch.linalg.qr(torch.cat((design,penalty),-2), mode="reduced")
        score = ll.sum(-1) - .5*(lam*(weights-center).square()).sum(-1)
        score = score + .5*lam.log().sum() - r.diagonal(dim1=-2,dim2=-1).abs().log().sum(-1)
        winner = near_argmax(score.mT)
        b = torch.arange(len(s),device=s.device)
        return weights[winner,b], var[winner,b], score[winner,b], winner

    def seal(self, w, op, kind):
        a = torch.linspace(-1,1,32,dtype=w.dtype,device=w.device).expand(len(w),-1)
        x = self.features(a,op,kind)
        y = (x * w[:,None,3:]).sum(-1)
        psi = self.compile_basis(a)
        e = torch.eye(17,dtype=w.dtype,device=w.device).expand(len(w),-1,-1)
        coeff,_ = qr_solve(torch.cat((psi,1e-3*e),-2),torch.cat((y,torch.zeros_like(e[:,:,0])),-1))
        fitted = (psi*coeff[:,None,:]).sum(-1)
        return coeff,(fitted-y).square().mean(-1)

    def emissions(self, o, a, ws, wc):
        u = (self.compile_basis(a)*wc[:,None,:]).sum(-1)
        main = (self.state(o)*ws[:,None,:]).sum(-1)
        return self.link(main[...,None,None] + self.d + self.m*u[...,None,None])[0]


def near_argmax(scores):
    """Smallest index within the fixed roundoff band of the max log score."""
    return (scores >= scores.amax(-1,keepdim=True)-1e-9).to(torch.int64).argmax(-1)


class Unified(nn.Module):
    def __init__(self, has_k1=True):
        super().__init__()
        self.k1 = old_make(K1,torch.float64) if has_k1 else None
        self.k2 = LC()

    def adapt(self, s, parent=None, no_smooth=False):
        has_k1 = self.k1 is not None
        k1_bundle = {}
        scores = []
        k1_diagnostics = {}
        p1 = None if parent is None else parent.k1 or None
        if has_k1:
            k1_bundle,d,_ = self.k1.adapt(s,p1)
            k1_diagnostics = {key:d[key] for key in ('rank','virt_mse')}
            logprior = s.new_tensor(PRI1[int(p1 is not None)]).log()
            scores.append(torch.logsumexp(d['lml']+logprior,-1))
        zero = s.new_zeros((len(s),17))
        available = (s.new_zeros(len(s),dtype=torch.bool) if parent is None
                     else (parent.k2_w != 0).any(-1))
        op = zero if parent is None else canonical(parent.k2_w.detach(), parent.k2_rms.detach())
        kinds = KINDS if bool(available.any()) else KINDS[:3]
        states, comps, var, logits, winners, errors, teachers = [],[],[],[],[],[],[]
        for kind in kinds:
            w,v,logit,j = self.k2.fit(s,op,kind,8 if self.training else 12,no_smooth)
            coeff,error = self.k2.seal(w,op,kind)
            states.append(w[:,:3]); comps.append(coeff); var.append(v); errors.append(error)
            teachers.append(w)
            logits.append(logit); winners.append(j)
        l2 = torch.stack(logits,-1)
        prior = s.new_tensor([1/3,1/3,1/3,0.,0.]).expand(len(s),-1).clone()
        if len(kinds)==5:
            prior[available,2:] = 1/9
        safe = prior[:,:len(kinds)].clamp_min(1e-300).log()
        l2 = (l2+safe).masked_fill(prior[:,:len(kinds)]==0,-torch.inf)
        coef = torch.stack(comps,1)
        winner = near_argmax(l2)
        bi = torch.arange(len(s),device=s.device)
        exported = coef[bi,winner]
        grid = torch.linspace(-1,1,32,dtype=s.dtype,device=s.device)
        rms = ((exported @ self.k2.compile_basis(grid).mT).square().mean(-1)+1e-4).sqrt()
        logall = torch.log_softmax(torch.cat((torch.stack(scores,-1),l2),-1) if scores else l2,-1)
        b = Bundle(Parents(k1_bundle,exported,rms),torch.stack(states,1),coef,torch.stack(var,-1),
                   logall,torch.log_softmax(l2,-1),kinds,has_k1)
        return b, dict(null_mass=logall[:,int(has_k1)].exp(), start=torch.stack(winners,-1),
                       promoted=winner, model_scores=l2, k1=k1_diagnostics,
                       k2_virtual_mse=torch.stack(errors,-1), k2_teacher=tuple(teachers))

    def query(self, b, trace, alternate=None, open_loop=False):
        o,a,y = trace.unbind(-1)
        lls, means, means_alt = [],[],[]
        if b.has_k1:
            h = encode(self.k1.gru,trace)
            mu,var = self.k1.predict(h,a,b.parent.k1)
            lls.append(-nll(mu,var,y)); means.append(mu)
            if alternate is not None:
                means_alt.append(self.k1.predict(h,alternate,b.parent.k1)[0])
        for i,kind in enumerate(b.kinds):
            strict = kind=="null"
            ws,wc = b.k2_state[:,i],b.k2_operator[:,i]
            var = b.k2_var[:,i,None,None,None]
            lt = self.k2.transition(o,a,strict)
            mu = self.k2.emissions(o,a,ws,wc)
            ll,past,_ = log_filter(lt,gaussian(mu,var,y[...,None,None]),open_loop=open_loop)
            lls.append(ll)
            means.append(((past[..., :,None]+lt).exp()*mu).sum((-1,-2)))
            if alternate is not None:
                alt_t = self.k2.transition(o,alternate,strict)
                alt_mu = self.k2.emissions(o,alternate,ws,wc)
                means_alt.append(((past[..., :,None]+alt_t).exp()*alt_mu).sum((-1,-2)))
        logs = torch.stack(lls,-1)
        past = torch.cat((torch.zeros_like(logs[:,:1]),logs.cumsum(1)[:,:-1]),1)
        post = torch.log_softmax(b.log_weights[:,None]+past,-1)
        logp = torch.logsumexp(post+logs,-1)
        eff = None if alternate is None else (post.exp()*(torch.stack(means,-1)-torch.stack(means_alt,-1))).sum(-1)
        return logp, eff, logs, post

    def window(self, sup, qry, arm=R4):
        p = None
        losses, bundles = [],[]
        for s,q in zip(sup,qry):
            b,_ = self.adapt(s,None if arm.endswith("_Blocked") else p,arm.endswith("_NoSmooth"))
            logp,_,logs,_ = self.query(b,q)
            active = 2 if b.has_k1 else 1  # remove strict null; keep transition-only
            w = torch.log_softmax(b.log_weights[:,active:],-1)
            k2_loss = -torch.logsumexp(logs[...,active:].sum(1)+w,-1).mean()/q.size(1)
            loss = -logp.mean() + .5*k2_loss
            if b.has_k1:
                loss = loss-.25*logs[...,0].mean()
            bundles.append(b)
            losses.append(loss)
            p = b.parent
        return torch.stack(losses).mean(),bundles


def make(arm):
    if arm in (K1,R4+"_K1Only","B006_Delta_NLL","Copy_Init"):
        return old_make(K1 if arm==R4+"_K1Only" else arm,torch.float64)
    return Unified(has_k1=arm!=R4+"_K2Only")


def optimizer(model):
    if not isinstance(model,Unified):
        return torch.optim.AdamW(model.parameters(),lr=.005,weight_decay=1e-4)
    groups = [{"params": model.k2.parameters(),"lr":.03}]
    if model.k1 is not None:
        groups.insert(0,{"params":model.k1.parameters(),"lr":.005})
    return torch.optim.AdamW(groups,weight_decay=1e-4)
