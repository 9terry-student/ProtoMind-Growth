"""CPU predictive memory, history competitors and live runtime state interventions."""
from dataclasses import dataclass
from time import process_time_ns

import numpy as np
import torch
from torch import nn

from world import FAMILIES, factual_rows, hidden_signal, masked_inputs, state_world

POLES = np.array([.0, .45, .78, .91, .97, .993, 1.0])
SCALE = .25
CH = 8


def bias(x):
    return np.c_[np.ones(len(x)), x]


def ridge(x, y, penalty=.3, center=None):
    rhs = x.T @ y
    if center is not None:
        rhs += penalty * center
    return np.linalg.solve(x.T @ x + penalty*np.eye(x.shape[-1]), rhs)


def mse(q, y):
    return float(np.mean((q-y)**2)/SCALE)


def padded(items):
    lengths = np.array([len(x) for x in items])
    out = np.zeros((len(items), max(lengths), items[0].shape[-1]))
    for i,x in enumerate(items):
        out[i,:len(x)] = x
    return out, lengths


def bank(items):
    x, lengths = padded(items)
    out = np.zeros((len(items),len(POLES),x.shape[-1]))
    for i in range(x.shape[1]):
        active = i < lengths
        out[active] = out[active] * POLES[None,:,None] + x[active,i,None,:]
    return out


@dataclass
class Compact:
    poles: np.ndarray
    loading: np.ndarray
    head: np.ndarray
    live: np.ndarray

    @classmethod
    def fit(cls, x, y, random=None):
        banked = bank(x)
        current = np.array([r[-1,:4] for r in x])
        base = bias(current)
        poles, weights = [], []
        for _ in range(2):
            residual = y - base @ ridge(base, y, .3)
            if random is None:
                # Profile exact source-fit errors for candidate forgetting times.
                coef = np.array([ridge(c,residual,.7) for c in banked.transpose(1,0,2)])
                pred = np.einsum("npc,pc->np", banked, coef)
                score = -np.mean((pred-residual[:,None])**2,axis=0)
                if poles:
                    score[np.isin(POLES,poles)] = -np.inf
                ix = int(np.argmax(score))
                axis = coef[ix]
            else:
                ix = 6 if not poles else 4
                axis = random.normal(size=CH)
            axis /= max(np.linalg.norm(axis),1e-10)
            weights.append(axis)
            poles.append(POLES[ix])
            base = np.c_[base, banked[:,ix] @ axis]
        return cls(np.array(poles),np.stack(weights),ridge(base,y,.3),np.zeros(2))

    def recurrence(self, values, start=None):
        # Persist only the learned scalar states, with no stored past observations.
        live = np.zeros(len(self.poles)) if start is None else start.copy()
        for u in values:
            live = self.poles*live + self.loading @ u
        return live

    def features(self, items, mode="actual", random=None):
        z = []
        for i, x in enumerate(items):
            cut = len(x)-5
            if mode=="actual":
                state = self.recurrence(x)
            elif mode=="recent32":
                state = self.recurrence(x[-32:])
            elif mode=="flat":
                j = np.arange(len(x)-1,-1,-1)
                state = np.sum((x @ self.loading.T)*(self.poles[None,:]**j[:,None]),axis=0)
            else:
                original = self.recurrence(x[:cut])
                if mode=="reset":
                    start = np.zeros_like(original)
                elif mode=="replace":
                    replacement = items[i^1] if len(items)%2==0 else items[(i+1)%len(items)]
                    start = self.recurrence(replacement[:cut])
                else:
                    v = random.normal(size=len(original))
                    start = np.linalg.norm(original)/max(np.linalg.norm(v),1e-10)*v
                self.live = start.copy()
                state = self.recurrence(x[cut:],self.live)
                if mode=="restored":
                    self.live = np.asarray(original.tolist())
                    state = self.recurrence(x[cut:],self.live)
            z.append(state)
        return bias(np.c_[np.array([r[-1,:4] for r in items]), z])

    def snapshot(self):
        return {"poles":self.poles.tolist(),"loading":self.loading.tolist(),"head":self.head.tolist(),"live":self.live.tolist()}

    @classmethod
    def restore(cls, data):
        return cls(*(np.array(data[k]) for k in ("poles","loading","head","live")))


class SourceGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru=nn.GRU(CH,12,batch_first=True)
        self.head=nn.Linear(12+4,1)

    def representation(self,x,n):
        h,_=self.gru(x)
        i=torch.arange(len(x))
        return torch.cat((h[i,n-1],x[i,n-1,:4]),dim=1)

    def forward(self,x,n):
        return self.head(self.representation(x,n)).flatten()


def window(items,n):
    out=[]
    for x in items:
        h=x[-n:]
        raw=np.pad(h,((n-len(h),0),(0,0)))
        width=np.arange(len(h)-1,-1,-1)
        pooled=np.r_[h.sum(axis=0), (.97**width)@h, (.85**width)@h]
        out.append(np.r_[raw.ravel()*.34,pooled, np.linalg.norm(h[:,:3],axis=0),len(h)*.04])
    return bias(np.array(out))


def kernel(x,x2):
    lin = x @ x2.T
    sq = (x*x).sum(1)[:,None]+(x2*x2).sum(1)-2*lin
    return lin + .75*np.exp(-sq.clip(0,None)/8)


def direct(train,y,mode):
    if mode=="full_prefix":
        x=bias(np.c_[bank(train).reshape(len(train),-1),np.array([r[-1,:4] for r in train])])
    else:
        width=int(mode[6:]) if mode.startswith("window") else 96
        x=window(train,width)
    if mode=="kernel":
        q=kernel(x,x)
        w=np.linalg.solve(q+.26*np.eye(len(x)),y)
        used=x.nbytes
    else:
        w=x.T @ np.linalg.solve(x @ x.T+.24*np.eye(len(x)),y)
        used=x.shape[1]*8
    return w,x if mode=="kernel" else None,used


def run(root,family):
    ancestry,new,shots,paired,env=state_world(root,family)
    target=new+paired
    y=np.array([a[2][-1] for a in ancestry])
    y2=np.array([a[2][-1] for a in target])
    signal=np.array([hidden_signal(a) for a in paired]).reshape(-1,2)
    random=lambda tag: np.random.default_rng(np.random.SeedSequence([root,FAMILIES.index(family),tag]))
    tables={}
    for mode in ("learned","observation_only","action_shuffle","random_state"):
        tick=process_time_ns()
        acts=mode!="observation_only"
        rs=random(4203) if mode=="action_shuffle" else None
        tx=[masked_inputs(x,acts,rs) for x in ancestry]
        m=Compact.fit(tx,y,random(4204) if mode=="random_state" else None)
        core_cpu=process_time_ns()-tick
        tick=process_time_ns()
        ex=[masked_inputs(x,acts,rs) for x in target]
        estimates=m.features(ex)@m.head
        effect=(estimates[24:].reshape(-1,2)[:,0]-estimates[24:].reshape(-1,2)[:,1])
        truth=signal[:,0]-signal[:,1]
        pair_score=float(1-np.mean((effect-truth)**2)/max(np.mean(truth**2),.25))
        tables[mode]={"risk":mse(estimates[:24],y2[:24]),"pair_risk":mse(estimates[24:],y2[24:]),
                      "pair_score":pair_score,"predictions":estimates.tolist(), "source_cpu":core_cpu,
                      "eval_cpu":process_time_ns()-tick,"state":m.snapshot(),"live_bytes":m.live.nbytes}
    tx=[masked_inputs(a) for a in ancestry]
    ex=[masked_inputs(a) for a in target]
    for mode in ("window3","window8","window32","window96","kernel","full_prefix"):
        tick=process_time_ns()
        head,basis,n=direct(tx,y,mode)
        cpu=process_time_ns()-tick
        tick=process_time_ns()
        if mode=="full_prefix":
            h=bias(np.c_[bank(ex).reshape(len(ex),-1),np.array([r[-1,:4] for r in ex])])
        else:
            h=window(ex,int(mode[6:]) if mode.startswith("window") else 96)
        p=(kernel(h,basis) if basis is not None else h) @ head
        tables[mode]={"risk":mse(p[:24],y2[:24]),"pair_risk":mse(p[24:],y2[24:]),"predictions":p.tolist(),
                      "source_cpu":cpu,"eval_cpu":process_time_ns()-tick,"parameter_bytes_estimate":n}
    tick=process_time_ns()
    # Compute training separately from independent panel forwarding.
    # The training routine is split below so the evaluator never enters its meter.
    torch.manual_seed(root)
    gru=SourceGRU().cpu()
    x,n=padded(tx)
    v=torch.tensor(x,dtype=torch.float32)
    lengths=torch.tensor(n)
    label=torch.tensor(y,dtype=torch.float32)
    optimizer=torch.optim.AdamW(gru.parameters(),lr=.018)
    for _ in range(24):
        optimizer.zero_grad(set_to_none=True)
        loss=((gru(v,lengths)-label)**2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gru.parameters(),1.)
        optimizer.step()
    cpu=process_time_ns()-tick
    tick=process_time_ns()
    x,n=padded(ex)
    with torch.inference_mode():
        p=gru(torch.tensor(x,dtype=torch.float32),torch.tensor(n)).numpy()
    tables["history_gru"]={"risk":mse(p[:24],y2[:24]),"pair_risk":mse(p[24:],y2[24:]),
                           "predictions":p.tolist(),"source_cpu":cpu,"eval_cpu":process_time_ns()-tick,
                           "weights":{k:v.detach().tolist() for k,v in gru.state_dict().items()},
                           "parameter_bytes":sum(v.numel()*4 for v in gru.parameters())}
    m=Compact.restore(tables["learned"]["state"])
    actual=m.features(ex) @ m.head
    expect=Compact.restore(m.snapshot())
    assert np.allclose(expect.features(ex,"flat") @ m.head, actual, atol=1e-12,rtol=0)
    trajectories=[masked_inputs(a) for a in shots]
    adapt_y=np.array([a[2][-1] for a in shots])
    interventions={}
    for mode in ("actual","reset","recent32","replace","random","restored"):
        tick=process_time_ns()
        q=m.features(trajectories, mode,random(4205))
        coeff=ridge(q,adapt_y,1.0,m.head)
        cpu=process_time_ns()-tick
        tick=process_time_ns()
        inference=m.features(ex,mode,random(4205))@m.head
        fitted=expect.features(ex)@coeff
        interventions[mode]={"pair_risk":mse(inference[24:],y2[24:]),"target_risk":mse(fitted[:24],y2[:24]),
                             "direct_prediction":inference.tolist(),"fitted_prediction":fitted.tolist(),
                             "adapted_head":coeff.tolist(),"cpu":cpu,"eval_cpu":process_time_ns()-tick}
    assert interventions["actual"]["direct_prediction"] == interventions["restored"]["direct_prediction"]
    assert interventions["actual"]["adapted_head"] == interventions["restored"]["adapted_head"]
    # Online packet resume restores the ongoing state before consuming the suffix.
    saved=expect.snapshot()
    first=ex[0][:34]
    expect.live=expect.recurrence(first)
    at=expect.snapshot()
    restored=Compact.restore(at)
    assert np.array_equal(expect.recurrence(ex[0][34:],expect.live),
                          restored.recurrence(ex[0][34:],restored.live))
    return {"arms":tables,"interventions":interventions,"environment_cpu":env,
            "source":[factual_rows(x) for x in ancestry],"adapt":[factual_rows(x) for x in shots],
            "test":[factual_rows(x) for x in target],"evaluator_signal":signal.tolist(),
            "exact_alias":family in ("delay","variable","integrator","impossible"),
            "window_lower_bound":float(np.mean((signal[:,0]-signal[:,1])**2)/4/SCALE),
            "source_start_state":saved,"resume_state":at,"environment_restore":new[0][4]}


def battery(root):
    return {name:run(root,name) for name in FAMILIES}
