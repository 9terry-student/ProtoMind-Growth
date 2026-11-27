"""Replay only verified observed engineering data. No experiment launcher calls."""
from argparse import ArgumentParser
from dataclasses import replace
from decimal import Decimal, localcontext
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import types

import torch

LIMIT=1e-12


def gap(a,b):
    return float((a-b).abs().max())


def high_precision(past_weight, log_scores):
    # Evaluation oracle for rounding of the combinator only. Input model
    # scores are already computed, so this cannot recover upstream precision.
    with localcontext() as c:
        c.prec=70
        pos=[i for i,x in enumerate(past_weight) if math.isfinite(x)]
        w=[Decimal.from_float(past_weight[i]) for i in pos]
        scores=[[Decimal.from_float(x[i]) for i in pos] for x in log_scores]
        prefix=[x+sum(s[j] for s in scores[:-1]) for j,x in enumerate(w)]
        def lse(v):
            m=max(v)
            return m+sum((x-m).exp() for x in v).ln()
        return lse([x+y for x,y in zip(prefix,scores[-1])])-lse(prefix)


def archived_prefix_oracle(data):
    # Perturb only the K1 likelihoods recorded by the original audit. For a
    # one-component shift x, logsumexp changes by log(1+p*(exp(x)-1)).
    with localcontext() as ctx:
        ctx.prec=70
        acc=sum(map(Decimal.from_float,data['K1_prefix_logp_differences']))
        now=Decimal.from_float(data['K1_current_logp_difference'])
        pre=Decimal.from_float(data['base_prior_posterior_before_y'][0])
        post=Decimal.from_float(data['base_posterior_after_y'][0])
        def change(p,x):
            return (1+p*(x.exp()-1)).ln()
        return dict(k1_prefix_sum=float(acc),prefix_only=float(change(post,acc)-change(pre,acc)),
                    prefix_and_current=float(change(post,acc+now)-change(pre,acc)))


def query(u,ev,m,b,q,a):
    n,p,t,_=q.shape
    x=q.reshape(n*p,t,3)
    alt=x[...,1].clone()
    alt[:,-1]=a.flatten()
    bv=ev.repeat(b,p)
    logp,e,ls,post=m.query(bv,x,alt)
    return logp,e,ls,post,bv.log_weights


@torch.no_grad()
def frozen_failure(u,ev,patch,raw):
    d=torch.load(raw/'eval_data/W2_270001.pt',weights_only=True)
    p=raw/'jobs/W2_270001_Rev4_LCEBOF'
    cp=torch.load(p/'checkpoint.pt',weights_only=True)
    evidence=torch.load(p/'w4_primary_raw.pt',weights_only=True)
    recorded=evidence['gauge_raw']['G3']
    old=recorded['Related']['raw'][0,...,5]
    scaled=recorded['-7.0_both']['raw'][0,...,5]
    archived=dict(max_logp=gap(old,scaled),worst_pair=[float(old[8,22]),float(scaled[8,22])])
    g,T=2,4
    saved=u.Parents(**next(v['parent'] for v in evidence['gates'] if v['g']==3 and v['T']==4))
    s,q,a=d['S'][g,:,:T],d['Q'][g],d['A'][g]
    row=8*q.size(1)+22
    results={}
    for name in ('native','qr_residual'):
        m=u.make(u.R4).eval()
        if name=='qr_residual':
            m.k1=patch.make_unified_k1().eval()
        m.load_state_dict(cp['theta'])
        b,di=m.adapt(s,saved)
        lp,e,ls,_,w=query(u,ev,m,b,q,a)
        base=(lp,e,ls,w)
        rec={}
        for scale,rail in itertools.product((-7.,-2.5,.125,4.),('both','k1','k2')):
            z,dz=m.adapt(s,ev.scale_p(saved,scale,rail))
            l1,e1,s1,_,w1=query(u,ev,m,z,q,a)
            p0=high_precision(w[row].tolist(),ls[row].tolist())
            p1=high_precision(w1[row].tolist(),s1[row].tolist())
            rec[f'{scale}_{rail}']=dict(
                logp=gap(lp[:,-1],l1[:,-1]), effect=gap(e[:,-1],e1[:,-1]),
                worst_archived_row_logp_diff=float(l1[row,-1]-lp[row,-1]),
                worst_archived_row_precise_combiner_diff=float(p1-p0),
                k1_prefix_model_diff=gap(ls[:,:-1,0],s1[:,:-1,0]),
                k2_scores_equal=torch.equal(ls[...,1:],s1[...,1:]),
                start_same=torch.equal(di['start'],dz['start']),
                map_same=torch.equal(di['promoted'],dz['promoted']))
        results[name]=rec
        if name=='native':
            native_base=base
        else:
            results['nominal_drift']=dict(logp=gap(lp,native_base[0]),effect=gap(e,native_base[1]),
                k1_model_logp=gap(ls[...,0],native_base[2][...,0]))
    return archived,results


@torch.no_grad()
def controls(u,ev,patch,raw):
    rows={}
    for f in ('W1','W2'):
        d=torch.load(raw/'eval_data'/f'{f}_270001.pt',weights_only=True)
        cp=torch.load(raw/'jobs'/f'{f}_270001_Rev4_LCEBOF'/'checkpoint.pt',weights_only=True)
        all_preds={}
        for label in ('native','qr_residual'):
            m=u.make(u.R4).eval()
            if label=='qr_residual':
                m.k1=patch.make_unified_k1().eval()
            m.load_state_dict(cp['theta'])
            S,Q,A=(d[n] for n in ('S','Q','A'))
            p=m.adapt(S[0])[0].parent
            sham,rot,_=ev.make_shams(m,p,S[0])
            inputs={'Related':p,'Wrong':m.adapt(d['alt']['wrong'])[0].parent,
                    'Unrelated':m.adapt(d['alt']['unrelated'])[0].parent,
                    'Sham':sham,'Sham_OrthRot':rot}
            all_preds[label]={}
            for t in (4,24):
                for condition,par in inputs.items():
                    # Isolate the K1 difference while holding K2 parent fixed.
                    both=u.Parents(par.k1,p.k2_w,p.k2_rms)
                    b,_=m.adapt(S[1,:,:t],both)
                    lp,e,*_=query(u,ev,m,b,Q[1],A[1])
                    all_preds[label][t,condition]=e[:,-1],lp[:,-1]
        rows[f]=[]
        for (t,cond),value in all_preds['qr_residual'].items():
            diff_in_control=[gap(v,n) for v,n in zip(value,all_preds['native'][t,cond])]
            distance=[gap(v,n) for v,n in zip(value,all_preds['qr_residual'][t,'Related'])]
            orig_distance=[gap(v,n) for v,n in zip(all_preds['native'][t,cond],all_preds['native'][t,'Related'])]
            rows[f].append(dict(T=t,condition=cond,effect=distance[0],logp=distance[1],
                                native_effect=orig_distance[0],native_logp=orig_distance[1],
                                candidate_vs_native=dict(effect=diff_in_control[0],logp=diff_in_control[1])))
    return rows


def gradient_evidence(u,patch,raw):
    from pm_astra_next.core import encode,nll
    d=torch.load(raw/'eval_data/W2_270001.pt',weights_only=True)
    cp=torch.load(raw/'jobs/W2_270001_Rev4_LCEBOF/checkpoint.pt',weights_only=True)
    rows={}
    gradients={}
    for label in ('native','qr_residual'):
        m=u.make(u.R4)
        if label=='qr_residual':
            m.k1=patch.make_unified_k1()
        m.load_state_dict(cp['theta'])
        k=m.k1
        p1=k.adapt(d['S'][0,:2])[0]
        p2=k.adapt(d['S'][1,:2],p1)[0]
        p3=k.adapt(d['S'][2,:2,:4],p2)[0]
        q=d['Q'][2,:2,0]
        mu,var=k.predict(encode(k.gru,q),q[...,1],p3)
        loss=nll(mu,var,q[...,2]).mean()
        fields=('w_inline','s_rms','dw_c','db_c')
        names=[f'G{g}.{name}' for g in (1,2) for name in fields]+['theta.W_comp','theta.log_eta_eb']
        targets=[p[name] for p in (p1,p2) for name in fields]+[k.W_comp.weight,k.log_eta_eb]
        vals=torch.autograd.grad(loss,targets)
        assert all(v.isfinite().all() and v.abs().max()>0 for v in vals)
        gradients[label]=dict(zip(names,vals))
        rows[label]=dict(loss=float(loss.detach()),norms={n:float(v.norm()) for n,v in zip(names,vals)})
    rows['max_deltas']={n:gap(v,gradients['native'][n]) for n,v in gradients['qr_residual'].items()}
    return rows


@torch.no_grad()
def synthetic_k2(u,ev,patch,raw,boundary_data):
    d=torch.load(raw/'eval_data/W2_270001.pt',weights_only=True)
    cp=torch.load(raw/'jobs/W2_270001_Rev4_LCEBOF'/'checkpoint.pt',weights_only=True)
    w=torch.tensor(boundary_data['w'],dtype=torch.float64)
    rms=torch.tensor(boundary_data['rms'],dtype=torch.float64)
    out={}
    for label in ('native','qr_residual'):
        m=u.make(u.R4).eval()
        if label=='qr_residual':
            m.k1=patch.make_unified_k1().eval()
        m.load_state_dict(cp['theta'])
        S,Q,A=(d[n] for n in ('S','Q','A'))
        p=m.adapt(S[0])[0].parent
        p=u.Parents(p.k1,w.expand_as(p.k2_w).clone(),rms.expand_as(p.k2_rms).clone())
        q=ev.scale_p(p,-2.5,'k2')
        b,_=m.adapt(S[1,:,:4],p)
        bb,_=m.adapt(S[1,:,:4],q)
        lp,e,*_=query(u,ev,m,b,Q[1],A[1])
        pp,ee,*_=query(u,ev,m,bb,Q[1],A[1])
        out[label]=dict(canonical_gap=gap(u.canonical(p.k2_w,p.k2_rms),u.canonical(q.k2_w,q.k2_rms)),
                        effect=gap(e[:,-1],ee[:,-1]),logp=gap(lp[:,-1],pp[:,-1]))
    return out


def main():
    p=ArgumentParser()
    for k in ('source','raw','out','archived-prefix','r40-boundary'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    manifest=json.loads((a.raw/'manifest.json').read_bytes())['files']
    for e in manifest:
        b=(a.raw/e['path']).read_bytes()
        assert len(b)==e['bytes'] and hashlib.sha256(b).hexdigest()==e['sha256']
    if sys.platform=='win32':
        # Frozen evaluator imports resource but does not consult it here.
        sys.modules['resource']=types.ModuleType('resource')
    sys.path.insert(0,str(a.source.resolve()))
    import unified as u
    import eval_r41 as ev
    import stable_k1 as patch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    archived,res=frozen_failure(u,ev,patch,a.raw)
    result=dict(torch=str(torch.__version__),raw_files=len(manifest),archived=archived,replay=res,
                archived_k1_likelihood_only_high_precision=archived_prefix_oracle(json.loads(a.archived_prefix.read_bytes())),
                non_gauge=controls(u,ev,patch,a.raw),gradient=gradient_evidence(u,patch,a.raw),
                synthetic_k2=synthetic_k2(u,ev,patch,a.raw,json.loads(a.r40_boundary.read_bytes())['quantization_boundary']))
    a.out.write_bytes((json.dumps(result,indent=2,allow_nan=False)+'\n').encode())
    print(json.dumps({n:res[n]['-7.0_both'] for n in ('native','qr_residual')},indent=2))


if __name__=='__main__':
    main()
