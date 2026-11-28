"""Read-only branch predictions and interventions on already-observed R4-1 checkpoints."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import torch

from audit_raw import W, WORLDS, ROOTS, U, B, K1, K2, O, RAW, SPLITS, load

STEPS=(4,8,12,16,24)
METHODS=("unified","internal_k1","internal_k2","equal_branches","support_branch_weight",
         "prefix_map","oracle_binary","independent_k2","independent_k1","open_loop","trained_blocked")


def query_parts(m,u,ev,b,traces,alternate):
    """Compute separate exact density and action-contrast per structure."""
    count,probes,length,_=traces.shape
    t=traces.reshape(-1,length,3)
    alt=t[:,:,1].clone()
    alt[:,-1]=alternate.flatten()
    bb=ev.repeat(b,probes)
    o,a,y=t.unbind(-1)
    h=u.encode(m.k1.gru,t)
    mu,var=m.k1.predict(h,a,bb.parent.k1)
    logs=[-u.nll(mu,var,y)]
    effects=[mu[:,-1]-m.k1.predict(h,alt,bb.parent.k1)[0][:,-1]]
    states=[]
    for i,k in enumerate(bb.kinds):
        ws,wc=bb.k2_state[:,i],bb.k2_operator[:,i]
        lt=m.k2.transition(o,a,k=="null")
        mu=m.k2.emissions(o,a,ws,wc)
        var=bb.k2_var[:,i,None,None,None]
        ll,prior,_=u.log_filter(lt,u.gaussian(mu,var,y[...,None,None]))
        log_t_alt=m.k2.transition(o,alt,k=="null")
        mu_alt=m.k2.emissions(o,alt,ws,wc)
        log_prior=prior[:,-1,:,None]
        ef=((log_prior+lt[:,-1]).exp()*mu[:,-1]-(log_prior+log_t_alt[:,-1]).exp()*mu_alt[:,-1]).sum((-2,-1))
        effects.append(ef)
        logs.append(ll)
        states.append(prior[:,-1].exp())
    ll=torch.stack(logs,-1)
    eff=torch.stack(effects,-1)
    pre=bb.log_weights+ll[:,:-1].sum(1)
    post=pre.softmax(-1)
    branch_pre=post[:,0]
    base=bb.log_weights.exp()[:,0]
    rel=pre[:,1:].softmax(-1)
    e1,e2=eff[:,0],(rel*eff[:,1:]).sum(-1)
    full=(eff*post).sum(-1)
    scores=torch.stack((ll[:,-1,0],torch.logsumexp(rel.log()+ll[:,-1,1:],-1),
                        torch.logsumexp(torch.log_softmax(pre,-1)+ll[:,-1],-1)),-1)
    odds=pre[:,0]-torch.logsumexp(pre[:,1:],-1)
    supp=bb.log_weights[:,0]-torch.logsumexp(bb.log_weights[:,1:],-1)
    latent=torch.stack(states,1)
    ec=-torch.xlogy(latent,latent).sum(-1)
    latent_entropy=(rel*ec).sum(-1)
    shape=(count,probes)
    return [x.reshape(*shape,*x.shape[1:]) for x in
            (full,e1,e2,branch_pre,base,scores,odds,supp,latent_entropy)]


def summarize(pred,scores,y,post,support):
    e=(pred-y[...,None])**2
    a=(e[...,1]<e[...,2])
    b=(scores[...,0]>scores[...,1])
    r={}
    for name,sl in SPLITS.items():
        tt=e[:,sl]
        target=y[:,sl]
        pp=post[:,sl]
        ss=support[:,sl]
        report=dict(mse=tt.mean((0,1)).tolist(),zero=float((target**2).mean()),
                    mean_logp=scores[:,sl].mean((0,1)).tolist(),
                    mean_k1_prefix=float(pp.mean()),mean_k1_support=float(ss.mean()),
                    k1_effect_wins=float(a[:,sl].mean()),k1_density_wins=float(b[:,sl].mean()),
                    density_effect_rank_agreement=float((a[:,sl]==b[:,sl]).mean()),
                    effect_reliability_brier_prefix=float(((pp-a[:,sl])**2).mean()),
                    effect_reliability_brier_support=float(((ss-a[:,sl])**2).mean()),
                    k1_effect_win_rate_when_prefix_prefers_it=float(a[:,sl][pp>.5].mean()) if (pp>.5).any() else None,
                    k1_prefix_majority=float((pp>.5).mean()))
        r[name]=report
    return r


def auc_mse(t): return np.tensordot(W,t,axes=(0,0))


def parent_predict(m,ev,inputs,d):
    out={}
    for g,ps in inputs.items():
        for name,p in ps.items():
            es=[]
            for t in STEPS:
                b,_=m.adapt(d['S'][g,:,:t],p)
                pred,lp,*_=ev.get_prediction(m,b,d['Q'][g],d['A'][g],U)
                y=d['Y'][g,...,0]
                es.append((pred-y).square().mean(-1).numpy())
            e=np.stack(es)
            out[f'G{g+1}_{name}']=dict(all=float(auc_mse(e).mean()),
                                   aligned=float(auc_mse(e[:,:8]).mean()),
                                   opposite=float(auc_mse(e[:,8:]).mean()))
    return out


def archived_paths(x):
    result={}
    for group in (x['paths'],x['branch_controls']['paths']):
        for k,v in group.items():
            e=v['metrics'][...,0].numpy()
            vals={name:float(auc_mse((v['metrics'] if name=='All' else v['metrics_split'][name])[...,0].numpy()).mean()) for name in SPLITS}
            result[k]=dict(**vals,aligned=float(auc_mse(e[:,:8]).mean()),
                           opposite=float(auc_mse(e[:,8:]).mean()))
    return result


def diag_snapshot(m,d,record,blocked):
    y=d['Y'][...,0]
    e=record['raw'][...,4]
    pred=e[:,-1]
    mse=(pred-y).square().mean((-2,-1))
    result=dict(zeros=y.square().mean((-2,-1)).tolist(),t24_mse=mse.tolist(),
                t24_pred_rms=pred.square().mean((-2,-1)).sqrt().tolist(),
                t24_cross=(pred*y).mean((-2,-1)).tolist(),
                trajectories=[], parameters={n:v.detach().tolist() for n,v in m.k2.named_parameters() if not n.startswith('trans')})
    parent=None
    for g,row in enumerate(record['diagnostics']):
        b,f=m.adapt(d['S'][g],None if blocked else parent)
        parent=b.parent
        o,a,_=d['S'][g].unbind(-1)
        basis=m.k2.basis(a)
        vals=torch.linalg.svdvals(basis)
        p=b.log_weights.exp()[:,0]
        grid=torch.linspace(-1,1,32,dtype=torch.float64)
        export=parent.k2_w@m.k2.compile_basis(grid).mT
        result['trajectories'].append(dict(
            latent_model_prob=b.log_weights2.exp().mean(0).tolist(),
            support_k1=float(p.mean()),prefix_k1=float(row[-1]['query_log_weights'][...,0].exp().mean()),
            latent_choice=Counter(f['promoted'].tolist()),starts=[dict(Counter(c.tolist())) for c in f['start'].mT],
            heldout_k2=float(row[-1]['k2_heldout']['support_weighted'].mean()),
            heldout_k1=float(row[-1]['k1_heldout'].mean()),
            virtual_k2=float(f['k2_virtual_mse'].mean()),
            compiled_effect_rms=float(export.square().mean().sqrt()),
            basis_smin_median=float(vals[:,-1].median()),
            flips=[m.k2.transition(o.new_tensor(0.),o.new_tensor(ax)).exp().tolist() for ax in (-.8,0,.8)],
            variance=[float(b.k2_var[:,j].mean()) for j in range(b.k2_var.size(1))]))
    return result


@torch.no_grad()
def analyze(z,u,ev,world,root,out):
    d=load(z,f'eval_data/{world}_{root}.pt')
    D={a:load(z,f'jobs/{world}_{root}_{a}/w80_raw.pt') for a in (U,B,K1,K2,O)}
    m=u.make(U).eval()
    m.load_state_dict(load(z,f'jobs/{world}_{root}_{U}/w80_theta.pt'))
    n=u.make(B).eval()
    n.load_state_dict(load(z,f'jobs/{world}_{root}_{B}/w80_theta.pt'))
    s,q,alt,y=(d[n] for n in ('S','Q','A','Y'))
    y=y[...,0]
    summary=[]
    rich=[]
    replay=[]
    p=None
    keep=[]
    for g in range(3):
        per_t=[]
        for i,t in enumerate(STEPS):
            b,_=m.adapt(s[g,:,:t],p)
            ef,e1,e2,post,support,logs,odds,supp,ent=query_parts(m,u,ev,b,q[g],alt[g])
            err=float((ef-D[U]['raw'][g,i,...,4]).abs().max())
            log_err=float((logs[...,2]-D[U]['raw'][g,i,...,5]).abs().max())
            replay.append(dict(g=g+1,T=t,effect=err,logp=log_err))
            e_oracle=torch.where((e1-y[g]).square()<(e2-y[g]).square(),e1,e2)
            predictions=torch.stack((ef,e1,e2,(e1+e2)*.5,support*e1+(1-support)*e2,
                                     torch.where(post>.5,e1,e2),e_oracle,
                                     *(D[a]['raw'][g,i,...,4] for a in (K2,K1,O,B))),-1)
            per_t.append(summarize(predictions.numpy(),logs.numpy(),y[g].numpy(),post.numpy(),support.numpy()))
            rich.append(dict(effect=predictions.numpy(),logp=logs.numpy(),support_logodds=supp.numpy(),
                             prefix_logodds=odds.numpy(),latent_entropy=ent.numpy(),
                             zero=y[g].numpy(),official_logp=D[U]['raw'][g,i,...,5].numpy()))
        summary.append(per_t)
        p=b.parent
        keep.append(p)
    p1=keep[0]
    only_k1=u.Parents(p1.k1,torch.zeros_like(p1.k2_w),p1.k2_rms)
    only_k2=u.Parents({},p1.k2_w,p1.k2_rms)
    new=parent_predict(m,ev,{1:dict(K1_parent_only=only_k1,K2_parent_only=only_k2)},d)
    saved=archived_paths(D[U])
    details={a:[] for a in (U,B)}
    if world=='W2':
        for arm,model in [(U,m),(B,n)]:
            for w in (0,20,40,80):
                model.load_state_dict(load(z,f'jobs/{world}_{root}_{arm}/w{w}_theta.pt'))
                d0=D[arm] if w==80 else load(z,f'jobs/{world}_{root}_{arm}/w{w}_raw.pt')
                details[arm].append(diag_snapshot(model,d,d0,arm==B))
    raw={k:np.stack([r[k] for r in rich]).reshape(3,5,*rich[0][k].shape) for k in rich[0]}
    np.savez_compressed(out/f'{world}_{root}_arrays.npz',**raw)
    result=dict(world=world,root=root,methods=METHODS,summary=summary,new_parent_controls=new,
                archived_controls=saved,w2_snapshots=details,replay_diff=replay)
    (out/f'{world}_{root}.json').write_bytes((json.dumps(result,indent=2,allow_nan=False)+'\n').encode())
    print('diagnosed',world,root,flush=True)


def main():
    p=argparse.ArgumentParser()
    for n in ('raw','source','out'): p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1)
    a=p.parse_args()
    assert 0<=a.shard<a.shards
    with a.raw.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==RAW
    sys.path.insert(0,str(a.source))
    import unified as u
    import eval_r41 as ev
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    a.out.mkdir(exist_ok=True,parents=True)
    with ZipFile(a.raw) as z:
        for world,root in list((f,r) for r in ROOTS for f in WORLDS)[a.shard::a.shards]:
            analyze(z,u,ev,world,root,a.out)


if __name__=='__main__': main()
