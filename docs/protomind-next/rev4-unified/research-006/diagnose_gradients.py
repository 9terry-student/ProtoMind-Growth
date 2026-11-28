"""Local objective gradients on factual windows. No optimizer or parameter changes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import torch

from audit_raw import U,B,K2,ROOTS,RAW,load


def dot(x,y): return float(x@y)


def diagnose(m,sup,qry,u,blocked):
    joint=[]
    independent=[]
    aux=[]
    rho=[]
    parent=None
    # Only take derivatives with respect to the K2 slow parameters.
    for parameter in m.k1.parameters():
        parameter.requires_grad_(False)
    for s,q in zip(sup,qry):
        b,_=m.adapt(s,None if blocked else parent)
        lp,_,logs,post=m.query(b,q)
        ll=logs[...,1:].sum(1)
        kl=b.log_weights2
        joint.append(-lp.mean())
        independent.append(-torch.logsumexp(kl+ll,-1).mean()/q.size(1))
        aux.append(-torch.logsumexp(torch.log_softmax(kl[:,1:],-1)+ll[:,1:],-1).mean()/q.size(1))
        rho.append(float(post[...,0].detach().exp().mean()))
        parent=b.parent
    params=list(m.k2.parameters())
    actual=(torch.stack(joint)+.5*torch.stack(aux)).mean()
    isolated=(torch.stack(independent)+.5*torch.stack(aux)).mean()
    ga,gi=[torch.cat([x.reshape(-1) for x in torch.autograd.grad(loss,params,retain_graph=i==0)])
           for i,loss in enumerate((actual,isolated))]
    return dict(joint=float(actual.detach()),k2_only=float(isolated.detach()),joint_norm=float(ga.norm()),
                isolated_norm=float(gi.norm()),cos=dot(ga,gi)/(float(ga.norm()*gi.norm())+1e-300),
                component_along_isolated=dot(ga,gi)/(dot(gi,gi)+1e-300),
                difference_norm=float((ga-gi).norm()),k1_prefix_mass=rho)


def main():
    p=argparse.ArgumentParser()
    for k in ('raw','source','out'): p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    with a.raw.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==RAW
    sys.path.insert(0,str(a.source))
    import unified as u
    from pm_astra_next import worlds
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    rows=[]
    init=[]
    with ZipFile(a.raw) as z:
        # All W2 roots, one prespecified factual window (79). Including the
        # anomalous root and the other roots on the same diagnostic.
        for world in ('W1','W2'):
            for r in ROOTS:
                s,q=worlds.train_streams(world,r,79,4)
                hashval=hashlib.sha256(s.tobytes()+q.tobytes()).hexdigest()
                si,qi=torch.from_numpy(s),torch.from_numpy(q)
                nu=load(z,f'jobs/{world}_{r}_{U}/w0_theta.pt')
                k2=load(z,f'jobs/{world}_{r}_{K2}/w0_theta.pt')
                init.append(dict(family=world,root=r,unequal=[k for k,v in k2.items() if not torch.equal(v,nu[k])]))
                for arm in (U,B):
                    pre=f'jobs/{world}_{r}_{arm}/'
                    archived=json.loads(z.read(pre+'complete.json'))['records'][-1]['data_sha']
                    ws=(0,20,40,80) if world=='W2' else (0,80)
                    for w in ws:
                        model=u.make(arm).train()
                        model.load_state_dict(load(z,pre+f'w{w}_theta.pt'))
                        rows.append(dict(family=world,root=r,arm=arm,window=79,milestone=w,
                                         batch_bytes_match=hashval==archived,
                                         **diagnose(model,si,qi,u,arm==B)))
                print('gradient',world,r,flush=True)
    a.out.write_bytes((json.dumps(dict(results=rows,k2_initial_unequal=init,updates=0),indent=2,
                                 allow_nan=False)+'\n').encode())


if __name__=='__main__': main()
