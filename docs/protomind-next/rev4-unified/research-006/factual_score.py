"""Retrospective observable-score check. Existing action pair and factual y only
enter the score. True effects are read separately to measure its sampling error.
"""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from audit_raw import RAW, ROOTS, WORLDS, W, SPLITS, load


def observable(contrast,y,baseline):
    return contrast**2-4*contrast*(y-baseline)


def main():
    p=ArgumentParser()
    for n in ('raw','branch-dir','out'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    with a.raw.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==RAW
    torch.set_num_threads(1)
    report={}
    with ZipFile(a.raw) as z:
        for f in WORLDS:
            rows=[]
            for root in ROOTS:
                d=load(z,f'eval_data/{f}_{root}.pt')
                q=d['Q'].numpy()[:,None,:,:, -1,:]
                truth=d['Y'].numpy()[:,None,:,:,0]
                with np.load(a.branch_dir/f'{f}_{root}_arrays.npz') as state:
                    methods=state['effect']
                    post=1/(1+np.exp(-np.clip(state['prefix_logodds'],-700,700)))
                options={'internal_k1_vs_k2':(methods[...,1],methods[...,2]),
                         'unified_vs_internal_k2':(methods[...,0],methods[...,2])}
                groups={}
                for comp,(x,y) in options.items():
                    groups[comp]={}
                    diff=observable(x,q[...,2],q[...,0])-observable(y,q[...,2],q[...,0])
                    actual=(x-truth)**2-(y-truth)**2
                    for split,sl in SPLITS.items():
                        pr=np.einsum('t,gt->g',W,diff[...,sl].mean((-2,-1)))
                        ev=np.einsum('t,gt->g',W,actual[...,sl].mean((-2,-1)))
                        groups[comp][split]=dict(observable=pr.tolist(),evaluator_risk_delta=ev.tolist())
                rows.append(dict(root=root,groups=groups,k1_prefix_mass_by_gen_t=post.mean((-2,-1)).tolist()))
            report[f]=dict(roots=rows,means={c:{s:{k:np.mean([x['groups'][c][s][k] for x in rows],axis=0).tolist()
                        for k in ('observable','evaluator_risk_delta')} for s in SPLITS} for c in options})
    a.out.write_bytes((json.dumps(report,indent=2,allow_nan=False)+'\n').encode())


if __name__=='__main__':main()
