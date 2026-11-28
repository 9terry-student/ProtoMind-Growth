"""W2-only diagnosis of the independently trained Blocked model on all observed roots."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import torch
from audit_raw import B, RAW, ROOTS, load
from diagnose_branches import query_parts


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    for n in ('raw','source','out'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    with a.raw.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==RAW
    sys.path.insert(0,str(a.source))
    import unified as u
    import eval_r41 as ev
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    result={}
    with ZipFile(a.raw) as z:
        for root in ROOTS:
            r=[]
            d=load(z,f'eval_data/W2_{root}.pt')
            for window in (0,20,40,80):
                m=u.make(B).eval()
                m.load_state_dict(load(z,f'jobs/W2_{root}_{B}/w{window}_theta.pt'))
                v=[]
                for g in range(3):
                    b,di=m.adapt(d['S'][g])
                    full,k1,k2,p0,sup,logs,odds,so,entropy=query_parts(m,u,ev,b,d['Q'][g],d['A'][g])
                    y=d['Y'][g,...,0]
                    py=(y**2).mean()
                    v.append(dict(
                        ratios=[float((x-y).square().mean()/py) for x in (full,k1,k2)],
                        pred_rms=[float(x.square().mean().sqrt()) for x in (full,k1,k2)],
                        pred_cross=[float((x*y).mean()) for x in (full,k1,k2)],
                        k2_latent_entropy=float(entropy.mean()),
                        k1_support=float(sup.mean()),k1_prefix=float(p0.mean()),
                        K2_model_prob=b.log_weights2.exp().mean(0).tolist(),
                        logp=logs.mean((0,1)).tolist()))
                r.append(dict(window=window,gen=v))
            result[root]=r
    a.out.write_bytes((json.dumps(result,indent=2,allow_nan=False)+'\n').encode())


if __name__=='__main__':main()
