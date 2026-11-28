"""Research 006 read-only R4-1 archive verification. No model training."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import itertools
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np
import torch

RAW="0c804b79adcb8c2dd7e6095084ea2c9a7e3724f8aaafbaeea88c8a80ec65d70e"
SOURCE="daadbf95f41461db572c0342a0a3fcaa9e4f2827c46430e8b9935d350542a873"
ENV="1b8411e0222c4d441b2c954f27f816ba433749612b6164bd55fdfdefa98f6090"
APPROVAL="1b85f9fd19d7cda038d0104f882261da61d8e17c04f545abcc5788bfc0d2d3ee"
ROOTS=range(276001,276009)
WORLDS=("W1","W2")
U="Rev4_LCEBOF"
B,K1,K2,O,S=[U+"_"+s for s in ("Blocked","K1Only","K2Only","OpenLoop","NoSmooth")]
R,D,C="N1_Rev31_EBOF","B006_Delta_NLL","Copy_Init"
ARMS=(U,B,K1,K2,O,S,R,D,C)
W=np.array([2,4,4,6,4])/20
SPLITS={"All":slice(None),"In-Support":slice(None,None,2),"OOD":slice(1,None,2)}


def digest(b):
    return hashlib.sha256(b).hexdigest()


def load(z,name):
    return torch.load(io.BytesIO(z.read(name)),weights_only=True,map_location='cpu')


def eq(a,b):
    if torch.is_tensor(a): return torch.equal(a,b)
    if isinstance(a,dict): return a.keys()==b.keys() and all(eq(v,b[k]) for k,v in a.items())
    if isinstance(a,(tuple,list)): return len(a)==len(b) and all(eq(x,y) for x,y in zip(a,b))
    return a==b


def finite_tree(a):
    if torch.is_tensor(a): return bool(torch.isfinite(a).all())
    if isinstance(a,dict): return all(finite_tree(v) for v in a.values())
    if isinstance(a,(tuple,list)): return all(finite_tree(v) for v in a)
    return True


def recompute(a):
    y,f,p,v,h,ll,_=a.unbind(-1)
    err=h-y
    fe=(h-f).square().mean(-1)
    floor=(p+v).mean(-1)
    return torch.stack((err.square().mean(-1),y.square().mean(-1),-ll.mean(-1),
                        ((y*h)>0).double().mean(-1),fe,floor,fe-floor),-1)


def auc(t): return np.einsum('t,...t->...',W,t)


def paired(x,win=0,ci=False,margin=None):
    ix=np.random.Generator(np.random.PCG64(20261127)).integers(0,8,size=(100000,8))
    a,b,c=np.quantile(x[ix].mean(1),[.025,.95,.975])
    m=float(x.mean()); n=int(np.sum(x<0))
    return dict(differences=x.tolist(),mean=m,wins=n,CI95=[float(a),float(c)],upper95=float(b),
                passed=bool(b<margin if margin is not None else m<0 and n>=win and (not ci or c<0)))


def science(all_rows):
    verdict={}
    for f in WORLDS:
        gather=lambda arm:np.stack([all_rows[f,r,arm]['summary']['All'] for r in ROOTS])
        arr={a:gather(a) for a in ARMS}  # root,g,t,law,metric
        mse={a:x[...,0].mean(-1) for a,x in arr.items()}
        av={a:auc(x) for a,x in mse.items()}
        zero=arr[U][...,1].mean(-1)
        res={'C1':{},'C3':{},'C4b':{},'C5':{}}
        assert all(np.array_equal(x[...,1],arr[U][...,1]) for x in arr.values())
        for a in (U,B):
            x,y=mse[a][:,:,-1],mse[D][:,:,-1]
            den=zero[:,:,-1]
            ratio=x/den
            passed=((ratio<.5)&(x<y)).all() if f=='W2' else ((x.mean(0)<=.5*den.mean(0))&(x.mean(0)<y.mean(0))).all()
            res['C1'][a]=dict(ratio=ratio.tolist(),denominator=den.tolist(),mse=x.tolist(),baseline=y.tolist(),
                               pooled_ratio=(x.mean(0)/den.mean(0)).tolist(),passed=bool(passed))
        for key,ix in [('aligned',slice(0,8)),('opposite',slice(8,16))]:
            res['C3'][key]=paired(auc((arr[U][:,1,:,ix,0]-arr[B][:,1,:,ix,0]).mean(-1)),6,True)
        def path(key): return np.array([auc(all_rows[f,r,U]['paths'][key][...,0].mean(-1)) for r in ROOTS])
        for k in ('Blocked','Structurally-Wrong','Unrelated','Sham','Sham_OrthRot','Copy_Init'):
            other=av[C][:,1] if k=='Copy_Init' else path('G2_'+k)
            res['C4b'][k]=paired(path('G2_Related')-other,6 if f=='W2' else 0)
        for k in ('Blocked','K2_from_Blocked','ChildSwap_NonGauge','Unexperienced_Copy_K1'):
            res['C5'][k]=paired(path('G3_K2_from_Exact')-path('G3_'+k),7 if f=='W1' else 6)
        if f=='W1':
            name='W1_noninferiority'
            res[name]={f'G{g+1}':paired(av[U][:,g]-av[R][:,g],margin=.001) for g in range(3)}
        else:
            name='W2_ablation'
            res[name]={f'{a}_G{g+1}':paired(av[U][:,g]-av[a][:,g],8) for a in (K1,O) for g in range(3)}
        res['passed']=all(q['passed'] for group in res.values() for q in group.values())
        res['all_auc_by_root']={a:v.tolist() for a,v in av.items()}
        verdict[f]=res
    return verdict


def archive_provenance(z,path,parts):
    assert path.stat().st_size==1051736820
    with path.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==RAW
    joined=hashlib.sha256()
    for p in parts['parts']:
        h=hashlib.sha256()
        with (path.parent/p['name']).open('rb') as f:
            assert f.seek(0,2)==p['bytes']; f.seek(0)
            for b in iter(lambda:f.read(2**20),b''): h.update(b); joined.update(b)
        assert h.hexdigest()==p['sha256']
    assert joined.hexdigest()==RAW
    records=json.loads(z.read('manifest.json'))['files']
    names=set(z.namelist())
    assert len(names)==len(z.namelist()) and {x['path'] for x in records}==names-{'manifest.json'}
    assert len(records)==len(names)-1
    for r in records:
        b=z.read(r['path'])
        assert len(b)==r['bytes'] and digest(b)==r['sha256'],r['path']
    cfg=json.loads(z.read('RUN_CONFIG.json'))
    ap=json.loads(z.read('release/approval.json'))
    assert digest(z.read('release/approval.json'))==APPROVAL and cfg==json.loads(z.read('release/approved_plan.json'))
    assert cfg['roots']==list(ROOTS) and cfg['families']==list(WORLDS) and cfg['arms']==list(ARMS)
    h=digest(json.dumps(cfg['environment'],sort_keys=True,separators=(',',':')).encode())
    assert h==cfg['environment_sha256']==ap['environment_sha256']==ENV
    manifest=z.read('source/SOURCE_MANIFEST.json')
    assert digest(manifest)==cfg['source_manifest_sha256']==ap['source_manifest_sha256']==SOURCE
    for k,v in json.loads(manifest)['files'].items(): assert digest(z.read('source/'+k))==v
    return dict(files=len(records),part_count=len(parts['parts']),source_sha=SOURCE,environment_sha=ENV)


def audit(z,worlds):
    jobs={}
    metrics_count=0
    mdiff=0.
    checked=Counter()
    gates={}
    time_rows=[]
    optimizer_steps=Counter()
    regenerated_mismatch=[]
    stored_verdict=json.loads(z.read('R41_VERDICT.json'))
    all_names=z.namelist()
    worker_logs={n:z.read(n).decode('utf-8',errors='replace') for n in all_names if re.fullmatch(r'worker\d_\d+.log',n)}
    launch_counts=sorted({int(k.split('_')[-1].split('.')[0]) for k in worker_logs})
    launches=[dict(timestamp_ns=i,utc=datetime.fromtimestamp(i/1e9,timezone.utc).isoformat(),
                   interrupts=sum('KeyboardInterrupt' in v for k,v in worker_logs.items() if str(i) in k),
                   complete=sum(len(re.findall(r' COMPLETE$',v,re.M)) for k,v in worker_logs.items() if str(i) in k),
                   complete_already=sum(v.count('COMPLETE_ALREADY') for k,v in worker_logs.items() if str(i) in k))
              for i in launch_counts]
    job_order=list(itertools.product(WORLDS,ROOTS,ARMS))
    interrupted_heads={}
    for name, lines in worker_logs.items():
        if 'KeyboardInterrupt' not in lines:
            continue
        slot=int(name[6])
        n=len(re.findall(r' COMPLETE$',lines,re.M))
        interrupted_heads[tuple(job_order[slot::4][n])]=name
    assert len([n for n in all_names if re.fullmatch(r'jobs/[^/]+/complete.json',n)])==144
    milestones={}
    for f,r in itertools.product(WORLDS,ROOTS):
        ev=f'eval_data/{f}_{r}.pt'
        d=load(z,ev)
        esha=digest(z.read(ev))
        em=json.loads(z.read(ev.removesuffix('.pt')+'.json'))
        assert em['sha256']==esha and d['S'].shape==(3,16,24,3) and d['Q'].shape==(3,16,32,5,3)
        assert list(d['signs'].tolist())==[1]*8+[-1]*8
        assert float(d['PF'].square().mean().sqrt())<1e-6
        batches=[]
        for t in range(80):
            sup,qry=worlds.train_streams(f,r,t,4)
            assert sup.shape==qry.shape==(3,4,24,3)
            batches.append(digest(sup.tobytes()+qry.tobytes()))
        checked['regenerated_unique_batches']+=len(batches)
        archived_batch_hashes=None
        parity={}
        for a in ARMS:
            jd=f'jobs/{f}_{r}_{a}/'
            meta=json.loads(z.read(jd+'complete.json'))
            ident=dict(family=f,root=r,arm=a,windows=80,batch=4,mode='dev',
                       source_manifest_sha256=SOURCE,environment_sha256=ENV,eval_sha=esha)
            assert meta['identity']==ident and meta['transitions']==46080 and meta['privileged_extra']==0
            assert all(digest(z.read(jd+n))==h for n,h in meta['hashes'].items())
            checked['job_file_hashes']+=len(meta['hashes'])
            assert [(w['step'],w['transitions'],w['privileged_extra']) for w in meta['records']]==[(t+1,576,0) for t in range(80)]
            actual=[v['data_sha'] for v in meta['records']]
            if archived_batch_hashes is None:
                archived_batch_hashes=actual
                misses=[t for t,(x,y) in enumerate(zip(actual,batches)) if x!=y]
                checked['regenerated_byte_matches']+=80-len(misses)
                if misses: regenerated_mismatch.append(dict(family=f,root=r,windows=misses,
                                                              first=[actual[misses[0]],batches[misses[0]]]))
            else:
                assert actual==archived_batch_hashes
            assert all(np.isfinite([i['loss'],i['grad_norm']]).all() for i in meta['records'])
            checked['ledger_records']+=80
            c=load(z,jd+'checkpoint.pt')
            assert c['identity']==ident and c['step']==80 and c['logs']==meta['records']
            assert c['rng'].dtype==torch.uint8 and c['rng'].ndim==1
            assert finite_tree(c['theta']) and finite_tree(c['opt']) and c['train_seconds']==meta['train_seconds']
            optimizer_steps.update(int(s['step']) for s in c['opt']['state'].values())
            pb=parity.setdefault(a,{k:c[k] for k in ('theta','opt','rng','logs','step')})
            checked['checkpoint']+=1
            if meta['elapsed_seconds_this_process']<meta['train_seconds']:
                time_rows.append(dict(job=(f,r,a),elapsed=meta['elapsed_seconds_this_process'],train=meta['train_seconds'],
                                      next_in_interrupted_worker=interrupted_heads.get((f,r,a)),
                                      launch_lines={k:[s for s in v.splitlines() if s.startswith(f'{f} {r} {a} ')]
                                                    for k,v in worker_logs.items() if f'{f} {r} {a} ' in v},
                                      member_times={n:z.getinfo(jd+n).date_time for n in ('w0_raw.pt','w20_raw.pt','w40_raw.pt','checkpoint.pt','complete.json')}))
            def group(g,gen=None):
                nonlocal metrics_count,mdiff
                raw=g['raw']
                assert raw.isfinite().all()
                target=d['Y'][:,None].expand(-1,5,-1,-1,-1) if gen is None else d['Y'][gen][None].expand(5,-1,-1,-1)
                factual=d['Q'][:,None,:,:,-1,2].expand(-1,5,-1,-1) if gen is None else d['Q'][gen,None,:,:,-1,2].expand(5,-1,-1)
                assert eq(raw[...,:4],target) and eq(raw[...,6],factual)
                out={}
                for name,sl in SPLITS.items():
                    m=recompute(raw[...,sl,:])
                    old=g['metrics'] if name=='All' else g['metrics_split'][name]
                    err=float((m-old).abs().max())
                    mdiff=max(mdiff,err)
                    assert err<1e-12
                    metrics_count+=m.numel()
                    out[name]=m.numpy()
                return out
            mp={}
            for t in (0,20,40,80):
                mark=json.loads(z.read(jd+f'w{t}_eval_commit.json'))
                assert mark['step']==t and all(digest(z.read(jd+n))==h for n,h in mark['hashes'].items())
                zz=load(z,jd+f'w{t}_raw.pt')
                theta=load(z,jd+f'w{t}_theta.pt')
                assert finite_tree(theta) and set(theta)==set(c['theta'])
                if t==80: assert eq(c['theta'],theta) and sum(v.numel() for v in theta.values())==meta['params']
                checked['milestone']+=1
                rr=group(zz)
                mp[t]={k:auc(v[...,0].mean(-1)).tolist() for k,v in rr.items()}
            milestones[f'{f}/{r}/{a}']=mp
            paths={k:group(v,int(k[1])-1)['All'] for k,v in zz['paths'].items()}
            checked['joint_paths']+=len(paths)
            if a==U:
                assert len(zz['gates'])==10 and len(paths)==15
                assert eq(zz['paths']['G2_Related']['raw'],zz['paths']['G2_Restore']['raw'])
                mx=Counter()
                for k,v in zz['branch_controls']['paths'].items():
                    group(v,int(k[1])-1);checked['branch_paths']+=1
                for g,gg in zz['gauge_raw'].items():
                    ref=gg['Related']['raw']
                    ref_mse=recompute(ref)[...,0].numpy().T
                    assert len(gg)==7
                    for k,v in gg.items():
                        rec=group(v,int(g[1])-1);checked['gauge_groups']+=1
                        ga=float(np.abs(auc(rec['All'][...,0].T-ref_mse)).max())
                        mx['auc']=max(mx['auc'],ga)
                        for col,name in [(4,'effect'),(5,'logp')]:
                            mx[name]=max(mx[name],float((v['raw'][...,col]-ref[...,col]).abs().max()))
                for g in zz['gates']:
                    assert len(g['gauge'])==6
                    for k,row in g['gauge'].items():
                        raw=zz['gauge_raw'][f"G{g['g']}"]
                        tid=(4,8,12,16,24).index(g['T'])
                        assert all(row[n]==float((raw[k]['raw'][tid,...,col]-raw['Related']['raw'][tid,...,col]).abs().max())
                                   for n,col in (('logp',5),('effect',4)))
                        assert row['start_same'] and row['promoted_same']
                        checked['gauge_comparisons']+=1
                    for q in ('restore','erased','isolated','future_effect','future_weights','null_effect','null_history'):
                        assert g.get(q,0)==0
                    assert max(g['zero_logp'],g['zero_effect'])<1e-12
                    mx['zero_logp']=max(mx['zero_logp'],g['zero_logp'])
                    mx['zero_effect']=max(mx['zero_effect'],g['zero_effect'])
                for v in zz['sham_audit'].values():
                    assert v['valid'].all() and (v['cos2'][~v['degenerate']]<.25).all()
                assert max(mx.values())<1e-12
                gates[f'{f}/{r}']=dict(mx)
            jobs[f,r,a]=dict(summary=rr,paths=paths)
        assert eq(parity[U],parity[O]) and eq(parity[K1],parity[R])
        checked['parity']+=2
        print('verified',f,r,flush=True)
    assert metrics_count==4166400 and len(jobs)==144
    got=science(jobs)
    mismatch=0.
    for f,b in got.items():
        old=stored_verdict['science'][f]
        assert b['passed']==old['pass']
        for name,q in b.items():
            if name not in old: continue
            if not isinstance(q,dict):continue
            for a,v in q.items():
                assert v['passed']==old[name][a]['pass']
                for k in ('differences','mean','CI95','upper95'):
                    if k in v: mismatch=max(mismatch,float(np.max(np.abs(np.asarray(v[k])-old[name][a][k]))))
    assert mismatch<1e-12
    return dict(metrics_count=metrics_count,metric_maxerr=mdiff,checked=checked,gates=gates,milestones=milestones,
                regenerated_byte_mismatch=regenerated_mismatch,
                optimizer_slot_step_counts=optimizer_steps,timing_anomalies=time_rows,launches=launches,
                interrupted_worker_next_jobs=[dict(job=k,log=v) for k,v in interrupted_heads.items()],
                worker_exits=json.loads(z.read('worker_exits.json')),science=got,bootstrap_maxerr=mismatch,
                logged_transitions=checked['ledger_records']*576,
                logged_train_s=sum(c['train_seconds'] for c in stored_verdict['compute']),
                reported_this_process_s=sum(c['elapsed_seconds_this_process'] for c in stored_verdict['compute']))


def main():
    p=argparse.ArgumentParser()
    for n in ('raw','parts','source','out'): p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with ZipFile(a.raw) as z:
        prov=archive_provenance(z,a.raw,json.loads(a.parts.read_bytes()))
        for name in z.namelist():
            if name.startswith('source/') and name.endswith('.py'):
                assert (a.source/name.removeprefix('source/')).read_bytes()==z.read(name)
        sys.path.insert(0,str(a.source))
        from pm_astra_next import worlds
        result=audit(z,worlds)
    a.out.write_bytes((json.dumps(dict(provenance=prov,local_torch=str(torch.__version__),local_numpy=np.__version__,**result),
                                 indent=2,allow_nan=False)+'\n').encode())


if __name__=='__main__': main()
