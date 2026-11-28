"""Equal-root summaries of exploratory diagnostics. No fit or routing selection."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_raw import W,ROOTS,WORLDS,U,B


def read(p):return json.loads(p.read_bytes())


def mean(x):return np.asarray(x).mean(0).tolist()


def summary(rows,grad):
    result={}
    for f in WORLDS:
        rr=[rows[f,r] for r in ROOTS]
        r={}
        for split in ('All','In-Support','OOD'):
            arr=np.stack([[[l[split]['mse'] for l in g] for g in x['summary']] for x in rr])
            a=np.einsum('t,rgtm->rgm',W,arr)
            methods=rr[0]['methods']
            d={k:a[...,i] for i,k in enumerate(methods)}
            mix=d['unified']-d['internal_k2']
            rep=d['internal_k2']-d['independent_k2']
            assert np.allclose(mix+rep,d['unified']-d['independent_k2'],atol=1e-15)
            r[split]=dict(aucs={k:mean(v) for k,v in d.items()},
                          inference=mean(mix),internal_vs_independent=mean(rep),
                          inference_worsens_roots=(mix>0).sum(0).tolist(),
                          internal_k2_worse_roots=(rep>0).sum(0).tolist(),
                          per_root={k:v.tolist() for k,v in d.items()})
        keys=('mean_k1_prefix','mean_k1_support','k1_effect_wins','k1_density_wins',
              'density_effect_rank_agreement','effect_reliability_brier_prefix',
              'effect_reliability_brier_support','k1_prefix_majority','mean_logp')
        r['T24_routing']={s:{k:mean([[g[-1][s][k] for g in x['summary']] for x in rr])
                            for k in keys} for s in ('All','In-Support','OOD')}
        r['interventions']={}
        for key in ('all','aligned','opposite'):
            base=np.asarray([x['archived_controls']['G2_Related'][('All' if key=='all' else key)] for x in rr])
            none=np.asarray([x['archived_controls']['G2_Blocked'][('All' if key=='all' else key)] for x in rr])
            k1=np.asarray([x['new_parent_controls']['G2_K1_parent_only'][key] for x in rr])
            k2=np.asarray([x['new_parent_controls']['G2_K2_parent_only'][key] for x in rr])
            st={'only_k1_minus_neither':k1-none,'only_k2_minus_neither':k2-none,
                'both_minus_neither':base-none,'interaction':base-k1-k2+none}
            for name in ('Wrong','Unrelated','Sham','Sham_OrthRot'):
                for ending in ('','_K1_only','_K2_only'):
                    long='Structurally-Wrong' if name=='Wrong' and not ending else name
                    pp=f'G2_{long+ending}'
                    st[pp]=np.asarray([x['archived_controls'][pp][('All' if key=='all' else key)] for x in rr])-base
            r['interventions'][key]={k:dict(mean=float(v.mean()),positive=int((v>0).sum()),by_root=v.tolist()) for k,v in st.items()}
        r['cross_runtime_replay_max']={k:max(r0[k] for v in rr for r0 in v['replay_diff']) for k in ('effect','logp')}
        result[f]=r
    res=grad['results']
    result['gradients']={f:{a:dict(
            cosine_range=[float(np.min(v)),float(np.max(v))],
            cos_median=float(np.median(v)),
            negative=int(np.sum(np.asarray(v)<0)),
            projection_median=float(np.median([x['component_along_isolated'] for x in res if x['family']==f and x['arm']==a and x['milestone']==80])))
            for a in (U,B) if (v:=[x['cos'] for x in res if x['family']==f and x['arm']==a and x['milestone']==80])} for f in WORLDS}
    result['gradient_batch_byte_matches']=sum(x['batch_bytes_match'] for x in res)
    result['gradient_rows']=len(res)
    result['abnormal_gradient_trace']=[x for x in res if x['family']=='W2' and x['root']==276008]
    return result


def main():
    p=argparse.ArgumentParser()
    for n in ('branch-dir','gradient','out'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    d={(f,r):read(a.branch_dir/f'{f}_{r}.json') for f in WORLDS for r in ROOTS}
    a.out.write_bytes((json.dumps(summary(d,read(a.gradient)),indent=2,allow_nan=False)+'\n').encode())


if __name__=='__main__':main()
