"""Evidence consistency, paired allocation isolation and exact physical readback."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from track_b_origin.persistence import write_json
from track_b_v101.experiment import CONDITIONS, ROOT, code_digest, file_hash, restore, suite, make
from track_b_v101.worlds import BlindWorld, BlindWorldSpec


def verify(directory,confirmation=False,freeze_file='docs/v102_confirmation_freeze.json',seed_file='docs/v102_confirmation_seeds.json'):
    torch.set_num_threads(1)
    directory=directory.resolve()
    rows=[json.loads(p.read_text()) for p in sorted((directory/'runs').glob('*.json'))]
    seeds=sorted({r['lock']['seed'] for r in rows})
    if confirmation:
        f=json.loads((ROOT/freeze_file).read_text())
        sd=json.loads((ROOT/seed_file).read_text())
        assert f['code_sha256']==code_digest()==sd['frozen_code_sha256']
        assert sd['freeze_sha256']==file_hash(ROOT/freeze_file)
        for name,digest in f['files'].items():
            assert file_hash(ROOT/name)==digest, name
        assert sorted(sd['seeds'])==seeds and len(rows)==len(seeds)*len(CONDITIONS)
    hashes={}
    checkpoints=0
    plans=0
    pairs=[]
    for p in sorted((directory/'checkpoints').glob('*.pt')):
        digest=file_hash(p)
        assert digest==json.loads(p.with_suffix('.sha256.json').read_text())['sha256']
        hashes[p.relative_to(ROOT).as_posix()]=digest
        checkpoints+=1
    for r in rows:
        assert r['done']==144
        seed=r['lock']['seed']
        others=[x for x in rows if x['lock']['seed']==seed]
        assert len({x['experience_sha256'] for x in others})==1
        assert all(x['budget']['train_rows']==144*8*32 for x in others)
        for e in r['events']:
            assert set(e.get('fit_ids',[])).isdisjoint(e.get('hold_ids',[]))
        for ev in r['evaluations']:
            for records in [ev.get('plans',[])]+list(ev.get('negative_controls',{}).values()):
                for rec in records:
                    env=BlindWorld('ABC',rec['reset_seed'],BlindWorldSpec(seed),disable=rec['disabled'])
                    env.reset()
                    env.obs=np.array(rec['start'][:6],dtype=np.float32)
                    for a,actual in zip(rec['actions'],rec['outcomes']):
                        np.testing.assert_array_equal(env.step(a),np.asarray(actual,dtype=np.float32))
                    assert rec['success']==(abs(env.obs[rec['axis']]-rec['goal'])<=.12)
                    if rec['eligible']:
                        assert all(x>.16 for x in rec['cf_best'].values()) and rec['oracle_best']<=.12
                    if rec['tag']=='unreachable':
                        assert not rec['success']
                    plans+=1
    for seed in seeds:
        g=next(r for r in rows if r['lock']['seed']==seed and r['lock']['condition']=='growth')
        a=next(r for r in rows if r['lock']['seed']==seed and r['lock']['condition']=='all_pairs')
        gstate=restore(directory/'checkpoints'/f's{seed}_growth.pt')['learner']
        astate=restore(directory/'checkpoints'/f's{seed}_all_pairs.pt')['learner']
        assert gstate.events==astate.events and gstate.discovered_specs==astate.discovered_specs
        np.testing.assert_array_equal(gstate.gamma,astate.gamma)
        np.testing.assert_array_equal(gstate.node_lut,astate.node_lut)
        for k,w in gstate.net.state_dict().items():
            torch.testing.assert_close(w,astate.net.state_dict()[k],rtol=0,atol=0)
        for ge,ae in zip(g['evaluations'],a['evaluations']):
            assert ge['prediction']==ae['prediction']
            assert ge.get('plans',[])==ae.get('plans',[])
        pairs.append(dict(seed=seed,identical_predictions=True,identical_shared_weights=True,
                          growth_parameters=g['budget']['parameters'],all_pairs_parameters=a['budget']['parameters']))
    # Recompute evaluator-only task suite independently of saved task rows.
    for seed in seeds:
        g=next(r for r in rows if r['lock']['seed']==seed and r['lock']['condition']=='growth')
        saved=next(e for e in g['evaluations'] if e['at']==112)['plans']
        for fresh,old in zip(suite(seed),saved):
            assert fresh['eligible']==old['eligible'] and fresh['cf_best']==old['cf_best'] and fresh['goal']==old['goal']
    result=dict(verified=True,code_sha256=code_digest(),runs=len(rows),environment_units=len(seeds),
                checkpoint_hashes=hashes,checkpoints=checkpoints,replayed_plans=plans,allocation_pairs=pairs,
                shared_experience_verified=True,fit_hold_disjoint=True,oracle_eligibility_recomputed=True,
                note='Costs reported separately for residual/auxiliary parameters, LUT and numeric banks. No claim of equal FLOPs.')
    write_json(directory/'integrity.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('checkpoint_hashes','allocation_pairs')}))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    p.add_argument('--confirmation',action='store_true')
    p.add_argument('--freeze-file',default='docs/v102_confirmation_freeze.json')
    p.add_argument('--seed-file',default='docs/v102_confirmation_seeds.json')
    args=p.parse_args()
    verify(args.directory,args.confirmation,args.freeze_file,args.seed_file)
