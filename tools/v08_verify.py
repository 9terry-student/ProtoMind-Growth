"""Verify paired starts, oracle separation, preserved files and complete checkpoint inventories."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from track_b_origin.persistence import write_json
from track_b_v06.loop import load_v06_checkpoint,episodes_digest,file_sha256
from track_b_v08.experiment import ROOT,SCENARIOS,CONDITIONS,code_digest,evaluation_seed,trajectory_digest

def verify(stage):
    root=ROOT/f'results/v08_{stage}';rows=[];states={};checked=[]
    lock=json.loads((root/'execution_lock.json').read_text())
    assert lock['code_sha256']==code_digest()
    for scenario,schedule in SCENARIOS.items():
        for seed in range(3):
            starts=[];oracle_references=[]
            for condition in CONDITIONS:
                rid=f'{scenario}_seed{seed}_{condition}';p=root/'runs'/f'{rid}.json'
                result=json.loads(p.read_text());state=load_v06_checkpoint(root/'checkpoints'/f'{rid}.pt')
                assert result['eval_seed']==evaluation_seed(stage,list(SCENARIOS).index(scenario),seed)
                assert result['code_sha256']==lock['code_sha256']
                assert state['completed_episodes']==sum(n for _,n in schedule)
                assert result['integrity']['model_unchanged'] and result['integrity']['original_edge_weights_intact']
                assert result['metrics']['environment_actions']==192+12*state['completed_episodes']
                assert result['metrics']['max_oracle_decomposition_error']<1e-6
                assert episodes_digest(state['episodes'])==result['integrity']['experience_sha256']
                container=type('Recorded',(),dict(episodes=state['episodes']))()
                assert trajectory_digest(container)==result['integrity']['trajectory_sha256']
                assert all(len(ep.actions)==12 for ep in state['episodes'])
                assert all(x['solver_gap']==0. for e in result['episode_logs'] for x in e['planning_v08'])
                starts.append(np.stack([ep.history for ep in state['episodes']]))
                oracle_references.append([(e['horizon'],e['goal'],e['tolerance'],e['oracle_best_error'],e['reachable']) for e in result['episode_logs']])
                assert all(not e['goal_success'] or e['reachable'] for e in result['episode_logs'])
                checked.append(dict(run=rid,sha256=file_sha256(root/'checkpoints'/f'{rid}.pt')))
                rows.append(result)
            assert all(np.array_equal(starts[0],s) for s in starts[1:])
            assert all(oracle_references[0]==s for s in oracle_references[1:])
    schema=root/'transitions_schema.json'
    if schema.exists():
        meta=json.loads(schema.read_text(encoding='utf-8'))
        assert file_sha256(root/meta['file'])==meta['sha256']
        assert meta['rows']==sum(r['metrics']['episodes']*12 for r in rows)
        assert meta['exact_numeric_roundtrip']
    return dict(stage=stage,runs=len(rows),checkpoints=checked,paired_start_groups=len(SCENARIOS)*3,
        environment_actions=sum(r['metrics']['environment_actions'] for r in rows),all_assertions_passed=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--stages',nargs='+',default=['development','confirmation']);a=p.parse_args()
    preserved=('track_b_origin','track_b_v02','track_b_v03','track_b_v04','track_b_v05','track_b_v05_relation_diagnostic',
               'track_b_v06','track_b_v07','track_b_v071','results/v071_confirmation','results/v071_development')
    git_available=(ROOT/'.git').exists()
    changed=subprocess.check_output(['git','diff','--name-only','539e97e5eb13becff67da4893786b784c1e286fc','--',*preserved],cwd=ROOT,text=True) if git_available else ''
    assert not changed,changed
    from track_b_v071.experiment import code_digest as legacy_digest
    legacy=legacy_digest()
    prior=json.loads((ROOT/'docs/v071_delivery_receipt_20261116.json').read_text(encoding='utf-8'))
    assert legacy==prior['runtime_sha256']
    report=dict(code_sha256=code_digest(),preserved_v071_runtime_sha256=legacy,preserved_baseline_unchanged=True if git_available else None,baseline_git_diff_checked=git_available,stages=[verify(s) for s in a.stages])
    write_json(ROOT/'results/v08_verification.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='stages'}))
    print([(s['stage'],s['runs'],s['environment_actions']) for s in report['stages']])

if __name__=='__main__':main()
