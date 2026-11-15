"""Artifact verification and exact replay checks for v0.7.1."""
import hashlib
import json
from pathlib import Path
import subprocess

from track_b_origin.persistence import write_json
from track_b_v071.experiment import ROOT,SCENARIOS,CONDITIONS,evaluation_seed,code_digest


def runs(folder):
    return {p.stem:json.loads(p.read_text(encoding='utf-8')) for p in (folder/'runs').glob('*.json')}


def compare(reference,replay):
    a,b=runs(reference),runs(replay);checks=[]
    for name,new in b.items():
        old=a[name]
        checks.append(dict(run=name,trajectory=old['integrity']['trajectory_sha256']==new['integrity']['trajectory_sha256'],
            episode_logs=old['episode_logs']==new['episode_logs'],probe=old['probe']==new['probe'],
            mechanism=old['mechanism']==new['mechanism'],monitor=old['monitor_summary']==new['monitor_summary'],
            independent_evaluation=old['independent_evaluation']==new['independent_evaluation'],
            metrics={k:v for k,v in old['metrics'].items() if k!='compute_cost'}==
                    {k:v for k,v in new['metrics'].items() if k!='compute_cost'}))
    if not all(all(v for k,v in row.items() if k!='run') for row in checks):raise AssertionError('Replay mismatch')
    return checks


def seed_registry():
    groups={}
    offsets={'v06_final_excluded':45000,'v07_development_excluded':225000,
             'v07_final_excluded':745000,'development':2250000,'confirmation':6250000}
    for stage,offset in offsets.items():
        values=set();bases=[]
        for i,(_,schedule) in enumerate(SCENARIOS.items()):
            for s,env_seed in enumerate((8101,9301,10901)):
                base=offset+env_seed+1000*i;bases.append(base)
                values.update([base,base+1000,base+2000,base+1019,base+2019,base+50000,base+50011,
                               base+701,base+719,base+733])
                values.update(base+10000+17*ep for ep in range(sum(n for _,n in schedule)))
                common=base+(190000 if stage in ('development','confirmation') else 90000)
                values.update([common,common+11])
        groups[stage]=dict(bases=bases,derived=sorted(values))
    new=[set(groups[s]['derived']) for s in ('development','confirmation')]
    excluded=set().union(*(set(groups[s]['derived']) for s in offsets if 'excluded' in s))
    assert not new[0]&new[1] and not (new[0]|new[1])&excluded
    groups['restriction']='Old v0.7 confirmation seed 753101 appears only in preserved-code mechanism audit; no new policy is evaluated or selected on it.'
    write_json(ROOT/'results/v071_seed_registry.json',groups)
    return groups


def verify():
    main=ROOT/'results/v071_confirmation';data=runs(main)
    expected={f'{sc}_seed{s}_{c}' for sc in SCENARIOS for s in range(3) for c in CONDITIONS}
    assert set(data)==expected
    fingerprint=code_digest()
    assert json.loads((ROOT/'docs/v071_confirmation_freeze.json').read_text())['runtime_sha256']==fingerprint
    for name,r in data.items():
        assert r['code_sha256']==fingerprint
        i=list(SCENARIOS).index(r['scenario'])
        assert r['eval_seed']==evaluation_seed('confirmation',i,r['seed_index'])
        count=sum(n for _,n in SCENARIOS[r['scenario']]);m=r['metrics']
        assert m['total_environment_steps']==(count+16)*12
        assert m['probe_actions']<=count*4
        assert r['integrity']['model_unchanged'] and r['integrity']['original_edge_weights_intact']
        if r['condition'].startswith('I'):
            caps={x['episode']:x for x in r['mechanism']['budget_logs']}
            for event in r['probe']['logs']:
                assert event['outcome_received'] and len(event['actual_outcome'])==6
                assert 'target_transition_observed' not in event
                assert event['step']>=r['episode_logs'][event['episode']]['horizon']
                assert event['relation'] in caps[event['episode']]['eligible_relations']
            if r['condition']=='I_no_early':assert m['early_validation_calls']==0
            if r['condition']=='I_no_feedback':assert m['probe_rows_used_in_confirmation']==0
    protected=['track_b_origin','track_b_v02','track_b_v03','track_b_v04','track_b_v05',
               'track_b_v05_relation_diagnostic','track_b_v06','track_b_v07',
               'results/v06_confirm','results/v07_confirmation','results/v07_development']
    subprocess.run(['git','diff','--exit-code','68028d6','--',*protected],cwd=ROOT,check=True)
    manifest=json.loads((ROOT/'evidence/manifest.json').read_text())
    for row in manifest['files']:
        assert hashlib.sha256((ROOT/row['path']).read_bytes()).hexdigest()==row['sha256']
    development=compare(ROOT/'results/v071_development',ROOT/'results/v071_development_replay')
    resumed=compare(main,ROOT/'results/v071_cli_resume')
    assert len(development)==6 and len(resumed)==18
    seed_registry()
    write_json(ROOT/'results/v071_verification.json',dict(confirmation_runs=len(data),
        development_replays=development,cli_resume_checks=resumed,code_sha256=fingerprint,
        preserved_packages_and_results=True,official_checkpoint_hashes_intact=True,
        fresh_seed_domains_disjoint=True,corrected_observation_order=True,matched_environment_budget=True))
    print('Verified 144 confirmation runs, 6 exact development replays, 18 exact CLI resumes and preserved baselines')


if __name__=='__main__':verify()
