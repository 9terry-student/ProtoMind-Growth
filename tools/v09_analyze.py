"""Prespecified per-bootstrap metrics. Episodes are never treated as model repeats."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from track_b_origin.persistence import write_json
CURRENT=((24,'shift'),(40,'A'),(56,'B'),(72,'AB'),(88,'reverse'))

def metrics(r):
    table={(e['snapshot'],e['kind']):e for e in r['evaluations']}
    new=[table[k] for k in CURRENT];plans=[p for e in new for p in e['plans']]
    reach=[p for p in plans if p['reachable']]
    old0=table[(0,'old')];old88=table[(88,'old')];old104=table[(104,'old')]
    def success(e):return float(np.mean([p['success'] for p in e['plans']]))
    result=dict(new_prediction_mse=float(np.mean([e['prediction_mse'] for e in new])),
        new_goal_success=float(np.mean([p['success'] for p in plans])),new_goal_count=len(plans),
        new_reachable_success=float(np.mean([p['success'] for p in reach])) if reach else None,
        new_reachable_count=len(reach),new_oracle_regret=float(np.mean([p['regret'] for p in plans])),
        zero_shot_AB_mse=table[(56,'AB')]['prediction_mse'],zero_shot_AB_success=success(table[(56,'AB')]),
        zero_shot_chain_success=float(table[(56,'AB')]['plans'][6]['success']),
        learned_chain_success=float(table[(72,'AB')]['plans'][6]['success']),
        old_initial_mse=old0['prediction_mse'],old_before_return_mse=old88['prediction_mse'],old_after_return_mse=old104['prediction_mse'],
        old_forgetting_before=old88['prediction_mse']-old0['prediction_mse'],old_forgetting_after=old104['prediction_mse']-old0['prediction_mse'],
        old_initial_success=success(old0),old_before_return_success=success(old88),old_after_return_success=success(old104),
        parameter_growth=r['budget']['parameters']-r['budget']['initial_parameters'],
        added_relations=sum(e['approved'] for e in r['events']),novel_episode_flags=sum(e.get('novel',False) for e in r['curves']),
        **r['budget'])
    result['acquisition_actions']={}
    boundaries=((0,8,'old'),(8,24,'shift'),(24,40,'A'),(40,56,'B'),(56,72,'AB'),(72,88,'reverse'),(88,104,'return'))
    for start,end,name in boundaries:
        curve=np.asarray([c['mse'] for c in r['curves'][start:end]])
        target=float(curve[:4].mean())*.5;hit=next(((i+1)*12 for i in range(7,len(curve)) if curve[i-3:i+1].mean()<=target),None)
        result['acquisition_actions'][name]=hit
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out)
    rows=[]
    for f in sorted((out/'runs').glob('*.json')):
        r=json.loads(f.read_text());rows.append(dict(model=r['lock']['model'],condition=r['lock']['condition'],metrics=metrics(r)))
    aggregate={};paired={}
    for condition in sorted({r['condition'] for r in rows}):
        selected=[r for r in rows if r['condition']==condition];record={}
        for key,value in selected[0]['metrics'].items():
            if not isinstance(value,(int,float)):continue
            vals=[r['metrics'][key] for r in selected]
            record[key]=dict(mean=float(np.mean(vals)),sd=float(np.std(vals,ddof=1)) if len(vals)>1 else 0.,per_model=vals)
        aggregate[condition]=record
    by={(r['model'],r['condition']):r['metrics'] for r in rows}
    for left,right in (('growth','fixed'),('growth','static'),('growth','all_pairs'),('all_pairs','neural'),('static','neural_small'),('growth','no_replay'),('growth','no_gate'),('growth','no_relations'),('growth','no_plan_use')):
        models=sorted(m for m,c in by if c==left and (m,right) in by)
        if not models:continue
        paired[left+'_minus_'+right]={key:[by[(m,left)][key]-by[(m,right)][key] for m in models] for key in
            ('new_prediction_mse','new_goal_success','new_oracle_regret','zero_shot_AB_mse','old_forgetting_after')}
    subsets={}
    for label,indices in (('blind_models',(1,2,4)),('fresh_bootstraps',(3,4)),('preserved_bootstraps',(0,1,2))):
        subsets[label]={}
        for condition in aggregate:
            group=[r for r in rows if r['model'] in indices and r['condition']==condition]
            if group:subsets[label][condition]={k:dict(mean=float(np.mean([r['metrics'][k] for r in group])),models=[r['model'] for r in group]) for k in ('new_prediction_mse','new_goal_success','new_oracle_regret')}
    write_json(out/'analysis.json',dict(replication_unit='independent bootstrap model, descriptive n only',rows=rows,aggregate=aggregate,paired=paired,subsets=subsets))
    with (out/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        keys=[k for k,v in rows[0]['metrics'].items() if isinstance(v,(int,float))]
        writer=csv.DictWriter(stream,fieldnames=['model','condition']+keys);writer.writeheader()
        for r in rows:writer.writerow(dict(model=r['model'],condition=r['condition'],**{k:r['metrics'][k] for k in keys}))
    print(json.dumps({c:{k:round(d[k]['mean'],6) for k in ('new_prediction_mse','new_goal_success','new_oracle_regret','parameter_growth')} for c,d in aggregate.items()},indent=2))

if __name__=='__main__':main()
