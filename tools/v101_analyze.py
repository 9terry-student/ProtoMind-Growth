"""Descriptive paired analysis; no model or task selection from confirmation."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from track_b_origin.persistence import write_json
from track_b_v101.experiment import CONDITIONS, ZERO_SHOT, POST


def mean(values):
    values=[x for x in values if x is not None]
    return float(np.mean(values)) if values else None


def summarize(directory):
    rows=[]
    for p in sorted((directory/'runs').glob('*.json')):
        r=json.loads(p.read_text())
        c=r['lock']['condition']
        for ev in r['evaluations']:
            plans=ev.get('plans',[])
            eligible=[p for p in plans if p['eligible']]
            disc=ev['discovery']
            full_specs=bool(disc['specs']) or not disc['discovered']
            # Legacy and unconditional mean blocks do not expose hinge descriptors.
            if c in ('v10_growth','no_cond_fit','neural'):
                full_specs=False
            row=dict(seed=r['lock']['seed'],condition=c,at=ev['at'],
                     success=mean([int(p['success']) for p in eligible]),
                     eligible=len(eligible),attempted=len([p for p in plans if p['tag']!='unreachable']),
                     all_start_success=mean([int(p['success']) for p in plans if p['tag']!='unreachable']),
                     regret=mean([p['regret'] for p in eligible]),
                     prediction_mse=mean([p['mse'] for p in ev['prediction']]),
                     prediction_accuracy=mean([p['within_012'] for p in ev['prediction']]),
                     old_mse=ev['prediction'][0]['mse'],
                     relation_precision=disc['precision'] if full_specs else None,
                     relation_recall=disc['recall'] if full_specs else None,
                     slot_precision=disc['slot_precision'],slot_recall=disc['slot_recall'],
                     wrong_approval_rate=disc['wrong_approval_rate'] if full_specs else None,
                     relations_found=len(disc['discovered']),relations_matched=len(disc['matched']) if full_specs else None,
                     approvals=disc['approvals'],wrong_approvals=disc['wrong_approvals'] if full_specs else None,
                     false_slot_approval_rate=disc['false_slot_approval_rate'],
                     null_candidate_fpr=disc['null_candidate_false_positive_rate'],
                     parameters=r['budget']['parameters'],auxiliary_parameters=r['budget'].get('auxiliary_parameters',0),
                     node_lut_scalars=r['budget'].get('node_lut_scalars',0),node_bank_scalars=r['budget'].get('node_bank_scalars',0),
                     train_rows=r['budget']['train_rows'],predict_rows=r['budget']['predict_rows'],
                     gate_rows=r['budget']['gate_rows'],train_seconds=r['budget']['train_seconds'],
                     node_fit_rows=r['budget'].get('node_fit_rows',0),relation_fit_rows=r['budget'].get('relation_fit_rows',0),
                     experience_rows=r['done']*16)
            rows.append(row)
            for mode,control in ev.get('negative_controls',{}).items():
                er=[p for p in control if p['eligible']]
                rows.append(dict(row,condition='growth_'+mode,success=mean([int(p['success']) for p in er]),
                                 regret=mean([p['regret'] for p in er]),all_start_success=mean([int(p['success']) for p in control if p['tag']!='unreachable'])))
    summary=[]
    for c in list(CONDITIONS)+['growth_remove','growth_shuffle']:
        selected=[r for r in rows if r['condition']==c and r['at']==ZERO_SHOT]
        if not selected:
            continue
        retention=[]
        for r in selected:
            end=next((e for e in rows if e['seed']==r['seed'] and e['condition']==c and e['at']==144),None)
            if end:
                atpost=next(e for e in rows if e['seed']==r['seed'] and e['condition']==c and e['at']==POST)
                original=next(x for x in directory.joinpath('runs').glob('*.json') if x.name==f"s{r['seed']}_{c}.json")
                raw=json.loads(original.read_text())
                postmatched=set(next(e for e in raw['evaluations'] if e['at']==POST)['discovery']['matched'])
                endmatched=set(next(e for e in raw['evaluations'] if e['at']==144)['discovery']['matched'])
                retention.append(dict(seed=r['seed'],relation_knowledge_retention=len(postmatched&endmatched)/len(postmatched) if postmatched else None,
                                      old_mse_after_return=end['old_mse'],old_mse_at_zero_shot=r['old_mse']))
        numeric=[k for k in selected[0] if k not in ('seed','condition','at','eligible','attempted')]
        item=dict(condition=c,environment_units=len(selected),eligible=sum(r['eligible'] for r in selected),attempted=sum(r['attempted'] for r in selected),
                  coverage=sum(r['eligible'] for r in selected)/sum(r['attempted'] for r in selected),
                  units=selected,retention=retention)
        item.update({k:mean([r[k] for r in selected]) for k in numeric})
        found=sum(r['relations_found'] for r in selected)
        matched=sum(r['relations_matched'] or 0 for r in selected)
        item['pooled_relation_precision']=matched/found if found and any(r['relations_matched'] is not None for r in selected) else None
        item['environments_with_eligible_tasks']=sum(r['success'] is not None for r in selected)
        item['environments_with_discoveries']=sum(r['relations_found']>0 for r in selected)
        summary.append(item)
    paired=[]
    growth={r['seed']:r for r in rows if r['condition']=='growth' and r['at']==ZERO_SHOT}
    for c in list(CONDITIONS)+['growth_remove','growth_shuffle']:
        if c=='growth':
            continue
        differences=[]
        for r in rows:
            if r['condition']==c and r['at']==ZERO_SHOT and r['seed'] in growth and r['success'] is not None:
                differences.append(dict(seed=r['seed'],difference=growth[r['seed']]['success']-r['success']))
        if differences:
            x=np.array([d['difference'] for d in differences])
            boot=np.random.default_rng(5101).choice(x,(10000,len(x)),replace=True).mean(axis=1)
            paired.append(dict(comparison='growth - '+c,units=differences,mean=float(x.mean()),
                               paired_bootstrap_95ci=np.quantile(boot,[.025,.975]).tolist(),n=len(x)))
    result=dict(summary=summary,paired=paired,run_count=len(list((directory/'runs').glob('*.json'))),rows=rows)
    write_json(directory/'analysis.json',result)
    if rows:
        with (directory/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(dict(run_count=result['run_count'],summary=[{k:r[k] for k in ('condition','success','coverage','relation_precision','relation_recall','false_slot_approval_rate','parameters')} for r in summary]),ensure_ascii=False))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    summarize(p.parse_args().directory)
