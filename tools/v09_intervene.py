"""Exploratory frozen-weight intervention, specified after confirmation started.

Zero only newly allocated relation blocks. Never retrain, select goals, or alter
the canonical frozen policies. This is secondary analysis, not a new tuned policy.
"""
import argparse
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from track_b_origin.persistence import write_json
from track_b_v09.experiment import restore,assess,OFFSETS

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out)
    torch.set_num_threads(1);rows=[];discovery=[]
    for path in sorted((out/'checkpoints').glob('*_growth.pt')):
        state=restore(path);base=state['learner'];model=state['lock']['model'];seed=OFFSETS[state['lock']['stage']]+model*10000+500000
        canonical={(r['snapshot'],r['kind']):r for r in state['evaluations']}
        for snap in base.knowledge:
            step=snap['metadata']['step'];kind={24:'shift',40:'A',56:'B',72:'AB',88:'reverse'}.get(step)
            if kind is None:continue
            for probe in [kind]+(['AB'] if step==56 else []):
                learner=deepcopy(base)
                learner.net.blocks=torch.nn.ParameterDict({k:v for k,v in learner.net.blocks.items() if 'blocks.'+k in snap['weights']})
                learner.net.load_state_dict(snap['weights'])
                masked=[]
                with torch.no_grad():
                    for k,v in learner.net.blocks.items():
                        if int(k) not in learner.initial_slots:v.zero_();masked.append(int(k))
                changed=assess(learner,probe,seed,step,plans=True);original=canonical[(step,probe)]
                rows.append(dict(model=model,snapshot=step,kind=probe,zeroed_slots=masked,
                    original=original,intervention=changed))
        for slot in (13,24):
            event=next((e for e in base.events if e['slot']==slot and e['approved']),None)
            discovery.append(dict(model=model,slot=slot,initially_available=slot in base.initial_slots,first_approved_episode=event['at'] if event else None,
                note='evaluator-only correspondence to added A/B numeric dynamics; predictive experts are not causal relation truth'))
    primary=[r for r in rows if not(r['snapshot']==56 and r['kind']=='AB')]
    before=[p for r in primary for p in r['original']['plans']];after=[p for r in primary for p in r['intervention']['plans']]
    write_json(out/'added_relation_intervention.json',dict(exploratory=True,
        interpretation='frozen all-other weights; no retraining and no policy/goal selection; not prespecified confirmation endpoint',
        original_success=float(np.mean([p['success'] for p in before])),masked_success=float(np.mean([p['success'] for p in after])),
        original_regret=float(np.mean([p['regret'] for p in before])),masked_regret=float(np.mean([p['regret'] for p in after])),
        discovery=discovery,rows=rows))
    print(f'{len(rows)} exploratory frozen-weight probes complete')

if __name__=='__main__':main()
