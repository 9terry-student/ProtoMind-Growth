"""Exploratory fixed-hold acquisition audit by exact replay of frozen learning.

Not new independent model training. Original prequential proxy remains reported.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from track_b_origin.persistence import write_json
from track_b_v09.experiment import restore,make,assess,OFFSETS
from track_b_v09.worlds import SCHEDULE

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);rows=[];verified=[]
    for path in sorted((out/'checkpoints').glob('*.pt')):
        state=restore(path);canonical=state['learner'];index=state['lock']['model'];stage=state['lock']['stage']
        seed=OFFSETS[stage]+index*10000;learner=make(canonical.condition,index,seed+7);done=0
        for phase,(kind,count) in enumerate(SCHEDULE):
            probes=[]
            if kind!='old':
                baseline=assess(learner,kind,seed+500000,done,plans=False)['prediction_mse']
                probes.append(dict(actions=0,mse=baseline))
            for local in range(count):
                learner.observe(state['raw'][done]);done+=1
                if kind!='old' and (local+1)%4==0:
                    score=assess(learner,kind,seed+500000,done,plans=False)['prediction_mse']
                    probes.append(dict(actions=(local+1)*12,mse=score))
            if kind!='old':
                hit=next((probes[j]['actions'] for j in range(2,len(probes)) if
                          probes[j-1]['mse']<=.8*baseline and probes[j]['mse']<=.8*baseline),None)
                rows.append(dict(model=index,condition=canonical.condition,kind=kind,phase=phase,
                    initial_mse=baseline,probes=probes,acquisition_actions=hit,censored_at=count*12 if hit is None else None))
        assert learner.curves==canonical.curves and learner.events==canonical.events
        for k,v in canonical.net.state_dict().items():torch.testing.assert_close(v,learner.net.state_dict()[k],rtol=0,atol=0)
        assert learner.rng.bit_generator.state==canonical.rng.bit_generator.state
        verified.append(path.stem);print(path.stem+' exact learning replay',flush=True)
    write_json(out/'sample_efficiency_fixed_hold.json',dict(exploratory=True,exact_replay_runs=verified,
        criterion='20% reduction from pre-phase MSE on identical held observations, two consecutive 4-episode probes; 48-action measurement resolution, 192-action censoring',
        independent_models=5,note='diagnostic added after confirmation; not additional independent replications',rows=rows))

if __name__=='__main__':main()
