"""Planner-only CPU timing on identical recorded numeric histories; zero environment actions."""
from itertools import product
from time import perf_counter
import numpy as np
import torch
from track_b_origin.persistence import write_json
from track_b_v06.experiment import load_v05_frozen_checkpoint
from track_b_v06.loop import load_v06_checkpoint
from track_b_v08.experiment import ROOT
from track_b_v08.loop import AdaptiveLoop
from track_b_v08.planner import GoalPlanner

def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    rows=[]
    for seed in range(3):
        model,cells,edges,path,sha=load_v05_frozen_checkpoint(seed,ROOT/'evidence/formal')
        loop=AdaptiveLoop('U_CL',model,cells,edges,path,sha,10258101,
            static_warmup_episodes=16,validate_every_episodes=4)
        state=load_v06_checkpoint(ROOT/f'results/v08_development/checkpoints/E5_seed{seed}_U_CL.pt')
        loop.monitor.load_state_dict(state['monitor']);loop.controller.load_state_dict(state['controller'])
        loop._restore_audit_state(state['v071_audit'])
        ep=state['episodes'][0];histories=ep.histories()
        _,target,_=loop.base_predictor.predict(histories,ep.actions,np.full(12,-1))
        sources=np.r_[-1,target[:-1]]
        for h in (2,3,4):
            for repeat in range(6):
                # Rotate order to reduce timing bias from concurrent CPU load.
                modes=['legacy_open','hard_closed','mean_closed','ensemble_closed']
                modes=modes[repeat%4:]+modes[:repeat%4]
                for mode in modes:
                    planner=GoalPlanner(loop.controller,loop.bank,mode.split('_')[0] if mode!='legacy_open' else 'hard',12)
                    began=perf_counter()
                    if mode=='legacy_open':
                        loop.controller.plan(histories[0],list(product(range(5),repeat=h)),2,.65)
                    else:
                        for t in range(h):
                            planner.plan(histories[t],list(product(range(5),repeat=h-t)),2,.65,int(sources[t]))
                    seconds=perf_counter()-began
                    if repeat>0:rows.append(dict(seed=seed,horizon=h,repeat=repeat,mode=mode,seconds=seconds))
    aggregate={}
    for mode in sorted({r['mode'] for r in rows}):
        group=[r['seconds'] for r in rows if r['mode']==mode]
        aggregate[mode]=dict(mean_seconds=float(np.mean(group)),median_seconds=float(np.median(group)),
            per_horizon={str(h):float(np.mean([r['seconds'] for r in rows if r['mode']==mode and r['horizon']==h])) for h in (2,3,4)})
    for item in aggregate.values():item['ratio_to_legacy_open']=item['mean_seconds']/aggregate['legacy_open']['mean_seconds']
    write_json(ROOT/'results/v08_planner_benchmark.json',dict(environment_actions=0,
        data='Identical first recorded development E5 U_CL episode histories, same final posterior/controller per seed',
        repeats_after_one_warmup=5,diagnostic_comparisons_included=True,aggregate=aggregate,raw=rows))
    print(aggregate)

if __name__=='__main__':main()
