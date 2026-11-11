"""Instrument preserved v0.7 only; old confirmation seed is audit-only."""
from copy import deepcopy
from pathlib import Path
import ast
from unittest.mock import patch

import numpy as np
import torch

from track_b_origin.persistence import write_json
from track_b_v06.experiment import load_v05_frozen_checkpoint
import track_b_v07.loop as legacy
from track_b_v07.controller import ActiveRelationProbe

ROOT=Path(__file__).resolve().parents[1]


def main():
    torch.set_num_threads(1)
    timeline=[]
    original_simulator=legacy.simulator
    original_observe=ActiveRelationProbe.observe
    def simulator(kind,seed):
        env=original_simulator(kind,seed)
        step=env.step
        def actual(action):
            timeline.append(dict(event='environment_step_started',action=int(action)))
            obs=step(action)
            timeline.append(dict(event='environment_outcome_available',observation=obs.tolist()))
            return obs
        env.step=actual
        return env
    def observe(self,event,source,target,monitor):
        original_observe(self,event,source,target,monitor)
        if event is not None:
            rec=monitor.records.get(event['relation'])
            hypotheses=[rec.original_edge,rec.active_edge]+([rec.candidate_edge] if rec.candidate_edge is not None else [])
            unique=len({tuple(np.asarray(e.coefficients).ravel())+tuple(e.lower)+tuple(e.upper) for e in hypotheses})
            timeline.append(dict(event='legacy_observe_before_act',probe=deepcopy(event),
                                 state_when_probed=rec.status,validation_episodes=rec.confirmation_stats.get('episodes',0),
                                 predictive_gain=rec.predictive_gain,uncertainty=rec.uncertainty,
                                 distinct_relation_hypotheses=unique,
                                 note='No current action outcome has been obtained'))
    model,cells,edges,path,sha=load_v05_frozen_checkpoint(0,ROOT/'evidence/formal')
    loop=legacy.ContinuousPlanningLoop('E',model,cells,edges,path,sha,753101,
                                     static_warmup_episodes=16,validate_every_episodes=4)
    with patch.object(legacy,'simulator',simulator),patch.object(ActiveRelationProbe,'observe',observe):
        result=loop.run_schedule([('E5',8)])
    probes=[x for x in timeline if x['event']=='legacy_observe_before_act']
    assert probes and all(timeline[i+1]['event']=='environment_step_started'
                          for i,x in enumerate(timeline) if x['event']=='legacy_observe_before_act')
    result['mechanism_audit']=dict(
        baseline='68028d62973eef988c58738e569945ed2b90eeeb',eval_seed=753101,
        usage='old confirmation seed, audit and bug reproduction only',
        premature_observed_flags=len(probes),
        validations_after_planning_episodes=[x['episode_index']+1 for x in result['episode_logs'] if x['revalidated']],
        stable_active_budget_events=sum(x['state_when_probed']=='ACTIVE' and x['validation_episodes']>=4
            and float(x['predictive_gain'] or 0)>1.64*float(x['uncertainty'] or 0) for x in probes),
        identical_hypothesis_positive_score_events=sum(x['distinct_relation_hypotheses']==1
            and x['probe']['predicted_utility']>0 for x in probes),
        mechanism_5='Probes occur after scored horizon; same-episode goals cannot depend on their outcomes. Subsequent planning effects require monitor feedback.',
        timeline=timeline)
    out=ROOT/'results/v071_audit';out.mkdir(parents=True,exist_ok=True)
    write_json(out/'legacy_instrumentation.json',result)
    print(f'Logged {len(probes)} premature observation flags; validations at planning episodes 4 and 8')


if __name__=='__main__':
    main()
