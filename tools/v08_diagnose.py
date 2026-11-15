"""Failure analysis only on preserved confirmation data; no policy selection."""
from itertools import product
from pathlib import Path
import json
import numpy as np
import torch
from track_b_v06.experiment import load_v05_frozen_checkpoint
from track_b_v06.loop import load_v06_checkpoint
from track_b_v05.core import effect
from track_b_v05.planning import Prediction
from track_b_origin.representation import advance
from track_b_origin.persistence import write_json

ROOT=Path(__file__).resolve().parents[1]

def main():
    torch.set_num_threads(1)
    rows=[]; episodes=[]
    for seed in range(3):
        model,cells,_,_,_=load_v05_frozen_checkpoint(seed,ROOT/'evidence/formal')
        node=Prediction(model,cells)
        for p in sorted((ROOT/'results/v071_confirmation/runs').glob(f'*_seed{seed}_*.json')):
            r=json.loads(p.read_text())
            if r['condition'] not in ('D','I'):continue
            state=load_v06_checkpoint(ROOT/'results/v071_confirmation/checkpoints'/p.with_suffix('.pt').name)
            catalog=state['v071_audit']['audit_edge_catalog']
            for ep,log in zip(state['episodes'],r['episode_logs']):
                h=log['horizon'];tokens={tuple(t) for t in log['active_tokens']}
                edges=[e for t,e in catalog.items() if t in tokens]
                pred=Prediction(model,cells,edges)
                seq=np.asarray([ep.actions[:h]])
                roll=pred.rollout(ep.history,seq)[0][0]
                histories=ep.histories()[:h]
                base,targets,_=node.predict(histories,ep.actions[:h],np.full(h,-1))
                source=np.r_[-1,targets[:-1]]
                teacher=pred.predict(histories,ep.actions[:h],source)[0]
                # Evaluator-only, optimistic best single known edge or null at each actual row.
                # This is a relation-catalogue bound, not a physical causal label.
                relation_oracle=base.copy()
                for t in range(h):
                    candidates=[base[t]]
                    for e in catalog.values():
                        if (int(source[t]),int(targets[t]))==(e.source[0],e.target[0]):
                            candidates.append(base[t]+effect(histories[t:t+1],e)[0])
                    losses=np.square(np.stack(candidates)-ep.outcomes[t]).mean(axis=1)
                    relation_oracle[t]=candidates[int(np.argmin(losses))]
                item=dict(condition=r['condition'],scenario=r['scenario'],seed=seed,
                    episode=log['episode_index'],reachable=log['reachable'],success=log['goal_success'],
                    error=log['final_goal_error'],oracle_error=log['oracle_best_error'],
                    regret=log['final_goal_error']-log['oracle_best_error'],
                    node_mse=float(np.square(base-ep.outcomes[:h]).mean()),
                    graph_teacher_mse=float(np.square(teacher-ep.outcomes[:h]).mean()),
                    relation_oracle_mse=float(np.square(relation_oracle-ep.outcomes[:h]).mean()),
                    terminal_rollout_axis_mse=float((roll[-1,2]-ep.outcomes[h-1,2])**2),
                    terminal_teacher_axis_mse=float((teacher[-1,2]-ep.outcomes[h-1,2])**2))
                # Exhaustive candidate-space minimization separates search implementation from scoring.
                if log['reachable'] and not log['goal_success']:
                    sequences=np.asarray(list(product(range(5),repeat=h)))
                    rolls=pred.rollout(ep.history,sequences)[0]
                    scores=np.abs(rolls[:,-1,2]-log['goal'])
                    index=int(np.flatnonzero(np.all(sequences==seq[0],axis=1))[0])
                    item['reconstructed_score_gap']=float(scores[index]-scores.min())
                    item['reconstruction_caveat']='active tokens recovered; historical coherent sibling mask not serialized'
                episodes.append(item)
    for c in ('D','I'):
        logs=[e for e in episodes if e['condition']==c]
        failures=[e for e in logs if e['reachable'] and not e['success']]
        rows.append(dict(condition=c,episodes=len(logs),success=sum(e['success'] for e in logs),
            reachable=sum(e['reachable'] for e in logs),avoidable_failures=len(failures),
            unreachable=sum(not e['reachable'] for e in logs),
            all_means={k:float(np.mean([e[k] for e in logs])) for k in ('regret','node_mse','graph_teacher_mse','relation_oracle_mse','terminal_rollout_axis_mse','terminal_teacher_axis_mse')},
            avoidable_failure_means={k:float(np.mean([e[k] for e in failures])) for k in ('regret','node_mse','graph_teacher_mse','relation_oracle_mse','terminal_rollout_axis_mse','terminal_teacher_axis_mse')}))
    write_json(ROOT/'results/v08_initial_diagnosis.json',dict(baseline='539e97e5eb13becff67da4893786b784c1e286fc',
        purpose='failure analysis only; old confirmation excluded from new policy selection',summary=rows,episodes=episodes))
    print(json.dumps(rows,indent=2))

if __name__=='__main__':main()
