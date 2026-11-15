"""Descriptive, seed-paired analysis; never selects a confirmation policy."""
import argparse
import json
import numpy as np
from track_b_origin.persistence import write_json
from track_b_v08.experiment import ROOT,CONDITIONS,SCENARIOS

COMPARISONS=(('N_CL','N_OL','재계획만 추가'),('G_CL','N_CL','고정 관계 그래프 추가'),
    ('A_CL','G_CL','온라인 관계 적응 추가'),('I_CL','A_CL','I 탐색·조기 검증 추가'),
    ('I_CL','I','I에 재계획 추가'),('U_CL','I_CL','관계 후보 분포를 의사결정에 연결'),
    ('U_CL','U_mean','불확실성 분포 전파'),('U_CL','U_no_probe','능동 관계 탐색'),
    ('U_CL','U_no_validation','온라인 관계 검증·수정'))

def pool(rows):
    logs=[e for r in rows for e in r['episode_logs']]
    reach=[e for e in logs if e['reachable']]
    total=len(logs)
    follow=[r['metrics']['followup'] for r in rows]
    plans=[x for e in logs for x in e['planning_v08']]
    loss=sum(e['oracle_planning_loss'] for e in logs)
    last_loss=sum(e['oracle_step_action_losses'][-1] for e in logs)
    result=dict(episodes=total,successes=sum(e['goal_success'] for e in logs),reachable=len(reach),
        reachable_successes=sum(e['goal_success'] for e in reach),
        goal_success_rate=float(np.mean([e['goal_success'] for e in logs])),
        reachable_goal_success_rate=float(np.mean([e['goal_success'] for e in reach])) if reach else None,
        final_goal_error_mean=float(np.mean([e['final_goal_error'] for e in logs])),
        oracle_planning_loss=loss/total,oracle_best_error=float(np.mean([e['oracle_best_error'] for e in logs])),
        last_action_oracle_loss=last_loss/total,earlier_actions_oracle_loss=(loss-last_loss)/total,
        oracle_optimal_episodes=sum(abs(e['oracle_planning_loss'])<1e-6 for e in logs),
        goal_planning_rows=sum(r['metrics']['goal_planning_rows'] for r in rows),
        comparison_rows=sum(r['metrics']['goal_comparison_rows'] for r in rows),
        loop_wall_seconds=sum(r['metrics']['compute_cost']['wall_seconds'] for r in rows),
        posthoc_oracle_seconds=sum(r['metrics']['oracle_evaluation_seconds'] for r in rows),
        environment_actions=sum(r['metrics']['environment_actions'] for r in rows),
        goal_plan_calls=sum(r['metrics']['goal_plan_calls'] for r in rows),
        probe_actions=sum(r['metrics']['probe_actions'] for r in rows),
        probe_model_rows=sum(r['metrics']['probe_compute_rows'] for r in rows),
        validation_calls=sum(r['metrics']['validation_calls'] for r in rows),
        followup_successes=sum(r['successes'] for r in follow),followup_episodes=sum(r['episodes'] for r in follow),
        nonzero_uncertainty_plans=sum(x.get('predicted_terminal_variance',0)>1e-10 for x in plans),
        solver_max_gap=max(x['solver_gap'] for x in plans))
    uncertain=[(e,e['planning_v08'][-1]) for e in logs if 'predicted_success_probability' in e['planning_v08'][-1]]
    if uncertain:
        result['final_plan_brier']=float(np.mean([(x['predicted_success_probability']-int(e['goal_success']))**2 for e,x in uncertain]))
    return result

def analyze(stage):
    rows=[json.loads(p.read_text()) for p in (ROOT/f'results/v08_{stage}/runs').glob('*.json')]
    overall={c:pool([r for r in rows if r['condition']==c]) for c in CONDITIONS}
    per_seed={c:{str(s):pool([r for r in rows if r['condition']==c and r['seed_index']==s]) for s in range(3)} for c in CONDITIONS}
    comparisons=[]
    for a,b,label in COMPARISONS:
        metrics={}
        for key in ('goal_success_rate','reachable_goal_success_rate','final_goal_error_mean','oracle_planning_loss','last_action_oracle_loss'):
            values=[per_seed[a][str(s)][key]-per_seed[b][str(s)][key] for s in range(3)]
            metrics[key]=dict(pooled_delta=overall[a][key]-overall[b][key],per_seed=values,
                mean=float(np.mean(values)),sd=float(np.std(values,ddof=1)))
        comparisons.append(dict(a=a,b=b,label=label,metrics=metrics))
    by_scenario={s:{c:pool([r for r in rows if r['condition']==c and r['scenario']==s]) for c in CONDITIONS} for s in SCENARIOS}
    return dict(stage=stage,runs=len(rows),overall=overall,per_seed=per_seed,comparisons=comparisons,by_scenario=by_scenario)

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['development','confirmation'],required=True);a=p.parse_args()
    result=analyze(a.stage);write_json(ROOT/f'results/v08_{a.stage}_analysis.json',result)
    for c,r in result['overall'].items():print(c,f"{r['successes']}/{r['episodes']}",f"reachable {r['reachable_successes']}/{r['reachable']}",f"error {r['final_goal_error_mean']:.6f}",f"loss {r['oracle_planning_loss']:.6f}")

if __name__=='__main__':main()
