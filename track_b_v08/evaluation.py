"""Independent post-execution oracle; nothing returned to the live policy."""
from copy import deepcopy
from itertools import product
from time import perf_counter
import numpy as np
from track_b_v05.environment import simulator
from track_b_origin.representation import advance
from .planner import rollout


def terminal_values(env,remaining,axis):
    """Enumerate simulator branches without equations, labels or special action identities."""
    values=[]
    for action in range(5):
        branch=deepcopy(env);obs=branch.step(action)
        if remaining==1:values.append(float(obs[axis]))
        else:values.extend(terminal_values(branch,remaining-1,axis))
    return values


def evaluate(loop,result):
    began=perf_counter();oracle_steps=0
    for ep,log in zip(loop.episodes,result['episode_logs']):
        h=log['horizon'];goal=log['goal'];axis=2;tol=log['tolerance']
        env=simulator(log['regime_evaluator_only'],loop.seed+10000+log['episode_index']*17)
        env.reset()
        vals=np.asarray(terminal_values(env,h,axis));errors=np.abs(vals-goal)
        oracle_steps+=sum(5**i for i in range(1,h+1))
        log['oracle_best_error']=float(errors.min());log['reachable']=bool(errors.min()<=tol)
        # Actual action prefix is used only by this evaluator after the complete run.
        regret_steps=[]
        for t,action in enumerate(ep.actions[:h]):
            remaining=h-t
            table=errors if t==0 else np.abs(np.asarray(terminal_values(env,remaining,axis))-goal)
            if t:oracle_steps+=sum(5**i for i in range(1,remaining+1))
            action_best=table.reshape(5,-1).min(1)
            regret_steps.append(float(action_best[action]-table.min()))
            env.step(int(action))
        # Telescopes exactly for deterministic benchmarks (verified and reported).
        log['oracle_planning_loss']=log['final_goal_error']-log['oracle_best_error']
        log['oracle_step_action_losses']=regret_steps
        log['oracle_loss_decomposition_error']=abs(sum(regret_steps)-log['oracle_planning_loss'])
        if 'planning_v08' not in log:
            log['planning_v08']=[dict(prediction_rows=h*5**h,comparison_rows=2*h*5**h,
                remaining=h,candidate_count=5**h,particles=1,actions=log['planned_actions'],
                source=-1,solver_gap=0.)]
        log['goal_actions']=ep.actions[:h].tolist()
    logs=result['episode_logs'];reach=[e for e in logs if e['reachable']]
    follow=[]
    for e in logs:
        schedule=result['schedule'];phase=e['phase_index']
        offset=e['episode_index']-sum(x['episodes'] for x in schedule[:phase])
        if 1<=offset<=8 and (len(schedule)==1 or phase>0):follow.append(e)
    def metrics(selected):
        reachable=[e for e in selected if e['reachable']]
        return dict(episodes=len(selected),successes=sum(e['goal_success'] for e in selected),
            reachable=len(reachable),reachable_successes=sum(e['goal_success'] for e in reachable),
            goal_success_rate=float(np.mean([e['goal_success'] for e in selected])),
            reachable_goal_success_rate=float(np.mean([e['goal_success'] for e in reachable])) if reachable else None,
            final_goal_error_mean=float(np.mean([e['final_goal_error'] for e in selected])),
            oracle_planning_loss=float(np.mean([e['oracle_planning_loss'] for e in selected])),
            oracle_best_error=float(np.mean([e['oracle_best_error'] for e in selected])))
    result['metrics'].update(metrics(logs))
    result['metrics']['followup']=metrics(follow)
    result['metrics'].update(goal_planning_rows=sum(x['prediction_rows'] for e in logs for x in e['planning_v08']),
        goal_comparison_rows=sum(x['comparison_rows'] for e in logs for x in e['planning_v08']),
        goal_plan_calls=sum(len(e['planning_v08']) for e in logs),environment_actions=192+12*len(logs),
        oracle_environment_steps=oracle_steps,oracle_evaluation_seconds=perf_counter()-began,
        max_oracle_decomposition_error=max(e['oracle_loss_decomposition_error'] for e in logs))
    # Update phase summaries whose legacy fields were calculated before the post-hoc oracle.
    result['phases']=[dict(phase_index=i,regime=x['regime'],**metrics([e for e in logs if e['phase_index']==i]))
                      for i,x in enumerate(result['schedule'])]
    result['oracle_boundary']='Post-policy evaluation; no oracle data enters planner, posterior or validation'
    return result
