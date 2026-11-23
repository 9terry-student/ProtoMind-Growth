"""H002 exploratory: paired candidate pools; model-generated probes vs two controls.

Not an M1d-integrated Core. Neither novelty nor confirmatory testing is asserted.
Prediction locks are written before evaluator test outcomes are calculated.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from core import begin, predict, parameters, sha, SharedRepresentation, IndependentPredictor
from evaluator import PrivateWorld, evaluate_predictions
from question_policy import POLICIES, choose_probe

REGIMES = ('SHARED', 'ROTATED_SHARED', 'UNRELATED_NEGATIVE')


def episode(seed, regime, policy, out, *, steps=60, rounds=6, probes_per_round=8,
            pool_size=32):
    # Initial observations, candidate pools, validation and unseen evaluation cases
    # are generated before inquiry, using the same seed for the 3 paired arms.
    world = PrivateWorld(seed, regime)
    rng = np.random.default_rng(40000 + seed)
    initial = world.observation(48)
    pools = [world.observation(pool_size) for _ in range(rounds)]
    validation_x = world.observation(48)
    test_x = world.observation(128)
    # Noise sequence also uses the same seed; each arm consumes 48+48+48 feedback
    # events in the same order, though selected states and actions may differ.
    rows = [{'x':x.tolist(), 'action':i%2, 'y':world.respond(x,i%2)}
            for i,x in enumerate(initial)]
    probe_logs = []
    counts = [24,24]
    training_start = time.process_time()
    for rd, pool in enumerate(pools):
        shared, independent = begin(seed+3, rows, steps=steps)
        available = list(range(pool_size))
        for j in range(probes_per_round):
            choice = choose_probe(pool, available, shared, independent, counts, policy, rng)
            idx, a = choice['index'], choice['action']
            # Pre-outcome commitment in memory, explicit input and prediction trace.
            record = {**choice, 'round':rd, 'step':rd*probes_per_round+j,
                      'x':pool[idx].tolist(), 'outcome_before_choice':None}
            probe_logs.append(record)
            rows.append({'x':pool[idx].tolist(), 'action':a,
                         'y':world.respond(pool[idx], a)})
            available.remove(idx)
            counts[a] += 1
    shared, independent = begin(seed+3, rows, steps=steps)
    training_cpu = time.process_time() - training_start
    # Same 48 evaluation interactions and model choice rule for all inquiry arms.
    validation_actions = np.arange(len(validation_x))%2
    val_truth = np.asarray([world.respond(x,int(a)) for x,a in zip(validation_x,validation_actions)])
    s_val = predict(shared, validation_x)[np.arange(len(validation_x)), validation_actions]
    i_val = predict(independent,validation_x)[np.arange(len(validation_x)), validation_actions]
    s_loss=float(np.mean((s_val-val_truth)**2))
    i_loss=float(np.mean((i_val-val_truth)**2))
    theory = 'INTEGRATE' if s_loss <= 0.95*i_loss else 'HOLD_INTEGRATION'
    p_s, p_i = predict(shared,test_x), predict(independent,test_x)
    test_lock = dict(theory=theory, predicted_shared=p_s.tolist(),
                     predicted_independent=p_i.tolist(),test_observations=test_x.tolist(),
                     selected_predicted_actions=np.argmax(p_s if theory=='INTEGRATE' else p_i,axis=1).tolist(),
                     candidate_question_count=len(probe_logs),
                     provenance={'question_policy':'HUMAN_SPECIFIED_PRIOR',
                                 'selected_probes':'PROTOMIND_CORE_GENERATED' if policy!='RANDOM' else 'RANDOM_CONTROL',
                                 'environment_truth':'EVALUATOR_ONLY'})
    name=f'{regime}-{seed}-{policy}'
    out.mkdir(parents=True, exist_ok=True)
    locked_path=out/f'{name}.prediction_lock.json'
    locked_path.write_text(json.dumps(test_lock,sort_keys=True,allow_nan=False))
    locked_hash=sha(test_lock)
    # THE EVALUATOR HAS NOT BEEN CALLED ON THE UNSEEN TEST PAIRS UNTIL NOW.
    s_eval, truth=evaluate_predictions(world,test_x,p_s)
    i_eval,_=evaluate_predictions(world,test_x,p_i)
    score=s_eval if theory=='INTEGRATE' else i_eval
    oracle_actions=np.argmax(truth,axis=1)
    rank_correct=float(np.mean(np.asarray(test_lock['selected_predicted_actions'])==oracle_actions))
    result=dict(regime=regime,seed=seed,policy=policy,development_only=True,
                training_actions=len(rows),validation_actions=len(validation_x),
                prospective_test_pairs=len(test_x)*2,question_count=len(probe_logs),
                candidate_contexts_per_round=pool_size,
                action_counts=counts,gradient_steps=steps*2*(rounds+1),
                model_fits=2*(rounds+1),cpu_training_seconds=training_cpu,
                shared_parameters=parameters(shared),independent_parameters=parameters(independent),
                validation_mse={'shared':s_loss,'independent':i_loss},
                selected_theory=theory,
                heldout_mse={'shared':s_eval['mse'],'independent':i_eval['mse'],'selected':score['mse']},
                prospective_action_ranking_accuracy=rank_correct,
                false_unification=(regime=='UNRELATED_NEGATIVE' and theory=='INTEGRATE'),
                prediction_lock_sha256=locked_hash)
    (out/f'{name}.json').write_text(json.dumps(dict(result=result,probes=probe_logs,
                                                   train_rows=rows,validation_x=validation_x.tolist(),
                                                   validation_a=validation_actions.tolist(),
                                                   validation_y=val_truth.tolist(),
                                                   unseen_evaluator_truth=truth.tolist()),
                                              sort_keys=True,allow_nan=False))
    torch.save({'shared':shared.state_dict(),'independent':independent.state_dict(),
                'seed':seed,'regime':regime,'policy':policy},out/f'{name}.checkpoint.pt')
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seeds',type=int,default=4)
    p.add_argument('--steps',type=int,default=60)
    args=p.parse_args()
    torch.set_num_threads(1)
    results=[]
    for regime in REGIMES:
        for seed in range(1,args.seeds+1):
            for policy in POLICIES:
                results.append(episode(seed,regime,policy,args.out,steps=args.steps))
    grouped=[]
    for regime in REGIMES:
        for pol in POLICIES:
            rows=[r for r in results if r['regime']==regime and r['policy']==pol]
            grouped.append({'regime':regime,'policy':pol,'n_worlds':len(rows),
                            'mean_test_mse':float(np.mean([r['heldout_mse']['selected'] for r in rows])),
                            'false_unifications':sum(r['false_unification'] for r in rows),
                            'integrations':sum(r['selected_theory']=='INTEGRATE' for r in rows),
                            'mean_action_ranking_accuracy':float(np.mean([r['prospective_action_ranking_accuracy'] for r in rows]))})
    summary=dict(state='DEVELOPMENT_ONLY',research_hypothesis='H-P18-OPEN-CONCEPT-QUESTION-002',
                 scientific_hold=True, independent_confirmation_seeds=[],
                 independent_confirmation_runs=0,regimes=REGIMES,policies=POLICIES,
                 arms=grouped,results=results,
                 limitations=['External researcher designed active question policy and synthetic worlds',
                 'No actual transfer across worlds or physical causal discovery',
                 'Candidate observation states are provided as intervention options',
                 'Model capacities matched approximately, gradient count equal; actual FLOPs may differ',
                 'Small development sample with dependent interventions; no confirmatory claims'])
    (args.out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,sort_keys=True,indent=2))
    print(json.dumps({'episodes':len(results),'grouped':grouped},indent=2))

if __name__=='__main__':
    main()
