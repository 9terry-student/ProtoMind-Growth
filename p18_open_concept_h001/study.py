"""Standalone minimal cold-start study, not an M1d-integrated Core.

Usage: python -m study --out RESULTS_DIR --seeds 2 (from this folder)
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from core import (ConceptLedger, begin, parameters, predict, propose_question,
                  sha, SharedRepresentation, IndependentPredictor)
from evaluator import PrivateWorld, evaluate_predictions


def episode(seed, regime, active, out, *, training_steps=220):
    world = PrivateWorld(seed, regime)
    rng = np.random.default_rng(seed+5500)
    # Disjoint sequential data: learner sees only (x, chosen_action, observed_effect).
    initial = world.observation(48)
    rows = [{"x": x.tolist(), "action": i % 2, "y": world.respond(x, i % 2)}
            for i, x in enumerate(initial)]
    shared, separate = begin(seed+3, rows, training_steps)
    prospective = world.observation(64)
    questions = []
    counts = [24, 24]
    for step, x in enumerate(prospective):
        q = propose_question(x, shared, separate, counts, active=active, rng=rng)
        a = q["action"]
        q.update({"step": step, "observed_x": x.tolist(), "outcome_before_selection": None})
        questions.append(q)
        rows.append({"x": x.tolist(), "action": a, "y": world.respond(x,a)})
        counts[a] += 1
    shared, separate = begin(seed+3, rows, training_steps)
    # This validation set is not the independent heldout evaluation. Its action
    # observations are charged to both arms equally.
    vx = world.observation(48)
    va = np.arange(48) % 2
    vy = np.array([world.respond(x,int(a)) for x,a in zip(vx,va)])
    ps, pi = predict(shared,vx), predict(separate,vx)
    vs = float(np.mean((ps[np.arange(len(va)),va]-vy)**2))
    vi = float(np.mean((pi[np.arange(len(va)),va]-vy)**2))
    theory = "INTEGRATE_SHARED_REPRESENTATION" if vs <= 0.95*vi else "HOLD_INTEGRATION"
    chosen = shared if theory.startswith("INTEGRATE") else separate
    test_x = world.observation(128)
    # Predictions and selected theory are locked before evaluator sees test truth.
    locked = {"shared":predict(shared,test_x).tolist(),
              "independent":predict(separate,test_x).tolist(),
              "selected_theory":theory,
              "test_x":test_x.tolist()}
    locked["predicted_action_choices"] = np.argmax(
        np.asarray(locked["shared"] if theory.startswith("INTEGRATE")
                   else locked["independent"]), axis=1).tolist()
    prefix=f"{regime}-{seed}-{'active' if active else 'random'}"
    checkpoint_file=out/f"{prefix}.checkpoint.pt"
    torch.save({"shared":shared.state_dict(),"independent":separate.state_dict(),
                "selected_theory":theory,"seed":seed,"regime":regime},checkpoint_file)
    checkpoint_sha256=hashlib.sha256(checkpoint_file.read_bytes()).hexdigest()
    # Persist predictions before evaluator-only test outcomes are computed.
    (out/f"{prefix}.prediction_lock.json").write_text(json.dumps(locked,sort_keys=True))
    locked_hash = sha(locked)
    s, truth = evaluate_predictions(world,test_x,np.asarray(locked["shared"]))
    i, _ = evaluate_predictions(world,test_x,np.asarray(locked["independent"]))
    selected = s if theory.startswith("INTEGRATE") else i
    masked = None
    if theory.startswith("INTEGRATE"):
        with torch.no_grad():
            z = torch.zeros((len(test_x),1))
            masked_prediction = shared.head(z).numpy()
        masked, _ = evaluate_predictions(world,test_x,masked_prediction)
    predictive_ranking_accuracy = float(np.mean(np.asarray(locked["predicted_action_choices"]) == np.argmax(truth,axis=1)))
    ledger = ConceptLedger.empty()
    ledger.publish("latent:z0", evidence={"validation_mse":vs,"competing_mse":vi,"status":theory})
    if theory == "HOLD_INTEGRATION":
        ledger.records["latent:z0"]["status"] = "HOLD"
        ledger.events.append({"event": "INTEGRATION_REJECTED", "cause": "VALIDATION_COMPETITOR_BETTER"})
    ledger.publish("predict:action0", depends_on=["latent:z0"] if theory.startswith("INTEGRATE") else (),
                   evidence={"heldout_mse":selected["per_action_mse"][0]})
    ledger.publish("predict:action1", depends_on=["latent:z0"] if theory.startswith("INTEGRATE") else (),
                   evidence={"heldout_mse":selected["per_action_mse"][1]})
    result = {"seed":seed,"regime":regime,"arm":"ACTIVE" if active else "RANDOM",
              "state":"DEVELOPMENT_ONLY", "selection":theory, "train_actions":len(rows),
              "validation_actions":len(va),"total_learning_actions":len(rows)+len(va),
              "unseen_test_pairs":len(test_x)*2,
              "offline_predictive_action_ranking_accuracy":predictive_ranking_accuracy,
              "actions_counts":counts,"questions_from_disagreement":sum(q["trigger"].startswith("RIVAL") for q in questions),
              "valid_mse":{"shared":vs,"independent":vi},
              "test_mse":{"shared":s["mse"],"independent":i["mse"],"selected":selected["mse"],
                          "latent_masked":None if masked is None else masked["mse"]},
              "shared_parameters":parameters(shared),"independent_parameters":parameters(separate),
              "locked_predictions_sha256":locked_hash,"checkpoint_sha256":checkpoint_sha256,"provenance":{
                  "learner_architecture":"HUMAN_SPECIFIED_PRIOR",
                  "learned_weights_and_selected_questions":"PROTOMIND_CORE_GENERATED",
                  "evaluation_truth":"EVALUATOR_ONLY"},
              "knowledge":ledger.records,
              "capability_claim":"PREDICTIVE_ONLY_NO_CAUSAL_EXECUTION_AUTHORITY"}
    prefix=f"{regime}-{seed}-{'active' if active else 'random'}"
    (out/f"{prefix}.json").write_text(json.dumps({"result":result,"questions":questions,
                   "training_transitions":rows,"selection_validation_rows":[{"x":x.tolist(),"action":int(a),"y":float(y)} for x,a,y in zip(vx,va,vy)],
                   "locked_predictions":locked,"heldout_evaluator_truth":truth.tolist()},
                   indent=2,sort_keys=True,ensure_ascii=False))
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,default=2)
    p.add_argument("--steps",type=int,default=220)
    a=p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True,exist_ok=True)
    results=[]
    for regime in ("SHARED","ROTATED_SHARED","UNRELATED_NEGATIVE"):
        for seed in range(1,1+a.seeds):
            for active in (True,False):
                results.append(episode(seed,regime,active,a.out,training_steps=a.steps))
    summary={"state":"DEVELOPMENT_ONLY", "independent_confirmation_runs":0,
             "independent_confirmation_seeds":[], "base_commit":"0f06f946e31b8f6e47101940cbaa10b6aa8c363c",
             "status":"SCIENTIFIC_HOLD", "design_limitations":[
                 "Standalone toy world, not M1d integrated",
                 "Human-specified scalar bottleneck and gradient algorithm",
                 "No independent confirmation, causal verification, or human-unknown discovery",
                 "Developer knows evaluator mechanisms; Core module does not import them"],
             "results":results}
    (a.out/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True,ensure_ascii=False))
    print(json.dumps({"episodes":len(results),"regimes":{
            k:[{"arm":r["arm"],"selection":r["selection"],"mse":round(r["test_mse"]["selected"],4)}
               for r in results if r["regime"]==k] for k in
            ("SHARED","ROTATED_SHARED","UNRELATED_NEGATIVE")}},indent=2))

if __name__ == '__main__':
    main()
