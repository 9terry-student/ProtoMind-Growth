"""Post hoc first-menu intervention on the *same* locked initial state.

This evaluator-side diagnostic uses all candidate outcomes only after the main
development trajectories are sealed. It never supplies those outcomes upstream.
"""
import argparse
import copy
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .analyze import rho, stats
from .learner import Learner
from .study import Evaluator, LABELS
from .wire import digest, file_hash, lock


def read(path):
    return json.loads(path.read_bytes())


def audit_world(ev, source, out, config):
    first = read(source / "q00.lock.json")
    initial = read(source / "initial.json")
    sealed = read(source / "prediction.lock.json")
    recorded_result = read(source / "result.json")
    case = initial["case"]
    out.mkdir()
    xs = np.asarray(initial["diagnostic_x"])
    rows = initial["rows"]
    pre = Learner(case["learner_seed"])
    checkpoint_path = source / "model.pt"
    assert file_hash(checkpoint_path) == sealed["checkpoint_sha256"]
    ckpt = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
    for model, optimizer, weights, moments in zip(
            pre.models, pre.optimizers, ckpt["initial"], ckpt["initial_optim"], strict=True):
        model.load_state_dict(weights)
        optimizer.load_state_dict(moments)
    control = copy.deepcopy(pre)
    control.update(rows)
    unobserved_fit = control.predict(xs)
    original_choice = first["selected"]
    final_label = sealed["final_routed_label"]
    rows_out = []
    for i, action in np.ndindex((config["candidates"], 2)):
        branch = out / f"candidate-{i}-{action}"
        branch.mkdir()
        obs = ev.send("open", seed=case["seed"], family=case["family"], mode="paid", variant="native",
                      config=config, dir=str(branch.resolve()))
        assert obs["rows"] == rows and obs["diagnostic_x"] == initial["diagnostic_x"]
        assert ev.send("menu") == first["menu"]
        event = dict(first, selected=[i, action], source_query_sha256=file_hash(source / "q00.lock.json"),
                     purpose="POSTHOC_ALL_CANDIDATES_WITH_FIXED_INITIAL_STATE")
        event["selected_score"] = first["committed_scores"][i][action]
        query_lock = lock(branch / "q00.lock.json", event)
        response = ev.send("act", {"lock": event, "sha256": query_lock})
        row = [first["menu"]["observations"][i], action, response["y"]]
        lock(branch / "q00.response.json", {"row": row, **response})
        clone = copy.deepcopy(pre)
        clone.update(rows + [row])
        post = clone.predict(xs)
        vx = ev.send("route")
        h = lock(branch / "route.lock.json", {"contexts": vx, "predictions": clone.predict(vx).tolist(),
                                             "use": "validation closed without using outcomes for routing"})
        ev.send("route_results", h)
        prediction = {label: p.tolist() for label, p in zip(LABELS, post, strict=True)}
        prediction.update({f"{label}_no_data": p.tolist() for label, p in zip(LABELS, unobserved_fit, strict=True)})
        ph = lock(branch / "prediction.lock.json", {"trace_sha256": digest([[0, i, action]]),
                    "threshold": 0.20, "plans": {}, "predictions": prediction,
                    "learning_curve": [], "continuation_without_sample": {}, "source_model_sha256": file_hash(checkpoint_path),
                    "scope": "first locked menu only; retrospective counterfactual fit", "score": event["selected_score"],
                    "falsifier": "VOI score ranks marginal improvements above uniform choices"})
        outcome = ev.send("finish", ph)
        lock(branch / "result.json", outcome)
        if [i, action] == original_choice:
            archived = read(source / "q00.response.json")
            assert archived["y"] == response["y"]
            for label in LABELS:
                assert np.isclose(outcome["metrics"][label]["mse"], recorded_result["learning_curve"][1][label]["mse"],
                                  atol=1e-12, rtol=0)
        metrics = outcome["metrics"]
        row_out = {"candidate": i, "action": action, "chosen": [i, action] == original_choice,
                   "score": first["committed_scores"][i][action],
                   "reduction": first["components"]["predicted_variance_reduction"][i][action],
                   "local_variance": first["components"]["variance"][i][action],
                   "evaluation_query_high": outcome["query_high"][0], "response": row[-1]}
        for label in LABELS:
            for key in ("clean_mse", "high_mse"):
                control_error = metrics[f"{label}_no_data"][key]
                row_out[f"gain_{label}_{key}"] = None if control_error is None else control_error - metrics[label][key]
        rows_out.append(row_out)
    summary = {"case": case, "candidate_rows": rows_out, "fixed_reference_routing": final_label,
               "retrospective_only": True, "known_main_outcomes_before_diagnostic": True}
    lock(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("main_run", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run = read(a.main_run / "RUN.json")
    assert not read(a.main_run / "COMPLETED.json")["failures"]
    a.output.mkdir()
    study = run["protocol"]
    all_worlds, grouped = [], {}
    with Evaluator() as ev:
        for fam, seeds in study["roots"].items():
            grouped[fam] = {"clean_mse": [], "high_mse": []}
            for seed in seeds:
                name = f"{fam}-{seed}-paid-native-VOI_COMBINED"
                info = audit_world(ev, a.main_run / name, a.output / name, study["accounting"])
                label = info["fixed_reference_routing"]
                for endpoint in grouped[fam]:
                    items = info["candidate_rows"]
                    xs = [v[f"gain_{label}_{endpoint}"] for v in items]
                    if xs[0] is None:
                        continue
                    chosen = next(v[f"gain_{label}_{endpoint}"] for v in items if v["chosen"])
                    grouped[fam][endpoint].append({"seed": seed,
                        "score_rho": rho([v["score"] for v in items], xs),
                        "variance_reduction_rho": rho([v["reduction"] for v in items], xs),
                        "chosen_minus_uniform_gain": chosen - mean(xs), "chosen_gain": chosen})
                all_worlds.append(name)
                print(f"{name}: 16 matched candidate outcomes checked", flush=True)
    metrics = {fam: {name: {"worlds": rows,
                        "chosen_minus_uniform_gain": stats([v["chosen_minus_uniform_gain"] for v in rows]),
                        "mean_score_rho": mean(v["score_rho"] for v in rows),
                        "mean_variance_reduction_rho": mean(v["variance_reduction_rho"] for v in rows)}
                    for name,rows in assays.items() if rows} for fam,assays in grouped.items()}
    lock(a.output / "CANDIDATE_ANALYSIS.json", {"state": "POSTHOC_DEVELOPMENT_ONLY",
         "main_run_configuration_sha256": file_hash(a.main_run / "RUN.json"),
         "quantities": {"worlds": len(all_worlds), "simulated_candidate_branches": len(all_worlds) * 16},
         "worlds": all_worlds, "metrics": metrics})


if __name__ == "__main__":
    main()
