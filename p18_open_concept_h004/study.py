"""Prospective development study. The evaluator is a separate subprocess."""
import argparse
import copy
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import psutil
import torch

from .learner import Inquiry, Learner, NeuralRecipe, choose, goal_plan
from .wire import digest, file_hash, lock, raw

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_bytes())
LABELS = ("shared", "independent")
CF_STEPS = {0, 6, 12}


class Evaluator:
    def __enter__(self):
        self.proc = subprocess.Popen([sys.executable, "-B", "-m", "p18_open_concept_h004.evaluator"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        return self

    def __exit__(self, *exc):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.proc.stdout.close()

    def send(self, op, *args, **fields):
        request = {"op": op, "args": args, **fields}
        self.proc.stdin.write(raw(request) + b"\n")
        self.proc.stdin.flush()
        answer = self.proc.stdout.readline()
        if not answer:
            raise RuntimeError(f"evaluator pipe closed during {op}")
        return json.loads(answer)


def choose_route(pred, truth):
    errors = ((pred - truth) ** 2).mean(axis=(1, 2))
    if len(errors) == 1:
        return 0, errors.tolist()
    return int(errors[0] > 0.95 * errors[1]), errors.tolist()


def as_dict(values, labels):
    return {name: p.tolist() for name, p in zip(labels, values, strict=True)}


def positional_budget(account, initial, val_actions):
    paid_units = account["charged_units"]
    return {**account, "calibration_sample_actions": len(initial), "calibration_repeat_actions": len(initial) // 2,
            "routing_validation_actions": val_actions, "calibration_context_reads": len(initial) // 4,
            "routing_context_reads": val_actions // 2, "calibration_moves": 0, "routing_moves": 0,
            "training_paid_units_all_stages": paid_units + len(initial) + val_actions + len(initial) // 4 + val_actions // 2}


def episode(ev, out, case, config, recipe, code_hashes):
    out.mkdir(parents=True)
    t_start, wall = time.process_time(), time.perf_counter()
    obs = ev.send("open", seed=case["seed"], family=case["family"], mode=case["mode"],
                  variant=case["variant"], config=config, dir=str(out.resolve()))
    rng = np.random.default_rng(case["learner_seed"])
    process = psutil.Process()
    peak = process.memory_info().rss
    initial = obs["rows"]
    history = initial.copy()
    diagnostics_x = np.asarray(obs["diagnostic_x"])
    initial_sha = lock(out / "initial.json", {"rows": initial, "diagnostic_x": obs["diagnostic_x"],
                       "evaluator_pid": ev.proc.pid, "case": case, "code_hashes": code_hashes})
    learner = Learner(case["learner_seed"], recipe)
    inquiry = Inquiry(case["learner_seed"], initial)
    labels = ("neural",) if recipe else LABELS
    policy = "VOI_COMBINED" if case["arm"] == "NO_DEPENDENCY" else case["arm"]
    timing = dict(fit=0.0, inquiry=0.0, audit=0.0)
    t = time.process_time()
    learner.update(history, cold=True)
    timing["fit"] += time.process_time() - t
    t = time.process_time()
    initial_model = copy.deepcopy(learner)
    initial_scores = learner.predict(diagnostics_x)
    curves = [as_dict(initial_scores, labels)]
    timing["audit"] += time.process_time() - t
    trace, receipts, cf = [], [], {}
    while (menu := ev.send("menu")) is not None:
        step = len(trace)
        xs = np.asarray(menu["observations"])
        t = time.process_time()
        selection, score, features, prediction = choose(policy, xs, learner, history, inquiry, rng)
        timing["inquiry"] += time.process_time() - t
        candidate, act = selection
        event = {"step": step, "selected": selection, "menu": menu, "prior_trace": digest(trace),
                 "prior_observations": digest(history), "initial_file": initial_sha, "versions": code_hashes,
                 "rival_models": labels, "rival_predictions": prediction.tolist(),
                 "committed_scores": score.tolist() if score is not None else None,
                 "selected_score": float(score[candidate, act]) if score is not None else None,
                 "components": {k: v.tolist() for k, v in features.items()},
                 "scope": "locally reachable one-step diagnostic interaction in one synthetic world",
                 "falsifier": PROTOCOL["falsifier"], "cost_before_action": {**learner.cost(), **timing},
                 "origin": "PROTOMIND_CORE_GENERATED" if policy not in
                     {"RANDOM", "NEURAL_RANDOM", "QUESTION_REPLACE", "SCORE_SHUFFLE"} else "HUMAN_SPECIFIED_PRIOR"}
        if case["mode"] != "tune" and policy in {"VOI_COMBINED", "NOISE_ONLY", "PURE_NOISE"} and step in CF_STEPS:
            t = time.process_time()
            shadow = copy.deepcopy(learner)
            shadow.update(history)
            cf[str(step)] = as_dict(shadow.predict(diagnostics_x), labels)
            timing["audit"] += time.process_time() - t
        qh = lock(out / f"q{step:02d}.lock.json", event)
        response = ev.send("act", {"lock": event, "sha256": qh})
        trace.append([step, candidate, act])
        row = [xs[candidate].tolist(), act, response["y"]]
        history.append(row)
        receipts.append(lock(out / f"q{step:02d}.response.json", {"row": row, **response}))
        t = time.process_time()
        learner.update(history)
        timing["fit"] += time.process_time() - t
        t = time.process_time()
        curves.append(as_dict(learner.predict(diagnostics_x), labels))
        peak = max(peak, process.memory_info().rss)
        timing["audit"] += time.process_time() - t

    route_x = ev.send("route")
    final_rivals = learner.predict(route_x)
    initial_rivals = initial_model.predict(route_x)
    route_sha = lock(out / "route.lock.json", {"x": route_x, "rival_predictions": final_rivals.tolist(),
                     "initial_predictions": initial_rivals.tolist(), "history": digest(history)})
    validation = np.asarray(ev.send("route_results", route_sha))
    selected, errors = choose_route(final_rivals, validation)
    selected_initial, initial_errors = choose_route(initial_rivals, validation)
    if case["mode"] == "tune":
        result = {"case": case, "recipe": recipe.__dict__, "route_mse": errors[0], "validation": validation.tolist(),
                  "cost": learner.cost(), "cpu": time.process_time() - t_start, "n_queries": len(trace)}
        lock(out / "tuning_result.json", result)
        return result

    goal_data = ev.send("goals")
    goal_x = np.asarray(goal_data["contexts"])
    flat_goal = goal_x.reshape(-1, 3)
    final_goal = learner.predict(flat_goal).reshape(len(labels), len(goal_x), 3, 2)
    init_goal = initial_model.predict(flat_goal).reshape(len(labels), len(goal_x), 3, 2)
    cut = case["arm"] == "NO_DEPENDENCY"
    selected_label = labels[selected_initial] if cut else labels[selected]
    predictions = curves[-1].copy()
    predictions["selected"] = (curves[0] if cut else curves[-1])[selected_label]
    predictions["initial_routed"] = curves[0][labels[selected_initial]]
    plans = {k: goal_plan(v) for k, v in zip(labels, final_goal, strict=True)}
    plans["selected"] = goal_plan(init_goal[selected_initial]) if cut else plans[selected_label]
    plans["initial_routed"] = goal_plan(init_goal[selected_initial])
    checkpoint = out / "model.pt"
    torch.save({"initial": [m.state_dict() for m in initial_model.models],
                "final": [m.state_dict() for m in learner.models],
                "initial_optim": [m.state_dict() for m in initial_model.optimizers],
                "final_optim": [m.state_dict() for m in learner.optimizers]}, checkpoint)
    peak = max(peak, process.memory_info().rss)
    cost = {**learner.cost(), "cpu_seconds_before_holdout": time.process_time() - t_start,
            "cpu_stage_seconds": timing, "wall_seconds_before_holdout": time.perf_counter() - wall,
            "rss_sampled_bytes": peak, "queries": len(trace), "intentional_deferrals": 0,
            "diagnostic_predictions_per_model": len(curves) * len(diagnostics_x),
            "counterfactual_extra_fits": len(cf),
            "initial_model_extra_holdout_contexts": len(route_x) + len(flat_goal)}
    payload = {"case": case, "trace_sha256": digest(trace), "history_sha256": digest(history),
               "initial": initial_sha, "responses": receipts, "route_lock": route_sha,
               "scope": "paired development world; untouched input contexts and charged two-action simulated goals",
               "falsifier": PROTOCOL["falsifier"], "code_hashes": code_hashes, "priors": PROTOCOL["priors"],
               "checkpoint_sha256": file_hash(checkpoint), "routed_label": selected_label,
               "final_routed_label": labels[selected], "route_mse": errors, "initial_route_mse": initial_errors,
               "validation_y": validation.tolist(), "goal_inputs": goal_data["contexts"],
               "threshold": goal_data["threshold"], "plans": plans, "predictions": predictions,
               "learning_curve": curves, "continuation_without_sample": cf, "cost": cost}
    committed = lock(out / "prediction.lock.json", payload)
    result = ev.send("finish", committed)
    cost.update(positional_budget(result["account"], initial, 2 * len(route_x)))
    cost.update(total_wall_seconds=time.perf_counter() - wall, total_process_cpu_seconds=time.process_time() - t_start,
                goal_control_actions=2 * len(goal_x), goal_moves=len(goal_x), goal_samples=2 * len(goal_x))
    result.update(case=case, cost=cost, routed_label=selected_label, initial_selected_label=labels[selected_initial],
                  history_sha256=payload["history_sha256"])
    lock(out / "result.json", result)
    return result


def tune(ev, out, protocol, hashes):
    options = [NeuralRecipe(width, rate) for width in ((24,), (32, 24)) for rate in (0.012, 0.027)]
    scores = []
    for i, recipe in enumerate(options):
        bucket = []
        for j, (family, seed) in enumerate(protocol["tuning_roots"].items()):
            case = {"family": family, "seed": seed, "mode": "tune", "variant": "native",
                    "arm": "NEURAL_RANDOM", "learner_seed": 51001 + j}
            bucket.append(episode(ev, out / f"tune-{i}-{family}", case, protocol["accounting"], recipe, hashes))
        scores.append({"recipe": recipe.__dict__, "mean_route_mse": float(np.mean([v["route_mse"] for v in bucket])),
                       "results": bucket})
    winner = min(range(len(scores)), key=lambda i: scores[i]["mean_route_mse"])
    lock(out / "TUNING.json", {"selection": winner, "metrics": scores, "oracle_holdout_scored": False})
    return options[winner]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    hashes = {p.name: file_hash(p) for p in sorted(HERE.iterdir()) if p.suffix in (".json", ".py")}
    hashes["h002_core"] = file_hash(HERE.parent / "p18_open_concept_h002/core.py")
    lock(out / "RUN.json", {"protocol": PROTOCOL, "file_sha256": hashes, "python": sys.version,
        "torch": torch.__version__, "numpy": np.__version__, "psutil": psutil.__version__, "platform": platform.platform(),
        "started_unix_ns": time.time_ns(), "learner_process_pid": os.getpid(), "torch_threads": torch.get_num_threads()})
    summary, failures = [], []
    with Evaluator() as ev:
        recipe = tune(ev, out, PROTOCOL, hashes)
        for index, (family, seeds) in enumerate(PROTOCOL["roots"].items()):
            for world_index, seed in enumerate(seeds):
                modes = [("paid", v, PROTOCOL["arms"]) for v in PROTOCOL["variants"]]
                modes.append(("ideal", "native", PROTOCOL["ideal_arms"]))
                for mode, variant, arms in modes:
                    order = np.random.default_rng(seed).permutation(arms).tolist()
                    for arm in order:
                        case = {"family": family, "seed": seed, "mode": mode, "variant": variant,
                                "arm": arm, "learner_seed": 66001 + 10 * index + world_index}
                        name = f"{family}-{seed}-{mode}-{variant}-{arm}"
                        try:
                            result = episode(ev, out / name, case, PROTOCOL["accounting"],
                                             recipe if arm == "NEURAL_RANDOM" else None, hashes)
                            summary.append(name)
                            print(f"{name} {result['metrics']['selected']['mse']:.6f}", flush=True)
                        except Exception:
                            receipt = {"episode": name, "traceback": traceback.format_exc()}
                            failures.append(receipt)
                            lock(out / f"{name}.failure.json", receipt)
                            print(receipt, flush=True)
                            if ev.proc.poll() is not None:
                                lock(out / "INTERRUPTED.json", {"finished": summary, "failures": failures})
                                raise
    lock(out / "COMPLETED.json", {"episodes": summary, "failures": failures, "state": "DEVELOPMENT_ONLY"})
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
