"""Run a fixed development panel with prospective intervention and evaluation locks."""
import argparse
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from p18_open_concept_h002.core import parameters, predict, sha
from .evaluator import World
from .learner import Inquiry, fit_models, latent

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
SCORED = {"VOI", "VOI_SHUFFLE", "QUESTION_DROP", "QUESTION_REPLACE",
          "REP_REPLACE", "NO_REUSE", "NO_DEPENDENCY"}
PROVENANCE = PROTOCOL["provenance"]


def byte_hash(path):
    import hashlib
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def persist(path, payload):
    data = json.dumps(payload, sort_keys=True, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    return byte_hash(path)


def event(handle, payload):
    handle.write(json.dumps(payload, sort_keys=True, allow_nan=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def rss():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in
                ("peak", "working", "qpp", "qp", "qnp", "qn", "page", "peak_page")]
        counters = Counters()
        counters.size = ctypes.sizeof(counters)
        process = ctypes.windll.kernel32.GetCurrentProcess
        process.restype = wintypes.HANDLE
        query = ctypes.windll.psapi.GetProcessMemoryInfo
        query.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        if not query(process(), ctypes.byref(counters), counters.size):
            raise ctypes.WinError()
        return counters.working
    import resource
    scale = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale


def select(policy, available, scores, rng, last_step):
    if policy in {"RANDOM", "NEURAL_RANDOM", "QUESTION_REPLACE", "ACTION_ONLY"}:
        position = int(rng.choice(available))
        action = int(scores[position].argmax()) if policy == "ACTION_ONLY" else int(rng.integers(2))
        return position, action, "ACTION_DISAGREEMENT" if policy == "ACTION_ONLY" else "RANDOM"
    ranking = scores[available].copy()
    if policy == "VOI_SHUFFLE":
        ranking = rng.permutation(ranking.ravel()).reshape(ranking.shape)
    row, action = np.unravel_index(ranking.argmax(), ranking.shape)
    position = int(available[row])
    if policy == "QUESTION_DROP":
        return position, int(action), "REMOVED"
    if policy in SCORED and ranking[row, action] < 1e-5 and not last_step:
        return position, int(action), "DEFERRED"
    return position, int(action), "PERMUTED_VALUE" if policy == "VOI_SHUFFLE" else "MAX_SCORE"


def rows_from(world, xs, actions, noises):
    return [{"x": x.tolist(), "action": a, "y": world.feedback(x, a, n)}
            for x, a, n in zip(xs, actions, noises, strict=True)]


def predictions(models, xs, cost):
    cost["prediction_context_model_pairs"] += len(xs) * len(models)
    return np.stack([predict(m, xs) for m in models])


def route(pred, validation_rows):
    acts = [row["action"] for row in validation_rows]
    truth = np.asarray([row["y"] for row in validation_rows])
    errors = ((pred[:, np.arange(len(acts)), acts] - truth) ** 2).mean(axis=1)
    if len(errors) == 1:
        return 0, "NEURAL", errors.tolist()
    integrate = errors[0] <= 0.95 * errors[1]
    return int(not integrate), "INTEGRATE" if integrate else "HOLD_INTEGRATION", errors.tolist()


def episode(family, seed, policy, out, config, hashes):
    out.mkdir()
    total_wall, total_cpu = time.perf_counter(), time.process_time()
    rng = np.random.default_rng(np.random.SeedSequence([seed, 53]))
    world = World(seed, family)
    n_init = config["initial_contexts"]
    rounds, pool_size, probes = (config[k] for k in ("rounds", "pool_size", "probes_per_round"))
    initial_x = world.observations(0, n_init)
    pools = world.observations(1, rounds * pool_size).reshape(rounds, pool_size, 3)
    anchors = world.observations(2, config["anchor_contexts"])
    validation_x = world.observations(3, config["validation_contexts"])
    holdout_x = world.observations(4, config["test_contexts"])
    noise = world.streams[5]
    initial = rows_from(world, np.repeat(initial_x, 4, axis=0),
                        [0, 0, 1, 1] * n_init, noise.normal(size=4 * n_init))
    probe_noise = noise.normal(size=(rounds, pool_size, 2))
    validation_actions = [0, 1] * len(validation_x)
    validation_noise = noise.normal(size=len(validation_actions))
    rows = initial.copy()
    cpu = dict(fit=0.0, inquiry=0.0, inference=0.0, evaluation=0.0)
    cost = dict(fits=0, gradient_steps=0, training_sample_steps=0,
                prediction_context_model_pairs=0, scorer_calls=0, scoring_feature_rows=0)
    rss_samples = [rss()]
    questions = []
    counts = np.array([2 * n_init, 2 * n_init])
    neural = policy == "NEURAL_RANDOM"
    start_commit = persist(out / "initial.json", {"rows": initial, "anchors": anchors.tolist(),
                            "provenance": PROVENANCE, "version_hashes": hashes})
    initial_models = None
    with (out / "questions.jsonl").open("x", encoding="utf-8", newline="\n") as log:
        for rnd in range(rounds + 1):
            t = time.process_time()
            models = fit_models(seed + 3, rows, config["steps"], neural=neural)
            cpu["fit"] += time.process_time() - t
            cost["fits"] += len(models)
            cost["gradient_steps"] += len(models) * config["steps"]
            cost["training_sample_steps"] += len(models) * config["steps"] * len(rows)
            rss_samples.append(rss())
            if initial_models is None:
                initial_models = models
            if rnd == rounds:
                break

            pred_models = initial_models if policy == "NO_REUSE" else models
            fit_rows = initial if policy == "NO_REUSE" else rows
            pool = pools[rnd]
            t = time.process_time()
            pred = predictions(pred_models, pool, cost)
            cpu["inference"] += time.process_time() - t
            inquiry = Inquiry(pred_models, initial, anchors, policy == "REP_REPLACE", seed)
            available = np.arange(pool_size)
            for step in range(probes):
                t = time.process_time()
                components = {}
                scores = np.zeros((pool_size, 2))
                if policy in SCORED:
                    components = inquiry.scores(pool, fit_rows, pred)
                    scores = components["utility"]
                    cost["scorer_calls"] += 1
                elif policy in {"RIVAL_ACTIVE", "ACTION_ONLY"}:
                    scores = np.abs(pred[0] - pred[1]) + 0.07 / np.sqrt(counts + 1)
                i, action, decision = select(policy, available, scores, rng, step == probes - 1)
                cpu["inquiry"] += time.process_time() - t
                record = {"round": rnd, "step": step, "index": i, "action": action,
                          "x": pool[i].tolist(), "decision": decision,
                          "question_origin": "PROTOMIND_CORE_GENERATED"
                          if decision in {"MAX_SCORE", "ACTION_DISAGREEMENT", "DEFERRED"}
                          else "HUMAN_SPECIFIED_PRIOR",
                          "prior_observations_sha256": sha(rows), "initial_commit": start_commit,
                          "training_sample_count": len(rows), "inquiry_sample_count": len(fit_rows),
                          "applicable_scope": "current world's numeric one-step response",
                          "falsifier": "locked rival predictive squared errors and paired downstream error",
                          "candidate_pool": pool.tolist(), "available": available.tolist(),
                          "chosen_score": float(scores[i, action]),
                          "rival_predictions": pred[:, i, action].tolist(),
                          "predictions": pred.tolist(), "scores": scores.tolist(),
                          "score_components": {k: v.tolist() for k, v in components.items()},
                          "cost_to_date": {**cost, "candidate_contexts": (rnd + 1) * pool_size,
                                           "cpu": dict(cpu), "rss_bytes": rss()}}
                question_hash = sha(record)
                event(log, {"type": "before_action", "sha256": question_hash, "record": record})
                if decision in {"DEFERRED", "REMOVED"}:
                    questions.append({**record, "acted": False})
                else:
                    value = world.feedback(pool[i], action, probe_noise[rnd, i, action])
                    row = {"x": pool[i].tolist(), "action": action, "y": value}
                    event(log, {"type": "response", "question_sha256": question_hash, "row": row})
                    questions.append({**record, "acted": True})
                    rows.append(row)
                    counts[action] += 1
                available = available[available != i]
            cost["scoring_feature_rows"] += inquiry.feature_calls
            rss_samples.append(rss())

    selected_models = initial_models if policy == "NO_DEPENDENCY" else models
    model_file = out / "model.pt"
    torch.save({"final": [m.state_dict() for m in models],
                "initial": [m.state_dict() for m in initial_models]}, model_file)
    vx = np.repeat(validation_x, 2, axis=0)
    t = time.process_time()
    validation_pred = predictions(selected_models, vx, cost)
    cpu["inference"] += time.process_time() - t
    validation_hash = persist(out / "validation_lock.json", {
        "x": vx.tolist(), "actions": validation_actions, "predictions": validation_pred.tolist(),
        "rows_sha256": sha(rows), "scope": "development routing calibration", "version_hashes": hashes})
    validation_rows = rows_from(world, vx, validation_actions, validation_noise)
    idx, theory, validation_mse = route(validation_pred, validation_rows)

    t = time.process_time()
    pred = predictions(selected_models, holdout_x, cost)
    diagnostics = {}
    if not neural:
        shared = selected_models[0]
        z = latent(shared, holdout_x)
        cost["latent_diagnostic_contexts"] = len(holdout_x)
        diagnostics["shared_zero_latent"] = predict(shared.head, np.zeros_like(z))
        diagnostics["shared_permuted_latent"] = predict(shared.head, np.roll(z, 1, axis=0))
        cost["diagnostic_head_contexts"] = 2 * len(holdout_x)
    cpu["inference"] += time.process_time() - t
    cost.update(parameters=[parameters(m) for m in models],
                tensor_parameter_bytes=sum(p.numel() * p.element_size() for m in models for p in m.parameters()),
                anchor_contexts=len(anchors), candidate_contexts=rounds * pool_size,
                initial_actions=len(initial), inquiry_actions=len(rows) - len(initial),
                validation_actions=len(validation_actions), heldout_pairs=2 * len(holdout_x),
                sampled_rss_max_bytes=max(*rss_samples, rss()), cpu_seconds=cpu.copy(),
                wall_seconds_through_prediction=time.perf_counter() - total_wall)
    lock = {"research": config["id"], "state": "DEVELOPMENT_ONLY",
            "family": family, "seed": seed, "arm": policy,
            "rivals": ["shared_scalar", "independent_heads"] if not neural else ["general_mlp"],
            "theory": theory, "selected": idx, "validation_mse": validation_mse,
            "falsifier": config["decisions"], "scope": "new contexts within this synthetic world; single action",
            "initial_sha256": start_commit, "validation_sha256": validation_hash,
            "training_sha256": sha(rows), "queries_sha256": byte_hash(out / "questions.jsonl"),
            "model_sha256": byte_hash(model_file), "version_hashes": hashes, "cost": cost.copy(),
            "provenance": PROVENANCE, "test_x": holdout_x.tolist(),
            "test_predictions": pred.tolist(), "interventions": {k: v.tolist() for k, v in diagnostics.items()}}
    lock_hash = persist(out / "prediction_lock.json", lock)

    t = time.process_time()
    scores = [world.evaluate(holdout_x, v)[0] for v in pred]
    selected, truth = world.evaluate(holdout_x, pred[idx])
    diag_scores = {name: world.evaluate(holdout_x, v)[0] for name, v in diagnostics.items()}
    actual_questions = [q for q in questions if q["acted"]]
    asked_x = np.asarray([q["x"] for q in actual_questions]).reshape(-1, 3)
    asked_responses = world.response_surface(asked_x)
    trap = world.trap(asked_x)
    diagnostic = (np.abs(asked_responses[:, 0] - asked_responses[:, 1]) >= 0.5)
    # Prespecified near-equivalence rival predicts identical response under action 1.
    distinguish = diagnostic & (np.asarray([q["action"] for q in actual_questions], dtype=int) == 1)
    cpu["evaluation"] += time.process_time() - t
    cost.update(cpu_seconds=cpu, process_cpu_seconds=time.process_time() - total_cpu,
                wall_seconds=time.perf_counter() - total_wall)
    result = {"family": family, "seed": seed, "arm": policy, "theory": theory,
              "selected": selected, "rival_metrics": scores, "representation_interventions": diag_scores,
              "false_unification": theory == "INTEGRATE" if family == "C_UNRELATED" and not neural else None,
              "trap_questions": int(trap.sum()), "distinguishing_questions": int(distinguish.sum()),
              "deferred": sum(q["decision"] == "DEFERRED" for q in questions),
              "removed": sum(q["decision"] == "REMOVED" for q in questions),
              "action_counts": counts.tolist(),
              "prediction_lock_sha256": lock_hash, "cost": cost}
    persist(out / "result.json", {"result": result, "holdout_truth": truth.tolist(),
            "validation_observations": validation_rows, "evaluator_question_truth": asked_responses.tolist(),
            "acted_question_in_noise": trap.tolist(), "acted_question_distinguishes": distinguish.tolist()})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    hashes = {name: byte_hash(HERE / name) for name in ("protocol.json", "learner.py", "evaluator.py", "study.py")}
    for name in ("core.py", "question_policy.py"):
        hashes["h002_" + name] = byte_hash(HERE.parent / "p18_open_concept_h002" / name)
    persist(args.out / "run.json", {"protocol": PROTOCOL, "hashes": hashes,
            "python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
            "platform": platform.platform(), "torch_threads": torch.get_num_threads(),
            "utc_start_ns": time.time_ns(), "seed_source": "development-only fixed disjoint ranges"})
    results, failures = [], []
    for family, seeds in PROTOCOL["seeds"].items():
        for seed in seeds:
            order = np.random.default_rng(seed).permutation(PROTOCOL["arms"])
            for arm in order.tolist():
                target = args.out / f"{family}-{seed}-{arm}"
                try:
                    row = episode(family, seed, arm, target, PROTOCOL, hashes)
                    results.append(row)
                    print(f"{target.name} {row['selected']['mse']:.6f}", flush=True)
                except Exception:
                    failure = {"episode": target.name, "traceback": traceback.format_exc()}
                    failures.append(failure)
                    persist(target / "failure.json", failure)
                    print(f"FAILED {target.name} {failure['traceback']}", flush=True)
    persist(args.out / "summary.json", {"results": results, "failures": failures,
            "status": "SCIENTIFIC_HOLD", "independent_confirmation_runs": 0})
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
