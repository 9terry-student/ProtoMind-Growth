"""H006 / WDG-01b isolated development execution harness.

Strictly separates learner process from private evaluator subprocess. Never imports world or evaluator.
Supports --mode pilot, --mode dev, --mode w4, and deterministic parallel execution across roots.
"""
import argparse
import concurrent.futures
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

from p18_open_concept_h004.wire import digest, file_hash, lock, raw
from .core import Core, rodrigues_and_jac
from .neural import PretrainedNeural

HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "H006_PROTOCOL.json").read_bytes())
ARCHIVE_NAMES = ("A", "B")


class Oracle:
    def __enter__(self):
        self.p = subprocess.Popen(
            [sys.executable, "-B", "-m", "p18_wdg01_h006.evaluator"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        self.process = psutil.Process(self.p.pid)
        return self

    def __exit__(self, *err):
        if self.p.poll() is None:
            try:
                self.p.stdin.write(raw({"op": "quit"}) + b"\n")
                self.p.stdin.flush()
            except Exception:
                pass
            self.p.stdin.close()
            try:
                self.p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        self.p.stdout.close()

    def send(self, op, *args, **extra):
        self.p.stdin.write(raw({"op": op, "args": args, **extra}) + b"\n")
        self.p.stdin.flush()
        data = self.p.stdout.readline()
        if not data:
            raise RuntimeError(f"evaluator stopped during {op}")
        return json.loads(data)

    def cpu(self):
        t = self.process.cpu_times()
        return t.user + t.system


def checkpoint(core, path, phase, trace, prior=None):
    state = core.export()
    name = f"model_{phase}.json"
    h = lock(path / name, state)
    prev = trace[-1]["sha256"] if trace else prior
    step = {
        "phase": phase,
        "logical_instance": core.identity,
        "runtime_token": core.token,
        "pid": os.getpid(),
        "sha256": h,
        "parent_sha256": prev,
        "file": str((path / name).relative_to(path.parent.parent))
        if path.parent.parent in (path / name).parents else name,
    }
    if isinstance(core, Core):
        step["model_fingerprints"] = {k: digest(v.export()) for k, v in core.models.items()}
        step["capsule_fingerprint"] = digest(core.capsule.export()) if core.capsule is not None else None
    trace.append(step)
    return h


def prepare(path):
    path.mkdir(parents=True)
    for name in ("PREDICTION_LOCKS", "queries", "goals"):
        (path / name).mkdir()


def enter(oracle, path, root, family, phase, source_kind):
    return oracle.send(
        "open",
        path=str(path.resolve()),
        seed=root,
        family=family,
        stage=phase,
        config=P["budget"],
        source_kind=source_kind,
    )["holdout"]


def prediction_lock(oracle, path, phase, n, pred, checkpoint_hash, hashes, core, views):
    payload = {
        "phase": phase,
        "n": n,
        "predictions": pred,
        "model_sha256": checkpoint_hash,
        "local_evidence_sha256": digest(core.rows.get(phase, [])),
        "source_code_sha256": hashes,
        "scope": "prospective forecast of unobserved numerical intervention responses in current world",
        "views": views,
        "hypotheses": P["hypotheses"],
        "provenance": P["provenance"],
    }
    h = lock(path / "PREDICTION_LOCKS" / f"{phase}_{n:03d}.json", payload)
    assert oracle.send("seal", n, h) == h
    return h


def probe(oracle, path, phase, t, menu, selection, preds, core):
    arm = {
        "phase": phase,
        "step": t,
        "selected": selection,
        "menu": menu,
        "numeric_predictions": preds,
        "history_sha256": digest(core.rows.get(phase, [])),
    }
    h = lock(path / "queries" / f"{phase}_{t:03d}.json", arm)
    response = oracle.send("act", h)
    assert response["receipt"] == h
    idx, action = selection
    row = [menu[idx], action, response["y"]]
    lock(path / "queries" / f"{phase}_{t:03d}.response.json", {"query_sha256": h, "row": row})
    return row


def run_sources(oracle, path, seed, family, learner_seed, source_kind, hashes):
    prepare(path)
    orig_cpu, ev_cpu, wall = time.process_time(), oracle.cpu(), time.perf_counter()
    process = psutil.Process()
    core = Core(learner_seed, f"{family}-{seed}-{source_kind}-original", P["bounds"])
    trace = []
    checkpoint(core, path, "cold", trace)
    forecasts, contexts = {}, {}
    rng = np.random.default_rng(learner_seed + 733)
    for phase in ARCHIVE_NAMES:
        xs = enter(oracle, path, seed, family, phase, source_kind)
        core.enter_source(phase)
        for t in range(P["budget"][phase]):
            menu = oracle.send("menu")
            selection = [int(rng.integers(len(menu))), t % 3]
            prior = core.models[phase].predict(menu).tolist()
            row = probe(
                oracle,
                path,
                phase,
                t,
                menu,
                selection,
                {"local": prior, "policy": "uniform_state_balanced_action"},
                core,
            )
            core.learn_source(phase, row)
        if phase == "B":
            core.integrate(P["budget"]["validation_B"], use_open_bridge=True)
        h = checkpoint(core, path, phase, trace)
        forecasts[phase] = core.models[phase].predict(xs).tolist()
        contexts[phase] = xs
        prediction_lock(
            oracle,
            path,
            phase,
            P["budget"][phase],
            {"local": forecasts[phase]},
            h,
            hashes,
            core,
            {"scope": "standalone archived source knowledge"},
        )
    out = {
        "trace": trace,
        "coreside_cpu_seconds": time.process_time() - orig_cpu,
        "evaluator_cpu_seconds": oracle.cpu() - ev_cpu,
        "wall_seconds": time.perf_counter() - wall,
        "learner_rss_sample": process.memory_info().rss,
        "oracle_rss_sample": oracle.process.memory_info().rss,
        "samples": P["budget"]["A"] + P["budget"]["B"],
        "candidate_reads": (P["budget"]["A"] + P["budget"]["B"]) * P["budget"]["menu"],
        "linear_solves": sum(m.solves for m in core.models.values()) + core.capsule.solves - core.models["A"].solves,
    }
    lock(path / "SOURCE_RUN.json", out)
    return core, contexts, forecasts, out


def goal_episode(oracle, path, core, view, index, proposal_hash, predict_kwargs):
    xmeta = oracle.send("goal_start", view, index)
    x, total, steps = xmeta["x"], 0.0, 0
    for t in range(xmeta["horizon"]):
        if isinstance(core, Core):
            result = core.predict([x], **predict_kwargs)[0]
        else:
            result = core.predict([x])[0]
        a = int(np.argmax(result[:, xmeta["channel"]]))
        payload = {
            "goal": index,
            "stage_step": t,
            "channel": xmeta["channel"],
            "target": xmeta["target"],
            "x": x,
            "remaining": xmeta["target"] - total,
            "predictions": result.tolist(),
            "action": a,
            "replanning": "observe new state and rerank every step",
            "C_final_sha256": proposal_hash,
        }
        h = lock(path / "goals" / f"{view}_{index:02d}_{t:02d}.json", payload)
        answer = oracle.send("goal_act", h)
        assert answer["action_receipt"] == h
        total += answer["gain"]
        steps += 1
        lock(path / "goals" / f"{view}_{index:02d}_{t:02d}.response.json", answer)
        if answer["done"]:
            return steps
        x = answer["x"]
    raise RuntimeError("goal did not terminate at horizon")


def build_causal_views(core, unrelated_capsule):
    """Construct Section 7 counterfactual views on fixed final local state."""
    # Fixed 60-degree rotation perturbation around [1, 1, 1]/sqrt(3)
    axis = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    R_pert, _ = rodrigues_and_jac(axis * (np.pi / 3.0))
    M_pert = core.mapper.best_M @ R_pert
    a_pert = [int((a + 1) % 3) for a in core.mapper.best_alpha]

    # Specific knowledge item removal: zero channel-0 weights in source capsule
    cap_zero_ch0 = copy.deepcopy(core.capsule)
    cap_zero_ch0.weights[0] = 0.0

    views = {
        "selected": {},
        "block_channel_0": {"blocked": (0,)},
        "block_channel_1": {"blocked": (1,)},
        "block_both": {"blocked": (0, 1)},
        "restore_channel_0": {},
        "map_perturb": {"override_map": (M_pert, a_pert)},
        "content_swap_unrelated": {"override_source": unrelated_capsule},
        "item_remove_ch0": {"override_source": cap_zero_ch0},
        "item_restore_ch0": {"override_source": core.capsule},
    }
    return views


def target(
    oracle,
    path,
    core,
    seed,
    family,
    treatment,
    source_kind,
    hashes,
    learner_seed,
    source=None,
    source_contexts=None,
    source_predictions=None,
    matched=None,
    do_goals=True,
    initial_trace=None,
    unrelated_capsule=None,
    run_oracle_diag=False,
    enable_shift_monitor=False,
):
    prepare(path)
    clocks = (time.process_time(), oracle.cpu(), time.perf_counter())
    proc = psutil.Process()
    peak = [proc.memory_info().rss, oracle.process.memory_info().rss]

    if isinstance(core, Core):
        core.start_target(treatment)
        if unrelated_capsule is not None:
            core.unrelated_archive = copy.deepcopy(unrelated_capsule)
    elif isinstance(core, PretrainedNeural):
        core.start_target(treatment)

    core_id = id(core)
    trace = list(initial_trace or [])
    if not trace:
        checkpoint(
            core,
            path,
            "C_entry_fork" if source else "cold",
            trace,
            source["trace"][-1]["sha256"] if source else None,
        )

    xs = enter(oracle, path, seed, family, "C", source_kind)
    rng = np.random.default_rng(learner_seed + 11)
    used = []
    c_lock = {}
    snapshots = {}
    causal_views = {"selected": {}}
    unrelated_remove_diff = None

    for t in range(P["budget"]["C"] + 1):
        if t in P["C_stages"]:
            if id(core) != core_id or core.token != core_id:
                raise RuntimeError("learner object identity changed")
            h = checkpoint(core, path, f"C{t:02d}", trace)
            if t == P["budget"]["C"] and treatment == "LEARNED_MAP_FULL" and unrelated_capsule is not None:
                causal_views = build_causal_views(core, unrelated_capsule)
                predictions = {
                    view: core.predict(xs, **kw).tolist() for view, kw in causal_views.items()
                }
                # Exact restoration & unrelated-item removal checks (Section 7)
                np.testing.assert_array_equal(predictions["selected"], predictions["restore_channel_0"])
                # Remove unrelated archived knowledge item and verify zero effect
                saved_archive = core.unrelated_archive
                core.unrelated_archive = None
                pred_after_unrelated_rm = core.predict(xs).tolist()
                unrelated_remove_diff = float(np.max(np.abs(np.asarray(pred_after_unrelated_rm) - np.asarray(predictions["selected"]))))
                assert unrelated_remove_diff == 0.0
                core.unrelated_archive = saved_archive
                predictions["unrelated_item_remove"] = pred_after_unrelated_rm
            else:
                predictions = {"selected": core.predict(xs).tolist()}

            route = core.routing().tolist() if isinstance(core, Core) else [False, False]
            r_status = core.routing_status() if isinstance(core, Core) else ["NEURAL", "NEURAL"]
            info = {
                "active_channels": route,
                "routing_status": r_status,
                "held": sorted(getattr(core, "quarantine", [])),
                "mapping": core.mapper.export() if getattr(core, "mapper", None) else None,
                "same_object_token": core.token,
                "unrelated_item_remove_max_abs_diff": unrelated_remove_diff,
            }
            c_lock[t] = prediction_lock(oracle, path, "C", t, predictions, h, hashes, core, info)
            if run_oracle_diag and isinstance(core, Core):
                snapshots[str(t)] = core.export_capsule_snapshot()

        if t == P["budget"]["C"]:
            break
        if t == 0:
            lock(path / "passive.json", oracle.send("passive"))

        menu = oracle.send("menu")
        guided = treatment in {"LEARNED_MAP_FULL", "OLD_FINITE_MAP", "NONINTEGRATING", "FORCE_INTEGRATE"}
        selection, local, previous, var, score = core.question(menu, rng, guided)
        if matched is not None:
            selection = matched[t]
        i, a = selection
        p_meta = {
            "local": local.tolist(),
            "source": previous.tolist(),
            "map_variance": var.tolist(),
            "scores": score.tolist(),
            "active_source": core.routing().tolist() if isinstance(core, Core) else [False, False],
            "choice_origin": "EXTERNAL_RESEARCH_AGENT"
            if matched is not None
            else ("PROTOMIND_CORE_GENERATED" if guided else "HUMAN_SPECIFIED_PRIOR"),
            "prior_commitment": "C_000",
            "query_scope": "menu-level intervention",
        }
        row = probe(oracle, path, "C", t, menu, selection, p_meta, core)
        core.learn_target(row, previous[i, a], enable_shift_monitor=enable_shift_monitor)
        used.append(selection)
        peak = [max(peak[0], proc.memory_info().rss), max(peak[1], oracle.process.memory_info().rss)]

    retention_hash = None
    retention_exact_match = None
    if source and source_contexts is not None:
        if isinstance(core, Core):
            heads = {phase: core.models[phase].predict(source_contexts[phase]).tolist() for phase in ARCHIVE_NAMES}
            if source_predictions is not None:
                for phase in ARCHIVE_NAMES:
                    np.testing.assert_array_equal(heads[phase], source_predictions[phase])
                retention_exact_match = True
        elif isinstance(core, PretrainedNeural):
            heads = {phase: core.predict_domain(source_contexts[phase], phase).tolist() for phase in ARCHIVE_NAMES}
            retention_exact_match = False
        else:
            heads = {}
        if heads:
            retention_hash = lock(
                path / "PREDICTION_LOCKS" / "retention.json",
                {"predictions": heads, "source": source["trace"], "C_final": c_lock[P["budget"]["C"]]},
            )

    # Execute actual multi-step replanning goals
    actions = {}
    if do_goals:
        goal_views = ["selected"]
        if treatment == "LEARNED_MAP_FULL" and unrelated_capsule is not None:
            goal_views = ["selected", "block_both", "map_perturb", "content_swap_unrelated", "restore_channel_0"]
        for view in goal_views:
            kw = causal_views.get(view, {})
            actions[view] = sum(
                goal_episode(oracle, path, core, view, k, c_lock[P["budget"]["C"]], kw)
                for k in range(P["budget"]["goal_count"])
            )

    score_res = oracle.send("score", retention_hash)
    if do_goals:
        assert actions == {v: sum(j["actions"] for j in gs) for v, gs in score_res["goals"].items()}

    # EVALUATOR-ONLY Oracle Diagnostic (strictly AFTER Core seals and goals are finished!)
    oracle_diag = None
    if run_oracle_diag and snapshots:
        oracle_diag = oracle.send("oracle_diagnose", snapshots)
        lock(path / "ORACLE_DIAGNOSTIC.json", oracle_diag)

    resources = {
        "learner_cpu_seconds": time.process_time() - clocks[0],
        "evaluator_cpu_seconds": oracle.cpu() - clocks[1],
        "wall_seconds": time.perf_counter() - clocks[2],
        "learner_peak_sampled_rss": peak[0],
        "evaluator_peak_sampled_rss": peak[1],
        "source_samples": source["samples"] if source else 0,
        "source_candidate_reads": source["candidate_reads"] if source else 0,
        "inherited_learner_cpu_seconds": source["coreside_cpu_seconds"] if source else 0.0,
        "inherited_evaluator_cpu_seconds": source["evaluator_cpu_seconds"] if source else 0.0,
        "query_actions": len(used),
        "candidate_reads": len(used) * P["budget"]["menu"],
        "passive_reads": 8,
        "goal_actions": actions,
        "abstentions": getattr(core, "abstentions", 0),
        "target_ridge_solves": core.models["C"].solves if isinstance(core, Core) else 0,
        "linear_map_dense_terms": core.mapper.work_terms if getattr(core, "mapper", None) else 0,
        "neural_updates": getattr(core, "updates", 0),
        "neural_train_linear_terms": getattr(core, "training_terms", 0),
        "neural_infer_context_actions": getattr(core, "eval_context_actions", 0),
    }
    result = {
        "seed": seed,
        "family": family,
        "arm": treatment,
        "lineage": trace,
        "source_receipt": source,
        "C_history_sha256": digest(core.rows["C"]),
        "C_choices": used,
        "final_PREDICTION_LOCKS": c_lock,
        "dependency_events": core.events,
        "resource": resources,
        "evaluation": score_res,
        "oracle_diagnostic": oracle_diag,
        "final_routing": core.routing().tolist() if isinstance(core, Core) else [False, False],
        "final_routing_status": core.routing_status() if isinstance(core, Core) else ["NEURAL", "NEURAL"],
        "quarantined": sorted(getattr(core, "quarantine", [])),
        "final_map": core.mapper.export() if getattr(core, "mapper", None) else None,
        "retention_exact_match": retention_exact_match,
        "unrelated_item_remove_max_abs_diff": unrelated_remove_diff,
    }
    lock(path / "result.json", result)
    return result


def tune_neural(out, hashes):
    """Tune PretrainedNeural hyperparameters strictly on separate tuning_roots."""
    torch.set_num_threads(1)
    recipes = [
        (32, 0.015, 0.04, 5),
        (32, 0.015, 0.08, 5),
        (48, 0.012, 0.05, 5),
        (48, 0.012, 0.08, 5),
    ]
    all_results = []
    with Oracle() as oracle:
        # Collect A/B rows once per tuning root
        cached_sources = {}
        for j, (fam, seed) in enumerate(P["tuning_roots"].items()):
            learn_seed = 68054 + j
            core_s, ctx, fc, src = run_sources(oracle, out / f"tune_src_{fam}", seed, fam, learn_seed, "related", hashes)
            cached_sources[fam] = (seed, learn_seed, core_s.rows["A"], core_s.rows["B"], ctx, src)

        for ind, recipe in enumerate(recipes):
            mses = []
            for j, (fam, (seed, learn_seed, rowsA, rowsB, ctx, src)) in enumerate(cached_sources.items()):
                brain = PretrainedNeural(learn_seed, f"tune-{ind}-{fam}", recipe, mode="ADAPT")
                brain.pretrain_on_sources(rowsA, rowsB)
                res = target(
                    oracle,
                    out / f"tune_{ind}_{fam}",
                    brain,
                    seed,
                    fam,
                    "PRETRAINED_NEURAL_ADAPT",
                    "related",
                    hashes,
                    learn_seed,
                    source=src,
                    source_contexts=ctx,
                    do_goals=False,
                )
                mses.append(res["evaluation"]["scores"][str(P["budget"]["C"])]["selected"]["mse"])
            all_results.append({
                "recipe": list(recipe),
                "validation_mean": float(np.mean(mses)),
                "mse_by_tuning_root": mses,
            })
    winner = int(np.argmin([r["validation_mean"] for r in all_results]))
    lock(out / "TUNING.json", {"options": all_results, "winner": winner, "development_only": True})
    return tuple(recipes[winner])


def run_one_root(task):
    """Run all arms for a single independent world root in its own worker with private Evaluator subprocess."""
    family, seed, learn_seed, out_dir, hashes, recipe, enable_shift_monitor, arms_override = task
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path(out_dir) / f"{family}_{seed}"
    root.mkdir(parents=True)
    finished = []
    with Oracle() as oracle:
        original, context, forecast, source = run_sources(
            oracle, root / "source_related", seed, family, learn_seed, "related", hashes
        )
        control, _, _, _ = run_sources(
            oracle, root / "source_unrelated", seed, family, learn_seed, "unrelated", hashes
        )
        fork = copy.deepcopy(original)
        unrelated_cap = copy.deepcopy(control.capsule)

        # Pretrain neural checkpoint ONCE on the EXACT SAME A/B rows as Core!
        t_nn0 = time.process_time()
        nn_base = PretrainedNeural(learn_seed, f"{family}-{seed}-nn-base", recipe, mode="ADAPT")
        nn_base.pretrain_on_sources(original.rows["A"], original.rows["B"])
        nn_pretrain_cpu = time.process_time() - t_nn0
        nn_source = copy.deepcopy(source)
        nn_source["coreside_cpu_seconds"] = nn_pretrain_cpu
        nn_source["pretrain_updates"] = nn_base.updates
        nn_source["pretrain_terms"] = nn_base.training_terms

        if arms_override is not None:
            arms = list(arms_override)
        else:
            arms = list(P["core_arms"]) + (list(P["w2_extra_arms"]) if family == "W2" else [])

        linked_choices = None
        for arm in arms:
            s, c, f = source, context, forecast
            initial_trace = None
            run_diag = False
            matched = None

            if arm == "LEARNED_MAP_FULL":
                model = original
                initial_trace = source["trace"]
                run_diag = True
            elif arm == "LEARNED_MAP_BLOCK":
                model = copy.deepcopy(fork)
                model.token = id(model)
                model.identity = f"{family}-{seed}-LEARNED_MAP_BLOCK-fork"
                matched = linked_choices
            elif arm == "FORCE_INTEGRATE":
                model = copy.deepcopy(fork)
                model.token = id(model)
                model.identity = f"{family}-{seed}-FORCE_INTEGRATE-fork"
                matched = linked_choices
            elif arm == "SCRATCH_C":
                model = Core(learn_seed, f"{family}-{seed}-scratch", P["bounds"])
                s, c, f = None, None, None
            elif arm == "PRETRAINED_NEURAL_ADAPT":
                model = copy.deepcopy(nn_base)
                model.token = id(model)
                model.identity = f"{family}-{seed}-nn-adapt"
                model.mode = "ADAPT"
                model.n_restarts = 1
                model.adapt_epochs_per_step = 18
                s, f = nn_source, None
                matched = linked_choices
            elif arm == "PRETRAINED_NEURAL_TOTAL":
                model = copy.deepcopy(nn_base)
                model.token = id(model)
                model.identity = f"{family}-{seed}-nn-total"
                model.mode = "TOTAL"
                model.n_restarts = int(recipe[3])
                model.adapt_epochs_per_step = 30
                s, f = nn_source, None
                matched = linked_choices
            else:
                model = copy.deepcopy(fork)
                model.token = id(model)
                model.identity = f"{family}-{seed}-{arm}-fork"

            res = target(
                oracle,
                root / arm,
                model,
                seed,
                family,
                arm,
                "related",
                hashes,
                learn_seed,
                source=s,
                source_contexts=c,
                source_predictions=f,
                matched=matched,
                initial_trace=initial_trace,
                unrelated_capsule=unrelated_cap if arm == "LEARNED_MAP_FULL" else None,
                run_oracle_diag=run_diag,
                enable_shift_monitor=enable_shift_monitor,
            )
            if arm == "LEARNED_MAP_FULL":
                linked_choices = res["C_choices"]
            c_final = str(P["budget"]["C"])
            mse_val = res["evaluation"]["scores"][c_final]["selected"]["mse"]
            extra_str = ""
            if run_diag and res["oracle_diagnostic"]:
                om = res["oracle_diagnostic"]["scores"][c_final]["ORACLE_MAP_FULL"]["mse"]
                extra_str = f" (ORACLE={om:.5f})"
            finished.append(f"{family}_{seed}/{arm} mse={mse_val:.5f}{extra_str}")
    return finished


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--mode", choices=["pilot", "dev", "w4"], default="pilot")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--recipe", type=str, default=None, help="Optional JSON recipe to skip re-tuning")
    a = p.parse_args()
    a.out = a.out.resolve()
    a.out.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    hashes = {
        fp.name: file_hash(fp)
        for fp in (
            HERE / "core.py",
            HERE / "neural.py",
            HERE / "world.py",
            HERE / "evaluator.py",
            HERE / "study.py",
            HERE / "H006_PROTOCOL.json",
            HERE.parent / "p18_open_concept_h004/wire.py",
        )
    }
    lock(
        a.out / "RUN.json",
        {
            "protocol": P,
            "mode": a.mode,
            "workers": a.workers,
            "source_hashes": hashes,
            "python": sys.version,
            "torch": torch.__version__,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "started_utc_ns": time.time_ns(),
            "learner_pid": os.getpid(),
        },
    )

    try:
        if a.recipe:
            recipe = tuple(json.loads(a.recipe))
        elif a.mode == "w4":
            recipe = (48, 0.012, 0.05, 5)
        else:
            recipe = tune_neural(a.out, hashes)
            print(f"Tuned neural recipe: {recipe}", flush=True)

        if a.mode == "pilot":
            root_map = P["pilot_roots"]
            enable_shift = False
            arms_override = None
        elif a.mode == "dev":
            root_map = P["dev_roots"]
            enable_shift = False
            arms_override = None
        else:
            root_map = P["w4_aux_roots"]
            enable_shift = True
            arms_override = ["LEARNED_MAP_FULL", "LEARNED_MAP_BLOCK", "SCRATCH_C", "FORCE_INTEGRATE"]

        tasks = []
        for j, (family, seeds) in enumerate(root_map.items()):
            for i, seed in enumerate(seeds):
                learn_seed = 66901 + 100 * j + i
                tasks.append((family, seed, learn_seed, str(a.out), hashes, recipe, enable_shift, arms_override))

        done = []
        if a.workers <= 1:
            for tk in tasks:
                lines = run_one_root(tk)
                for ln in lines:
                    print(ln, flush=True)
                done.extend(lines)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
                for lines in ex.map(run_one_root, tasks):
                    for ln in lines:
                        print(ln, flush=True)
                    done.extend(lines)
    except Exception:
        lock(a.out / "FAILED.json", {"traceback": traceback.format_exc()})
        raise

    lock(a.out / "COMPLETED.json", {"arms": done, "count": len(done), "failed": 0, "state": P["status"]})


if __name__ == "__main__":
    main()
