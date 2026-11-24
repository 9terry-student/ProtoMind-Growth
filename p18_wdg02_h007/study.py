"""Staged H007 / WDG-02 execution harness (Phases 1-4).

Runs separate-process private Evaluator, all 9 learning arms + Evaluator-only ORACLE_STRUCTURE,
7 Section 8 causal structure ablations, Section 9 5-arm question-to-discovery ablations,
and Section 10 1-step greedy vs 3-step lookahead planning comparisons.
Never imports world or evaluator.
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
from .core import GrowthCore
from .rivals import NeuralRival

HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "H007_PROTOCOL.json").read_bytes())

CAUSAL_ABLATIONS = (
    "selected",
    "REMOVE_NODE",
    "RANDOM_NODE",
    "SEVER_SPECIFIC_EDGE",
    "SEVER_UNRELATED_EDGE",
    "PERTURB_SEMANTICS",
    "RESTORE_ORIGINAL",
)


class Oracle:
    def __enter__(self):
        self.p = subprocess.Popen(
            [sys.executable, "-B", "-m", "p18_wdg02_h007.evaluator"],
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


def prepare(path):
    path.mkdir(parents=True)
    for sub in ("PREDICTION_LOCKS", "queries", "probes", "goals"):
        (path / sub).mkdir()


def collect_source_data(oracle, path, seed, family, learner_seed):
    """Collect identical A and B raw observations once per world root (shared by all arms!)."""
    prepare(path)
    rng = np.random.default_rng(learner_seed + 501)
    source_rows = {}
    source_holdouts = {}
    for stage in ("A", "B"):
        xs = oracle.send("open", path=str(path.resolve()), seed=seed, family=family, stage=stage, config=P["budget"])["holdout"]
        source_holdouts[stage] = xs
        rows = []
        n_steps = P["budget"][f"source_{stage}"]
        for t in range(n_steps):
            menu = oracle.send("menu")
            sel = [int(rng.integers(len(menu))), t % 3]
            h = lock(path / "queries" / f"{stage}_{t:03d}.json", {"stage": stage, "step": t, "selected": sel})
            resp = oracle.send("act", h)
            rows.append([menu[sel[0]], sel[1], resp["y"]])
        source_rows[stage] = rows
    return source_rows, source_holdouts


def run_target_arm(
    oracle,
    path,
    model,
    seed,
    family,
    arm,
    hashes,
    learner_seed,
    source_holdouts,
    source_cpu_s=0.0,
    matched_choices=None,
    q_mode="STRUCT_GUIDED_Q",
    run_causal_views=False,
    run_oracle_diag=False,
    run_greedy_compare=False,
):
    prepare(path)
    t_cpu0, t_ev0, t_wall0 = time.process_time(), oracle.cpu(), time.perf_counter()
    proc = psutil.Process()
    peak_rss = proc.memory_info().rss

    model.start_target()
    xs_hold = oracle.send("open", path=str(path.resolve()), seed=seed, family=family, stage="C", config=P["budget"])["holdout"]
    rng = np.random.default_rng(learner_seed + 77)
    n_c = P["budget"]["target_C"]
    n_probes = P["budget"]["composed_probes"]
    # Schedule 2-step composed probes after step 12, 16, 20, 24, 28, 32
    probe_schedule = {12 + 4 * k: k for k in range(n_probes)}

    used_choices = []
    q_trace = []
    c_locks = {}

    for t in range(n_c + 1):
        if t in P["C_stages"]:
            preds = {"selected": model.predict(xs_hold).tolist()}
            if t == n_c and run_causal_views and isinstance(model, GrowthCore):
                for ab in CAUSAL_ABLATIONS:
                    if ab == "selected":
                        continue
                    ab_arg = None if ab == "RESTORE_ORIGINAL" else ab
                    preds[ab] = model.predict(xs_hold, ablate=ab_arg).tolist()
                np.testing.assert_array_equal(preds["selected"], preds["RESTORE_ORIGINAL"])

            ckpt_h = lock(path / f"model_C{t:02d}.json", model.export())
            lock_payload = {
                "phase": "C",
                "n": t,
                "arm": arm,
                "q_mode": q_mode,
                "predictions": preds,
                "model_sha256": ckpt_h,
                "source_code_sha256": hashes,
                "provenance": P["provenance"],
            }
            lh = lock(path / "PREDICTION_LOCKS" / f"C_{t:03d}.json", lock_payload)
            assert oracle.send("seal", t, lh) == lh
            c_locks[str(t)] = lh

        if t == n_c:
            break

        # Composed 2-step action probe (strictly separated from menu choice, Section 9!)
        if t in probe_schedule:
            p_idx = probe_schedule[t]
            x0 = oracle.send("probe_start", p_idx)["x0"]
            actions_2, p_struct_y2, p_static_y2, p_origin = model.synthesize_2step_probe(x0, rng, q_mode=q_mode)
            ph = lock(
                path / "probes" / f"probe_{p_idx:02d}.json",
                {
                    "probe_idx": p_idx,
                    "step": t,
                    "x0": x0,
                    "actions": actions_2,
                    "pred_struct_y2": p_struct_y2,
                    "pred_static_y2": p_static_y2,
                    "origin": p_origin,
                },
            )
            p_out = oracle.send("probe_exec", p_idx, ph)
            # Feed both steps of composed probe into model experience + transition model!
            model.observe_target([p_out["x0"], actions_2[0], p_out["y1"]], next_x=p_out["x1"])
            model.observe_target([p_out["x1"], actions_2[1], p_out["y2"]], next_x=p_out["x2"])
            q_trace.append({
                "family": family,
                "seed": seed,
                "arm": arm,
                "q_mode": q_mode,
                "step": t,
                "kind": "COMPOSED_2STEP_PROBE",
                "actions": actions_2,
                "origin": p_origin,
            })

        # Standard menu selection
        menu = oracle.send("menu")
        sel, q_origin = model.choose_menu_query(menu, rng, q_mode=q_mode)
        if matched_choices is not None:
            sel = matched_choices[t]
            q_origin = "MATCHED_COUNTERFACTUAL"
        qh = lock(path / "queries" / f"C_{t:03d}.json", {"step": t, "selected": sel, "origin": q_origin})
        resp = oracle.send("act", qh)
        model.observe_target([menu[sel[0]], sel[1], resp["y"]], next_x=resp["nx"])
        used_choices.append(sel)
        q_trace.append({
            "family": family,
            "seed": seed,
            "arm": arm,
            "q_mode": q_mode,
            "step": t,
            "kind": "MENU_SELECTION",
            "selected": sel,
            "origin": q_origin,
        })
        peak_rss = max(peak_rss, proc.memory_info().rss)

    # A/B retention lock
    ret_hash = None
    if source_holdouts:
        if isinstance(model, GrowthCore):
            ret_preds = {
                "A": model._predict_source_A(source_holdouts["A"]).tolist(),
                "B": model.base_B.predict(source_holdouts["B"]).tolist(),
            }
        else:
            ret_preds = {
                "A": model.predict_domain(source_holdouts["A"], "A").tolist(),
                "B": model.predict_domain(source_holdouts["B"], "B").tolist(),
            }
        ret_hash = lock(path / "PREDICTION_LOCKS" / "retention.json", {"predictions": ret_preds})

    # Multi-step non-greedy goals (and optional 1-step greedy comparison + causal goal views!)
    goal_views = [("selected", "LOOKAHEAD_3", None)]
    if run_greedy_compare:
        goal_views.append(("greedy_1step", "GREEDY_1", None))
    if run_causal_views and isinstance(model, GrowthCore):
        goal_views.append(("ablate_REMOVE_NODE", "LOOKAHEAD_3", "REMOVE_NODE"))
        goal_views.append(("ablate_PERTURB_SEMANTICS", "LOOKAHEAD_3", "PERTURB_SEMANTICS"))

    for v_name, p_mode, ab_arg in goal_views:
        for g_idx in range(P["budget"]["goal_count"]):
            meta = oracle.send("goal_start", v_name, g_idx)
            x = meta["x"]
            horizon = meta["horizon"]
            for st in range(horizon):
                if isinstance(model, GrowthCore) and ab_arg is not None:
                    # Predict with ablated structure for causal goal evaluation
                    orig_pred = model.predict
                    model.predict = lambda xx, _ab=ab_arg, _op=orig_pred: _op(xx, ablate=_ab)
                    a = model.plan_goal_action(x, g_idx, family, horizon - st, planner_mode=p_mode)
                    model.predict = orig_pred
                else:
                    a = model.plan_goal_action(x, g_idx, family, horizon - st, planner_mode=p_mode)
                gh = lock(path / "goals" / f"{v_name}_{g_idx:02d}_{st:02d}.json", {"goal": g_idx, "step": st, "action": a})
                ans = oracle.send("goal_act", gh)
                if ans["done"]:
                    break
                x = ans["x"]

    score_res = oracle.send("score", ret_hash)
    oracle_diag = oracle.send("oracle_structure_diagnose") if run_oracle_diag else None
    if oracle_diag is not None:
        lock(path / "ORACLE_STRUCTURE_DIAGNOSTIC.json", oracle_diag)

    resources = {
        "learner_cpu_seconds": time.process_time() - t_cpu0,
        "inherited_source_cpu_seconds": source_cpu_s,
        "total_cpu_seconds": (time.process_time() - t_cpu0) + source_cpu_s,
        "evaluator_cpu_seconds": oracle.cpu() - t_ev0,
        "wall_seconds": time.perf_counter() - t_wall0,
        "peak_rss_mb": peak_rss / (1024 * 1024),
        "param_count": model.total_param_count(),
        "replay_buffer_rows": getattr(model, "replay_buffer_rows", 0),
        "source_samples": P["budget"]["source_A"] + P["budget"]["source_B"],
        "target_menu_samples": n_c,
        "target_probe_steps": n_probes * 2,
    }
    result = {
        "family": family,
        "seed": seed,
        "arm": arm,
        "q_mode": q_mode,
        "C_choices": used_choices,
        "prediction_locks": c_locks,
        "evaluation": score_res,
        "oracle_structure": oracle_diag,
        "dependency_graph": model.export_dependency_graph() if isinstance(model, GrowthCore) else None,
        "growth_trace": model.growth_trace if isinstance(model, GrowthCore) else [],
        "revision_events": model.revision_events if isinstance(model, GrowthCore) else [],
        "question_trace": q_trace,
        "resource": resources,
    }
    lock(path / "result.json", result)
    return result


def run_one_root(task):
    family, seed, learn_seed, out_dir, hashes, run_q_ablations = task
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path(out_dir) / f"{family}_{seed}"
    root.mkdir(parents=True)
    lines = []

    with Oracle() as oracle:
        src_rows, src_holdouts = collect_source_data(oracle, root / "source_data", seed, family, learn_seed)

        # Pre-fit GrowthCore source checkpoint ONCE (cloned cleanly for GROWTH_BLOCK / H006_STATIC / etc.)
        t0 = time.process_time()
        gc_full = GrowthCore(learn_seed, f"{family}-{seed}-GROWTH_FULL", P["growth_bounds"], arm="GROWTH_FULL")
        gc_full.learn_source("A", src_rows["A"])
        gc_full.learn_source("B", src_rows["B"])
        gc_src_cpu = time.process_time() - t0

        # Static/blocked source models
        def make_core(arm_name):
            ts = time.process_time()
            m = GrowthCore(learn_seed, f"{family}-{seed}-{arm_name}", P["growth_bounds"], arm=arm_name)
            m.learn_source("A", src_rows["A"])
            m.learn_source("B", src_rows["B"])
            return m, time.process_time() - ts

        # Pre-train neural base ONCE for PRETRAINED_NEURAL and REPLAY_NEURAL
        tn0 = time.process_time()
        nn_pre = NeuralRival(learn_seed, f"{family}-{seed}-PRETRAINED_NEURAL", "PRETRAINED_NEURAL")
        nn_pre.learn_source("A", src_rows["A"])
        nn_pre.learn_source("B", src_rows["B"])
        nn_src_cpu = time.process_time() - tn0

        linked_choices = None
        for arm in P["arms"]:
            if arm == "GROWTH_FULL":
                model, scpu = gc_full, gc_src_cpu
                matched = None
            elif arm == "GROWTH_BLOCK":
                model, scpu = make_core("GROWTH_BLOCK")
                matched = linked_choices
            elif arm in ("H006_STATIC", "GROWTH_RANDOM", "FIXED_CAPACITY_MATCH", "NONINTEGRATING"):
                model, scpu = make_core(arm)
                matched = linked_choices if arm == "GROWTH_RANDOM" else None
            elif arm == "MIXTURE_OF_EXPERTS":
                tm0 = time.process_time()
                model = NeuralRival(learn_seed, f"{family}-{seed}-MoE", "MIXTURE_OF_EXPERTS")
                model.learn_source("A", src_rows["A"])
                model.learn_source("B", src_rows["B"])
                scpu = time.process_time() - tm0
                matched = linked_choices
            elif arm == "PRETRAINED_NEURAL":
                model = copy.deepcopy(nn_pre)
                model.arm = "PRETRAINED_NEURAL"
                scpu = nn_src_cpu
                matched = linked_choices
            elif arm == "REPLAY_NEURAL":
                model = copy.deepcopy(nn_pre)
                model.arm = "REPLAY_NEURAL"
                model.replay_buffer_rows = len(src_rows["A"]) + len(src_rows["B"])
                scpu = nn_src_cpu
                matched = linked_choices
            else:
                raise ValueError(arm)

            res = run_target_arm(
                oracle,
                root / arm,
                model,
                seed,
                family,
                arm,
                hashes,
                learn_seed,
                src_holdouts,
                source_cpu_s=scpu,
                matched_choices=matched,
                q_mode="STRUCT_GUIDED_Q",
                run_causal_views=(arm == "GROWTH_FULL"),
                run_oracle_diag=(arm == "GROWTH_FULL"),
                run_greedy_compare=(arm in ("GROWTH_FULL", "H006_STATIC")),
            )
            if arm == "GROWTH_FULL":
                linked_choices = res["C_choices"]
            c_fin = str(P["budget"]["target_C"])
            mse = res["evaluation"]["scores"][c_fin]["selected"]["mse"]
            g_succ = float(np.mean([g["success"] for g in res["evaluation"]["goals"]["selected"]])) * 100.0
            lines.append(f"{family}_{seed}/{arm:20s} mse36={mse:.4f} goal={g_succ:4.1f}%")

        # Section 9 Question-to-Discovery 5-arm ablation on W5_A and W5_C (first 4 roots each)
        if run_q_ablations and family in ("W5_A", "W5_C") and (seed % 100) <= 4:
            for qm in P["question_ablation_arms"]:
                q_model = copy.deepcopy(gc_full)
                q_model.token = id(q_model)
                q_model.identity = f"{family}-{seed}-Q-{qm}"
                effective_qm = "STRUCT_GUIDED_Q" if qm == "Q_PATH_RESTORE" else qm
                qres = run_target_arm(
                    oracle,
                    root / f"Q_{qm}",
                    q_model,
                    seed,
                    family,
                    f"Q_{qm}",
                    hashes,
                    learn_seed,
                    src_holdouts,
                    source_cpu_s=gc_src_cpu,
                    q_mode=effective_qm,
                )
                c_fin = str(P["budget"]["target_C"])
                qmse = qres["evaluation"]["scores"][c_fin]["selected"]["mse"]
                lines.append(f"{family}_{seed}/Q_{qm:18s} mse36={qmse:.4f}")
    return lines


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--phase", choices=["1", "2", "3", "all"], default="all")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    a.out = a.out.resolve()
    a.out.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    hashes = {
        fp.name: file_hash(fp)
        for fp in (
            HERE / "core.py",
            HERE / "rivals.py",
            HERE / "world.py",
            HERE / "evaluator.py",
            HERE / "study.py",
            HERE / "H007_PROTOCOL.json",
        )
    }
    lock(
        a.out / "RUN.json",
        {
            "protocol": P,
            "phase": a.phase,
            "workers": a.workers,
            "source_hashes": hashes,
            "python": sys.version,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "started_utc_ns": time.time_ns(),
        },
    )

    phase_fams = {
        "1": ["W5_A", "W5_F"],
        "2": ["W5_B", "W5_C"],
        "3": ["W5_D", "W5_E"],
        "all": P["families"],
    }[a.phase]

    tasks = []
    for j, fam in enumerate(phase_fams):
        for i, seed in enumerate(P["dev_roots"][fam]):
            learn_seed = 77901 + 100 * j + i
            tasks.append((fam, seed, learn_seed, str(a.out), hashes, True))

    done = []
    try:
        if a.workers <= 1:
            for tk in tasks:
                out_lines = run_one_root(tk)
                for ln in out_lines:
                    print(ln, flush=True)
                done.extend(out_lines)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
                for out_lines in ex.map(run_one_root, tasks):
                    for ln in out_lines:
                        print(ln, flush=True)
                    done.extend(out_lines)
    except Exception:
        lock(a.out / "FAILED.json", {"traceback": traceback.format_exc()})
        raise

    lock(a.out / "COMPLETED.json", {"count": len(done), "arms": done, "state": P["status"]})


if __name__ == "__main__":
    main()
