"""Staged H008 execution harness (Phases 1-4).

Enforces:
- Separate-process private Evaluator (never imports world or evaluator).
- Zero `family` parameter passed to Core or rivals (public numeric `reward_weights` only).
- Exact sealed B-end / C-end checkpoint branching with SHA-256 verification.
- Fair matched observations & equal shift detection across 2x2 factorial and rival arms.
"""
import argparse
import concurrent.futures
import json
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import psutil
import torch

from p18_open_concept_h004.wire import file_hash, lock, raw
from .core import FunctionalConceptCore
from .rivals import NeuralRivalH8

HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "H008_PROTOCOL.json").read_bytes())

CAUSAL_ABLATIONS = (
    "selected",
    "REMOVE_NODE",
    "RANDOM_NODE",
    "SEVER_SPECIFIC_EDGE",
    "PERTURB_SEMANTICS",
    "RESTORE_ORIGINAL",
)


class Oracle:
    def __enter__(self):
        self.p = subprocess.Popen(
            [sys.executable, "-B", "-m", "p18_wdg02_h008.evaluator"],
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
    path.mkdir(parents=True, exist_ok=True)
    for sub in ("PREDICTION_LOCKS", "queries", "probes", "goals"):
        (path / sub).mkdir(exist_ok=True)


def collect_source_data(oracle, path, seed, family, learner_seed):
    prepare(path)
    rng = np.random.default_rng(learner_seed + 501)
    source_rows, source_holdouts = {}, {}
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


def run_stage_arm(
    oracle,
    path,
    model,
    seed,
    family,
    stage,
    arm,
    hashes,
    learner_seed,
    source_holdouts,
    d_regime=None,
    source_cpu_s=0.0,
    matched_choices=None,
    q_mode="Q_STRUCT_GUIDED",
    run_causal_views=False,
    run_oracle_diag=False,
    run_greedy_compare=False,
    branch_digest=None,
):
    prepare(path)
    t_cpu0, t_ev0, t_wall0 = time.process_time(), oracle.cpu(), time.perf_counter()
    proc = psutil.Process()
    peak_rss = proc.memory_info().rss

    model.start_target(stage=stage)
    xs_hold = oracle.send("open", path=str(path.resolve()), seed=seed, family=family, stage=stage, d_regime=d_regime, config=P["budget"])["holdout"]
    rng = np.random.default_rng(learner_seed + (77 if stage == "C" else 177))
    n_steps = P["budget"]["target_C"] if stage == "C" else P["budget"]["target_D"]
    req_stages = P["C_stages"] if stage == "C" else P["D_stages"]
    n_probes = P["budget"]["composed_probes"] if stage == "C" else 3
    probe_schedule = ({12 + 4 * k: k for k in range(n_probes)} if stage == "C" else {6 + 5 * k: k for k in range(n_probes)})

    used_choices, q_trace, locks_map = [], [], {}
    for t in range(n_steps + 1):
        if t in req_stages:
            preds = {"selected": model.predict(xs_hold).tolist()}
            if t == n_steps and run_causal_views and isinstance(model, FunctionalConceptCore):
                for ab in CAUSAL_ABLATIONS:
                    if ab == "selected":
                        continue
                    ab_arg = None if ab == "RESTORE_ORIGINAL" else ab
                    preds[ab] = model.predict(xs_hold, ablate=ab_arg).tolist()
                np.testing.assert_array_equal(preds["selected"], preds["RESTORE_ORIGINAL"])

            ckpt_h = lock(path / f"model_{stage}{t:02d}.json", model.export())
            lh = lock(
                path / "PREDICTION_LOCKS" / f"{stage}_{t:03d}.json",
                {
                    "stage": stage,
                    "n": t,
                    "arm": arm,
                    "q_mode": q_mode,
                    "branch_checkpoint_sha256": branch_digest,
                    "predictions": preds,
                    "model_sha256": ckpt_h,
                    "source_code_sha256": hashes,
                    "provenance": P["provenance"],
                },
            )
            assert oracle.send("seal", t, lh) == lh
            locks_map[str(t)] = lh

        if t == n_steps:
            break

        if t in probe_schedule:
            p_idx = probe_schedule[t]
            x0 = oracle.send("probe_start", p_idx)["x0"]
            actions_2, ps_y2, pb_y2, p_orig = model.synthesize_2step_probe(x0, rng, q_mode=q_mode)
            ph = lock(
                path / "probes" / f"probe_{p_idx:02d}.json",
                {"probe_idx": p_idx, "step": t, "x0": x0, "actions": actions_2, "pred_struct_y2": ps_y2, "pred_static_y2": pb_y2, "origin": p_orig},
            )
            p_out = oracle.send("probe_exec", p_idx, ph)
            model.observe_target([p_out["x0"], actions_2[0], p_out["y1"]], next_x=p_out["x1"])
            model.observe_target([p_out["x1"], actions_2[1], p_out["y2"]], next_x=p_out["x2"])
            q_trace.append({"stage": stage, "step": t, "kind": "COMPOSED_2STEP_PROBE", "actions": actions_2, "origin": p_orig})

        menu = oracle.send("menu")
        sel, q_orig = model.choose_menu_query(menu, rng, q_mode=q_mode)
        if matched_choices is not None:
            sel = matched_choices[t]
            q_orig = "MATCHED_COUNTERFACTUAL"
        qh = lock(path / "queries" / f"{stage}_{t:03d}.json", {"step": t, "selected": sel, "origin": q_orig})
        resp = oracle.send("act", qh)
        model.observe_target([menu[sel[0]], sel[1], resp["y"]], next_x=resp["nx"])
        used_choices.append(sel)
        q_trace.append({"stage": stage, "step": t, "kind": "MENU_SELECTION", "selected": sel, "origin": q_orig})
        peak_rss = max(peak_rss, proc.memory_info().rss)

    # Retention A/B lock
    ret_hash = None
    if source_holdouts:
        if isinstance(model, FunctionalConceptCore):
            ret_preds = {
                "A": model._predict_source_A(source_holdouts["A"], use_target_overrides=False).tolist(),
                "B": model.base_B.predict(source_holdouts["B"]).tolist(),
            }
        else:
            ret_preds = {
                "A": model.predict_domain(source_holdouts["A"], "A").tolist(),
                "B": model.predict_domain(source_holdouts["B"], "B").tolist(),
            }
        ret_hash = lock(path / "PREDICTION_LOCKS" / "retention.json", {"predictions": ret_preds})

    # Public numeric-reward-weight goal execution (ZERO family name passed to planner!)
    goal_views = [("selected", "LOOKAHEAD_3", None)]
    if run_greedy_compare:
        goal_views.append(("greedy_1step", "GREEDY_1", None))
    if run_causal_views and isinstance(model, FunctionalConceptCore):
        goal_views.append(("ablate_REMOVE_NODE", "LOOKAHEAD_3", "REMOVE_NODE"))

    for v_name, p_mode, ab_arg in goal_views:
        for g_idx in range(P["budget"]["goal_count"]):
            meta = oracle.send("goal_start", v_name, g_idx)
            x = meta["x"]
            horizon = meta["horizon"]
            rw = meta["reward_weights"]  # PUBLIC numeric weights ONLY!
            for st_g in range(horizon):
                if isinstance(model, FunctionalConceptCore) and ab_arg is not None:
                    orig_pred = model.predict
                    model.predict = lambda xx, _ab=ab_arg, _op=orig_pred: _op(xx, ablate=_ab)
                    a = model.plan_goal_action(x, rw, horizon - st_g, planner_mode=p_mode)
                    model.predict = orig_pred
                else:
                    a = model.plan_goal_action(x, rw, horizon - st_g, planner_mode=p_mode)
                gh = lock(path / "goals" / f"{v_name}_{g_idx:02d}_{st_g:02d}.json", {"goal": g_idx, "step": st_g, "action": a})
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
    }
    res = {
        "family": family,
        "d_regime": d_regime,
        "stage": stage,
        "seed": seed,
        "arm": arm,
        "q_mode": q_mode,
        "branch_checkpoint_sha256": branch_digest,
        "choices": used_choices,
        "prediction_locks": locks_map,
        "evaluation": score_res,
        "oracle_structure": oracle_diag,
        "dependency_graph": model.export_dependency_graph() if isinstance(model, FunctionalConceptCore) else None,
        "failure_memory": getattr(model, "failure_memory", []),
        "cause_diagnoses": getattr(model, "cause_diagnoses", []),
        "revision_events": getattr(model, "revision_events", []),
        "growth_trace": getattr(model, "growth_trace", []),
        "question_trace": q_trace,
        "resource": resources,
    }
    lock(path / "result.json", res)
    return res


def run_phase1_root(task):
    family, seed, lseed, out_dir, hashes = task
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path(out_dir) / f"{family}_{seed}"
    root.mkdir(parents=True)
    lines = []

    with Oracle() as oracle:
        src_rows, src_hold = collect_source_data(oracle, root / "source_data", seed, family, lseed)

        # Build & SEAL B-end checkpoints ONCE per backbone type!
        def make_sealed_core(**kw):
            t0 = time.process_time()
            m = FunctionalConceptCore(lseed, f"{family}-{seed}", P["bounds"], **kw)
            m.learn_source("A", src_rows["A"])
            m.learn_source("B", src_rows["B"])
            return m.seal_checkpoint(), time.process_time() - t0

        sealed_growth, cpu_g = make_sealed_core(enable_growth=True, enable_revision=True)
        sealed_static, cpu_s = make_sealed_core(enable_growth=False, enable_revision=True)
        sealed_lowr, cpu_lr = make_sealed_core(enable_growth=False, enable_revision=True, fixed_lowrank=True)
        sealed_hcap, cpu_hc = make_sealed_core(enable_growth=False, enable_revision=True, high_capacity=True)

        t0 = time.process_time()
        rn = NeuralRivalH8(lseed, f"{family}-{seed}-REPLAY", P["bounds"], arm="REPLAY_NEURAL_WITH_REVISION", enable_revision=True)
        rn.learn_source("A", src_rows["A"]); rn.learn_source("B", src_rows["B"])
        sealed_rn, cpu_rn = rn.seal_checkpoint(), time.process_time() - t0

        t0 = time.process_time()
        moe = NeuralRivalH8(lseed, f"{family}-{seed}-MOE", P["bounds"], arm="MOE_WITH_REVISION", enable_revision=True)
        moe.learn_source("A", src_rows["A"]); moe.learn_source("B", src_rows["B"])
        sealed_moe, cpu_moe = moe.seal_checkpoint(), time.process_time() - t0

        # Run GROWTH_WITH_REVISION first to collect matched counterfactual choices for fair 2x2 comparison!
        g_wr = FunctionalConceptCore.branch_from_checkpoint(sealed_growth, arm="GROWTH_WITH_REVISION", enable_growth=True, enable_revision=True)
        res_gwr = run_stage_arm(
            oracle, root / "GROWTH_WITH_REVISION", g_wr, seed, family, "C", "GROWTH_WITH_REVISION",
            hashes, lseed, src_hold, source_cpu_s=cpu_g, run_causal_views=True, run_oracle_diag=True,
            run_greedy_compare=True, branch_digest=sealed_growth["digest"],
        )
        matched = res_gwr["choices"]
        lines.append(f"{family}_{seed}/GROWTH_WITH_REVISION      mse36={res_gwr['evaluation']['scores']['36']['selected']['mse']:.4f}")

        arm_specs = [
            ("GROWTH_NO_REVISION", sealed_growth, cpu_g, dict(enable_growth=True, enable_revision=False), False),
            ("STATIC_WITH_REVISION", sealed_static, cpu_s, dict(enable_growth=False, enable_revision=True), False),
            ("STATIC_NO_REVISION", sealed_static, cpu_s, dict(enable_growth=False, enable_revision=False), False),
            ("FIXED_LOWRANK_WITH_REVISION", sealed_lowr, cpu_lr, dict(enable_growth=False, enable_revision=True), False),
            ("FIXED_CAPACITY_WITH_REVISION", sealed_hcap, cpu_hc, dict(enable_growth=False, enable_revision=True), False),
            ("REPLAY_NEURAL_WITH_REVISION", sealed_rn, cpu_rn, dict(enable_revision=True), True),
            ("MOE_WITH_REVISION", sealed_moe, cpu_moe, dict(enable_revision=True), True),
        ]
        for arm_name, sealed, scpu, kw, is_nn in arm_specs:
            mdl = (NeuralRivalH8.branch_from_checkpoint(sealed, arm=arm_name, **kw) if is_nn else FunctionalConceptCore.branch_from_checkpoint(sealed, arm=arm_name, **kw))
            r = run_stage_arm(
                oracle, root / arm_name, mdl, seed, family, "C", arm_name, hashes, lseed, src_hold,
                source_cpu_s=scpu, matched_choices=matched, branch_digest=sealed["digest"],
            )
            lines.append(f"{family}_{seed}/{arm_name:28s} mse36={r['evaluation']['scores']['36']['selected']['mse']:.4f}")

        # B-end sealed 6-arm Question-to-Discovery ablation on H8_A_STATIC_COND (first 6 roots)
        if family == "H8_A_STATIC_COND" and (seed % 100) <= 6:
            for qm in P["phase3_question_arms"]:
                q_mdl = FunctionalConceptCore.branch_from_checkpoint(sealed_growth, arm=f"Q_{qm}", enable_growth=True, enable_revision=True)
                if qm == "Q_PATH_BLOCK":
                    q_mdl.block_query_paths()
                elif qm == "Q_PATH_RESTORE":
                    q_mdl.block_query_paths()
                    q_mdl.restore_query_paths()
                qr = run_stage_arm(
                    oracle, root / f"Q_{qm}", q_mdl, seed, family, "C", f"Q_{qm}", hashes, lseed, src_hold,
                    source_cpu_s=cpu_g, q_mode=("Q_STRUCT_GUIDED" if qm == "Q_PATH_RESTORE" else qm),
                    branch_digest=sealed_growth["digest"],
                )
                lines.append(f"{family}_{seed}/Q_{qm:26s} mse36={qr['evaluation']['scores']['36']['selected']['mse']:.4f}")
    return lines


def run_phase2_root(task):
    """Phase 2: A -> B -> Static C -> Sealed C-end branch into 4 Concept Arms across 5 D-regimes."""
    seed, lseed, out_dir, hashes = task
    family = "H8_B_LATENT"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path(out_dir) / f"{family}_{seed}"
    root.mkdir(parents=True)
    lines = []

    with Oracle() as oracle:
        src_rows, src_hold = collect_source_data(oracle, root / "source_data", seed, family, lseed)
        t0 = time.process_time()
        gc = FunctionalConceptCore(lseed, f"{family}-{seed}-base", P["bounds"], enable_growth=True, enable_revision=True)
        gc.learn_source("A", src_rows["A"])
        gc.learn_source("B", src_rows["B"])
        src_cpu = time.process_time() - t0
        sealed_b = gc.seal_checkpoint()

        # Run Static C (demonstrating low immediate static C delta, then sealing post-B/C concept!)
        c_ret = FunctionalConceptCore.branch_from_checkpoint(sealed_b, arm="STATIC_C_RETAIN", concept_mode="CONCEPT_RETAIN")
        res_c_ret = run_stage_arm(oracle, root / "STATIC_C_RETAIN", c_ret, seed, family, "C", "STATIC_C_RETAIN", hashes, lseed, src_hold, source_cpu_s=src_cpu, branch_digest=sealed_b["digest"])
        c_blk = FunctionalConceptCore.branch_from_checkpoint(sealed_b, arm="STATIC_C_BLOCK", concept_mode="CONCEPT_BLOCK")
        res_c_blk = run_stage_arm(oracle, root / "STATIC_C_BLOCK", c_blk, seed, family, "C", "STATIC_C_BLOCK", hashes, lseed, src_hold, source_cpu_s=src_cpu, matched_choices=res_c_ret["choices"], branch_digest=sealed_b["digest"])
        lines.append(f"{family}_{seed}/STATIC_C ret={res_c_ret['evaluation']['scores']['36']['selected']['mse']:.4f} blk={res_c_blk['evaluation']['scores']['36']['selected']['mse']:.4f}")

        # Branch IDENTICAL sealed B-end checkpoint into 4 concept arms across ALL 5 D-regimes!
        for d_reg in P["phase2_d_regimes"]:
            matched_d = None
            for c_arm in P["phase2_concept_arms"]:
                dm = FunctionalConceptCore.branch_from_checkpoint(sealed_b, arm=c_arm, enable_growth=True, enable_revision=True, concept_mode=c_arm)
                rd = run_stage_arm(
                    oracle, root / d_reg / c_arm, dm, seed, family, "D", c_arm, hashes, lseed, src_hold,
                    d_regime=d_reg, source_cpu_s=src_cpu, matched_choices=matched_d,
                    branch_digest=sealed_b["digest"],
                )
                if matched_d is None:
                    matched_d = rd["choices"]
                lines.append(f"{family}_{seed}/{d_reg}/{c_arm:16s} mseD24={rd['evaluation']['scores']['24']['selected']['mse']:.4f}")
    return lines


def run_phase3_fm_root(task):
    """Phase 3a: Failure Memory (H8_FM_TRAP & H8_FM_REVALID) + B-end 6-arm Question Ablations."""
    family, seed, lseed, out_dir, hashes = task
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path(out_dir) / f"{family}_{seed}"
    root.mkdir(parents=True)
    lines = []

    with Oracle() as oracle:
        src_rows, src_hold = collect_source_data(oracle, root / "source_data", seed, family, lseed)
        t0 = time.process_time()
        gc = FunctionalConceptCore(lseed, f"{family}-{seed}", P["bounds"], enable_growth=True, enable_revision=True, failure_memory_mode="FAILURE_MEMORY_FULL")
        gc.learn_source("A", src_rows["A"])
        gc.learn_source("B", src_rows["B"])
        src_cpu = time.process_time() - t0
        sealed_b = gc.seal_checkpoint()

        # Run Stage C once to generate genuine Core FailureMemory from off-manifold refutation!
        c_mdl = FunctionalConceptCore.branch_from_checkpoint(sealed_b, arm="STAGE_C_DISCOVERY", failure_memory_mode="FAILURE_MEMORY_FULL")
        res_c = run_stage_arm(oracle, root / "STAGE_C_DISCOVERY", c_mdl, seed, family, "C", "STAGE_C_DISCOVERY", hashes, lseed, src_hold, source_cpu_s=src_cpu, branch_digest=sealed_b["digest"])
        sealed_c = c_mdl.seal_checkpoint()

        # Branch IDENTICAL sealed C-end checkpoint (containing Core's FailureMemory!) into all 5 FM arms on Stage D!
        for fm_arm in P["phase3_fm_arms"]:
            dm = FunctionalConceptCore.branch_from_checkpoint(sealed_c, arm=fm_arm, failure_memory_mode=fm_arm)
            rd = run_stage_arm(
                oracle, root / fm_arm, dm, seed, family, "D", fm_arm, hashes, lseed, src_hold,
                source_cpu_s=src_cpu, q_mode=("Q_FAILURE_MEMORY_GUIDED" if fm_arm in ("FAILURE_MEMORY_FULL", "FAILURE_MEMORY_SHUFFLED") else "Q_STRUCT_GUIDED"),
                branch_digest=sealed_c["digest"],
            )
            reapp = rd["dependency_graph"]["failure_memory_reapprovals"]
            sh_cnt = len([n for n in rd["dependency_graph"]["nodes"] if n["kind"] == "SHARED_FACTOR" and n["status"] == "APPROVED"])
            lines.append(f"{family}_{seed}/{fm_arm:26s} mseD24={rd['evaluation']['scores']['24']['selected']['mse']:.4f} sh={sh_cnt} reapp={reapp}")

        # 6-arm Question Ablation from sealed C-end checkpoint on H8_FM_TRAP (first 6 roots)
        if family == "H8_FM_TRAP" and (seed % 100) <= 6:
            for qm in P["phase3_question_arms"]:
                qm_mdl = FunctionalConceptCore.branch_from_checkpoint(sealed_c, arm=f"Q_{qm}", failure_memory_mode="FAILURE_MEMORY_FULL")
                if qm == "Q_PATH_BLOCK":
                    qm_mdl.block_query_paths()
                elif qm == "Q_PATH_RESTORE":
                    qm_mdl.block_query_paths()
                    qm_mdl.restore_query_paths()
                qr = run_stage_arm(
                    oracle, root / f"Q_{qm}", qm_mdl, seed, family, "D", f"Q_{qm}", hashes, lseed, src_hold,
                    source_cpu_s=src_cpu, q_mode=("Q_STRUCT_GUIDED" if qm == "Q_PATH_RESTORE" else qm),
                    branch_digest=sealed_c["digest"],
                )
                lines.append(f"{family}_{seed}/Q_{qm:26s} mseD24={qr['evaluation']['scores']['24']['selected']['mse']:.4f}")
    return lines


def run_phase3_scope_root(task):
    """Phase 3b: Epistemic Scope Separation (H8_D_SCOPE)."""
    seed, lseed, out_dir, hashes = task
    family = "H8_D_SCOPE"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path(out_dir) / f"{family}_{seed}"
    root.mkdir(parents=True)
    lines = []

    with Oracle() as oracle:
        src_rows, src_hold = collect_source_data(oracle, root / "source_data", seed, family, lseed)
        t0 = time.process_time()
        gc = FunctionalConceptCore(lseed, f"{family}-{seed}", P["bounds"], enable_growth=True, enable_revision=True)
        gc.learn_source("A", src_rows["A"]); gc.learn_source("B", src_rows["B"])
        cpu_g = time.process_time() - t0
        sealed_g = gc.seal_checkpoint()

        t0 = time.process_time()
        st = FunctionalConceptCore(lseed, f"{family}-{seed}-st", P["bounds"], enable_growth=False, enable_revision=True)
        st.learn_source("A", src_rows["A"]); st.learn_source("B", src_rows["B"])
        cpu_s = time.process_time() - t0
        sealed_s = st.seal_checkpoint()

        m_g = FunctionalConceptCore.branch_from_checkpoint(sealed_g, arm="GROWTH_WITH_SCOPE")
        rg = run_stage_arm(oracle, root / "GROWTH_WITH_SCOPE", m_g, seed, family, "C", "GROWTH_WITH_SCOPE", hashes, lseed, src_hold, source_cpu_s=cpu_g, run_causal_views=True, branch_digest=sealed_g["digest"])
        m_s = FunctionalConceptCore.branch_from_checkpoint(sealed_s, arm="STATIC_WITH_REVISION")
        rs = run_stage_arm(oracle, root / "STATIC_WITH_REVISION", m_s, seed, family, "C", "STATIC_WITH_REVISION", hashes, lseed, src_hold, source_cpu_s=cpu_s, matched_choices=rg["choices"], branch_digest=sealed_s["digest"])
        sc = rg["dependency_graph"]["channel_scope"]
        ch = rg["evaluation"]["scores"]["36"]["selected"]["channels"]
        lines.append(f"{family}_{seed}/GROWTH_WITH_SCOPE ch01={(ch[0]+ch[1])/2:.4f} ch23={(ch[2]+ch[3])/2:.4f} scope={sc}")
        ch_s = rs["evaluation"]["scores"]["36"]["selected"]["channels"]
        lines.append(f"{family}_{seed}/STATIC_WITH_REVISION ch01={(ch_s[0]+ch_s[1])/2:.4f} ch23={(ch_s[2]+ch_s[3])/2:.4f}")
    return lines


def run_phase4_comp_root(task):
    """Phase 4: Multi-node compositional structure (H8_G_COMP — 2 disjoint shared factors, 1 shifts)."""
    seed, lseed, out_dir, hashes = task
    family = "H8_G_COMP"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path(out_dir) / f"{family}_{seed}"
    root.mkdir(parents=True)
    lines = []

    with Oracle() as oracle:
        src_rows, src_hold = collect_source_data(oracle, root / "source_data", seed, family, lseed)
        t0 = time.process_time()
        gc = FunctionalConceptCore(lseed, f"{family}-{seed}", P["bounds"], enable_growth=True, enable_revision=True)
        gc.learn_source("A", src_rows["A"]); gc.learn_source("B", src_rows["B"])
        cpu_g = time.process_time() - t0
        sealed_g = gc.seal_checkpoint()

        t0 = time.process_time()
        st = FunctionalConceptCore(lseed, f"{family}-{seed}-st", P["bounds"], enable_growth=False, enable_revision=True)
        st.learn_source("A", src_rows["A"]); st.learn_source("B", src_rows["B"])
        cpu_s = time.process_time() - t0
        sealed_s = st.seal_checkpoint()

        m_gwr = FunctionalConceptCore.branch_from_checkpoint(sealed_g, arm="GROWTH_WITH_REVISION", enable_growth=True, enable_revision=True)
        rg = run_stage_arm(oracle, root / "GROWTH_WITH_REVISION", m_gwr, seed, family, "C", "GROWTH_WITH_REVISION", hashes, lseed, src_hold, source_cpu_s=cpu_g, run_causal_views=True, branch_digest=sealed_g["digest"])
        matched = rg["choices"]
        for arm_n, s_cp, c_s, kw in (
            ("GROWTH_NO_REVISION", sealed_g, cpu_g, dict(enable_growth=True, enable_revision=False)),
            ("STATIC_WITH_REVISION", sealed_s, cpu_s, dict(enable_growth=False, enable_revision=True)),
            ("STATIC_NO_REVISION", sealed_s, cpu_s, dict(enable_growth=False, enable_revision=False)),
        ):
            mm = FunctionalConceptCore.branch_from_checkpoint(s_cp, arm=arm_n, **kw)
            rr = run_stage_arm(oracle, root / arm_n, mm, seed, family, "C", arm_n, hashes, lseed, src_hold, source_cpu_s=c_s, matched_choices=matched, branch_digest=s_cp["digest"])
            lines.append(f"{family}_{seed}/{arm_n:22s} mse36={rr['evaluation']['scores']['36']['selected']['mse']:.4f}")
        n_sh = len([n for n in rg["dependency_graph"]["nodes"] if n["kind"] == "SHARED_FACTOR" and n["status"] == "APPROVED"])
        lines.insert(0, f"{family}_{seed}/GROWTH_WITH_REVISION   mse36={rg['evaluation']['scores']['36']['selected']['mse']:.4f} nodes={n_sh}")
    return lines


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--phase", choices=["1", "2", "3", "4"], required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    a.out = a.out.resolve()
    a.out.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    hashes = {
        fp.name: file_hash(fp)
        for fp in (HERE / "core.py", HERE / "rivals.py", HERE / "world.py", HERE / "evaluator.py", HERE / "study.py", HERE / "H008_PROTOCOL.json")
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

    done = []
    try:
        if a.phase == "1":
            tasks = [(fam, s, 88901 + 100 * j + i, str(a.out), hashes) for j, fam in enumerate(P["phase1_families"]) for i, s in enumerate(P["phase1_roots"][fam])]
            fn = run_phase1_root
        elif a.phase == "2":
            tasks = [(s, 889401 + i, str(a.out), hashes) for i, s in enumerate(P["phase2_roots"])]
            fn = run_phase2_root
        elif a.phase == "3":
            fm_tasks = [(fam, s, 889501 + 100 * j + i, str(a.out), hashes) for j, fam in enumerate(("H8_FM_TRAP", "H8_FM_REVALID")) for i, s in enumerate(P["phase3_fm_roots"][fam])]
            sc_tasks = [(s, 889701 + i, str(a.out), hashes) for i, s in enumerate(P["phase3_scope_roots"])]
            with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
                for out_l in ex.map(run_phase3_fm_root, fm_tasks):
                    for ln in out_l:
                        print(ln, flush=True)
                    done.extend(out_l)
                for out_l in ex.map(run_phase3_scope_root, sc_tasks):
                    for ln in out_l:
                        print(ln, flush=True)
                    done.extend(out_l)
            lock(a.out / "COMPLETED.json", {"count": len(done), "arms": done, "state": P["status"]})
            return
        else:
            tasks = [(s, 889801 + i, str(a.out), hashes) for i, s in enumerate(P["phase4_comp_roots"])]
            fn = run_phase4_comp_root

        with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
            for out_l in ex.map(fn, tasks):
                for ln in out_l:
                    print(ln, flush=True)
                done.extend(out_l)
    except Exception:
        lock(a.out / "FAILED.json", {"traceback": traceback.format_exc()})
        raise

    lock(a.out / "COMPLETED.json", {"count": len(done), "arms": done, "state": P["status"]})


if __name__ == "__main__":
    main()
