"""P18 H015 multi-phase temporal discovery runner with OS-isolated evaluator & SHA-256 locks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from itertools import product
from uuid import uuid4

import numpy as np
import psutil
import torch

from .audit import PKG, load, sha, all_protocol_roots
from .core import DiscoveryCore, canonical, digest, episodes_to_tensors
from .rivals import (
    fit_markov_current_only,
    fit_fixed_history_window,
    fit_adaptive_history,
    fit_linear_state_space,
    fit_small_gru,
    train_small_gru,
    fit_temporal_mlp,
    fit_predictive_state_baseline,
    aux_fit_stage,
    aux_scope_predict,
    _aux_feats,
    _knn_dist,
)


def atomic(path: Path, data):
    tmp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    with tmp.open("wb") as f:
        f.write(canonical(data) + b"\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


class RPC:
    def __init__(self, path: Path):
        self.log = path.open("xb")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "p18_discovery_core_h015.evaluator"],
            cwd=PKG.parent,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        self.seq = 0

    def record(self, event: str, data: dict, durable: bool = False):
        self.log.write(canonical({"event": event, "data": data}) + b"\n")
        self.log.flush()
        if durable:
            os.fsync(self.log.fileno())

    def call(self, op: str, **kw):
        self.seq += 1
        q = {"op": op} | kw
        locked = op in ("score_temporal", "ep_step", "plan_eval", "aux_query", "aux_score")
        self.record("lock" if locked else "request", {"seq": self.seq, "sha256": digest(q), "request": q}, locked)
        self.proc.stdin.write(json.dumps(q) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(self.proc.stderr.read())
        r = json.loads(line)
        self.record("response", {"seq": self.seq, "response": r})
        if not r["ok"]:
            raise RuntimeError(r)
        return r["data"]

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=10)
        self.log.close()


def tstart():
    return time.process_time(), time.perf_counter()


def usage(t):
    mem = psutil.Process().memory_info()
    return {
        "cpu_s": time.process_time() - t[0],
        "wall_s": time.perf_counter() - t[1],
        "rss_end": mem.rss,
        "lifetime_peak_working_set": getattr(mem, "peak_wset", None),
    }


def checkpoint(folder: Path, data: dict) -> str:
    path = folder / (data["sha256"] + ".json")
    if not path.is_file():
        atomic(path, data)
    return data["sha256"]


def _choose_action_seq(policy: str, o_cur, prev_a, z_a, z_b, core_a, core_b, gru_a, gru_b, h_ga, h_gb, vis_counts: dict, rng: np.random.Generator, resid_pat):
    """Select next real action a_t in continuous trajectory under the given temporal exploration policy."""
    if policy == "RANDOM_SEQ":
        return int(rng.integers(3)), 0.0

    if policy == "UNIFORM_COVERAGE_SEQ":
        # Pick action leading to least-visited (discretized o_cur, prev_a, a) state-action bin
        b0 = int(np.clip(np.floor((o_cur[0] + 1.0) * 2.5), 0, 4))
        b1 = int(np.clip(np.floor((o_cur[1] + 1.0) * 2.5), 0, 4))
        counts = [vis_counts.get((b0, b1, prev_a, a), 0) + 0.01 * rng.random() for a in range(3)]
        return int(np.argmin(counts)), 0.0

    if policy in ("UNCERTAINTY_SEQ", "UNCERTAINTY_THRESHOLD_STOP_SEQ"):
        scores = []
        for a in range(3):
            ya, oa = core_a.predict_step(z_a, o_cur, a)
            yb, ob = core_b.predict_step(z_b, o_cur, a)
            dis = abs(ya - yb) + 0.35 * float(np.linalg.norm(np.asarray(oa) - np.asarray(ob)))
            scores.append(dis)
        best = int(np.argmax(scores))
        return best, float(scores[best])

    if policy == "FAILURE_RIVAL_TEMPORAL_SEQ":
        # Competing Markov vs Latent-State disagreement + temporal transition coverage bonus
        scores = []
        b0 = int(np.clip(np.floor((o_cur[0] + 1.0) * 2.5), 0, 4))
        for a in range(3):
            # Rival 1: core_a (latent), Rival 2: core_a's Markov predictor, plus ensemble core_b
            yl, ol = core_a.predict_step(z_a, o_cur, a)
            yb, _ = core_b.predict_step(z_b, o_cur, a)
            with torch.no_grad():
                ot = torch.as_tensor(o_cur, dtype=torch.float32)[None, :]
                at = torch.zeros(1, 3, dtype=torch.float32)
                at[0, a] = 1.0
                ym = float(core_a.markov(ot, at)[0][0, 0])
            rival_gap = abs(yl - ym) + 0.70 * abs(yl - yb)
            # Mild visit bonus avoids sparse-cell starvation (Track B Inquiry-019 lesson!)
            nov = 0.08 / np.sqrt(1.0 + vis_counts.get((b0, prev_a, a), 0))
            scores.append(rival_gap + nov)
        best = int(np.argmax(scores))
        return best, float(scores[best])

    if policy == "GENERAL_SEQ_ACTIVE":
        # General 2-GRU ensemble disagreement across candidate actions
        scores = []
        with torch.no_grad():
            ot = torch.as_tensor(o_cur, dtype=torch.float32)[None, None, :]
            pa = torch.zeros(1, 1, 3, dtype=torch.float32)
            pa[0, 0, int(prev_a)] = 1.0
            za, _ = gru_a.gru(torch.cat([ot, pa], dim=-1), h_ga)
            zb, _ = gru_b.gru(torch.cat([ot, pa], dim=-1), h_gb)
            for a in range(3):
                at = torch.zeros(1, 1, 3, dtype=torch.float32)
                at[0, 0, a] = 1.0
                ya = float(gru_a.y_head(gru_a.read(torch.cat([za, ot, at], dim=-1)))[0, 0, 0])
                yb = float(gru_b.y_head(gru_b.read(torch.cat([zb, ot, at], dim=-1)))[0, 0, 0])
                scores.append(abs(ya - yb))
        best = int(np.argmax(scores))
        return best, float(scores[best])

    raise ValueError(policy)


def _plan_goal_seq(core: DiscoveryCore, o0: list, target: float, horizon: int):
    """Open/closed-loop model-predictive sequence search of length horizon using learned state z_t."""
    best_seq = [1] * horizon
    best_cost = np.inf
    z0 = np.zeros(core.latent_dim, dtype=np.float32)
    for seq in product(range(3), repeat=horizon):
        z = z0.copy()
        o_cur = list(o0)
        pa = 1
        cost = 0.0
        for a in seq:
            z = core.step_state(z, o_cur, pa)
            yp, o_next = core.predict_step(z, o_cur, a)
            cost += (yp - target) ** 2 + 0.02 * (a != 1)
            o_cur = o_next
            pa = a
        if cost < best_cost:
            best_cost = cost
            best_seq = list(seq)
    return best_seq


def _plan_goal_gru(gru, o0: list, target: float, horizon: int):
    best_seq = [1] * horizon
    best_cost = np.inf
    with torch.no_grad():
        for seq in product(range(3), repeat=horizon):
            h = torch.zeros(1, 1, gru.latent_dim, dtype=torch.float32)
            o_cur = list(o0)
            pa = 1
            cost = 0.0
            for a in seq:
                ot = torch.as_tensor(o_cur, dtype=torch.float32)[None, None, :]
                pat = torch.zeros(1, 1, 3, dtype=torch.float32); pat[0, 0, pa] = 1.0
                at = torch.zeros(1, 1, 3, dtype=torch.float32); at[0, 0, a] = 1.0
                z, h = gru.gru(torch.cat([ot, pat], dim=-1), h)
                feat = gru.read(torch.cat([z, ot, at], dim=-1))
                yp = float(gru.y_head(feat)[0, 0, 0])
                o_cur = gru.o_head(feat)[0, 0].numpy().tolist()
                cost += (yp - target) ** 2 + 0.02 * (a != 1)
                pa = a
            if cost < best_cost:
                best_cost = cost
                best_seq = list(seq)
    return best_seq


def run_temporal_world(root: Path, family: str, seed: int, p: dict, fp: str, phase: str):
    receipt = root / f"{family}_{seed}.json"
    if receipt.is_file():
        if load(receipt)["fingerprint"] == fp:
            return receipt.name
        raise ValueError("Fingerprint mismatch")

    folder = root / (receipt.stem + "_" + uuid4().hex[:10])
    folder.mkdir()
    models = folder / "checkpoints"
    models.mkdir()
    ev = RPC(folder / "EXCHANGE.jsonl")
    summary = {}
    try:
        ev.call("open_temporal", family=family, seed=seed)
        T = p["episode_length"]
        hold_eps = ev.call("holdout_episodes", n_episodes=p["holdout_episodes"], length=T)["episodes"]

        # --- PHASE 1: Latent State Formation vs 7 Strong Rivals + Oracle + 10 Causal Interventions ---
        if phase in ("diagnostic", "phase1"):
            train_eps = ev.call("passive_episodes", n_episodes=p["train_episodes"], length=T, offset=0)["episodes"]
            ep_n = p["train_epochs"]
            ldim = p["latent_dim"]
            L = p["history_window"]
            p1 = {}

            # 1. DISCOVERY_CORE
            core, meta_c = DiscoveryCore.fit(train_eps, seed, latent_dim=ldim, epochs=ep_n)
            c_sha = checkpoint(models, core.seal())
            pred_c, _ = core.predict_episodes(hold_eps, mode="ACTUAL_STATE")
            p1["DISCOVERY_CORE"] = ev.call("score_temporal", arm="P1/DISCOVERY_CORE", predict=pred_c.tolist()) | meta_c | {"sha256": c_sha}

            # 2. MARKOV_CURRENT_ONLY
            pr, mt = fit_markov_current_only(train_eps, hold_eps, seed + 10, epochs=ep_n)
            p1["MARKOV_CURRENT_ONLY"] = ev.call("score_temporal", arm="P1/MARKOV_CURRENT_ONLY", predict=pr.tolist()) | mt

            # 3. FIXED_HISTORY_WINDOW
            pr, mt = fit_fixed_history_window(train_eps, hold_eps, L=L)
            p1["FIXED_HISTORY_WINDOW"] = ev.call("score_temporal", arm="P1/FIXED_HISTORY_WINDOW", predict=pr.tolist()) | mt

            # 4. ADAPTIVE_HISTORY
            pr, mt = fit_adaptive_history(train_eps, hold_eps)
            p1["ADAPTIVE_HISTORY"] = ev.call("score_temporal", arm="P1/ADAPTIVE_HISTORY", predict=pr.tolist()) | mt

            # 5. LINEAR_STATE_SPACE
            pr, mt = fit_linear_state_space(train_eps, hold_eps, seed + 20, latent_dim=ldim, epochs=ep_n)
            p1["LINEAR_STATE_SPACE"] = ev.call("score_temporal", arm="P1/LINEAR_STATE_SPACE", predict=pr.tolist()) | mt

            # 6. SMALL_GRU (unhandicapped!)
            pr, mt, _ = fit_small_gru(train_eps, hold_eps, seed + 30, latent_dim=ldim, epochs=ep_n)
            p1["SMALL_GRU"] = ev.call("score_temporal", arm="P1/SMALL_GRU", predict=pr.tolist()) | mt

            # 7. TEMPORAL_MLP
            pr, mt = fit_temporal_mlp(train_eps, hold_eps, seed + 40, L=L, epochs=ep_n)
            p1["TEMPORAL_MLP"] = ev.call("score_temporal", arm="P1/TEMPORAL_MLP", predict=pr.tolist()) | mt

            # 8. PREDICTIVE_STATE_BASELINE (PSR)
            pr, mt = fit_predictive_state_baseline(train_eps, hold_eps, latent_dim=ldim, L=L)
            p1["PREDICTIVE_STATE_BASELINE"] = ev.call("score_temporal", arm="P1/PREDICTIVE_STATE_BASELINE", predict=pr.tolist()) | mt

            # 9. ORACLE_STATE_DIAGNOSTIC (Evaluator-only!)
            p1["ORACLE_STATE_DIAGNOSTIC"] = ev.call("oracle_state_diagnostic", n_train=p["train_episodes"], length=T, offset=0)

            # Matched-CPU 0.50s cap diagnostic on neural learners (DISCOVERY_CORE vs SMALL_GRU vs LSS)
            cap = p["matched_cpu_cap_s"]
            t0_c = time.process_time()
            c_cap, mt_cc = DiscoveryCore.fit(train_eps, seed, latent_dim=ldim, epochs=ep_n, cutoff=t0_c + cap)
            pr_cc, _ = c_cap.predict_episodes(hold_eps, mode="ACTUAL_STATE")
            t0_g = time.process_time()
            pr_gc, mt_gc, _ = fit_small_gru(train_eps, hold_eps, seed + 30, latent_dim=ldim, epochs=ep_n, cutoff=t0_g + cap)
            p1_capped = {
                "DISCOVERY_CORE_CAPPED": ev.call("score_temporal", arm="P1_CAP/DISCOVERY_CORE", predict=pr_cc.tolist()) | mt_cc,
                "SMALL_GRU_CAPPED": ev.call("score_temporal", arm="P1_CAP/SMALL_GRU", predict=pr_gc.tolist()) | mt_gc,
            }

            # --- 10 Functional Causal Interventions on the SAME Sealed Checkpoint (Section 8) ---
            causal = {}
            rng_c = np.random.default_rng(np.random.SeedSequence([seed, 1588]))
            for cmode in (
                "ACTUAL_STATE",
                "MEMORY_PATH_BLOCK",
                "SAME_LEN_HISTORY_PERTURB",
                "TIME_ORDER_SHUFFLE",
                "IRRELEVANT_HISTORY_PERTURB",
                "SAME_DIM_UNRELATED_STATE_SWAP",
                "FUNCTIONAL_NONEQUIV_CONTENT_SWAP",
                "FUNCTIONAL_EQUIV_ORTHOGONAL_INVARIANCE",
            ):
                pr_m, info_m = core.predict_episodes(hold_eps, mode=cmode, seed_rng=rng_c)
                causal[cmode] = ev.call("score_temporal", arm=f"CAUSAL/{cmode}", predict=pr_m.tolist()) | info_m

            # EXACT_ORIGINAL_RESTORE
            core_rest = DiscoveryCore.restore(load(models / (c_sha + ".json")))
            assert core_rest.seal()["sha256"] == c_sha
            pr_r, _ = core_rest.predict_episodes(hold_eps, mode="ACTUAL_STATE")
            causal["EXACT_ORIGINAL_RESTORE"] = ev.call("score_temporal", arm="CAUSAL/EXACT_RESTORE", predict=pr_r.tolist()) | {"sha_exact_match": True}

            # POST_BLOCK_EQUAL_BUDGET_READAPT (force memory_gate=0.0, allow full 55 epochs readout adaptation!)
            c_readapt, mt_ra = DiscoveryCore.fit(train_eps, seed, latent_dim=ldim, epochs=ep_n, force_memory_gate=0.0)
            pr_ra, _ = c_readapt.predict_episodes(hold_eps, mode="ACTUAL_STATE")
            causal["POST_BLOCK_EQUAL_BUDGET_READAPT"] = ev.call("score_temporal", arm="CAUSAL/POST_BLOCK_READAPT", predict=pr_ra.tolist()) | mt_ra

            summary["phase1"] = p1
            summary["phase1_capped"] = p1_capped
            summary["phase1_causal"] = causal

        # --- PHASE 2: Continuous Action-Sequence Temporal Exploration (Section 9) ---
        if phase in ("diagnostic", "phase2"):
            init_eps = ev.call("passive_episodes", n_episodes=p["phase2_init_episodes"], length=T, offset=50)["episodes"]
            ep_n = p["train_epochs"]
            ldim = p["latent_dim"]
            n_exp = p["phase2_explore_episodes"]
            p2 = {}

            policies = (
                "RANDOM_SEQ",
                "UNIFORM_COVERAGE_SEQ",
                "UNCERTAINTY_SEQ",
                "UNCERTAINTY_THRESHOLD_STOP_SEQ",
                "FAILURE_RIVAL_TEMPORAL_SEQ",
                "GENERAL_SEQ_ACTIVE",
            )
            for p_idx, pol in enumerate(policies):
                tp = tstart()
                exp_eps = list(init_eps)
                vis_counts = {}
                for ep in init_eps:
                    for s in ep:
                        b0 = int(np.clip(np.floor((s["o"][0] + 1.0) * 2.5), 0, 4))
                        b1 = int(np.clip(np.floor((s["o"][1] + 1.0) * 2.5), 0, 4))
                        vis_counts[(b0, b1, int(s["prev_a"]), int(s["a"]))] = vis_counts.get((b0, b1, int(s["prev_a"]), int(s["a"])), 0) + 1
                        vis_counts[(b0, int(s["prev_a"]), int(s["a"]))] = vis_counts.get((b0, int(s["prev_a"]), int(s["a"])), 0) + 1

                rng_p = np.random.default_rng(np.random.SeedSequence([seed, 2000 + p_idx]))
                stopped_early = False
                eps_collected = 0
                core_a = core_b = gru_a = gru_b = None
                # Fit initial pair of learners once before exploration, refit every 3 new episodes
                for ep_i in range(n_exp):
                    if ep_i % 3 == 0:
                        if pol == "GENERAL_SEQ_ACTIVE":
                            gru_a, _ = train_small_gru(exp_eps, seed + 210 + ep_i, latent_dim=ldim, epochs=28)
                            gru_b, _ = train_small_gru(exp_eps, seed + 220 + ep_i, latent_dim=ldim, epochs=28)
                        elif pol in ("UNCERTAINTY_SEQ", "UNCERTAINTY_THRESHOLD_STOP_SEQ", "FAILURE_RIVAL_TEMPORAL_SEQ"):
                            core_a, _ = DiscoveryCore.fit(exp_eps, seed + 230 + ep_i, latent_dim=ldim, epochs=28)
                            core_b, _ = DiscoveryCore.fit(exp_eps, seed + 240 + ep_i, latent_dim=ldim, epochs=28)

                    # Early stop check for UNCERTAINTY_THRESHOLD_STOP_SEQ
                    if pol == "UNCERTAINTY_THRESHOLD_STOP_SEQ" and ep_i >= 2:
                        # Measure mean ensemble disagreement on last 2 collected episodes
                        pa_l, _ = core_a.predict_episodes(exp_eps[-2:], mode="ACTUAL_STATE")
                        pb_l, _ = core_b.predict_episodes(exp_eps[-2:], mode="ACTUAL_STATE")
                        mean_dis = float(np.mean(np.abs(pa_l - pb_l)))
                        if mean_dis < 0.085 and core_a.memory_gate == 0.0:
                            stopped_early = True
                            break
                        if mean_dis < 0.055:
                            stopped_early = True
                            break

                    eid = f"{pol}-e{ep_i}"
                    st0 = ev.call("ep_start", id=eid, stream=10 + p_idx, ep_idx=ep_i)
                    o_cur = st0["o"]
                    prev_a = st0["prev_a"]
                    z_a = np.zeros(ldim, dtype=np.float32)
                    z_b = np.zeros(ldim, dtype=np.float32)
                    h_ga = torch.zeros(1, 1, ldim, dtype=torch.float32)
                    h_gb = torch.zeros(1, 1, ldim, dtype=torch.float32)
                    ep_rows = []
                    for t in range(T):
                        if core_a is not None:
                            z_a = core_a.step_state(z_a, o_cur, prev_a)
                            z_b = core_b.step_state(z_b, o_cur, prev_a)
                        a_t, _ = _choose_action_seq(pol, o_cur, prev_a, z_a, z_b, core_a, core_b, gru_a, gru_b, h_ga, h_gb, vis_counts, rng_p, None)
                        if gru_a is not None:
                            with torch.no_grad():
                                ot = torch.as_tensor(o_cur, dtype=torch.float32)[None, None, :]
                                pat = torch.zeros(1, 1, 3, dtype=torch.float32); pat[0, 0, int(prev_a)] = 1.0
                                _, h_ga = gru_a.gru(torch.cat([ot, pat], dim=-1), h_ga)
                                _, h_gb = gru_b.gru(torch.cat([ot, pat], dim=-1), h_gb)
                        res = ev.call("ep_step", id=eid, a=a_t)
                        ep_rows.append({"t": t, "o": o_cur, "prev_a": prev_a, "a": a_t, "y": res["y"], "o_next": res["o_next"]})
                        b0 = int(np.clip(np.floor((o_cur[0] + 1.0) * 2.5), 0, 4))
                        b1 = int(np.clip(np.floor((o_cur[1] + 1.0) * 2.5), 0, 4))
                        vis_counts[(b0, b1, int(prev_a), a_t)] = vis_counts.get((b0, b1, int(prev_a), a_t), 0) + 1
                        vis_counts[(b0, int(prev_a), a_t)] = vis_counts.get((b0, int(prev_a), a_t), 0) + 1
                        o_cur = res["o_next"]
                        prev_a = a_t
                    ev.call("ep_end", id=eid)
                    exp_eps.append(ep_rows)
                    eps_collected += 1

                # Final fit on acquired episodes: evaluate BOTH own learner AND common SMALL_GRU receiver!
                if pol == "GENERAL_SEQ_ACTIVE":
                    pr_own, mt_own, final_gru = fit_small_gru(exp_eps, hold_eps, seed + 300, latent_dim=ldim, epochs=ep_n)
                    sc_own = ev.call("score_temporal", arm=f"P2/{pol}/OWN", predict=pr_own.tolist())
                    sc_common = sc_own
                    # Online goal planning regret (4 goals, horizon 4)
                    regrets = []
                    for g in range(p["phase2_goals"]):
                        st_g = ev.call("ep_start", id=f"PLAN-{pol}-{g}", stream=800, ep_idx=g)
                        ev.call("ep_end", id=f"PLAN-{pol}-{g}")
                        tgt = float([-0.60, -0.20, 0.20, 0.60][g % 4])
                        seq_a = _plan_goal_gru(final_gru, st_g["o"], tgt, p["phase2_goal_horizon"])
                        regrets.append(ev.call("plan_eval", goal_idx=g, actions=seq_a)["regret"])
                    mem_gate_final = 1.0
                else:
                    final_core, mt_own = DiscoveryCore.fit(exp_eps, seed + 300, latent_dim=ldim, epochs=ep_n)
                    pr_own, _ = final_core.predict_episodes(hold_eps, mode="ACTUAL_STATE")
                    sc_own = ev.call("score_temporal", arm=f"P2/{pol}/OWN", predict=pr_own.tolist())
                    pr_cmn, _, _ = fit_small_gru(exp_eps, hold_eps, seed + 300, latent_dim=ldim, epochs=ep_n)
                    sc_common = ev.call("score_temporal", arm=f"P2/{pol}/COMMON_GRU", predict=pr_cmn.tolist())
                    regrets = []
                    for g in range(p["phase2_goals"]):
                        st_g = ev.call("ep_start", id=f"PLAN-{pol}-{g}", stream=800, ep_idx=g)
                        ev.call("ep_end", id=f"PLAN-{pol}-{g}")
                        tgt = float([-0.60, -0.20, 0.20, 0.60][g % 4])
                        seq_a = _plan_goal_seq(final_core, st_g["o"], tgt, p["phase2_goal_horizon"])
                        regrets.append(ev.call("plan_eval", goal_idx=g, actions=seq_a)["regret"])
                    mem_gate_final = final_core.memory_gate

                p2[pol] = {
                    "own_mse": sc_own["mse"],
                    "own_late_mse": sc_own["late_mse"],
                    "common_gru_mse": sc_common["mse"],
                    "episodes_explored": eps_collected,
                    "stopped_early": stopped_early,
                    "total_utility_cost": float(sc_own["mse"] + p["phase2_action_cost_per_ep"] * eps_collected),
                    "plan_regret_mean": float(np.mean(regrets)),
                    "memory_gate_final": mem_gate_final,
                    **usage(tp),
                }
            summary["phase2"] = p2

        perf = ev.call("cost")
    except Exception:
        import traceback
        (folder / "FAILED.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        ev.close()

    files = {str(q.relative_to(folder).as_posix()): sha(q.read_bytes()) for q in folder.rglob("*") if q.is_file()}
    summary |= {"family": family, "seed": seed, "phase": phase, "fingerprint": fp, "attempt": folder.name, "files": files, "evaluator": perf}
    atomic(receipt, summary)
    return receipt.name


def run_cross_world_t7(root: Path, subcondition: str, seed: int, p: dict, fp: str):
    """Phase 3: World A -> World B latent state reuse across 4 transfer subconditions (Section 10)."""
    receipt = root / f"T7_{subcondition}_{seed}.json"
    if receipt.is_file():
        if load(receipt)["fingerprint"] == fp:
            return receipt.name
        raise ValueError("Fingerprint mismatch")

    folder = root / (receipt.stem + "_" + uuid4().hex[:10])
    folder.mkdir()
    models = folder / "checkpoints"
    models.mkdir()
    ev = RPC(folder / "EXCHANGE.jsonl")
    summary = {}
    try:
        ev.call("open_temporal", family="T7_CROSS_WORLD_REUSE", seed=seed, subcondition=subcondition)
        T = p["episode_length"]
        ldim = p["latent_dim"]
        ep_n = p["train_epochs"]
        eps_a = ev.call("passive_episodes", role="A", n_episodes=p["phase3_world_a_episodes"], length=T, offset=0)["episodes"]
        eps_b = ev.call("passive_episodes", role="B", n_episodes=p["phase3_world_b_episodes"], length=T, offset=100)["episodes"]
        hold_b = ev.call("holdout_episodes", role="B", n_episodes=p["holdout_episodes"], length=T)["episodes"]

        # Train World A state representations (DiscoveryCore & SMALL_GRU)
        core_a, _ = DiscoveryCore.fit(eps_a, seed + 1, latent_dim=ldim, epochs=ep_n)
        w_a = core_a.seal()["model"]["weights"]
        gru_a, _ = train_small_gru(eps_a, seed + 2, latent_dim=ldim, epochs=ep_n)
        gru_a_state = deepcopy(gru_a.state_dict())

        # Create scrambled / unrelated encoder weights for PRIOR_CONTENT_SWAP
        rng_sw = np.random.default_rng(np.random.SeedSequence([seed, 709]))
        w_swap = deepcopy(w_a)
        for k in ("gate.weight", "cand.weight"):
            arr = np.asarray(w_swap[k], dtype=float)
            w_swap[k] = rng_sw.permutation(arr.ravel()).reshape(arr.shape).tolist()

        # Evaluate learning curve at n_b = 2, 4, 8 World-B episodes AND final 7-arm comparison at n_b = 8!
        curve = {}
        for nb in (2, 4, 8):
            sub_b = eps_b[:nb]
            # 1. PRIOR_STATE_REUSE (initialize encoder from World A, fine-tune + scope CV check vs scratch!)
            c_re, mt_re = DiscoveryCore.fit(sub_b, seed + 10 + nb, latent_dim=ldim, epochs=ep_n, init_encoder_weights=w_a, freeze_encoder=False)
            pr_re, _ = c_re.predict_episodes(hold_b, mode="ACTUAL_STATE")
            sc_re = ev.call("score_temporal", arm=f"P3/REUSE_{nb}", predict=pr_re.tolist())

            # 2. SCRATCH_TRAINING
            c_sc, mt_sc = DiscoveryCore.fit(sub_b, seed + 10 + nb, latent_dim=ldim, epochs=ep_n)
            pr_sc, _ = c_sc.predict_episodes(hold_b, mode="ACTUAL_STATE")
            sc_sc = ev.call("score_temporal", arm=f"P3/SCRATCH_{nb}", predict=pr_sc.tolist())

            # 3. GENERAL_GRU_TRANSFER
            pr_gt, mt_gt, _ = fit_small_gru(sub_b, hold_b, seed + 20 + nb, latent_dim=ldim, epochs=ep_n, init_state=deepcopy(gru_a_state))
            sc_gt = ev.call("score_temporal", arm=f"P3/GRU_TRANSFER_{nb}", predict=pr_gt.tolist())

            curve[str(nb)] = {
                "PRIOR_STATE_REUSE": sc_re["mse"],
                "SCRATCH_TRAINING": sc_sc["mse"],
                "GENERAL_GRU_TRANSFER": sc_gt["mse"],
            }
            if nb == 8:
                sha_re = checkpoint(models, c_re.seal())
                # 4. PRIOR_STATE_BLOCK (World A encoder frozen, memory path blocked to empirical mean)
                pr_blk, _ = c_re.predict_episodes(hold_b, mode="MEMORY_PATH_BLOCK")
                sc_blk = ev.call("score_temporal", arm="P3/PRIOR_STATE_BLOCK", predict=pr_blk.tolist())

                # 5. PRIOR_CONTENT_SWAP (scrambled World A encoder)
                c_sw, mt_sw = DiscoveryCore.fit(sub_b, seed + 18, latent_dim=ldim, epochs=ep_n, init_encoder_weights=w_swap, freeze_encoder=True)
                pr_sw, _ = c_sw.predict_episodes(hold_b, mode="ACTUAL_STATE")
                sc_sw = ev.call("score_temporal", arm="P3/PRIOR_CONTENT_SWAP", predict=pr_sw.tolist())

                # 6. FULL_EXPERIENCE_REPLAY (train jointly on World A subsample + World B)
                c_rp, mt_rp = DiscoveryCore.fit(eps_a[::3] + sub_b * 2, seed + 19, latent_dim=ldim, epochs=ep_n)
                pr_rp, _ = c_rp.predict_episodes(hold_b, mode="ACTUAL_STATE")
                sc_rp = ev.call("score_temporal", arm="P3/FULL_EXPERIENCE_REPLAY", predict=pr_rp.tolist())

                # 7. EXACT_RESTORE
                c_rs = DiscoveryCore.restore(load(models / (sha_re + ".json")))
                assert c_rs.seal()["sha256"] == sha_re
                pr_rs, _ = c_rs.predict_episodes(hold_b, mode="ACTUAL_STATE")
                sc_rs = ev.call("score_temporal", arm="P3/EXACT_RESTORE", predict=pr_rs.tolist())

                # 8. FROZEN_ENCODER_READOUT_ONLY (tests pure representation reuse without encoder fine-tuning!)
                c_fr, mt_fr = DiscoveryCore.fit(sub_b, seed + 28, latent_dim=ldim, epochs=ep_n, init_encoder_weights=w_a, freeze_encoder=True)
                pr_fr, _ = c_fr.predict_episodes(hold_b, mode="ACTUAL_STATE")
                sc_fr = ev.call("score_temporal", arm="P3/FROZEN_PRIOR_ENCODER", predict=pr_fr.tolist())

                summary["phase3"] = {
                    "PRIOR_STATE_REUSE": sc_re | mt_re | {"sha256": sha_re},
                    "FROZEN_PRIOR_ENCODER": sc_fr | mt_fr,
                    "PRIOR_STATE_BLOCK": sc_blk,
                    "PRIOR_CONTENT_SWAP": sc_sw | mt_sw,
                    "GENERAL_GRU_TRANSFER": sc_gt | mt_gt,
                    "FULL_EXPERIENCE_REPLAY": sc_rp | mt_rp,
                    "SCRATCH_TRAINING": sc_sc | mt_sc,
                    "EXACT_RESTORE": sc_rs | {"sha_exact_match": True},
                }
        summary["learning_curve"] = curve
        perf = ev.call("cost")
    except Exception:
        import traceback
        (folder / "FAILED.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        ev.close()

    files = {str(q.relative_to(folder).as_posix()): sha(q.read_bytes()) for q in folder.rglob("*") if q.is_file()}
    summary |= {"family": "T7_CROSS_WORLD_REUSE", "subcondition": subcondition, "seed": seed, "phase": "phase3", "fingerprint": fp, "attempt": folder.name, "files": files, "evaluator": perf}
    atomic(receipt, summary)
    return receipt.name


def run_aux_scope_world(root: Path, seed: int, fp: str):
    """Auxiliary study (Section 11): Active boundary probing vs H014 online scope + crossover."""
    receipt = root / f"AUX_SCOPE_{seed}.json"
    if receipt.is_file():
        if load(receipt)["fingerprint"] == fp:
            return receipt.name
        raise ValueError("Fingerprint mismatch")

    folder = root / (receipt.stem + "_" + uuid4().hex[:10])
    folder.mkdir()
    ev = RPC(folder / "EXCHANGE.jsonl")
    try:
        ev.call("open_aux", seed=seed)
        init = ev.call("aux_init", n_a=64, n_c=64, n_hold=120)
        st_a, st_c, menu, hold = init["stage_a"], init["stage_c"], init["menu"], init["hold"]
        w_a = aux_fit_stage(st_a)
        w_c = aux_fit_stage(st_c)

        # Compute distance to empirical Stage-A boundary (where fixed_w ~ 0.5)
        xa_raw = np.asarray([[*r["x"], *(np.eye(3)[int(r["a"])] * 0.8)] for r in st_a])
        xm_raw = np.asarray([[*r["x"], *(np.eye(3)[int(r["a"])] * 0.8)] for r in menu])
        d2_aa = ((xa_raw[:, None, :] - xa_raw[None, :, :]) ** 2).sum(axis=2)
        np.fill_diagonal(d2_aa, np.inf)
        r90 = float(np.quantile(np.sqrt(np.partition(d2_aa, 4, axis=1)[:, 4]), 0.90))
        dist_m = _knn_dist(xm_raw, xa_raw, k=5)
        fw_m = 1.0 / (1.0 + np.exp(4.5 * (dist_m / r90 - 1.15)))
        # Boundary uncertainty = fw * (1 - fw) * |pred_a - pred_c|
        Xm = _aux_feats(menu)
        bnd_score = fw_m * (1.0 - fw_m) * np.abs(Xm @ w_a - Xm @ w_c)
        active_ids = np.argsort(-bnd_score)[:6].tolist()

        rng = np.random.default_rng(np.random.SeedSequence([seed, 910]))
        unif6_ids = rng.choice(len(menu), size=6, replace=False).tolist()
        unif12_ids = rng.choice(len(menu), size=12, replace=False).tolist()

        cache = {}
        def get_rows(id_list):
            out = []
            for qid in id_list:
                if qid not in cache:
                    cache[qid] = ev.call("aux_query", id=qid)["row"]
                out.append(cache[qid])
            return out

        d_active = get_rows(active_ids)
        d_unif6 = get_rows(unif6_ids)
        d_unif12 = get_rows(unif12_ids)

        res = {}
        # 5 main comparisons + crossover (same active evidence fed to H014 & OOD retrain) + extra-obs count control (12)
        for nm, mode, d_obs in (
            ("FIXED_EMPIRICAL_SCOPE", "FIXED_EMPIRICAL_SCOPE", []),
            ("H014_ONLINE_ON_UNIF6", "H014_ONLINE_SCOPE", d_unif6),
            ("H014_ONLINE_ON_ACTIVE6", "H014_ONLINE_SCOPE", d_active),
            ("UNIFORM_BOUNDARY_EXPLORE_6", "UNIFORM_BOUNDARY_EXPLORE", d_unif6),
            ("UNIFORM_BOUNDARY_EXPLORE_12", "UNIFORM_BOUNDARY_EXPLORE", d_unif12),
            ("ACTIVE_BOUNDARY_PROBE_6", "ACTIVE_BOUNDARY_PROBE", d_active),
            ("GENERIC_OOD_RETRAIN_UNIF6", "GENERIC_OOD_RETRAIN", d_unif6),
            ("GENERIC_OOD_RETRAIN_ACTIVE6", "GENERIC_OOD_RETRAIN", d_active),
        ):
            pr = aux_scope_predict(st_a, w_a, w_c, d_obs, hold, mode)
            res[nm] = ev.call("aux_score", arm=f"AUX/{nm}", predict=pr.tolist()) | {"n_d_obs": len(d_obs)}

        perf = ev.call("cost")
    except Exception:
        import traceback
        (folder / "FAILED.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        ev.close()

    files = {str(q.relative_to(folder).as_posix()): sha(q.read_bytes()) for q in folder.rglob("*") if q.is_file()}
    summary = {"family": "AUX_SCOPE_SHIFT", "seed": seed, "phase": "aux_scope", "fingerprint": fp, "attempt": folder.name, "aux_results": res, "files": files, "evaluator": perf}
    atomic(receipt, summary)
    return receipt.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("diagnostic", "phase1", "phase2", "phase3", "aux_scope"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--audit", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    p = load(PKG / "H015_PROTOCOL.json")
    audited = load(args.audit)
    assert audited["passed"] and audited["roots"] == all_protocol_roots(p), "Seed audit mismatch!"

    code = {f.name: sha(f.read_bytes()) for f in sorted(PKG.glob("*.py"))}
    fp = digest({"sources": code, "protocol": p, "python": sys.version})
    out = args.out / args.phase
    out.mkdir(parents=True, exist_ok=True)

    lock = out / "ACTIVE.lock"
    with lock.open("x") as f:
        f.write(str(os.getpid()))
    try:
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            if args.phase == "diagnostic":
                futs = [pool.submit(run_temporal_world, out, fam, sd, p, fp, "diagnostic") for fam, sds in p["tuning"].items() for sd in sds]
            elif args.phase in ("phase1", "phase2"):
                futs = [pool.submit(run_temporal_world, out, fam, sd, p, fp, args.phase) for fam, sds in p["temporal_families"].items() for sd in sds]
            elif args.phase == "phase3":
                futs = [pool.submit(run_cross_world_t7, out, sub, sd, p, fp) for sub, sds in p["cross_world_t7"].items() for sd in sds]
            elif args.phase == "aux_scope":
                futs = [pool.submit(run_aux_scope_world, out, sd, fp) for sds in p["aux_boundary_scope"].values() for sd in sds]
            results = [f.result() for f in futs]
        atomic(out / "COMPLETE.json", {"worlds": results, "fingerprint": fp, "hashes": code, "wall_s": time.perf_counter() - t0})
        print(args.phase, len(results), round(time.perf_counter() - t0, 2), fp[:16], flush=True)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
