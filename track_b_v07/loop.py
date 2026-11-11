"""v0.7 loop adapted from preserved v0.6/dd717f7; original package is untouched.

Integrates the 8-stage closed loop:
Observe -> Predict -> Plan -> Act -> Collect Experience -> Validate Relations -> Update Graph Usage -> Plan Again
"""
from copy import deepcopy
from dataclasses import asdict
import hashlib
from itertools import product
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

from track_b_origin.environment import ACTIONS, OBS
from track_b_origin.exploration import Policy
from track_b_origin.persistence import load_checkpoint, save_checkpoint, write_json
from track_b_origin.representation import advance, initial
from track_b_v02.experiment import peak_rss
from track_b_v05.core import effect, rows_for, validate_fit
from track_b_v05.environment import Episode, collect, execute, simulator
from track_b_v05.planning import Prediction

from .controller import AdaptiveGraphController, model_sha256
from track_b_v06.monitor import OnlineRelationMonitor
from .controller import ActiveRelationProbe


CONDITIONS = ("A", "B", "C", "D", "E", "E_no_probe", "E_random", "E_no_uncertainty", "E_no_online")
CONDITION_NAMES = {
    "A": "node_only",
    "B": "v05_fixed_graph",
    "C": "v06_static_validation",
    "D": "v06_online_adaptive",
    "E": "v07_active_relation_probe",
    "E_no_probe": "v07_without_probing",
    "E_random": "v07_uniform_probe_control",
    "E_no_uncertainty": "v07_without_uncertainty_weight",
    "E_no_online": "v07_static_monitor_with_probing",
}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def episodes_digest(episodes) -> str:
    h = hashlib.sha256()
    for ep in episodes:
        h.update(str(ep.identity).encode())
        h.update(np.asarray(ep.history, dtype=np.float32).tobytes())
        h.update(np.asarray(ep.actions, dtype=np.int64).tobytes())
        h.update(np.asarray(ep.outcomes, dtype=np.float32).tobytes())
    return h.hexdigest()


def save_v06_checkpoint(path: Path, payload: dict, device: str = "cpu") -> str:
    """Save atomic v0.6 checkpoint with model hash, monitor state, RNG state, and integrity digest."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(path, payload, device)
    digest = file_sha256(path)
    meta_path = path.with_suffix(".integrity.json")
    write_json(
        meta_path,
        {
            "checkpoint_file": path.name,
            "checkpoint_sha256": digest,
            "checkpoint_bytes": path.stat().st_size,
            "model_sha256": payload.get("model_sha256"),
            "source_checkpoint_sha256": payload.get("source_checkpoint_sha256"),
            "condition": payload.get("condition"),
            "completed_episodes": payload.get("completed_episodes"),
            "total_episodes": payload.get("total_episodes"),
            "experience_sha256": payload.get("experience_sha256"),
        },
    )
    return digest


def load_v06_checkpoint(path: Path, device: str = "cpu") -> dict:
    """Load and verify v0.6 checkpoint integrity."""
    path = Path(path)
    meta_path = path.with_suffix(".integrity.json")
    if meta_path.exists():
        import json

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        actual_sha = file_sha256(path)
        if actual_sha != meta.get("checkpoint_sha256"):
            raise RuntimeError(
                f"Checkpoint SHA-256 mismatch for {path}: {actual_sha} != {meta.get('checkpoint_sha256')}"
            )
    state = load_checkpoint(path, device)
    if "episodes" in state and "experience_sha256" in state:
        actual_ep_sha = episodes_digest(state["episodes"])
        if actual_ep_sha != state["experience_sha256"]:
            raise RuntimeError("Collected experience digest mismatch on checkpoint restore!")
    return state


def audit_regime_invalid_edges(base_predictor: Prediction, edges, regime_kind: str, audit_seed: int) -> set[tuple[int, int]]:
    """Evaluator-only post-hoc audit identifying which edge tokens are harmful in `regime_kind`.

    NOTE: This function is ONLY called by the post-hoc metric aggregator to compute Metric 5
    (invalid relation usage frequency). Its output is NEVER passed to the agent, monitor, or controller.
    """
    audit_eps = tuple(collect(regime_kind, audit_seed, f"audit/{regime_kind}/{audit_seed}", 48))
    samples = base_predictor.samples(audit_eps)
    invalid_tokens = set()
    for edge in edges:
        pair = (int(edge.source[0]), int(edge.target[0]))
        mask = rows_for(samples.source, samples.target, pair)
        if int(mask.sum()) >= 6:
            stats = validate_fit(effect(samples.x[mask], edge), samples.residual[mask], samples.ids[mask])
            if stats["gain"] is not None and stats["gain"] <= 0.0:
                invalid_tokens.add(edge.token)
    return invalid_tokens


class ContinuousPlanningLoop:
    """Executes the continuous Observe-Predict-Plan-Act-Collect-Validate-Update-Plan loop."""

    def __init__(
        self,
        condition: str,
        model,
        cells,
        approved_edges,
        source_checkpoint_path: str | Path,
        source_checkpoint_sha256: str,
        seed: int,
        validate_every_episodes: int = 6,
        static_warmup_episodes: int = 48,
        episode_length: int = 12,
        horizons: tuple[int, ...] = (2, 3, 4),
        probe_budget: int = 4,
    ):
        if condition not in CONDITIONS:
            raise ValueError(f"Unknown condition {condition}; expected one of {CONDITIONS}")
        self.online_enabled = condition in ("D", "E", "E_no_probe", "E_random", "E_no_uncertainty")
        self.static_enabled = condition in ("C", "E_no_online")
        self.probe_mode = {"E": "active", "E_random": "random", "E_no_uncertainty": "no_uncertainty", "E_no_online": "active"}.get(condition, "off")
        self.prober = ActiveRelationProbe(seed + 733, self.probe_mode, probe_budget)
        self.schedule_config = None
        self.condition = condition
        self.condition_name = CONDITION_NAMES[condition]
        self.model = model
        self.cells = tuple(cells)
        self.approved_edges = tuple(deepcopy(e) for e in approved_edges)
        self.source_checkpoint_path = str(source_checkpoint_path)
        self.source_checkpoint_sha256 = str(source_checkpoint_sha256)
        self.initial_model_sha256 = model_sha256(model)
        self.seed = int(seed)
        self.validate_every_episodes = int(validate_every_episodes)
        self.static_warmup_episodes = int(static_warmup_episodes)
        self.episode_length = int(episode_length)
        self.horizons = tuple(int(h) for h in horizons)

        self.base_predictor = Prediction(self.model, self.cells)

        if condition == "A":
            self.monitor = None
            self.controller = AdaptiveGraphController(self.model, self.cells, monitor=None, fixed_edges=())
        elif condition == "B":
            self.monitor = OnlineRelationMonitor(
                self.cells, self.approved_edges, initial_status="ACTIVE", allow_online_revision=False
            )
            self.controller = AdaptiveGraphController(self.model, self.cells, monitor=self.monitor)
        elif self.static_enabled:
            self.monitor = OnlineRelationMonitor(
                self.cells,
                self.approved_edges,
                initial_status="ACTIVE",
                min_eval_rows=6,
                min_eval_episodes=4,
                min_confirm_rows=6,
                min_confirm_episodes=4,
                allow_online_revision=False,
            )
            self.controller = AdaptiveGraphController(self.model, self.cells, monitor=self.monitor)
        elif self.online_enabled:
            self.monitor = OnlineRelationMonitor(
                self.cells,
                self.approved_edges,
                initial_status="ACTIVE",
                window_episodes=32,
                min_eval_rows=6,
                min_eval_episodes=4,
                min_confirm_rows=5,
                min_confirm_episodes=4,
                suspend_gain_threshold=0.0002,
                confirm_min_gain=0.0005,
                confirm_rel_gain=0.04,
                confirm_z=1.10,
                revalidation_trigger_episodes=12,
                allow_online_revision=True,
            )
            self.controller = AdaptiveGraphController(
                self.model, self.cells, monitor=self.monitor, coherent_target_masking=True
            )

        self.rng = np.random.default_rng(self.seed + 701)
        self.policy = Policy("progress", self.seed + 719)
        self.episodes: list[Episode] = []
        self.episode_logs: list[dict] = []
        self.completed_episodes = 0
        self.static_validated = False
        self.elapsed_seconds = 0.0

    def _collect_warmup_episodes(self, kind: str, seed_offset: int, prefix: str, count: int) -> tuple[Episode, ...]:
        """Collect initial warmup episodes using disagreement + uniform exploration."""
        env = simulator(kind, self.seed + seed_offset)
        rng = np.random.default_rng(self.seed + seed_offset + 19)
        plain = self.base_predictor
        full = self.controller.fixed_graph_predictor
        result = []
        for idx in range(count):
            start_h = h = initial(env.reset())
            prev = -1
            acts, outs = [], []
            for step_t in range(self.episode_length):
                x_rep = np.repeat(h[None], ACTIONS, axis=0)
                a_all = np.arange(ACTIONS)
                s_rep = np.full(ACTIONS, prev)
                base_m, targets_all, _ = plain.predict(x_rep, a_all, s_rep)
                full_m, _, _ = full.predict(x_rep, a_all, s_rep)
                dis = np.square(full_m - base_m).mean(axis=1)
                if step_t % 3 == 1 and float(dis.max()) > 1e-6:
                    action = int(np.argmax(dis))
                else:
                    action = int(rng.integers(ACTIONS))
                obs = env.step(action)
                acts.append(action)
                outs.append(obs)
                h = advance(h, action, obs)
                prev = int(targets_all[action])
            result.append(Episode(f"{prefix}/{idx}", start_h, np.array(acts, dtype=np.int64), np.stack(outs)))
        return tuple(result)

    def run_schedule(
        self,
        schedule: list[tuple[str, int]],
        checkpoint_path: Path | None = None,
        stop_after_episodes: int | None = None,
        resume: bool = False,
    ) -> dict:
        """Run a stationary or multi-phase regime schedule.

        `schedule` is a list of `(environment_kind, num_episodes)` pairs.
        Note: `environment_kind` is used ONLY to instantiate the external `RelationWorld`
        simulator for each phase; it is NEVER passed to `self.monitor` or `self.controller`.
        """
        began = perf_counter()
        total_episodes = sum(n for _, n in schedule)
        if total_episodes <= 0 or any(n <= 0 for _, n in schedule):
            raise ValueError("Schedule must contain positive episode counts")
        self.schedule_config = [(str(k), int(n)) for k, n in schedule]

        # Expand schedule into per-episode simulator regime and phase index
        phase_by_ep = []
        for phase_idx, (kind, count) in enumerate(schedule):
            for _ in range(count):
                phase_by_ep.append((phase_idx, kind))

        if resume and checkpoint_path is not None and Path(checkpoint_path).exists():
            state = load_v06_checkpoint(checkpoint_path, str(self.model.device))
            if state.get("v07_config") != self._config():
                raise ValueError("Checkpoint protocol/configuration mismatch")
            self.prober.load_state_dict(state["prober"])
            if state["condition"] != self.condition or state["seed"] != self.seed:
                raise ValueError("Checkpoint condition/seed mismatch on resume")
            if state["model_sha256"] != self.initial_model_sha256:
                raise ValueError("Model SHA-256 mismatch on resume")
            if self.monitor is not None and state["monitor"] is not None:
                self.monitor.load_state_dict(state["monitor"])
            self.controller.load_state_dict(state["controller"])
            self.rng.bit_generator.state = state["np_rng_state"]
            if "policy" in state:
                self.policy = deepcopy(state["policy"])
            torch.set_rng_state(state["torch_rng_state"])
            self.episodes = list(state["episodes"])
            self.episode_logs = list(state["episode_logs"])
            self.completed_episodes = int(state["completed_episodes"])
            self.static_validated = bool(state["static_validated"])
            self.elapsed_seconds = float(state.get("elapsed_seconds", 0.0))

        # Static validation warmup for Condition C (and initial buffer seeding for Condition D)
        if self.completed_episodes == 0:
            first_kind = schedule[0][0]
            half_w = max(8, self.static_warmup_episodes // 2)
            sel_eps = self._collect_warmup_episodes(first_kind, 1000, f"warmup/{self.seed}/sel", half_w)
            conf_eps = self._collect_warmup_episodes(first_kind, 2000, f"warmup/{self.seed}/conf", half_w)
            if self.static_enabled and not self.static_validated:
                self.monitor.validate_static(self.base_predictor, sel_eps, conf_eps)
                self.controller.sync_with_monitor(step=0)
                self.static_validated = True
            elif self.online_enabled:
                for ep in sel_eps + conf_eps:
                    self.monitor.observe_episode(ep)
                self.monitor.validate_online(self.base_predictor)
                self.controller.sync_with_monitor(step=0)

        for ep_idx in range(self.completed_episodes, total_episodes):
            if stop_after_episodes is not None and ep_idx >= stop_after_episodes:
                self.elapsed_seconds += perf_counter() - began
                if checkpoint_path is not None:
                    self._save_state(checkpoint_path, total_episodes)
                return {"stopped_early": True, "completed_episodes": self.completed_episodes}

            phase_idx, kind = phase_by_ep[ep_idx]
            horizon = self.horizons[ep_idx % len(self.horizons)]
            candidates = list(product(range(ACTIONS), repeat=horizon))

            # Deterministic per-episode environment instance so all conditions A/B/C/D face identical
            # initial states, goals, and noise streams at every episode index `ep_idx`.
            ep_env = simulator(kind, self.seed + 10000 + ep_idx * 17)
            # 1. OBSERVE initial state
            start_obs = ep_env.reset()
            start_history = initial(start_obs)
            axis = 2
            goal = 0.65 if (ep_idx % 2 == 0) else -0.25
            tolerance = 0.24

            # Evaluator-only oracle reachability check on a deep-copied branch
            oracle_vals = np.array([execute(ep_env, start_history, seq)[-1, axis] for seq in candidates])
            oracle_best_err = float(np.min(np.abs(oracle_vals - goal)))
            reachable = bool(oracle_best_err <= tolerance)

            # 2. PREDICT & 3. PLAN using current active graph in controller
            plan_out = self.controller.plan(start_history, candidates, axis, goal)
            chosen_seq = plan_out["actions"]

            # 4. ACT in environment for the planned horizon H, then complete the 12-step episode
            history = start_history.copy()
            prev_cell = -1
            actions_taken = []
            outcomes_observed = []
            step_pred_errors = []
            step_used_edges = []
            active_tokens_at_step = [
                list(e.token)
                for e in self.controller.predictor.edges
                if e.token not in self.controller.predictor.masked
            ]

            if self.monitor is not None:
                self.prober.begin_episode(ep_idx, self.monitor)
            for step_t in range(self.episode_length):
                probe_event = None
                if step_t < horizon:
                    action = int(chosen_seq[step_t])
                    pred_obs, target_cells, used_edges = self.controller.predict(
                        history[None], np.array([action]), np.array([prev_cell])
                    )
                    pred_step = pred_obs[0]
                    next_cell = int(target_cells[0])
                    used_edge = int(used_edges[0])
                else:
                    # Exploratory continuation steps to complete the 12-step episode trajectory
                    x_rep = np.repeat(history[None], ACTIONS, axis=0)
                    a_all = np.arange(ACTIONS)
                    s_rep = np.full(ACTIONS, prev_cell)
                    means_all, targets_all, used_all = self.controller.predict(x_rep, a_all, s_rep)
                    base_all, _, _ = self.base_predictor.predict(x_rep, a_all, s_rep)
                    orig_all, _, _ = self.controller.fixed_graph_predictor.predict(x_rep, a_all, s_rep)
                    dis = np.maximum(
                        np.square(means_all - base_all).mean(axis=1),
                        np.square(orig_all - base_all).mean(axis=1),
                    )
                    if (step_t % 3 == 1) and float(dis.max()) > 1e-6:
                        action = int(np.argmax(dis))
                    elif (step_t + ep_idx) % 2 == 0:
                        action = int(self.rng.integers(ACTIONS))
                    else:
                        action = int(self.policy.select(history, means_all)[0])
                    action, probe_event = self.prober.select(
                        history, step_t, self.episode_length - step_t, action, self.controller)
                    pred_step = means_all[action]
                    next_cell = int(targets_all[action])
                    used_edge = int(used_all[action])

                if self.monitor is not None:
                    self.prober.observe(probe_event, prev_cell, next_cell, self.monitor)
                actual_obs = ep_env.step(action)
                step_mse = float(np.mean(np.square(actual_obs - pred_step)))
                if step_t >= horizon:
                    self.policy.observe(history, action, step_mse)

                actions_taken.append(action)
                outcomes_observed.append(actual_obs)
                step_pred_errors.append(step_mse)
                step_used_edges.append(used_edge)

                history = advance(history, action, actual_obs)
                prev_cell = next_cell

            # Record goal achievement at the planned horizon H
            horizon_outcome = outcomes_observed[horizon - 1]
            final_goal_error = float(abs(horizon_outcome[axis] - goal))
            goal_success = bool(final_goal_error <= tolerance)

            # 5. COLLECT EXPERIENCE
            episode_obj = Episode(
                f"online/{self.condition}/{self.seed}/ep{ep_idx:04d}",
                start_history,
                np.array(actions_taken, dtype=np.int64),
                np.stack(outcomes_observed),
            )
            self.episodes.append(episode_obj)
            if self.monitor is not None:
                self.monitor.observe_episode(episode_obj)

            # 6. VALIDATE RELATIONS & 7. UPDATE GRAPH USAGE (Condition D only)
            revalidated_this_ep = False
            if self.online_enabled and ((ep_idx + 1) % self.validate_every_episodes == 0):
                self.monitor.validate_online(self.base_predictor)
                self.controller.sync_with_monitor(step=self.monitor.total_steps_observed)
                revalidated_this_ep = True

            # Verify original model and edge weights immutability at every episode
            if model_sha256(self.model) != self.initial_model_sha256:
                raise RuntimeError("Original v0.5 WorldModel weights modified during loop!")
            if self.monitor is not None:
                self.monitor.verify_all_integrity()

            ep_log = {
                "episode_index": int(ep_idx),
                "phase_index": int(phase_idx),
                "regime_evaluator_only": kind,
                "horizon": int(horizon),
                "goal": float(goal),
                "tolerance": float(tolerance),
                "reachable": reachable,
                "oracle_best_error": oracle_best_err,
                "planned_actions": list(chosen_seq),
                "node_actions": list(plan_out["node_actions"]),
                "fixed_graph_actions": list(plan_out["fixed_graph_actions"]),
                "changed_vs_node": bool(plan_out["changed_vs_node"]),
                "changed_vs_fixed": bool(plan_out["changed_vs_fixed"]),
                "first_action_changed_vs_node": bool(plan_out["first_action_changed_vs_node"]),
                "first_action_changed_vs_fixed": bool(plan_out["first_action_changed_vs_fixed"]),
                "planned_edges_used": [int(x) for x in plan_out["edges"]],
                "step_edges_used": [int(x) for x in step_used_edges],
                "active_tokens": active_tokens_at_step,
                "goal_success": goal_success,
                "final_goal_error": final_goal_error,
                "episode_one_step_mse": float(np.mean(step_pred_errors)),
                "horizon_one_step_mse": float(np.mean(step_pred_errors[:horizon])),
                "revalidated": revalidated_this_ep,
                "relation_states": (
                    {str(k): r.status for k, r in sorted(self.monitor.records.items())}
                    if self.monitor is not None
                    else {}
                ),
            }
            self.episode_logs.append(ep_log)
            self.completed_episodes = ep_idx + 1

        self.elapsed_seconds += perf_counter() - began
        if checkpoint_path is not None:
            self._save_state(checkpoint_path, total_episodes)

        return self.summarize_run(schedule)

    def _save_state(self, checkpoint_path: Path, total_episodes: int) -> str:
        payload = {
            "v07_config": self._config(),
            "prober": self.prober.state_dict(),
            "condition": self.condition,
            "condition_name": self.condition_name,
            "seed": self.seed,
            "source_checkpoint_path": self.source_checkpoint_path,
            "source_checkpoint_sha256": self.source_checkpoint_sha256,
            "model_sha256": model_sha256(self.model),
            "monitor": self.monitor.state_dict() if self.monitor is not None else None,
            "controller": self.controller.state_dict(),
            "np_rng_state": deepcopy(self.rng.bit_generator.state),
            "policy": deepcopy(self.policy),
            "torch_rng_state": torch.get_rng_state(),
            "episodes": deepcopy(self.episodes),
            "experience_sha256": episodes_digest(self.episodes),
            "episode_logs": deepcopy(self.episode_logs),
            "completed_episodes": int(self.completed_episodes),
            "total_episodes": int(total_episodes),
            "static_validated": bool(self.static_validated),
            "elapsed_seconds": float(self.elapsed_seconds),
        }
        return save_v06_checkpoint(checkpoint_path, payload, str(self.model.device))

    def _config(self):
        return dict(version="v0.7-reconstruction", condition=self.condition, seed=self.seed,
                    source_checkpoint_sha256=self.source_checkpoint_sha256,
                    validate_every_episodes=self.validate_every_episodes,
                    static_warmup_episodes=self.static_warmup_episodes,
                    episode_length=self.episode_length, horizons=list(self.horizons),
                    probe_mode=self.probe_mode, probe_budget=self.prober.budget,
                    schedule=self.schedule_config)

    def summarize_run(self, schedule: list[tuple[str, int]]) -> dict:
        """Compute all 8 mandatory evaluation metrics across the run and per phase."""
        # Evaluator-only audit of which edge tokens are invalid in each regime
        all_distinct_edges = {}
        for e in self.approved_edges:
            all_distinct_edges[e.token] = e
        if self.monitor is not None:
            for tok, e in self.monitor.edge_vault.items():
                all_distinct_edges[tok] = e

        regimes = sorted({kind for kind, _ in schedule})
        invalid_by_regime = {
            kind: audit_regime_invalid_edges(self.base_predictor, list(all_distinct_edges.values()), kind, self.seed + 50000)
            for kind in regimes
        }

        total_eps = len(self.episode_logs)
        total_steps = total_eps * self.episode_length
        invalid_plan_uses = 0
        invalid_step_uses = 0
        total_plan_edge_slots = 0

        for log in self.episode_logs:
            kind = log["regime_evaluator_only"]
            inv_tokens = invalid_by_regime[kind]
            active_map = {tok[0]: tuple(tok) for tok in log["active_tokens"]}
            for eid in log["planned_edges_used"]:
                total_plan_edge_slots += 1
                if eid > 0 and active_map.get(eid) in inv_tokens:
                    invalid_plan_uses += 1
            for eid in log["step_edges_used"]:
                if eid > 0 and active_map.get(eid) in inv_tokens:
                    invalid_step_uses += 1

        # Metric 4: Experience count required to adapt after environment change
        adaptation_events = []
        cursor = 0
        for phase_idx, (kind, count) in enumerate(schedule):
            phase_logs = self.episode_logs[cursor : cursor + count]
            if phase_idx > 0 and phase_logs:
                inv_tokens = invalid_by_regime[kind]
                adapted_ep_offset = None
                for offset, plog in enumerate(phase_logs):
                    active_toks = {tuple(t) for t in plog["active_tokens"]}
                    # Adapted when no invalid edge token for the new regime remains active
                    if not (active_toks & inv_tokens):
                        adapted_ep_offset = offset
                        break
                adaptation_events.append(
                    {
                        "phase_index": phase_idx,
                        "regime": kind,
                        "phase_start_episode": cursor,
                        "adapted": adapted_ep_offset is not None,
                        "adaptation_episodes": adapted_ep_offset if adapted_ep_offset is not None else count,
                        "adaptation_experience_steps": (
                            adapted_ep_offset * self.episode_length
                            if adapted_ep_offset is not None
                            else count * self.episode_length
                        ),
                    }
                )
            cursor += count

        # Per-phase breakdown
        phase_summaries = []
        cursor = 0
        for phase_idx, (kind, count) in enumerate(schedule):
            plogs = self.episode_logs[cursor : cursor + count]
            cursor += count
            if not plogs:
                continue
            inv_tokens = invalid_by_regime[kind]
            p_inv_step = 0
            for plog in plogs:
                amap = {tok[0]: tuple(tok) for tok in plog["active_tokens"]}
                for eid in plog["step_edges_used"]:
                    if eid > 0 and amap.get(eid) in inv_tokens:
                        p_inv_step += 1
            reachable_logs = [p for p in plogs if p["reachable"]]
            phase_summaries.append(
                {
                    "phase_index": phase_idx,
                    "regime": kind,
                    "episodes": len(plogs),
                    "goal_success_count": sum(int(p["goal_success"]) for p in plogs),
                    "goal_success_rate": float(np.mean([p["goal_success"] for p in plogs])),
                    "reachable_success_rate": (
                        float(np.mean([p["goal_success"] for p in reachable_logs])) if reachable_logs else None
                    ),
                    "final_goal_error_mean": float(np.mean([p["final_goal_error"] for p in plogs])),
                    "one_step_mse": float(np.mean([p["episode_one_step_mse"] for p in plogs])),
                    "horizon_one_step_mse": float(np.mean([p["horizon_one_step_mse"] for p in plogs])),
                    "invalid_relation_step_uses": int(p_inv_step),
                    "invalid_relation_usage_rate": float(p_inv_step / (len(plogs) * self.episode_length)),
                    "planned_action_change_rate_vs_node": float(np.mean([p["changed_vs_node"] for p in plogs])),
                    "planned_action_change_rate_vs_fixed": float(np.mean([p["changed_vs_fixed"] for p in plogs])),
                }
            )

        monitor_summary = self.monitor.snapshot_summary() if self.monitor is not None else None
        suspensions = monitor_summary["total_suspensions"] if monitor_summary else 0
        reactivations = monitor_summary["total_reactivations"] if monitor_summary else 0
        revisions = monitor_summary["total_revisions"] if monitor_summary else 0

        reachable_all = [p for p in self.episode_logs if p["reachable"]]
        return {
            "probe": dict(logs=self.prober.logs, target_hits=dict(self.prober.hits),
                          compute_rows=self.prober.compute_rows),
            "condition": self.condition,
            "condition_name": self.condition_name,
            "seed": self.seed,
            "schedule": [{"regime": k, "episodes": n} for k, n in schedule],
            "metrics": {
                "probe_actions": len(self.prober.logs),
                "probe_action_changes": sum(int(e["changed"]) for e in self.prober.logs),
                "targeted_transition_hits": sum(self.prober.hits.values()),
                "exploration_steps": sum(self.episode_length-p["horizon"] for p in self.episode_logs),
                "total_environment_steps": total_steps + max(16, self.static_warmup_episodes) * self.episode_length,
                "probe_compute_rows": self.prober.compute_rows,
                "goal_success_rate": float(np.mean([p["goal_success"] for p in self.episode_logs])),
                "goal_success_count": int(sum(int(p["goal_success"]) for p in self.episode_logs)),
                "total_planning_episodes": int(total_eps),
                "reachable_goal_success_rate": (
                    float(np.mean([p["goal_success"] for p in reachable_all])) if reachable_all else None
                ),
                "final_goal_error_mean": float(np.mean([p["final_goal_error"] for p in self.episode_logs])),
                "final_goal_error_std": float(np.std([p["final_goal_error"] for p in self.episode_logs])),
                "one_step_mse": float(np.mean([p["episode_one_step_mse"] for p in self.episode_logs])),
                "horizon_one_step_mse": float(np.mean([p["horizon_one_step_mse"] for p in self.episode_logs])),
                "adaptation_experience_steps_mean": (
                    float(np.mean([e["adaptation_experience_steps"] for e in adaptation_events]))
                    if adaptation_events
                    else 0.0
                ),
                "adaptation_episodes_mean": (
                    float(np.mean([e["adaptation_episodes"] for e in adaptation_events]))
                    if adaptation_events
                    else 0.0
                ),
                "adaptation_events": adaptation_events,
                "invalid_relation_step_uses": int(invalid_step_uses),
                "invalid_relation_plan_uses": int(invalid_plan_uses),
                "invalid_relation_usage_rate": float(invalid_step_uses / max(total_steps, 1)),
                "invalid_relation_plan_usage_rate": float(invalid_plan_uses / max(total_plan_edge_slots, 1)),
                "suspension_count": int(suspensions),
                "reactivation_count": int(reactivations),
                "revision_count": int(revisions),
                "planned_action_change_rate_vs_node": float(
                    np.mean([p["changed_vs_node"] for p in self.episode_logs])
                ),
                "planned_action_change_rate_vs_fixed": float(
                    np.mean([p["changed_vs_fixed"] for p in self.episode_logs])
                ),
                "first_action_change_rate_vs_node": float(
                    np.mean([p["first_action_changed_vs_node"] for p in self.episode_logs])
                ),
                "first_action_change_rate_vs_fixed": float(
                    np.mean([p["first_action_changed_vs_fixed"] for p in self.episode_logs])
                ),
                "compute_cost": {
                    "wall_seconds": float(self.elapsed_seconds),
                    "cpu_peak_rss_bytes": int(peak_rss()),
                    "budget": self.controller.budget(),
                },
            },
            "phases": phase_summaries,
            "integrity": {
                "source_checkpoint_path": self.source_checkpoint_path,
                "source_checkpoint_sha256": self.source_checkpoint_sha256,
                "model_sha256_initial": self.initial_model_sha256,
                "model_sha256_final": model_sha256(self.model),
                "model_unchanged": model_sha256(self.model) == self.initial_model_sha256,
                "original_edge_weights_intact": (
                    self.monitor.verify_all_integrity() if self.monitor is not None else True
                ),
                "experience_sha256": episodes_digest(self.episodes),
            },
            "monitor_summary": monitor_summary,
            "episode_logs": self.episode_logs,
        }
