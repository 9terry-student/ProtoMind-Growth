"""Observation-feedback execution; reuses preserved evidence and validation machinery."""
from copy import deepcopy
from itertools import product
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from track_b_origin.environment import ACTIONS
from track_b_origin.representation import initial, advance
from track_b_v05.environment import Episode, simulator, execute
from track_b_v071.loop import MechanismLoop
from track_b_v06.loop import load_v06_checkpoint, save_v06_checkpoint, episodes_digest
from track_b_v07.controller import AdaptiveGraphController, model_sha256
from .planner import GoalPlanner

CONDITIONS=('D','I','N_OL','N_CL','G_CL','A_CL','I_CL','U_CL','U_mean','U_no_probe','U_no_validation')

class AdaptiveLoop(MechanismLoop):
    def __init__(self,condition,*args,**kwargs):
        if condition not in CONDITIONS[2:]:raise ValueError(condition)
        improved=condition in ('I_CL','U_CL','U_mean','U_no_probe','U_no_validation')
        super().__init__('I' if improved else 'D',*args,**kwargs)
        self.condition=self.condition_name=condition
        self.closed_loop=condition!='N_OL'
        self.validation_enabled=condition not in ('N_OL','N_CL','G_CL','U_no_validation')
        if condition in ('N_OL','N_CL','G_CL'):
            self.online_enabled=False
            edges=self.approved_edges if condition=='G_CL' else ()
            self.controller=AdaptiveGraphController(self.model,self.cells,fixed_edges=edges)
        if condition=='U_no_probe':self.prober.budget=0
        mode='ensemble' if condition in ('U_CL','U_no_probe','U_no_validation') else 'mean' if condition=='U_mean' else 'hard'
        self.planner=GoalPlanner(self.controller,self.bank,mode,particles=12)

    def _validation_due(self,ep):
        return super()._validation_due(ep) if self.validation_enabled else (False,[])

    def _audit_next_plan(self,*args):
        return dict(actions_before_update=None)

    def _config(self):
        return super()._config() | dict(version='v08-closed-loop-1',closed_loop=self.closed_loop,
            validation_enabled=self.validation_enabled,planner_mode=self.planner.mode,particles=self.planner.particles)

    def _save_state(self,path,total_episodes):
        payload=dict(v07_config=self._config(),v071_audit=self._audit_state(),v08_planner=self.planner.state_dict(),
            prober=self.prober.state_dict(),condition=self.condition,condition_name=self.condition_name,seed=self.seed,
            source_checkpoint_path=self.source_checkpoint_path,source_checkpoint_sha256=self.source_checkpoint_sha256,
            model_sha256=model_sha256(self.model),monitor=self.monitor.state_dict(),controller=self.controller.state_dict(),
            np_rng_state=deepcopy(self.rng.bit_generator.state),policy=deepcopy(self.policy),torch_rng_state=torch.get_rng_state(),
            episodes=deepcopy(self.episodes),experience_sha256=episodes_digest(self.episodes),episode_logs=deepcopy(self.episode_logs),
            completed_episodes=self.completed_episodes,total_episodes=total_episodes,static_validated=self.static_validated,
            elapsed_seconds=self.elapsed_seconds)
        return save_v06_checkpoint(path,payload,str(self.model.device))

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
            self._restore_audit_state(state["v071_audit"])
            self.planner.load_state_dict(state["v08_planner"])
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

        # Shared preserved warmup; numerical posterior telemetry is initialized independently.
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
            self._assimilate_warmup(sel_eps + conf_eps)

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

            # Oracle metrics are filled by the independent evaluator after policy execution.
            oracle_best_err = 0.0
            reachable = False

            # 2. PREDICT & 3. PLAN using current active graph in controller
            feedback_audit = self._audit_next_plan(start_history, candidates, axis, goal)
            self.planner.begin_episode()
            plan_out = self.planner.plan(start_history, candidates, axis, goal, source=-1)
            feedback_audit["actions_after_update"] = list(plan_out["actions"])
            feedback_audit["changed_by_last_update"] = (feedback_audit.get("actions_before_update") is not None and feedback_audit["actions_before_update"] != list(plan_out["actions"]))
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
                self.bank.begin_episode(f"online/{self.condition}/{self.seed}/ep{ep_idx:04d}")
                self.prober.begin_episode(ep_idx, self.monitor)
            for step_t in range(self.episode_length):
                probe_event = None
                if step_t < horizon:
                    if step_t > 0 and self.closed_loop:
                        remaining = list(product(range(ACTIONS), repeat=horizon-step_t))
                        revised = self.planner.plan(history, remaining, axis, goal, source=prev_cell)
                        action = int(revised["actions"][0])
                    else:
                        action = int(chosen_seq[step_t])
                    pred_obs, target_cells, used_edges = self.controller.predict(
                        history[None], np.array([action]), np.array([prev_cell])
                    )
                    pred_step = pred_obs[0]
                    next_cell = int(target_cells[0])
                    used_edge = int(used_edges[0])
                    base_learning = self.base_predictor.predict(history[None], np.array([action]), np.array([prev_cell]))[0][0]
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
                    base_learning = base_all[action]

                # Preserve legacy behavior for controls; corrected probes need actual outcomes.
                if not self.is_improved:
                    self.prober.observe(probe_event, prev_cell, next_cell, self.monitor)
                actual_obs = ep_env.step(action)
                experience_id = f"online/{self.condition}/{self.seed}/ep{ep_idx:04d}/{step_t}"
                evidence = self.bank.observe(history, base_learning, actual_obs, prev_cell, next_cell, experience_id, ep_idx)
                if probe_event is not None:
                    self.probe_ids.add(experience_id)
                if self.is_improved:
                    self.prober.observe(probe_event, prev_cell, next_cell, self.monitor,
                                        actual_outcome=actual_obs, experience_id=experience_id, evidence=evidence)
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

            planning_telemetry = self.planner.end_episode()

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
            due, validation_reasons = self._validation_due(ep_idx)
            if due:
                self.last_graph_before_validation = self._graph_snapshot()
                self.monitor_predictor.excluded_ids = self.probe_ids if self.exclude_probe_feedback else set()
                self.monitor.validate_online(self.monitor_predictor)
                self.controller.sync_with_monitor(step=self.monitor.total_steps_observed)
                self.last_validation_episode = ep_idx
                self.validation_logs.append(dict(episode=ep_idx, reasons=validation_reasons,
                    snapshot=self._relation_snapshot(), probe_evidence_excluded=self.exclude_probe_feedback))
                revalidated_this_ep = True

            # Verify original model and edge weights immutability at every episode
            if model_sha256(self.model) != self.initial_model_sha256:
                raise RuntimeError("Original v0.5 WorldModel weights modified during loop!")
            if self.monitor is not None:
                self.monitor.verify_all_integrity()

            ep_log = {
                "planning_v08": planning_telemetry,
                "executed_goal_actions": actions_taken[:horizon],
                "feedback_audit": feedback_audit,
                "hypotheses": self.bank.snapshot(),
                "relation_snapshot": self._relation_snapshot(),
                "validation_reasons": validation_reasons,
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
            if checkpoint_path is not None:
                self._save_state(checkpoint_path, total_episodes)

        self.elapsed_seconds += perf_counter() - began
        if checkpoint_path is not None:
            self._save_state(checkpoint_path, total_episodes)

        return self.summarize_run(schedule)

