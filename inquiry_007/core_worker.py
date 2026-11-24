"""Isolated Core worker for H-B-INQUIRY-007: Structural Inquiry in Combinatorial Worlds.

Blind numeric interface: receives only (n_sensors, n_actions, max_actions, warmup_probes, arm, contract)
and numeric actuation/probe outcomes. Never sees world family, true masks, axes, or probabilities.

Implements 6 shared-learner arms:
  - Q-STRUCT:  Structural competing-hypothesis selection + targeted discrimination + stopping
  - A-STRUCT:  Exact whole-panel 1-step VoI_1 / cost active learning + stopping
  - Q-PLACEBO: Generates & logs identical Q-STRUCT questions, executes A-STRUCT actions & stopping
  - R-STRUCT:  Random/balanced reachable exploration + same learner & stopping
  - Q-FIXED:   Q-STRUCT without early stopping (uses full action budget)
  - A-FIXED:   A-STRUCT without early stopping (uses full action budget)
"""
import json
import math
from pathlib import Path
from random import Random
import sys
import time

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from learner import FactoredActuation, StructuralSubsetLearner
    from gate import assess, still_possible
else:
    from inquiry_007.learner import FactoredActuation, StructuralSubsetLearner
    from inquiry_003.gate import assess, still_possible


ARMS = ("Q-STRUCT", "A-STRUCT", "Q-PLACEBO", "R-STRUCT", "Q-FIXED", "A-FIXED")


def bits_of(idx, k):
    return [(idx >> (k - 1 - j)) & 1 for j in range(k)]


def idx_of(bits):
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def propose_structural_question(learner, reach, costs, remaining_actions, q_cfg, min_reach):
    """Select the highest-leverage data-backed competing structural hypothesis pair (a, m1, m2)
    and its distinguishing condition c_target maximizing pure global structural model-discrimination
    (expected whole-panel model-weight-shift Brier reduction per physical action).
    """
    min_w = float(q_cfg["min_weight"])
    min_gap = float(q_cfg["target_min_gap"])
    min_support = int(q_cfg.get("min_mask_support", 1))
    affordable = (costs <= remaining_actions) & (reach >= min_reach)
    if not np.any(affordable):
        return None
    aff_idx = np.where(affordable)[0]
    r_aff = reach[aff_idx]
    c_aff = costs[aff_idx]

    best = None
    best_score = -1.0

    for a in range(learner.n_actions):
        w = learner.weights(a)
        P = learner.P_mat[a]  # (N_ctx, M)
        N_a = learner.N_mat[a]
        # Top plausible candidate masks
        top_m = [mi for mi in np.argsort(-w)[:8] if float(w[mi]) >= min_w]
        if len(top_m) < 2:
            continue
        voi_s_aff = learner.expected_voi_struct(a)[aff_idx]
        struct_rate = (r_aff * voi_s_aff) / c_aff
        for i in range(len(top_m)):
            m1 = int(top_m[i])
            w1 = float(w[m1])
            p1_all = P[:, m1]
            p1_aff = p1_all[aff_idx]
            sup1 = N_a[aff_idx, m1] >= min_support
            for j in range(i + 1, len(top_m)):
                m2 = int(top_m[j])
                w2 = float(w[m2])
                p2_all = P[:, m2]
                # Global panel disagreement between m1 and m2
                d_panel = float(np.mean((p1_all - p2_all) ** 2))
                if d_panel < 0.02:
                    continue
                p2_aff = p2_all[aff_idx]
                gaps = np.abs(p1_aff - p2_aff)
                valid = (gaps >= min_gap) & sup1 & (N_a[aff_idx, m2] >= min_support)
                if not np.any(valid):
                    continue
                # Score distinguishing contexts by pure global model-weight-shift Brier reduction / action
                scores = np.where(valid, struct_rate, -1.0)
                j_loc = int(np.argmax(scores))
                sc = float(scores[j_loc])
                if sc > best_score:
                    best_score = sc
                    c_target = int(aff_idx[j_loc])
                    p1_t = float(p1_all[c_target])
                    p2_t = float(p2_all[c_target])
                    contrast = np.maximum(np.abs(p1_aff - p1_t), np.abs(p2_aff - p2_t))
                    anchor_scores = r_aff * contrast / c_aff
                    anchor_scores = np.where(aff_idx == c_target, -1.0, anchor_scores)
                    a_loc = int(np.argmax(anchor_scores))
                    c_anchor = int(aff_idx[a_loc])
                    best = {
                        "action": a,
                        "pair": [m1, m2],
                        "masks": [list(learner.masks[m1]), list(learner.masks[m2])],
                        "weights": [w1, w2],
                        "target_idx": c_target,
                        "target_context": bits_of(c_target, learner.k),
                        "anchor_idx": c_anchor,
                        "anchor_context": bits_of(c_anchor, learner.k),
                        "pair_probabilities": [
                            [p1_t, float(p1_all[c_anchor])],
                            [p2_t, float(p2_all[c_anchor])],
                        ],
                        "target_gap": float(gaps[j_loc]),
                        "panel_disagreement": d_panel,
                        "target_prior_visits": int(learner.cell_visits[c_target, a]),
                        "score": sc,
                        "reach_mean": float(reach[c_target]),
                        "target_cost": int(costs[c_target]),
                    }
    return best


def pick_active_action(learner, reach, costs, remaining_actions, min_reach):
    """Exact 1-step expected whole-panel Brier reduction per action cost (A-STRUCT / A-FIXED)."""
    affordable = (costs <= remaining_actions) & (reach >= min_reach)
    if not np.any(affordable):
        # Fall back to any affordable context if all reachable exceed budget
        affordable = costs <= remaining_actions
        if not np.any(affordable):
            return None
    voi = learner.expected_voi_grid()  # (N_ctx, n_actions)
    scores = (reach[:, None] * voi) / costs[:, None]
    scores = np.where(affordable[:, None], scores, -1.0)
    flat_idx = int(np.argmax(scores))
    c_best, a_best = divmod(flat_idx, learner.n_actions)
    return {
        "target_idx": int(c_best),
        "action": int(a_best),
        "predicted_voi_brier": float(voi[c_best, a_best]),
        "score": float(scores[c_best, a_best]),
        "reach_mean": float(reach[c_best]),
        "target_cost": int(costs[c_best]),
    }


def pick_random_action(learner, reach, costs, remaining_actions, min_reach, rng):
    """Random/balanced exploration over affordable reachable (context, action) pairs (R-STRUCT)."""
    affordable = (costs <= remaining_actions) & (reach >= min_reach)
    if not np.any(affordable):
        affordable = costs <= remaining_actions
        if not np.any(affordable):
            return None
    aff_idx = np.where(affordable)[0]
    a_best = rng.randrange(learner.n_actions)
    c_best = int(aff_idx[rng.randrange(len(aff_idx))])
    return {
        "target_idx": c_best,
        "action": a_best,
        "predicted_voi_brier": 0.0,
        "score": 0.0,
        "reach_mean": float(reach[c_best]),
        "target_cost": int(costs[c_best]),
    }


class Worker:
    def __init__(self, arm, n_sensors, n_actions, max_actions, warmup_probes, contract):
        if arm not in ARMS:
            raise ValueError(f"unknown arm: {arm}")
        self.arm = arm
        self.k = int(n_sensors)
        self.n_actions = int(n_actions)
        self.max_actions = int(max_actions)
        self.warmup_probes = int(warmup_probes)
        self.contract = contract
        self.learner = StructuralSubsetLearner(self.k, self.n_actions, contract["learner"])
        self.actuation = FactoredActuation(self.k)
        self.rng = Random(934077)

        self.slot_index = 0
        self.active_probes = 0
        self.used_actions = 0
        self.stopped = False
        self.pending = None

        # Scoped sequential verification tracker (purely post-lock independent samples)
        self.looks = list(contract["looks"])
        self.max_scopes = int(contract["max_scopes_per_world"])
        self.alpha_look = float(contract["alpha"]) / float(self.max_scopes * len(self.looks))
        self.scope_serial = 0
        self.active_scope = None
        self.last_revised_scope_id = None
        self.question_serial = 0
        self.last_revised_question_id = None
        self.closed_scopes = []

    @property
    def remaining_actions(self):
        return self.max_actions - self.used_actions

    def _can_stop(self):
        if self.arm in ("Q-FIXED", "A-FIXED"):
            return False
        min_act = int(self.contract["stopping"]["min_active_probes_before_stop"])
        return self.active_probes >= min_act

    def _should_check_stop(self):
        if not self._can_stop():
            return False
        epoch_slots = int(self.contract["stopping"].get("epoch_slots", 16))
        return (self.active_probes % epoch_slots == 0)

    def _warmup_commands(self, step):
        cmd = [0] * self.k
        if step < self.k:
            cmd[step] = 1
        elif step < 2 * self.k:
            cmd[step - self.k] = 1
        else:
            idx = step % (self.k + 1)
            if idx < self.k:
                cmd[idx] = 1
        return cmd

    def _open_scope_from_question(self, q):
        """Lock a generalized contrast scope (S+ vs S-) BEFORE observing new probes."""
        if self.scope_serial >= self.max_scopes:
            return None
        a = q["action"]
        m1, m2 = q["pair"]
        P = self.learner.P_mat[a]
        p1_all = P[:, m1]
        p2_all = P[:, m2]
        # Contrast sides based on favorite m1's locked predictions (or m2 if m1 is flat)
        p_t1, p_a1 = q["pair_probabilities"][0]
        p_t2, p_a2 = q["pair_probabilities"][1]
        # Define disjoint locked sets: side 0 = contexts predicted close to target, side 1 = close to anchor
        ref = p1_all if abs(p_t1 - p_a1) >= abs(p_t2 - p_a2) else p2_all
        ref_t = p_t1 if abs(p_t1 - p_a1) >= abs(p_t2 - p_a2) else p_t2
        ref_a = p_a1 if abs(p_t1 - p_a1) >= abs(p_t2 - p_a2) else p_a2
        mid = 0.5 * (ref_t + ref_a)
        if ref_t >= ref_a:
            side0_mask = (ref >= mid).tolist()
            side1_mask = (ref < mid).tolist()
        else:
            side0_mask = (ref <= mid).tolist()
            side1_mask = (ref > mid).tolist()
        if not any(side0_mask) or not any(side1_mask):
            return None
        self.scope_serial += 1
        scope = {
            "scope_serial": self.scope_serial,
            "parent_scope_id": self.last_revised_scope_id,
            "opened_slot": self.slot_index,
            "action": a,
            "pair": [m1, m2],
            "masks": q["masks"],
            "pair_probabilities": [
                [float(np.mean(p1_all[side0_mask])), float(np.mean(p1_all[side1_mask]))],
                [float(np.mean(p2_all[side0_mask])), float(np.mean(p2_all[side1_mask]))],
            ],
            "side0_indices": [i for i, flag in enumerate(side0_mask) if flag],
            "side1_indices": [i for i, flag in enumerate(side1_mask) if flag],
            "side0_set": set(i for i, flag in enumerate(side0_mask) if flag),
            "side1_set": set(i for i, flag in enumerate(side1_mask) if flag),
            "samples": [[], []],
            "looks_done": set(),
            "probes_since_open": 0,
        }
        return scope

    def _update_scope(self, ctx_idx, action, bit):
        if self.active_scope is None:
            return None
        sc = self.active_scope
        if action != sc["action"]:
            return None
        sc["probes_since_open"] += 1
        if ctx_idx in sc["side0_set"]:
            sc["samples"][0].append(int(bit))
        elif ctx_idx in sc["side1_set"]:
            sc["samples"][1].append(int(bit))
        else:
            return None

        n_bal = min(len(sc["samples"][0]), len(sc["samples"][1]))
        verdict_event = None
        for look in self.looks:
            if n_bal >= look and look not in sc["looks_done"]:
                sc["looks_done"].add(look)
                res = assess(sc, sc["samples"], self.contract["gate"], self.alpha_look)
                res["look"] = look
                res["scope_serial"] = sc["scope_serial"]
                if res["verdict"] in ("APPROVE", "REVISE"):
                    verdict_event = self._close_scope(res, "DECIDED")
                    return verdict_event
        # Check futility or max look reached
        max_look = self.looks[-1]
        if n_bal >= max_look or sc["probes_since_open"] >= 2 * max_look + 8:
            res = assess(sc, sc["samples"], self.contract["gate"], self.alpha_look)
            res["look"] = max_look
            res["scope_serial"] = sc["scope_serial"]
            return self._close_scope(res, "HORIZON")
        rem_per_side = max(0, max_look - n_bal)
        if rem_per_side > 0 and not still_possible(sc["samples"], rem_per_side, self.contract["gate"], self.alpha_look):
            res = assess(sc, sc["samples"], self.contract["gate"], self.alpha_look)
            res["look"] = n_bal
            res["scope_serial"] = sc["scope_serial"]
            return self._close_scope(res, "EVIDENCE_FUTILITY")
        return None

    def _close_scope(self, review, stop_reason):
        sc = self.active_scope
        self.active_scope = None
        if review["verdict"] == "REVISE":
            self.last_revised_scope_id = sc["scope_serial"]
        else:
            self.last_revised_scope_id = None
        record = {
            "scope_serial": sc["scope_serial"],
            "parent_scope_id": sc["parent_scope_id"],
            "opened_slot": sc["opened_slot"],
            "closed_slot": self.slot_index,
            "action": sc["action"],
            "pair": sc["pair"],
            "masks": sc["masks"],
            "pair_probabilities": sc["pair_probabilities"],
            "side0_count": len(sc["side0_indices"]),
            "side1_count": len(sc["side1_indices"]),
            "side0_indices": sc["side0_indices"],
            "side1_indices": sc["side1_indices"],
            "samples_counts": [len(sc["samples"][0]), len(sc["samples"][1])],
            "stop_reason": stop_reason,
            "review": review,
        }
        self.closed_scopes.append(record)
        return record

    def intent(self):
        idx = self.slot_index
        # Check budget exhaustion
        if self.stopped or self.remaining_actions < 2:
            self.stopped = True
            self.pending = {"stopped": True, "index": idx}
            return {
                "index": idx,
                "stopped": True,
                "decision_mode": "BUDGET_EXHAUSTED" if self.remaining_actions < 2 else "STOP_INQUIRY",
                "commands": None,
                "probe": None,
                "target_idx": None,
                "origin": "STOP",
                "question": None,
                "placebo_question": None,
                "residual_eval": None,
            }

        # Warmup phase (identical blind schedule across all 6 arms)
        if idx < self.warmup_probes:
            cmd = self._warmup_commands(idx)
            cost = 2 + sum(cmd)
            if cost > self.remaining_actions:
                cmd = [0] * self.k
                cost = 2
            probe = idx % self.n_actions
            self.pending = {
                "stopped": False,
                "index": idx,
                "phase": "WARMUP",
                "commands": cmd,
                "probe": probe,
                "target_idx": None,
                "cost": cost,
                "origin": "WARMUP",
                "question": None,
                "placebo_question": None,
            }
            return {
                "index": idx,
                "stopped": False,
                "decision_mode": "WARMUP",
                "commands": cmd,
                "probe": probe,
                "target_idx": None,
                "origin": "WARMUP",
                "question": None,
                "placebo_question": None,
                "residual_eval": None,
            }

        # Active phase
        reach, costs = self.actuation.reach_and_cost_vectors()
        stop_cfg = self.contract["stopping"]
        min_reach = float(stop_cfg["min_reach_mean"])

        # Evaluate cross-cell residual value at epoch boundaries (for stopping arms AND logging)
        residual_eval = None
        if self.active_probes % int(stop_cfg.get("epoch_slots", 16)) == 0:
            residual_eval = self.learner.cross_cell_residual_value(
                reach,
                costs,
                self.remaining_actions,
                horizon_slots=int(stop_cfg["planning_horizon_slots"]),
                marginal_slot_cost=float(stop_cfg["marginal_slot_cost"]),
                min_reach=min_reach,
                calibration_multiplier=1.0,
            )
            if self._can_stop() and residual_eval["predicted_residual_brier"] < float(stop_cfg["min_residual_brier_total"]):
                self.stopped = True
                self.pending = {"stopped": True, "index": idx}
                return {
                    "index": idx,
                    "stopped": True,
                    "decision_mode": "STOP_INQUIRY",
                    "commands": None,
                    "probe": None,
                    "target_idx": None,
                    "origin": "STOP",
                    "question": None,
                    "placebo_question": None,
                    "residual_eval": residual_eval,
                }

        # Policy-specific target selection
        question = None
        placebo_question = None
        origin = None
        target_idx = None
        probe = None
        predicted_voi = 0.0

        if self.arm in ("Q-STRUCT", "Q-FIXED"):
            q = propose_structural_question(
                self.learner, reach, costs, self.remaining_actions, self.contract["question"], min_reach
            )
            if q is not None:
                self.question_serial += 1
                q["question_id"] = self.question_serial
                q["parent_question_id"] = self.last_revised_question_id
                question = q
                target_idx = q["target_idx"]
                probe = q["action"]
                origin = "STRUCTURAL_QUESTION"
                if self.active_scope is None:
                    self.active_scope = self._open_scope_from_question(q)
                voi_a = self.learner.expected_voi_1(probe)
                predicted_voi = float(voi_a[target_idx])
            else:
                act = pick_active_action(self.learner, reach, costs, self.remaining_actions, min_reach)
                if act is None:
                    self.stopped = True
                    self.pending = {"stopped": True, "index": idx}
                    return {
                        "index": idx, "stopped": True, "decision_mode": "BUDGET_EXHAUSTED",
                        "commands": None, "probe": None, "target_idx": None,
                        "origin": "STOP", "question": None, "placebo_question": None,
                        "residual_eval": residual_eval,
                    }
                target_idx = act["target_idx"]
                probe = act["action"]
                predicted_voi = act["predicted_voi_brier"]
                origin = "GENERIC_FALLBACK"

        elif self.arm in ("A-STRUCT", "A-FIXED"):
            act = pick_active_action(self.learner, reach, costs, self.remaining_actions, min_reach)
            if act is None:
                self.stopped = True
                self.pending = {"stopped": True, "index": idx}
                return {
                    "index": idx, "stopped": True, "decision_mode": "BUDGET_EXHAUSTED",
                    "commands": None, "probe": None, "target_idx": None,
                    "origin": "STOP", "question": None, "placebo_question": None,
                    "residual_eval": residual_eval,
                }
            target_idx = act["target_idx"]
            probe = act["action"]
            predicted_voi = act["predicted_voi_brier"]
            origin = "GENERIC_ACTIVE"

        elif self.arm == "Q-PLACEBO":
            # Generate & log exact Q-STRUCT question object, but do NOT alter A-STRUCT execution!
            pq = propose_structural_question(
                self.learner, reach, costs, self.remaining_actions, self.contract["question"], min_reach
            )
            if pq is not None:
                self.question_serial += 1
                pq["question_id"] = self.question_serial
                placebo_question = pq
            act = pick_active_action(self.learner, reach, costs, self.remaining_actions, min_reach)
            if act is None:
                self.stopped = True
                self.pending = {"stopped": True, "index": idx}
                return {
                    "index": idx, "stopped": True, "decision_mode": "BUDGET_EXHAUSTED",
                    "commands": None, "probe": None, "target_idx": None,
                    "origin": "STOP", "question": None, "placebo_question": placebo_question,
                    "residual_eval": residual_eval,
                }
            target_idx = act["target_idx"]
            probe = act["action"]
            predicted_voi = act["predicted_voi_brier"]
            origin = "PLACEBO_ACTIVE"

        elif self.arm == "R-STRUCT":
            act = pick_random_action(self.learner, reach, costs, self.remaining_actions, min_reach, self.rng)
            if act is None:
                self.stopped = True
                self.pending = {"stopped": True, "index": idx}
                return {
                    "index": idx, "stopped": True, "decision_mode": "BUDGET_EXHAUSTED",
                    "commands": None, "probe": None, "target_idx": None,
                    "origin": "STOP", "question": None, "placebo_question": None,
                    "residual_eval": residual_eval,
                }
            target_idx = act["target_idx"]
            probe = act["action"]
            predicted_voi = 0.0
            origin = "RANDOM_STRUCT"

        cmd = self.actuation.commands_for_context(target_idx)
        cost = 2 + sum(cmd)
        if cost > self.remaining_actions:
            # Should not happen since costs were checked, but safeguard
            cmd = [0] * self.k
            target_idx = 0
            cost = 2

        self.pending = {
            "stopped": False,
            "index": idx,
            "phase": "ACTIVE",
            "commands": cmd,
            "probe": probe,
            "target_idx": target_idx,
            "cost": cost,
            "origin": origin,
            "question": question,
            "placebo_question": placebo_question,
            "predicted_voi_brier": predicted_voi,
            "target_reach_est": float(reach[target_idx]),
        }
        return {
            "index": idx,
            "stopped": False,
            "decision_mode": "CONTINUE",
            "commands": cmd,
            "probe": probe,
            "target_idx": target_idx,
            "target_context": bits_of(target_idx, self.k),
            "origin": origin,
            "question": question,
            "placebo_question": placebo_question,
            "predicted_voi_brier": predicted_voi,
            "target_reach_est": float(reach[target_idx]),
            "residual_eval": residual_eval,
        }

    def prepare_probe(self, events, context):
        p = self.pending
        self.actuation.observe_events(events)
        c_real = idx_of(context)
        action = p["probe"]
        p_pred = self.learner.predict_cell(c_real, action)
        was_unseen = int(self.learner.cell_visits[c_real, action]) == 0
        p["realized_idx"] = c_real
        p["realized_context"] = list(context)
        p["p_pred"] = p_pred
        p["was_unseen"] = was_unseen
        return {
            "context": list(context),
            "realized_idx": c_real,
            "action": action,
            "predicted_prob": p_pred,
            "was_unseen": was_unseen,
            "target_hit": (p["target_idx"] is not None and p["target_idx"] == c_real),
        }

    def observe(self, outcome):
        p = self.pending
        self.pending = None
        c_real = p["realized_idx"]
        action = p["probe"]
        w_before, w_after = self.learner.observe(c_real, action, outcome)
        self.used_actions += p["cost"]
        if p["phase"] == "ACTIVE":
            self.active_probes += 1
        self.slot_index += 1

        # Track whether a question's favorite model was contradicted (for causal follow-up chain)
        q = p.get("question")
        contradicted = False
        if q is not None and p["target_idx"] == c_real:
            p_fav, p_alt = q["pair_probabilities"][0][0], q["pair_probabilities"][1][0]
            l_fav = p_fav if outcome else (1.0 - p_fav)
            l_alt = p_alt if outcome else (1.0 - p_alt)
            if l_fav <= 0.25 and l_alt >= 0.50:
                contradicted = True
                self.last_revised_question_id = q["question_id"]
            else:
                self.last_revised_question_id = None

        scope_closed = None
        if self.arm in ("Q-STRUCT", "Q-FIXED"):
            scope_closed = self._update_scope(c_real, action, outcome)

        return {
            "used_actions": self.used_actions,
            "remaining_actions": self.remaining_actions,
            "map_mask_idx": int(np.argmax(w_after)),
            "map_mask_weight": float(max(w_after)),
            "contradicted": contradicted,
            "scope_closed": scope_closed,
        }

    def observe_stop(self):
        self.pending = None
        self.slot_index += 1
        return {
            "used_actions": self.used_actions,
            "remaining_actions": self.remaining_actions,
            "stopped": True,
        }

    def readout(self):
        grid = self.learner.predict_grid()
        map_masks = []
        map_weights = []
        top3 = []
        for a in range(self.n_actions):
            w = self.learner.weights(a)
            order = np.argsort(-w)[:3]
            map_masks.append(list(self.learner.masks[int(order[0])]))
            map_weights.append(float(w[int(order[0])]))
            top3.append([(list(self.learner.masks[int(i)]), float(w[int(i)])) for i in order])
        return {
            "used_actions": self.used_actions,
            "total_observations": self.learner.total_observations,
            "forecasts": grid,
            "map_masks": map_masks,
            "map_weights": map_weights,
            "top3_masks": top3,
            "storage": self.learner.storage(),
        }

    def finish(self):
        # Close any open scope as ABSTAIN at horizon
        if self.active_scope is not None:
            sc = self.active_scope
            res = assess(sc, sc["samples"], self.contract["gate"], self.alpha_look)
            res["look"] = min(len(sc["samples"][0]), len(sc["samples"][1]))
            res["scope_serial"] = sc["scope_serial"]
            self._close_scope(res, "RUN_END")
        return {
            "used_actions": self.used_actions,
            "remaining_actions": self.remaining_actions,
            "storage": self.learner.storage(),
            "closed_scopes": self.closed_scopes,
        }


def main():
    t0 = time.process_time()
    worker = None
    for line in sys.stdin:
        msg = json.loads(line)
        op = msg["op"]
        if op == "init":
            worker = Worker(
                arm=msg["arm"],
                n_sensors=msg["n_sensors"],
                n_actions=msg["n_actions"],
                max_actions=msg["max_actions"],
                warmup_probes=msg["warmup_probes"],
                contract=msg["contract"],
            )
            out = worker.learner.storage()
        elif op == "intent":
            out = worker.intent()
        elif op == "prepare_probe":
            out = worker.prepare_probe(msg["events"], msg["context"])
        elif op == "observe":
            out = worker.observe(msg["outcome"])
        elif op == "observe_stop":
            out = worker.observe_stop()
        elif op == "readout":
            out = worker.readout()
        elif op == "summary":
            out = worker.finish()
        elif op == "finish":
            out = {"cpu_seconds": time.process_time() - t0}
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()
            break
        else:
            raise ValueError(f"unknown op: {op}")
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
