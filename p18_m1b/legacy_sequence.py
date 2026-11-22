"""Reuse a validated legacy steering prefix only inside its observed context."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .core import UnifiedCausalConceptCore


class SequenceQualifiedLegacyCore(UnifiedCausalConceptCore):
    """A scoped legacy steering prefix, followed by an independently scoped probe."""

    goal_horizon_remaining = 0

    def _routes(self, claim, node):
        for experiment in reversed(self.trial_log):
            if experiment["locked_revisions"].get(claim) != node["revision_id"]:
                continue
            witnesses = defaultdict(list)
            target = node["target"]
            alpha = node["model"].get("decay_alpha", 1.0)
            for block_index, block in enumerate(experiment["blocks"]):
                for tag in ("0", "1"):
                    steps, control = block[f"{tag}:1"], block[f"{tag}:0"][-1]
                    probe = steps[-1]
                    effect = ((probe["post"][target] - alpha * probe["pre"][target]) -
                              (control["post"][target] - alpha * control["pre"][target]))
                    for begin in range(len(steps) - 1):
                        seq = tuple(s["action"] for s in steps[begin:-1])
                        state = steps[begin]["pre"]
                        cell = self.cell(node, state)
                        witnesses[seq, cell].append((block_index, state, effect))
            return witnesses, experiment["locked_design"]["dynamics"]
        return {}, None

    def plan_goal(self, obs, target, sign, minimum, *, observation_space=None, diagnostic=None):
        direct = super().plan_goal(obs, target, sign, minimum, observation_space=observation_space,
                                   diagnostic=diagnostic)
        if (direct["action"] is not None or observation_space != self.config["observation_space"]
                or self.goal_horizon_remaining < 2):
            return direct
        candidates = []
        for claim, node in self.records.items():
            if (node["target"] != target or node["epistemic_status"] != "CAUSAL_VERIFIED"
                    or not self._available(node)):
                continue
            paths, dynamics = self._routes(claim, node)
            raw_inputs = self.raw_inputs(node)
            for (sequence, cell), evidence in paths.items():
                if len(sequence) >= self.goal_horizon_remaining or self.cell(node, obs) != cell:
                    continue
                if len({r[0] for r in evidence}) < 2 or min(sign * r[2] for r in evidence) < minimum + 0.08:
                    continue
                witnessed = np.asarray([r[1] for r in evidence])
                if not all(witnessed[:, i].min() - 0.12 <= obs[i] <= witnessed[:, i].max() + 0.12
                           for i in raw_inputs):
                    continue
                projected = list(obs)
                first = None
                for a in sequence:
                    projected = [a0 * x + b for x, (a0, b, _) in zip(projected, dynamics[a])]
                    if first is None:
                        first = list(projected)
                if not self._within_scope(node, projected, sign, minimum):
                    continue
                strength = sign * self.predict_record(node, projected)
                if strength >= minimum:
                    candidates.append((len(sequence), -strength, claim, node, sequence, first, raw_inputs, evidence))
        if not candidates:
            return direct
        _, neg_strength, claim, node, sequence, first, sensors, evidence = min(
            candidates, key=lambda x: (x[0], x[1], x[2], x[4]))
        return {"action": sequence[0], "decision_mode": "QUALIFIED_STEERING", "claim": claim,
                "rule_id": node["rule_id"], "revision_id": node["revision_id"], "depends_on": node["depends_on"],
                "scope": "PREFIX_OF_WITNESSED_MATCHED_PROBE", "test_sequence": [*sequence, node["action"]],
                "first_step_forecast": first, "relevant_raw_inputs": sensors,
                "witness_blocks": sorted({x[0] for x in evidence}), "forecast_signed": -neg_strength}

    def observe(self, next_obs):
        decision = self._decision
        result = super().observe(next_obs)
        if decision and decision["decision_mode"] == "QUALIFIED_STEERING":
            predicted = decision["first_step_forecast"]
            if any(abs(next_obs[i] - predicted[i]) > 0.30 for i in decision["relevant_raw_inputs"]):
                self._invalidate(decision["claim"], "WITNESSED_STEERING_ROUTE_FAILED_ONLINE")
        return result
