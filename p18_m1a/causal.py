"""Matched action-policy experiments. Receives numeric observations and actions only."""
from __future__ import annotations

import copy
import itertools

import numpy as np
from scipy.stats import t

from p18_m01_safety.core_m01 import SafeUnifiedInquiryCore
from p18_m0_unified.core_unified import eval_model_delta


class QualifiedInquiryCore(SafeUnifiedInquiryCore):
    """Keep M0.1 observational updates in shadow; qualify action effects separately."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.qualifications = {}

    def observe(self, next_obs):
        update = super().observe(next_obs)
        for rec in self.memory.values():
            rec["epistemic_class"] = "CAUSAL_UNRESOLVED"
            rec["prospective_evidence"]["epistemic_class"] = "CAUSAL_UNRESOLVED"
        for event in update["updates"]:
            if event.get("epistemic_class") == "CAUSAL_VERIFIED":
                event["epistemic_class"] = "CAUSAL_UNRESOLVED"
        return update

    def plan_goal_action(self, *args, **kwargs):
        raise RuntimeError("use a separately qualified action policy for goal execution")

    def checkpoint(self):
        result = super().checkpoint()
        result["m1a_action_qualifications"] = copy.deepcopy(self.qualifications)
        return result

    @classmethod
    def restore(cls, ckpt):
        core = super().restore(ckpt)
        core.qualifications = copy.deepcopy(ckpt["m1a_action_qualifications"])
        return core

    def design(self, claim, model):
        source = [int(model["s1"]), int(model["s2"])]
        mapping = self.learned_steering_map()
        target_action, target = map(int, claim.split(":"))
        if any(set(mapping.get(sensor, {})) != {-1, 1} for sensor in source):
            return None
        arms = {str(2 * i + j): [int(mapping[source[0]][2 * i - 1][0]),
                                 int(mapping[source[1]][2 * j - 1][0])]
                for i, j in itertools.product(range(2), repeat=2)}
        if len(set(sum(arms.values(), []))) != 4 or target_action in sum(arms.values(), []):
            return None
        cut = [float(model["cut1"]), float(model["cut2"])]
        predictions = []
        for i, j in itertools.product((-1, 1), repeat=2):
            state = [0.0] * self.width
            state[source[0]], state[source[1]] = cut[0] + 0.55 * i, cut[1] + 0.55 * j
            predictions.append(eval_model_delta(model, state))
        contrast = float(np.dot([1, -1, -1, 1], predictions))
        if abs(contrast) <= 0.40:
            return None
        return {"claim": claim, "model": copy.deepcopy(model), "source": source,
                "locked_contrast": contrast,
                "cuts": [float(model["cut1"]), float(model["cut2"])],
                "arms": arms, "action": target_action, "target": target}

    def qualify(self, plan, blocks, *, path_observations):
        """Certify the randomized sequence interaction, with sensor mediation unresolved."""
        source, target, model = plan["source"], plan["target"], plan["model"]
        alpha = float(model["decay_alpha"])
        outcome_contrasts, predicted_contrasts, errors = [], [], []
        first_stage_ok, nuisance_span, pre_span = [], [], []
        target_path_difference = []
        for block in blocks:
            observed, predicted, nuisance = [], [], []
            starts = []
            for q, order in itertools.product(range(4), range(2)):
                trial = block[f"{q}:{order}"]
                starts.append(trial["start"])
                steps = trial["steps"]
                actions = plan["arms"][str(q)][::1 if order == 0 else -1] + [plan["action"]]
                if [step["action"] for step in steps] != actions:
                    raise ValueError("intervention deviated from the locked assignment")
                before, after = steps[-1]["pre"], steps[-1]["post"]
                bits = [int(before[s] >= cut) for s, cut in zip(source, plan["cuts"])]
                first_stage_ok.append(q == 2 * bits[0] + bits[1])
                nuisance.append([v for i, v in enumerate(before) if i not in source])
                observed.append(after[target] - alpha * before[target])
                predicted.append(eval_model_delta(model, before))
            pre_span.append(float(np.max(np.ptp(starts, axis=0))))
            nuisance_span.append(float(np.max(np.ptp(nuisance, axis=0))))
            signs = np.array([1, -1, -1, 1])
            y, p = np.reshape(observed, (4, 2)), np.reshape(predicted, (4, 2))
            outcome_contrasts.append(float(signs @ y.mean(axis=1)))
            predicted_contrasts.append(float(signs @ p.mean(axis=1)))
            target_path_difference.append(float(np.max(np.abs(y[:, 0] - y[:, 1]))))
            errors.extend((y - p).ravel().tolist())
        n = len(blocks)
        predicted_mean = float(np.mean(predicted_contrasts))
        direction = 1 if plan["locked_contrast"] >= 0 else -1
        aligned = direction * np.asarray(outcome_contrasts)
        mean = float(aligned.mean())
        half_width = float(t.ppf(0.975, n - 1) * aligned.std(ddof=1) / np.sqrt(n))
        lower, upper = mean - half_width, mean + half_width
        unexplained = abs(mean - abs(predicted_mean))
        checks = {"fixed_blocks": n == 24, "matched_prestate": max(pre_span) <= 0.08,
                  "first_stage": np.mean(first_stage_ok) >= 0.98,
                  "observed_nuisance": max(nuisance_span) <= 0.20,
                  "route_agreement": np.mean(target_path_difference) <= 0.12,
                  "prediction_agreement": unexplained <= 0.30,
                  "positive_interaction": lower > 0.25 and direction * predicted_mean > 0.40}
        result = {"status": "CAUSAL_VERIFIED" if all(checks.values()) else "CAUSAL_UNRESOLVED",
                  "scope": "RANDOMIZED_TWO_STEER_ACTION_SEQUENCE_INTERACTION",
                  "sensor_mediation": "CAUSAL_UNRESOLVED", "checks": {k: bool(v) for k, v in checks.items()},
                  "blocks": n, "first_stage": float(np.mean(first_stage_ok)),
                  "pre_span_max": max(pre_span), "nuisance_span_max": max(nuisance_span),
                  "route_mean_max_gap": float(np.mean(target_path_difference)),
                  "signed_effect_ci95": [lower, upper], "signed_effect": mean,
                  "predicted_interaction": predicted_mean, "outcome_contrasts": outcome_contrasts,
                  "predicted_contrasts": predicted_contrasts, "pair_confirmed_null": lower > -0.25 and upper < 0.25,
                  "interventional_mse": float(np.mean(np.square(errors))), "path_observations": path_observations}
        self.qualifications[plan["claim"]] = result
        return result
