"""Paired closed-loop policy comparison and revision-specific forecasting questions."""
import math
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from core_v27 import OmegaV27
from envs_v26_krc import ACT_DIM, OBS_DIM, KRCWorld, trajectory_sha256
from omega_v26_krc_core import _seed_int, collect_policy_episodes_v26
from run_v27 import CONTRACT_PATH
from world_v27 import collect, intervention_batch


class InquiryModel(OmegaV27):
    def __init__(self, root, arm):
        super().__init__(root, arm)
        self.question_rows = []
        self.revision_evidence = defaultdict(float)
        self.previous_question = {}
        self.pending = None
        self.extra_edge_calls = 0

    @torch.no_grad()
    def select_endogenous_inquiry_action(self, h_t, o_t, ema5, ema85, a_prev, cand_rng, policy, n_candidates=12):
        inherited = {"z": "KRC_Endogenous_Inquiry", "schedule": "RKI_Schedule_Active", "mono": "Active_Monolithic"}
        if policy in inherited:
            return super().select_endogenous_inquiry_action(
                h_t, o_t, ema5, ema85, a_prev, cand_rng, inherited[policy], n_candidates,
            )
        actions = cand_rng.uniform(-1.35, 1.35, size=(n_candidates, ACT_DIM)).astype(np.float32)
        a = torch.from_numpy(actions)
        prev = o_t.expand(n_candidates, -1)
        u = torch.cat((h_t.expand(n_candidates, -1), prev, a), dim=-1)
        trace = torch.cat((prev, ema5.expand(n_candidates, -1), ema85.expand(n_candidates, -1), a,
                           a_prev.expand(n_candidates, -1)), dim=-1)
        z = F.silu(self.base_fc2(F.silu(self.base_fc1(u))))
        d1, d2 = self.head_h1(z), self.head_h2(z)
        lv = self.head_logvar(z).clamp(-5.5, 2.5)
        variance = lv.exp()
        disagreement = (d1 - d2).square().mean(dim=-1)
        excess = F.softplus(self.head_res(z)).squeeze(-1)
        pool = self.eval_archived_dag(trace)
        terms = {}
        for rev in self.revisions:
            key = (rev.concept_id, rev.rev_num)
            if rev.status == "CERTIFIED" and key in pool:
                ctx, _, dz = pool[key]
            elif rev.status == "PROVISIONAL":
                bus = self._assemble_parent_bus(trace, rev.parent_revs, pool)
                ctx, _, dz = rev.forward_rev(trace, bus)
            else:
                continue
            terms[key] = (ctx, ctx * dz, rev.status)

        ratio = 0.5 * torch.log1p(0.25 * (d1 - d2).square() / variance.clamp_min(1e-8)).mean(dim=-1)
        goal = "HEAD_RATIO"
        target_key = None
        if policy == "raw":
            zeros = torch.zeros_like(disagreement)
            cert = [c.squeeze(-1) for c, _, status in terms.values() if status == "CERTIFIED"]
            scope = [4 * (1 - c.squeeze(-1)) * delta.norm(dim=-1) for c, delta, status in terms.values() if status == "CERTIFIED"]
            provisional = [c.squeeze(-1) * (excess + disagreement) for c, _, status in terms.values() if status == "PROVISIONAL"]
            tensors = {"comp": disagreement, "falsify": torch.stack(provisional + [zeros]).amax(dim=0),
                       "scope": torch.stack(scope + [zeros]).amax(dim=0),
                       "struct": (1 - torch.stack(cert + [zeros]).amax(dim=0)) * excess}
            chosen = max(tensors, key=lambda key: (0.55 + 2.5 * self.elp_ema[key]) * float(tensors[key].max()))
            self.last_inquiry_signal = chosen
            goal = "RAW_" + chosen.upper()
            score = 1.35 * tensors[chosen] + 0.55 * disagreement + 0.25 * tensors["struct"] - 1.35 * variance.mean(dim=-1)
            if self.recent_active_actions:
                distances = np.linalg.norm(actions[:, None] - np.stack(self.recent_active_actions[-16:])[None], axis=-1)
                score = score + 0.20 * torch.from_numpy(distances.min(axis=1))
        elif policy == "no_competing":
            goal = "RESIDUAL_RATIO"
            score = torch.log1p(excess / variance.mean(dim=-1))
        elif policy in ("question", "random_question") and terms:
            ordered_keys = sorted(terms)
            question_scores = []
            for key in ordered_keys:
                _, contribution, _ = terms[key]
                contrast = 0.5 * torch.log1p(0.25 * contribution.square() / variance.clamp_min(1e-8)).mean(dim=-1)
                refutation_weight = 1.0 + 0.5 * math.tanh(max(0.0, -self.revision_evidence[key]))
                question_scores.append(contrast * refutation_weight)
            random_key = int(cand_rng.integers(len(ordered_keys)))
            question_matrix = torch.stack(question_scores)
            if policy == "random_question":
                key_indices = torch.full((n_candidates,), random_key, dtype=torch.long)
            else:
                key_indices = question_matrix.argmax(dim=0)
            score = ratio + question_matrix[key_indices, torch.arange(n_candidates)]
            goal = "REVISION_QUESTION"
        elif policy == "random":
            goal, score = "RANDOM", torch.zeros_like(ratio)
        else:
            score = ratio

        values = score.numpy().astype(np.float64)
        logits = (values - values.max()) / (0.35 * values.std() + 1e-8)
        weights = np.exp(np.clip(logits, -20, 0))
        index = int(cand_rng.choice(n_candidates, p=weights / weights.sum()))
        if goal == "REVISION_QUESTION":
            target_key = ordered_keys[int(key_indices[index])]
            combined = prev[index] + (d1[index] + d2[index]) * 0.5
            combined += sum(row[1][index] for row in terms.values())
            alternative = combined - terms[target_key][1][index]
            self.pending = (target_key, actions[index].tolist(), combined, alternative, lv[index], terms[target_key][2])
        self.inquiry_goal_counts[goal] = self.inquiry_goal_counts.get(goal, 0) + 1
        self.stats_cand_eval_flops += self._step_flops(is_backward=False) * float(n_candidates)
        self.recent_active_actions.append(actions[index].copy())
        self.recent_active_actions = self.recent_active_actions[-64:]
        self.extra_edge_calls += int(target_key is not None)
        return actions[index], goal

    def observe_question(self, outcome, block, episode, step):
        if self.pending is None:
            return
        key, action, main, competing, lv, status = self.pending
        actual = torch.as_tensor(outcome)
        loss_main = float(self.gaussian_nll_per_step(main, lv, actual))
        loss_competing = float(self.gaussian_nll_per_step(competing, lv, actual))
        before = self.revision_evidence[key]
        after = 0.95 * before + np.clip(loss_competing - loss_main, -1., 1.)
        self.revision_evidence[key] = after
        self.question_rows.append({
            "block": block, "episode": episode, "step": step, "identity": key, "status": status,
            "previous_question_index": self.previous_question.get(key), "action": action,
            "prediction": main.tolist(), "competing": competing.tolist(), "outcome": outcome.tolist(),
            "loss": loss_main, "competing_loss": loss_competing, "evidence_before": before, "evidence_after": after,
        })
        self.previous_question[key] = len(self.question_rows) - 1
        self.pending = None


def queried_rollout(model, family, root, block, policy, *, steps=32, n_episodes=4):
    if policy not in ("question", "random_question"):
        return collect_policy_episodes_v26(model, family, root, 101, block, n_episodes=n_episodes, steps=steps, policy=policy)
    all_obs, all_act = [], []
    decoy = probe = 0
    world = KRCWorld(family, root, stream_id=101)
    for episode in range(n_episodes):
        value = world.reset(block, episode)
        generator = np.random.default_rng(_seed_int("v26_cand", family, root, 101, block, episode))
        hidden = torch.zeros((1, 1, model.cfg.hidden_dim))
        previous = torch.zeros((1, ACT_DIM))
        fast = torch.from_numpy(value).view(1, OBS_DIM)
        slow = fast
        observations, actions = [value], []
        for step in range(steps):
            obs = torch.from_numpy(value).view(1, OBS_DIM)
            fast = 0.5 * (fast + obs)
            slow = 0.85 * slow + 0.15 * obs
            with torch.no_grad():
                encoded, hidden = model.gru(torch.cat((obs, previous), dim=-1).unsqueeze(1), hidden)
                action, _ = model.select_endogenous_inquiry_action(encoded.squeeze(1), obs, fast, slow, previous, generator, policy)
            value, info = world.step(action)
            model.observe_question(value, block, episode, step)
            observations.append(value)
            actions.append(action)
            previous = torch.from_numpy(action).view(1, ACT_DIM)
            decoy += bool(info.get("decoy_triggered"))
            probe += info.get("probe_gate", 0) > 0.5
        all_obs.append(np.stack(observations))
        all_act.append(np.stack(actions))
    return {"obs": torch.from_numpy(np.stack(all_obs)), "act": torch.from_numpy(np.stack(all_act)),
            "decoy_rate": decoy / (n_episodes * steps), "probe_rate": probe / (n_episodes * steps)}


@torch.no_grad()
def calibration(model, batch):
    obs, act = batch["obs"], batch["act"]
    pred = model.forward_sequence(obs, act)
    residual = obs[:, 1:] - pred["mu"]
    standard = residual * torch.exp(-0.5 * pred["logvar"])
    return {
        "coverage_90": float((standard.abs() <= 1.644854).float().mean()),
        "normalized_squared_residual": float(standard.square().mean()),
        "per_dimension_coverage_90": (standard.abs() <= 1.644854).float().mean(dim=(0, 1)).tolist(),
    }


@torch.no_grad()
def intervention_error(model, ab):
    obs, a0, a1, expected = ab
    # The final observation is never read by the predictor for the only step.
    sequence = torch.cat((obs, obs), dim=1)
    lower = model.forward_sequence(sequence, a0)["mu"]
    upper = model.forward_sequence(sequence, a1)["mu"]
    return float((upper - lower - expected).square().mean())


def run_inquiry(family, root):
    import json
    import time

    spec = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))["inquiry"]
    blocks = spec["families"][family]
    e5 = family == "E5_null_noise"
    test = collect(family, root, 601, 0, n_episodes=8, mode="passive" if e5 else "eval_full_disambig",
                   eval_context="post_flip" if family == "K2_closed_loop_inquiry_revision" else None)
    heldout_intervention = intervention_batch(family, root, blocks)
    validation = [collect(family, root, 151, block, n_episodes=3, mode="random_budget") for block in range(blocks)]
    results = {}
    source = None
    for arm in spec["arms"]:
        start = time.perf_counter()
        core_arm = {"mono": "Monolithic_ActiveMatched", "yoked_mono": "Monolithic_ActiveMatched",
                    "yoked_nocomp": "KRC_NoComposition"}.get(arm, "KRC_Unified")
        model = InquiryModel(root, core_arm)
        trajectories = []
        curve = []
        for block, val in enumerate(validation):
            if arm.startswith("yoked_"):
                batch = source[block]
            else:
                batch = queried_rollout(model, family, root, block, arm)
            trajectories.append(batch)
            model.train_lifetime_block(batch["obs"], batch["act"], val["obs"], val["act"])
            if (block + 1) % 8 == 0 or block + 1 == blocks:
                curve.append({"block": block + 1, **model.evaluate_batch(test["obs"], test["act"])})
        if arm == "question":
            source = trajectories
        results[arm] = {
            "curve": curve, "metrics": curve[-1], "calibration": calibration(model, test),
            "intervention_mse": intervention_error(model, heldout_intervention),
            "decoy": float(np.mean([b["decoy_rate"] for b in trajectories])),
            "probe": float(np.mean([b["probe_rate"] for b in trajectories])),
            "trajectory_hashes": [trajectory_sha256([b]) for b in trajectories],
            "goal_counts": model.inquiry_goal_counts, "event_log": model.event_log,
            "question_trace": model.question_rows,
            "question_pairs_scored": model.extra_edge_calls, "resources": model.get_resource_accounting(),
            "wall_seconds": time.perf_counter() - start,
        }
    return {"policies": results, "evaluation_sha256": trajectory_sha256([test] + validation)}
