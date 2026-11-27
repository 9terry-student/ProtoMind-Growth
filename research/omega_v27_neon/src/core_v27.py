"""DEV variants of the pinned v2.6 learner. See lifecycle_v27 for the scoped fork."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

LEGACY_SRC = Path(__file__).resolve().parents[2] / "omega_v26" / "krc001_neon" / "src"
sys.path.insert(0, str(LEGACY_SRC))
from omega_v26_krc_core import MAX_DAG_DEPTH, MAX_PARENTS, OmegaV26KRCModel, make_arm_config

from lifecycle_v27 import update_revisions


def mix_mean(base, persistence, knowledge, logvar, mechanism, gate=None):
    if mechanism == "orthogonal":
        direction = knowledge.detach()
        weight = torch.exp(-logvar.detach())
        norm = (direction.square() * weight).sum(dim=-1, keepdim=True)
        component = ((base - persistence) * direction * weight).sum(dim=-1, keepdim=True)
        return base - direction * (component / norm.clamp_min(1e-12)) + knowledge
    if mechanism == "convex":
        return base + gate * (persistence + knowledge - base)
    return base + knowledge


class OmegaV27(OmegaV26KRCModel):
    def __init__(self, root_seed, arm="KRC_Unified", *, hold_slots=1, hold_cap=None, mechanism="aux", witness=False):
        cfg = make_arm_config(arm)
        # Equal initialization/replay seeds across modular comparisons.
        if cfg.enable_revisions:
            cfg.arm_name = "KRC_Unified"
        super().__init__(cfg, root_seed)
        self.hold_slots = hold_slots
        self.hold_cap = hold_cap
        self.mechanism = mechanism
        self.hold_updates = 0
        self.hold_trace = []
        self.witness_enabled = witness
        self.witness_anchors = {}
        self.witness_scores = {}
        self.witness_trace = []
        self.gate = nn.Linear(cfg.hidden_dim, 1) if mechanism == "convex" else None
        if self.gate is not None:
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, -1.5)
            self._base_opt.add_param_group({"params": self.gate.parameters()})

    def _base_parameters(self):
        params = super()._base_parameters()
        gate = getattr(self, "gate", None)
        return params if gate is None else params + list(gate.parameters())

    def _spawn_revision(self, slot, cid, rev_num, parent_revs, dag_depth, reason):
        key = (cid, rev_num)
        if key in self.certified_archive or any(
            (r.concept_id, r.rev_num) == key and r.status != "EMPTY" for r in self.revisions
        ):
            return
        if any(parent not in self.certified_archive for parent in parent_revs):
            raise ValueError("Each parent must already be certified")
        depth = 1 + max((self.certified_archive[p].dag_depth for p in parent_revs), default=-1)
        if len(set(parent_revs)) != len(parent_revs) or len(parent_revs) > MAX_PARENTS:
            raise ValueError("Invalid parent list")
        if dag_depth != depth or depth > MAX_DAG_DEPTH:
            raise ValueError("Invalid depth")
        super()._spawn_revision(slot, cid, rev_num, parent_revs, dag_depth, reason)

    def _update_revisions_lifecycle(self, obs_train, act_train, obs_val, act_val):
        return update_revisions(self, obs_train, act_train, obs_val, act_val)

    def mean_with_knowledge(self, out, knowledge, active):
        gate = out["mix_gate"] if active else 0.0
        return mix_mean(out["mu_base_only"], out["persistence"], knowledge, out["logvar"], self.mechanism, gate)

    def forward_sequence(self, obs, act, **kwargs):
        out = super().forward_sequence(obs, act, **kwargs)
        out["persistence"] = obs[:, :-1]
        out["mix_gate"] = torch.sigmoid(self.gate(out["h_seq"])) if self.gate is not None else None
        if self.mechanism in ("direct", "convex"):
            out["mu_aux_base"] = out["mu_base_only"]
        if self.mechanism in ("orthogonal", "convex") and out["rev_deltas"]:
            knowledge = sum(out["rev_deltas"].values())
            for name in ("mu", "mu1", "mu2"):
                # Parent path and probe adapter come from the inherited forward.
                base = out[name] - knowledge
                out[name] = mix_mean(base, out["persistence"], knowledge, out["logvar"], self.mechanism, out["mix_gate"])
        return out

    @torch.no_grad()
    def counterfactual_dag(self, trace, *, excluded=(), blocked_edges=()):
        """Evaluate immutable operators with explicit key or edge interventions."""
        cache = {}
        for key, revision in sorted(self.certified_archive.items(), key=lambda item: item[1].dag_depth):
            if key in excluded:
                continue
            available = {p: cache[p] for p in revision.parent_revs if p in cache and (key, p) not in blocked_edges}
            bus = self._assemble_parent_bus(trace, revision.parent_revs, available)
            cache[key] = revision.forward_rev(trace, bus)
        return cache

    @torch.no_grad()
    def evaluate_components(self, obs, act):
        out = self.forward_sequence(obs, act)
        target = obs[:, 1:]
        delta = sum(out["rev_deltas"].values(), torch.zeros_like(target))
        means = {
            "joint": out["mu"], "backbone": out["mu_base_only"], "auxiliary": out["mu_aux_base"],
            "knowledge": out["persistence"] + delta, "persistence": out["persistence"],
        }
        return {
            key: float(self.gaussian_nll_per_step(mu, out["logvar"], target).mean())
            for key, mu in means.items()
        }

    @torch.no_grad()
    def record_witness_anchor(self, key):
        if not self.witness_enabled:
            return
        import copy
        modules = (self.gru, self.base_fc1, self.base_fc2, self.head_h1, self.head_h2, self.head_logvar)
        self.witness_anchors[key] = [copy.deepcopy(module).eval().requires_grad_(False) for module in modules]

    @torch.no_grad()
    def preupdate_witness(self, obs, act):
        if not self.witness_anchors:
            return
        from omega_v26_krc_core import compute_invariant_trace

        trace = compute_invariant_trace(obs, act)
        archive = self.eval_archived_dag(trace)
        earlier_actions = torch.cat((torch.zeros_like(act[:, :1]), act[:, :-1]), dim=1)
        previous = obs[:, :-1]
        for rev in self.revisions:
            key = (rev.concept_id, rev.rev_num)
            if rev.status != "CERTIFIED" or key not in self.witness_anchors:
                continue
            gru, fc1, fc2, h1, h2, logvar = self.witness_anchors[key]
            hidden, _ = gru(torch.cat((previous, earlier_actions), dim=-1))
            rep = torch.nn.functional.silu(fc2(torch.nn.functional.silu(fc1(torch.cat((hidden, previous, act), dim=-1)))))
            base = previous + (h1(rep) + h2(rep)) * 0.5
            ctx, _, delta = archive[key]
            lv = logvar(rep).clamp(-5.5, 2.5)
            score = self.gaussian_nll_per_step(base, lv, obs[:, 1:]) - self.gaussian_nll_per_step(base + ctx * delta, lv, obs[:, 1:])
            scope = ctx.squeeze(-1)
            if float(scope.mean()) < self.cfg.ctx_active_thresh:
                continue
            gain = float((scope * score).sum() / scope.sum().clamp_min(1e-8))
            streak = self.witness_scores.get(key, 0)
            self.witness_scores[key] = streak + 1 if gain < -0.05 else 0
            self.witness_trace.append({"block": self.block_count + 1, "key": key, "gain": gain, "streak": self.witness_scores[key]})

    def train_lifetime_block(self, obs_train, act_train, obs_val, act_val):
        if self.witness_enabled:
            self.preupdate_witness(obs_val, act_val)
        return super().train_lifetime_block(obs_train, act_train, obs_val, act_val)
