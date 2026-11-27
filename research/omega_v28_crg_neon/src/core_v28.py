"""Edge interventions on the v2.7 lifecycle and immutable functional revisions."""
from __future__ import annotations

import contextlib
import hashlib
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

V27_SRC = Path(__file__).resolve().parents[2] / "omega_v27_neon" / "src"
sys.path.insert(0, str(V27_SRC))
from core_v27 import OmegaV27
from omega_v26_krc_core import (
    MAX_PARENTS, FunctionalRevision, OmegaV26KRCModel, _seed_int, compute_ridge_relevance_r2,
)


@dataclass
class Edge:
    parent: tuple[int, int]
    slot: int
    mode: str
    root_seed: int
    flat_revision: object = None
    flat_key: tuple[int, int] | None = None


class CRGRevision(FunctionalRevision):
    def __init__(self, **options):
        super().__init__(**options)
        self.edge = None
        self.intervened_rows = 0

    def forward_rev(self, trace, parent_bus=None):
        edge = self.edge
        if edge is not None and edge.mode != "real" and parent_bus is not None:
            if edge.mode == "block_all":
                self.intervened_rows += parent_bus.numel() // parent_bus.shape[-1]
                return super().forward_rev(trace, torch.zeros_like(parent_bus))
            section = slice(edge.slot * self.parent_feat_dim, (edge.slot + 1) * self.parent_feat_dim)
            effective = parent_bus.clone()
            real = effective[..., section]
            if edge.mode == "blocked":
                replacement = torch.zeros_like(real)
            elif edge.mode == "flat":
                with torch.no_grad():
                    ctx, features, effect = edge.flat_revision.forward_rev(trace, None)
                    replacement = torch.cat((ctx * features, ctx * effect), dim=-1)
            elif edge.mode == "sham":
                data_hash = hashlib.blake2s(trace.detach().contiguous().numpy().tobytes(), digest_size=8).hexdigest()
                generator = torch.Generator().manual_seed(_seed_int(
                    "crg_sham", edge.root_seed, self.concept_id, self.rev_num, edge.slot, data_hash,
                ))
                replacement = torch.randn(real.shape, dtype=real.dtype, generator=generator)
                replacement *= real.detach().square().sum(dim=-1).mean().sqrt() / replacement.norm(
                    dim=-1, keepdim=True,
                ).clamp_min(1e-12)
            else:
                raise ValueError(edge.mode)
            effective[..., section] = replacement
            self.intervened_rows += int(real.numel() // real.shape[-1])
            parent_bus = effective
        return super().forward_rev(trace, parent_bus)


class CRG(OmegaV27):
    def __init__(self, root, arm="KRC_Unified", *, mechanism="aux", max_depth=3, replay_capacity=None):
        with torch.random.fork_rng(devices=[]):
            super().__init__(root, arm, mechanism=mechanism)
            previous = self.revisions
            self.revisions = nn.ModuleList(CRGRevision(rank=self.cfg.rev_rank, ctx_hidden=self.cfg.ctx_hidden)
                                           for _ in previous)
            self.revisions.load_state_dict(previous.state_dict())
        self.max_depth = max_depth
        self.flat_probe = False
        self.hidden_parent = None
        self.selection_log = []
        if replay_capacity is not None:
            self.cfg.replay_capacity = replay_capacity

    def _spawn_revision(self, slot, cid, rev_num, parent_revs, dag_depth, reason):
        key = (cid, rev_num)
        if key in self.certified_archive or any(
            (r.concept_id, r.rev_num) == key and r.status != "EMPTY" for r in self.revisions
        ):
            return
        if key in parent_revs or len(set(parent_revs)) != len(parent_revs) or len(parent_revs) > MAX_PARENTS:
            raise ValueError("Invalid parent identities")
        expected = 1 + max((self.certified_archive[p].dag_depth for p in parent_revs), default=-1)
        if expected != dag_depth or expected > self.max_depth:
            raise ValueError("Invalid DAG depth")
        self.revisions[slot].edge = None
        self.revisions[slot].intervened_rows = 0
        seed = _seed_int("crg_revision", self.root_seed, cid, rev_num)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            OmegaV26KRCModel._spawn_revision(self, slot, cid, rev_num, parent_revs, dag_depth, reason)

    def _select_parents_autonomously(self, trace, residual):
        # v2.6 scoring rule, with an explicit candidate-set intervention and depth ceiling.
        if not self.cfg.enable_lifetime_composition or not self.certified_archive:
            return [], 0
        cache = self.eval_archived_dag(trace)
        scores = []
        for key, rev in self.certified_archive.items():
            if rev.dag_depth >= self.max_depth:
                continue
            ctx, rep, function = cache[key]
            feature = torch.cat((ctx * rep, ctx * function), dim=-1)
            score = compute_ridge_relevance_r2(feature, residual)
            mask = ctx.squeeze(-1) >= 0.15
            fraction = float(mask.float().mean())
            if 0.05 <= fraction < 0.85 and int(mask.sum()) >= 20:
                score = max(score, compute_ridge_relevance_r2(feature[mask], residual[mask]) * math.sqrt(fraction))
            scores.append((score, key, rev.dag_depth))
        scores.sort(key=lambda item: item[0], reverse=True)
        chosen = [item for item in scores
                  if item[0] >= self.cfg.parent_select_r2_thresh and item[1] != self.hidden_parent][:MAX_PARENTS]
        self.selection_log.append({"block": self.block_count, "scores": scores, "hidden": self.hidden_parent,
                                   "chosen": [item[1] for item in chosen]})
        return [item[1] for item in chosen], 1 + max((item[2] for item in chosen), default=-1)

    def revision_at(self, key, *, archived=True):
        if archived and key in self.certified_archive:
            return self.certified_archive[key]
        return next((r for r in self.revisions if (r.concept_id, r.rev_num) == key and r.status != "EMPTY"), None)

    def root_ancestors(self, key):
        parents = self.certified_archive[key].parent_revs
        return {key} if not parents else set().union(*(self.root_ancestors(p) for p in parents))

    @torch.no_grad()
    def eval_archived_dag(self, trace):
        if self.probe_mode_active and self.flat_probe:
            steps = trace.numel() // trace.shape[-1]
            cache = {}
            for key, revision in self.certified_archive.items():
                cache[key] = revision.forward_rev(trace, None)
                self.stats_parent_call_flops += 2 * steps * sum(p.numel() for p in revision.parameters())
            return cache
        return super().eval_archived_dag(trace)

    def install_edge(self, key, parent, arm):
        revision = self.revision_at(key, archived=False)
        if revision is None or revision.status != "SHADOW_HOLD" or revision.hold_age:
            raise ValueError("Intervention must precede the candidate's first update")
        slot = revision.parent_revs.index(parent)
        mode = {"Normal": "real", "EdgeBlocked": "blocked", "EdgeRestored": "blocked",
                "FlatMatched": "flat", "ShamMatched": "sham"}[arm]
        flat = min(self.root_ancestors(parent)) if mode == "flat" else None
        revision.edge = Edge(parent, slot, mode, self.root_seed, self.certified_archive.get(flat), flat)
        return flat

    @contextlib.contextmanager
    def evaluate_edge(self, key, mode):
        active = self.revision_at(key, archived=False)
        archived = self.certified_archive.get(key)
        edges = [r.edge for r in (active, archived) if r is not None and r.edge is not None]
        original = [edge.mode for edge in edges]
        try:
            for edge in edges:
                edge.mode = mode
            yield
        finally:
            for edge, previous in zip(edges, original):
                edge.mode = previous
