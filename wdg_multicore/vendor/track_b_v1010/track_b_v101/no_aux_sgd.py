"""Non-invasive Phase A causal ablation learners for Track B v0.10.8.

Strictly preserves frozen track_b_v101/learner.py untouched.
Provides:
- NoAuxSGDLearner (S1): removes sgd_head allocation, forward/backward, and Adam updates
  from v101_mode ('growth') while keeping exact frozen prediction, growth, and planning.
- FunctionalResidualSGDLearner (S2): explicitly specified functional residual SGD head
  trained on the actual post-analytic residual y - (base + node_corr + gated_rel_corr)
  and connected into prediction output to test whether auxiliary SGD contributes any
  genuine predictive benefit beyond the analytic RBF+hinge core.
"""
from time import perf_counter
import numpy as np
import torch
from torch import nn

from track_b_v05.core import features
from track_b_v101.learner import Learner, Sparse


class _NullSGDHead:
    """Zero-parameter stand-in so frozen grow_v101() calls add() without touching learner.py."""
    def __init__(self):
        self.blocks = {}

    def add(self, slot):
        self.blocks[str(slot)] = None

    def parameters(self):
        return []


class _NullOptimizer:
    def add_param_group(self, group):
        return None


class NoAuxSGDLearner(Learner):
    """S1 — Exact frozen growth learner with auxiliary sgd_head & Adam loop completely removed."""

    def __init__(self, model, cells, edges, seed):
        super().__init__('growth', model, cells, edges, seed)
        # Drop dead auxiliary sgd_head and Adam optimizer cleanly
        self.sgd_head = _NullSGDHead()
        self.optimizer = _NullOptimizer()
        self.aux_sgd_enabled = False
        self.aux_sgd_seconds = 0.0

    def observe(self, episode):
        x = episode.histories()
        a = episode.actions
        y = episode.outcomes
        _, _, target = self.base.nodes(x, a)
        source = np.roll(target, 1)
        source[0] = -1
        base, _, route = self.prepare(x, a, source)
        self.ep_base[episode.identity] = base
        pred, _ = self.predict(x, a, source)
        err = float(np.square(pred - y).mean())
        reference = float(np.median([c['mse'] for c in self.curves[-8:]])) if self.curves else err
        self.curves.append(dict(
            episode=len(self.curves),
            mse=err,
            rows=len(a),
            novel=bool(err > max(.002, 2 * reference)),
        ))
        row = (x, a, y - base, route, episode.identity)
        (self.hold if len(self.curves) % 4 == 0 else self.fit).append(row)
        began = perf_counter()
        if len(self.curves) % 4 == 0:
            self.grow()
        # No auxiliary sgd_head forward/backward/step; updates and train_rows stay truthfully 0.
        self.train_seconds += perf_counter() - began

    def budget(self):
        b = super().budget()
        b['auxiliary_parameters'] = 0
        b['effective_inference_parameters'] = int(
            sum(p.numel() for p in self.net.parameters())
            + int(self.node_lut.size)
            + int(self.gamma.size)
            + int(self.driver_axis.size)
        )
        return b


class FunctionalResidualSGDLearner(Learner):
    """S2 — Functional residual SGD head connected to prediction.

    Specification (declared before testing):
    - Target residual: r_res = y_actual - (base + node_corr + gated_rel_corr)
      computed strictly on fit episodes (never hold).
    - Architecture: Sparse linear residual head over features(x) routed by slot (hinge_mode=False),
      trained with Adam (lr=0.003, weight_decay=1e-3, grad clip 1.0) on 8x32 minibatches/ep.
    - Functional path: added to non-planning predict() correction (and NOT allowed to
      overwrite analytic net.blocks or bypass grow_v101).
    """

    def __init__(self, model, cells, edges, seed):
        super().__init__('growth', model, cells, edges, seed)
        self.optimizer = torch.optim.Adam(self.sgd_head.parameters(), lr=0.003, weight_decay=1e-3)
        self.aux_sgd_enabled = True
        self.aux_sgd_seconds = 0.0

    def _analytic_correction_np(self, x, a, route, base_pred):
        with torch.no_grad():
            return super().correction(x, a, route, planning=False, base_pred=base_pred).numpy()

    def correction(self, x, a, route, planning=False, base_pred=None):
        base_corr = super().correction(x, a, route, planning=planning, base_pred=base_pred)
        if planning or not self.use_outcome_node:
            return base_corr
        gated_route = route.copy()
        for s_idx in range(5, 30):
            if s_idx not in self.baseline_slots and s_idx in self.slot_gate:
                gated_route[:, s_idx] *= self.slot_gate[s_idx]
        f_t = torch.as_tensor(features(x), dtype=torch.float32)
        res_corr = self.sgd_head(f_t, torch.as_tensor(gated_route))
        return base_corr + res_corr

    def observe(self, episode):
        x = episode.histories()
        a = episode.actions
        y = episode.outcomes
        _, _, target = self.base.nodes(x, a)
        source = np.roll(target, 1)
        source[0] = -1
        base, _, route = self.prepare(x, a, source)
        self.ep_base[episode.identity] = base
        pred, _ = self.predict(x, a, source)
        err = float(np.square(pred - y).mean())
        reference = float(np.median([c['mse'] for c in self.curves[-8:]])) if self.curves else err
        self.curves.append(dict(
            episode=len(self.curves),
            mse=err,
            rows=len(a),
            novel=bool(err > max(.002, 2 * reference)),
        ))
        row = (x, a, y - base, route, episode.identity)
        (self.hold if len(self.curves) % 4 == 0 else self.fit).append(row)
        began = perf_counter()
        if len(self.curves) % 4 == 0:
            self.grow()
        # Train sgd_head ONLY on actual post-analytic residual after node model exists
        if self.fit and self.use_outcome_node:
            t_sgd0 = perf_counter()
            recent = self.fit[-6:]
            pool = self.fit
            for _ in range(8):
                rows = []
                for j in range(32):
                    choices = recent if j < 16 else pool
                    ep = choices[int(self.rng.integers(len(choices)))]
                    i = int(self.rng.integers(len(ep[1])))
                    rows.append((ep[0][i], ep[1][i], ep[2][i], ep[3][i], ep[4], i))
                bx = np.asarray([r[0] for r in rows])
                ba = np.asarray([r[1] for r in rows])
                by = np.asarray([r[2] for r in rows])
                br = np.asarray([r[3] for r in rows])
                b_base = np.asarray([self.ep_base[r[4]][r[5]] for r in rows])
                ana_corr = self._analytic_correction_np(bx, ba, br, b_base)
                target_res = (by - ana_corr).astype(np.float32)
                gated_r = br.copy()
                for s_idx in range(5, 30):
                    if s_idx not in self.baseline_slots and s_idx in self.slot_gate:
                        gated_r[:, s_idx] *= self.slot_gate[s_idx]
                pred_sgd = self.sgd_head(torch.as_tensor(features(bx), dtype=torch.float32), torch.as_tensor(gated_r))
                loss = (pred_sgd - torch.as_tensor(target_res)).square().mean()
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.sgd_head.parameters(), 1.0)
                self.optimizer.step()
                self.updates += 1
                self.train_rows += 32
            self.aux_sgd_seconds += perf_counter() - t_sgd0
        self.train_seconds += perf_counter() - began
