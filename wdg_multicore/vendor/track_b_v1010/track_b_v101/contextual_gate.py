"""Strictly blind, fit-only contextual relation slot gating for ProtoMind Track B v0.10.6.

Design principles & information boundaries:
- Never imports worlds, experiment, evaluation, or oracle modules.
- Never reads learner.hold (fit-only evidence strictly disjoint from hold).
- Never erases or alters learned relation weights (net.blocks) or discovered_specs.
- Never restores checkpoints or receives regime/phase/environment identifiers.
- Leaves track_b_v101/learner.py and track_b_v101/planner.py completely unmodified.
"""
from itertools import product
import numpy as np
import torch

from track_b_origin.representation import advance
from track_b_v05.core import features
from track_b_v101.explorer import CausalExcitationExplorer


GATE_MODES = (
    'always_on',
    'pilot_v105',
    'blind_recent_fit',
    'stale_random_fit',
    'all_off_nonplan',
)


def _infer_target_axis(learner, slot, w):
    """Determine the single predicted output axis of a sparse relation block from learner state only."""
    spec = getattr(learner, 'discovered_specs', {}).get(slot)
    if spec is not None and 'd' in spec:
        return int(spec['d'])
    col_norms = np.linalg.norm(w, axis=0)
    return int(np.argmax(col_norms))


class BlindContextualGate:
    """Online blind contextual slot gate operating strictly on learner.fit."""

    def __init__(
        self,
        mode='blind_recent_fit',
        recent_n=8,
        decay=0.60,
        act_thresh=0.06,
        min_energy=0.005,
        on_alpha=0.55,
        off_alpha=0.25,
        on_ratio=0.55,
        off_ratio=1.15,
        cadence=1,
        seed=0,
    ):
        if mode not in GATE_MODES:
            raise ValueError(f'Unknown gate mode: {mode}')
        self.mode = mode
        self.recent_n = int(recent_n)
        self.decay = float(decay)
        self.act_thresh = float(act_thresh)
        self.min_energy = float(min_energy)
        self.on_alpha = float(on_alpha)
        self.off_alpha = float(off_alpha)
        self.on_ratio = float(on_ratio)
        self.off_ratio = float(off_ratio)
        self.cadence = int(cadence)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed + 7919)
        self.history = []
        self.flip_counts = {}
        self._last_gates = {}
        self._last_fit_len = 0
        self.audit_fit_only_ids = []

    def get_state(self):
        return dict(
            mode=self.mode,
            recent_n=self.recent_n,
            decay=self.decay,
            act_thresh=self.act_thresh,
            min_energy=self.min_energy,
            on_alpha=self.on_alpha,
            off_alpha=self.off_alpha,
            on_ratio=self.on_ratio,
            off_ratio=self.off_ratio,
            cadence=self.cadence,
            seed=self.seed,
            flip_counts=dict(self.flip_counts),
            last_gates=dict(self._last_gates),
            last_fit_len=int(self._last_fit_len),
        )

    def _record_step(self, ep_num, learner, slot_diag):
        cur_gates = {int(s): float(learner.slot_gate.get(s, 1.0)) for s in sorted(learner.discovered)}
        flips = 0
        for s, val in cur_gates.items():
            prev = self._last_gates.get(s)
            if prev is not None and abs(val - prev) > 0.5:
                self.flip_counts[s] = self.flip_counts.get(s, 0) + 1
                flips += 1
            self._last_gates[s] = val
        self.history.append(dict(
            ep=int(ep_num),
            fit_len=len(learner.fit),
            gates={str(k): v for k, v in cur_gates.items()},
            flips=int(flips),
            diag=slot_diag,
        ))

    def _update_pilot_v105(self, learner):
        """Exact reproduction of v0.10.5 tools/v105_study_d_gating.py for controlled comparison."""
        diag = {}
        if not getattr(learner, 'use_outcome_node', False) or not learner.discovered:
            return diag
        recent = learner.fit[-self.recent_n:]
        if len(recent) < 2:
            return diag
        gamma = learner.gamma
        for slot in sorted(learner.discovered):
            key = str(slot)
            if key not in learner.net.blocks:
                continue
            w = learner.net.blocks[key].detach().numpy()
            if float(np.linalg.norm(w)) < 1e-6:
                continue
            xs, res_list = [], []
            for e in recent:
                m = e[3][:, slot] > 0
                if not m.any() or e[4] not in learner.ep_base:
                    continue
                x_e = e[0][m]
                a_e = e[1][m]
                y_actual = learner.ep_base[e[4]][m] + e[2][m]
                y_node = gamma[None, :] * x_e[:, :6] + learner._lut_lookup(x_e[:, :6], a_e)
                xs.append(x_e)
                res_list.append(y_actual - y_node)
            if not xs:
                continue
            x_cat = np.concatenate(xs, axis=0)
            r_cat = np.concatenate(res_list, axis=0)
            pred = learner._eval_block(x_cat, w)
            act_mask = np.max(np.abs(pred), axis=1) > self.act_thresh
            if not act_mask.any():
                continue
            r_act = r_cat[act_mask]
            p_act = pred[act_mask]
            mse_before = float(np.mean(r_act ** 2))
            mse_after = float(np.mean((r_act - p_act) ** 2))
            if mse_after < 0.50 * mse_before:
                learner.slot_gate[slot] = 1.0
            elif mse_after > 1.20 * mse_before:
                learner.slot_gate[slot] = 0.0
            diag[str(slot)] = dict(
                n_act=int(act_mask.sum()),
                mse_before=round(mse_before, 6),
                mse_after=round(mse_after, 6),
                gate=float(learner.slot_gate.get(slot, 1.0)),
            )
        return diag

    def _update_target_axis_weighted(self, learner, episodes, weights):
        """Target-axis isolated, recency-weighted, numerically stable hysteresis update."""
        diag = {}
        if not getattr(learner, 'use_outcome_node', False) or not learner.discovered:
            return diag
        if len(episodes) < 1:
            return diag
        gamma = learner.gamma
        eps = 1e-6

        for slot in sorted(learner.discovered):
            key = str(slot)
            if key not in learner.net.blocks:
                continue
            w = learner.net.blocks[key].detach().numpy()
            if float(np.linalg.norm(w)) < 1e-6:
                continue
            d = _infer_target_axis(learner, slot, w)

            r_list, p_list, w_list = [], [], []
            for e, wt in zip(episodes, weights):
                m = e[3][:, slot] > 0
                if not m.any() or e[4] not in learner.ep_base:
                    continue
                x_e = e[0][m]
                a_e = e[1][m]
                y_actual = learner.ep_base[e[4]][m] + e[2][m]
                y_node = gamma[None, :] * x_e[:, :6] + learner._lut_lookup(x_e[:, :6], a_e)
                pred_e = learner._eval_block(x_e, w)
                p_d = pred_e[:, d]
                r_d = (y_actual - y_node)[:, d]
                act = np.abs(p_d) > self.act_thresh
                if act.any():
                    r_list.append(r_d[act])
                    p_list.append(p_d[act])
                    w_list.append(np.full(int(act.sum()), float(wt), dtype=np.float64))

            if not r_list:
                continue
            r_act = np.concatenate(r_list).astype(np.float64)
            p_act = np.concatenate(p_list).astype(np.float64)
            w_act = np.concatenate(w_list).astype(np.float64)

            p_energy = float(np.sum(w_act * (p_act ** 2)))
            if p_energy < self.min_energy:
                continue

            w_sum = float(np.sum(w_act))
            alpha = float(np.sum(w_act * r_act * p_act) / (p_energy + eps))
            mse_before = float(np.sum(w_act * (r_act ** 2)) / (w_sum + eps))
            mse_after = float(np.sum(w_act * ((r_act - p_act) ** 2)) / (w_sum + eps))

            cur_val = float(learner.slot_gate.get(slot, 1.0))
            if alpha >= self.on_alpha and mse_after <= self.on_ratio * (mse_before + eps):
                new_val = 1.0
            elif alpha <= self.off_alpha and mse_after >= self.off_ratio * (mse_before + eps):
                new_val = 0.0
            else:
                new_val = cur_val

            learner.slot_gate[slot] = new_val
            diag[str(slot)] = dict(
                d=int(d),
                n_act=int(len(r_act)),
                p_energy=round(p_energy, 6),
                alpha=round(alpha, 4),
                mse_before=round(mse_before, 6),
                mse_after=round(mse_after, 6),
                gate=float(new_val),
            )
        return diag

    def update(self, learner, ep_num=None):
        """Update learner.slot_gate strictly from learner.fit (never touches learner.hold)."""
        ep_num = len(learner.curves) if ep_num is None else int(ep_num)
        fit_len = len(learner.fit)
        diag = {}

        if self.mode == 'always_on':
            for s in learner.discovered:
                learner.slot_gate[s] = 1.0
            self._record_step(ep_num, learner, diag)
            self._last_fit_len = fit_len
            return

        if self.mode == 'all_off_nonplan':
            for s in learner.discovered:
                learner.slot_gate[s] = 0.0
            self._record_step(ep_num, learner, diag)
            self._last_fit_len = fit_len
            return

        # Note: grow_v101() can reset slot_gate[s]=1.0 on re-approval every 4 episodes even when
        # the current episode went into learner.hold. Therefore when mode uses fit evidence:
        # 1) Restore our last known gate values for slots that were not newly discovered, so
        #    hold-step grow() never silently undoes a fit-based OFF decision.
        # 2) Only re-estimate gates from learner.fit when cadence allows and fit has episodes.
        for s in learner.discovered:
            if s in self._last_gates:
                learner.slot_gate[s] = self._last_gates[s]

        should_run = (ep_num % self.cadence == 0) if self.cadence > 1 else (fit_len > self._last_fit_len or ep_num % 4 == 0)
        if should_run and fit_len >= 1:
            if self.mode == 'pilot_v105':
                recent = learner.fit[-self.recent_n:]
                self.audit_fit_only_ids.append([e[4] for e in recent])
                diag = self._update_pilot_v105(learner)
            elif self.mode == 'blind_recent_fit':
                recent = learner.fit[-self.recent_n:]
                self.audit_fit_only_ids.append([e[4] for e in recent])
                n_rec = len(recent)
                weights = [self.decay ** (n_rec - 1 - i) for i in range(n_rec)]
                diag = self._update_target_axis_weighted(learner, recent, weights)
            elif self.mode == 'stale_random_fit':
                # Context-removed causal ablation: exact same target-axis algorithm,
                # but samples fit episodes uniformly at random across history (no recency alignment).
                k = min(self.recent_n, fit_len)
                idx = self.rng.choice(fit_len, size=k, replace=False)
                sampled = [learner.fit[int(i)] for i in idx]
                self.audit_fit_only_ids.append([e[4] for e in sampled])
                weights = [1.0] * k
                diag = self._update_target_axis_weighted(learner, sampled, weights)

        self._last_fit_len = fit_len
        self._record_step(ep_num, learner, diag)


def rollout_sequences_gated(learner, history, seq, source=-1, gate_override=None):
    """Non-invasive gated rollout matching Learner.rollout_sequences without modifying learner.py.

    If gate_override is None, behaves identically to Learner.rollout_sequences (always_on).
    If gate_override is a dict {slot: gate_float}, multiplies relation routes by gate_override[slot].
    """
    if gate_override is None:
        return learner.rollout_sequences(history, seq, source)
    if int(source) < 0 or np.all(history[18:23] == 0):
        learner.plan_delta = np.zeros(6, dtype=np.float32)
    delta_init = learner.plan_delta.copy()
    h_base = np.repeat(history[None], len(seq), axis=0)
    if np.linalg.norm(delta_init) > 0:
        h_base[:, :6] -= delta_init[None]
    s_cur = np.full(len(seq), source)
    delta_state = np.repeat(delta_init[None], len(seq), axis=0)
    pred_comp = None
    for act in seq.T:
        base_pred, s_cur, route_cur = learner.prepare(h_base, act, s_cur)
        learner.predict_rows += len(act)
        n_corr = learner.node_correction(h_base[:, :6], act, base_pred=base_pred, planning=True)
        base_step = base_pred + n_corr
        x_comp = h_base.copy()
        x_comp[:, :6] += delta_state
        f_comp = torch.as_tensor(features(x_comp), dtype=torch.float32)
        rel_route = route_cur.copy()
        rel_route[:, :5] = 0
        for s_idx, gval in gate_override.items():
            if 5 <= int(s_idx) < 30:
                rel_route[:, int(s_idx)] *= float(gval)
        with torch.no_grad():
            rel_delta = (learner.net(f_comp, torch.as_tensor(rel_route)) - learner.net.bias).numpy()
        delta_state = delta_state * learner.gamma[None, :] + rel_delta
        pred_comp = (base_step + delta_state).astype(np.float32)
        h_base = advance(h_base, act, base_step)
    return pred_comp


def choose_with_gate(learner, history, horizon, axis, goal, source=-1, planning_gate_mode='always_on', fallback_tol=0.14):
    """Non-invasive planner wrapper supporting Study C planning-stage gate comparison.

    Modes:
    - 'always_on': exact frozen v0.10.2 planner (all discovered relations enabled during planning).
    - 'apply_nonplan_gate': diagnostic ablation applying learner.slot_gate directly in planning.
    - 'gated_with_reachability_fallback': uses learner.slot_gate first; ONLY if no action sequence
      under the active contextual gate can reach within fallback_tol of the goal, falls back to
      full stored relation memory (preserves zero-shot composition while blocking phantom relations
      whenever current-context relations suffice).
    """
    learner.planning_anchor = history[:6].copy()
    seq = np.asarray(list(product(range(5), repeat=horizon)), dtype=np.int64)
    if planning_gate_mode == 'always_on':
        pred = learner.rollout_sequences(history, seq, source)
        return int(seq[int(np.argmin(np.abs(pred[:, axis] - goal))), 0]), False

    gate_map = {int(s): float(learner.slot_gate.get(s, 1.0)) for s in learner.discovered}
    pred_gated = rollout_sequences_gated(learner, history, seq, source, gate_override=gate_map)
    best_gated_err = float(np.min(np.abs(pred_gated[:, axis] - goal)))

    if planning_gate_mode == 'apply_nonplan_gate':
        return int(seq[int(np.argmin(np.abs(pred_gated[:, axis] - goal))), 0]), False

    if planning_gate_mode == 'gated_with_reachability_fallback':
        if best_gated_err <= fallback_tol:
            return int(seq[int(np.argmin(np.abs(pred_gated[:, axis] - goal))), 0]), False
        pred_full = learner.rollout_sequences(history, seq, source)
        return int(seq[int(np.argmin(np.abs(pred_full[:, axis] - goal))), 0]), True

    raise ValueError(f'Unknown planning_gate_mode: {planning_gate_mode}')


def predict_single_step_gated(learner, x, a, source, gate_override=None):
    """Single-step planning prediction consistent with rollout_sequences_gated."""
    if gate_override is None:
        return learner.predict(x, a, source, planning=True)
    if int(source[0]) < 0 or np.all(x[0, 18:23] == 0):
        learner.plan_delta = np.zeros(6, dtype=np.float32)
    h_b = x.copy()
    if np.linalg.norm(learner.plan_delta) > 0:
        h_b[0, :6] -= learner.plan_delta
    base_b, target_b, route_b = learner.prepare(h_b, a, source)
    n_corr = learner.node_correction(h_b[:, :6], np.asarray(a), base_pred=base_b, planning=True)
    f_c = torch.as_tensor(features(x), dtype=torch.float32)
    rel_route = route_b.copy()
    rel_route[:, :5] = 0
    for s_idx, gval in gate_override.items():
        if 5 <= int(s_idx) < 30:
            rel_route[:, int(s_idx)] *= float(gval)
    with torch.no_grad():
        rel_d = (learner.net(f_c, torch.as_tensor(rel_route)) - learner.net.bias).numpy()[0]
    learner.plan_delta = learner.plan_delta * learner.gamma + rel_d
    pred_single = (base_b + n_corr + learner.plan_delta[None, :]).astype(np.float32)
    return pred_single, target_b


class ContextProbeExplorer(CausalExcitationExplorer):
    """Strictly blind surprise/flip-triggered context-verification wrapper around mscep_nsp_no_chain.

    Maintains zero self-transitions and never accesses truth, oracle, phase, or learner.hold.
    When recent online prediction novelty (learner.curves) or recent contextual gate flips
    indicate a possible regime shift, temporarily elevates deficit priority of discovered
    slots so their active tails are re-verified rather than starved at priority 0.08.
    """

    def __init__(self, gate, seed=0, probe_boost=0.90, probe_horizon=6):
        super().__init__(policy='mscep_nsp_no_chain', seed=seed)
        self.gate = gate
        self.probe_boost = float(probe_boost)
        self.probe_horizon = int(probe_horizon)
        self._probe_rem = 0
        self.probe_triggers = 0
        self.probe_episodes = 0

    def begin_episode(self, learner, obs0, ep_index, length=16):
        super().begin_episode(learner, obs0, ep_index, length)
        recent_novel = any(c.get('novel', False) for c in learner.curves[-2:]) if learner.curves else False
        recent_flip = any(h.get('flips', 0) > 0 for h in self.gate.history[-2:]) if self.gate.history else False
        if (recent_novel or recent_flip) and len(learner.discovered) >= 2:
            if self._probe_rem == 0:
                self.probe_triggers += 1
            self._probe_rem = self.probe_horizon
        if self._probe_rem > 0 and self.pos_def is not None:
            self._probe_rem -= 1
            self.probe_episodes += 1
            scale = self.probe_boost / 0.08
            for s in learner.discovered:
                if 5 <= int(s) < 30:
                    self.pos_def[int(s)] *= scale
                    self.neg_def[int(s)] *= scale
                    self.vis_def[int(s)] = max(float(self.vis_def[int(s)]), 0.50)

