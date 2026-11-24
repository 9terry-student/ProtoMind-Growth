"""Strictly blind separation of Relation Knowledge Existence vs Current Context Validity (Track B v0.10.8).

Information & safety boundaries:
- Never imports worlds, experiment, evaluation, ghost_benchmark, or oracle modules.
- Never reads learner.hold (fit-only evidence strictly disjoint from hold).
- Never erases or alters learned relation weights (net.blocks) or discovered_specs.
- Never receives regime/phase/context labels or oracle truth.
- Leaves frozen learner.py, fitting.py, planner.py, worlds.py, explorer.py, contextual_gate.py untouched.

State separation per discovered relation slot s:
- knowledge_exists: permanent boolean (True while slot in learner.discovered).
- status: one of {'CONFIRMED_ACTIVE', 'UNTESTED_IN_CONTEXT', 'CONTRADICTED_IN_CONTEXT'}.
- p_valid: scalar belief in [0, 1] reflecting current-context validity only.
- context_epoch: monotonic blind context counter incremented on high-energy contradiction/flip.
  Contradictions are scoped to the epoch in which they occurred and NEVER delete knowledge.
"""
from copy import deepcopy
import numpy as np

from track_b_v101.contextual_gate import _infer_target_axis


STATUS_CONFIRMED = 'CONFIRMED_ACTIVE'
STATUS_UNTESTED = 'UNTESTED_IN_CONTEXT'
STATUS_CONTRADICTED = 'CONTRADICTED_IN_CONTEXT'


class RelationValidityTracker:
    """Online blind tracker separating relation existence from current-context validity."""

    def __init__(
        self,
        act_thresh=0.05,
        min_energy=0.003,
        shift_min_energy=0.005,
        on_alpha=0.55,
        off_alpha=0.25,
        on_ratio=0.55,
        off_ratio=1.15,
        stale_fit_eps=14,
        evidence_decay=0.55,
        ep_refute_margin=0.04,
        ep_refute_min_err=0.08,
    ):
        self.act_thresh = float(act_thresh)
        self.min_energy = float(min_energy)
        self.shift_min_energy = float(shift_min_energy)
        self.on_alpha = float(on_alpha)
        self.off_alpha = float(off_alpha)
        self.on_ratio = float(on_ratio)
        self.off_ratio = float(off_ratio)
        self.stale_fit_eps = int(stale_fit_eps)
        self.evidence_decay = float(evidence_decay)
        self.ep_refute_margin = float(ep_refute_margin)
        self.ep_refute_min_err = float(ep_refute_min_err)

        self.context_epoch = 0
        self.last_processed_fit_len = 0
        self.states = {}  # slot -> dict
        self.epoch_shift_events = []
        self.audit_fit_only_ids = []

    def _init_slot(self, slot, fit_idx=0):
        return dict(
            slot=int(slot),
            knowledge_exists=True,
            status=STATUS_UNTESTED,
            p_valid=0.50,
            context_epoch=int(self.context_epoch),
            last_tested_fit_idx=int(fit_idx),
            last_tested_epoch=-1,
            supporting_evidence=0.0,
            contradicting_evidence=0.0,
            last_alpha=None,
            n_active_obs_in_epoch=0,
            total_confirmations=0,
            total_contradictions=0,
        )

    def ensure_discovered(self, learner):
        fit_len = len(learner.fit)
        for s in sorted(learner.discovered):
            si = int(s)
            if si not in self.states:
                st = self._init_slot(si, fit_idx=fit_len)
                # Newly discovered slot was just approved from recent fit evidence -> initial CONFIRMED
                st['status'] = STATUS_CONFIRMED
                st['p_valid'] = 0.85
                st['last_tested_epoch'] = int(self.context_epoch)
                self.states[si] = st
            else:
                self.states[si]['knowledge_exists'] = True
        # Mark any slot retracted by core learner as no longer existing
        for si in list(self.states.keys()):
            if si not in learner.discovered:
                self.states[si]['knowledge_exists'] = False

    def _eval_slot_on_episode(self, learner, slot, ep_row):
        """Evaluate slot active-region evidence on a single fit episode row."""
        key = str(slot)
        if key not in learner.net.blocks or ep_row[4] not in learner.ep_base:
            return None
        m = ep_row[3][:, slot] > 0
        if not m.any():
            return None
        w = learner.net.blocks[key].detach().numpy()
        if float(np.linalg.norm(w)) < 1e-6:
            return None
        d = _infer_target_axis(learner, slot, w)
        x_e = ep_row[0][m]
        a_e = ep_row[1][m]
        y_actual = learner.ep_base[ep_row[4]][m] + ep_row[2][m]
        y_node = learner.gamma[None, :] * x_e[:, :6] + learner._lut_lookup(x_e[:, :6], a_e)
        pred_e = learner._eval_block(x_e, w)
        p_d = pred_e[:, d]
        r_d = (y_actual - y_node)[:, d]
        act = np.abs(p_d) > self.act_thresh
        if not act.any():
            return None
        r_act = r_d[act].astype(np.float64)
        p_act = p_d[act].astype(np.float64)
        p_energy = float(np.sum(p_act ** 2))
        if p_energy < self.min_energy:
            return None
        eps = 1e-6
        alpha = float(np.sum(r_act * p_act) / (p_energy + eps))
        mse_before = float(np.mean(r_act ** 2))
        mse_after = float(np.mean((r_act - p_act) ** 2))
        return dict(
            n_act=int(len(r_act)),
            p_energy=p_energy,
            alpha=alpha,
            mse_before=mse_before,
            mse_after=mse_after,
            supports=bool(alpha >= self.on_alpha and mse_after <= self.on_ratio * (mse_before + eps)),
            contradicts=bool(alpha <= self.off_alpha and mse_after >= self.off_ratio * (mse_before + eps)),
        )

    def _trigger_epoch_shift(self, ep_num, fit_idx, trigger_slots):
        self.context_epoch += 1
        self.epoch_shift_events.append(dict(
            ep=int(ep_num),
            fit_idx=int(fit_idx),
            new_epoch=int(self.context_epoch),
            trigger_slots=[int(s) for s in sorted(trigger_slots)],
        ))
        # Scope prior context evidence to previous epoch; reset non-trigger slots to UNTESTED (NEVER delete!)
        for si, st in self.states.items():
            if not st['knowledge_exists']:
                continue
            if si not in trigger_slots:
                st['status'] = STATUS_UNTESTED
                st['p_valid'] = 0.50
                st['context_epoch'] = int(self.context_epoch)
                st['supporting_evidence'] = 0.0
                st['contradicting_evidence'] = 0.0
                st['n_active_obs_in_epoch'] = 0

    def _apply_evidence_to_slot(self, st, ev, fit_idx):
        st['supporting_evidence'] *= self.evidence_decay
        st['contradicting_evidence'] *= self.evidence_decay
        st['last_tested_fit_idx'] = int(fit_idx)
        st['last_tested_epoch'] = int(self.context_epoch)
        st['context_epoch'] = int(self.context_epoch)
        st['last_alpha'] = round(float(ev['alpha']), 4)
        st['n_active_obs_in_epoch'] += int(ev['n_act'])

        weight = float(min(ev['p_energy'] / max(self.min_energy, 1e-6), 8.0))
        if ev['supports']:
            st['supporting_evidence'] += weight
            st['total_confirmations'] += 1
        elif ev['contradicts']:
            st['contradicting_evidence'] += weight
            st['total_contradictions'] += 1
        else:
            # Ambiguous partial observation nudges gently toward alpha
            a_clip = float(np.clip(ev['alpha'], 0.0, 1.0))
            st['supporting_evidence'] += 0.35 * weight * a_clip
            st['contradicting_evidence'] += 0.35 * weight * (1.0 - a_clip)

        # Posterior p_valid from Beta(1 + sup, 1 + con)
        sup = float(st['supporting_evidence'])
        con = float(st['contradicting_evidence'])
        p_val = float((1.0 + sup) / (2.0 + sup + con))
        st['p_valid'] = round(p_val, 4)

        if ev['supports'] and p_val >= 0.65:
            st['status'] = STATUS_CONFIRMED
        elif ev['contradicts'] and p_val <= 0.35:
            st['status'] = STATUS_CONTRADICTED
        elif p_val >= 0.72:
            st['status'] = STATUS_CONFIRMED
        elif p_val <= 0.28:
            st['status'] = STATUS_CONTRADICTED
        else:
            st['status'] = STATUS_UNTESTED

    def update(self, learner, ep_num=None):
        """Incrementally update context validity strictly from new learner.fit episodes."""
        ep_num = len(learner.curves) if ep_num is None else int(ep_num)
        self.ensure_discovered(learner)
        fit_len = len(learner.fit)
        if not getattr(learner, 'use_outcome_node', False) or fit_len <= self.last_processed_fit_len:
            return

        for f_idx in range(self.last_processed_fit_len, fit_len):
            ep_row = learner.fit[f_idx]
            self.audit_fit_only_ids.append(ep_row[4])

            # 1. Gather evidence for all discovered slots in this fit episode
            ep_evs = {}
            shift_triggers = []
            for s in sorted(learner.discovered):
                si = int(s)
                ev = self._eval_slot_on_episode(learner, si, ep_row)
                if ev is None:
                    continue
                ep_evs[si] = ev
                st = self.states[si]
                if ev['p_energy'] >= self.shift_min_energy:
                    if st['status'] == STATUS_CONFIRMED and ev['contradicts']:
                        shift_triggers.append(si)
                    elif st['status'] == STATUS_CONTRADICTED and ev['supports']:
                        shift_triggers.append(si)

            # 2. If any slot strongly flipped status, advance context_epoch & scope prior contradictions
            if shift_triggers:
                self._trigger_epoch_shift(ep_num, f_idx + 1, shift_triggers)
                for si in shift_triggers:
                    st = self.states[si]
                    st['supporting_evidence'] = 0.0
                    st['contradicting_evidence'] = 0.0
                    st['n_active_obs_in_epoch'] = 0

            # 3. Apply episode evidence to every tested slot
            for si, ev in ep_evs.items():
                self._apply_evidence_to_slot(self.states[si], ev, f_idx + 1)

            # 4. Staleness decay toward UNTESTED_IN_CONTEXT for untested slots
            for si, st in self.states.items():
                if not st['knowledge_exists'] or si in ep_evs:
                    continue
                age = (f_idx + 1) - int(st['last_tested_fit_idx'])
                if age >= self.stale_fit_eps and st['status'] != STATUS_UNTESTED:
                    # Decay certainty gently without erasing knowledge
                    p_old = float(st['p_valid'])
                    p_new = 0.50 + 0.72 * (p_old - 0.50)
                    st['p_valid'] = round(p_new, 4)
                    if abs(p_new - 0.50) < 0.16:
                        st['status'] = STATUS_UNTESTED

        self.last_processed_fit_len = fit_len

    def clone_for_episode(self, learner, fresh_context=False):
        """Create an isolated episode-local copy (never mutates persistent tracker or learner).

        If fresh_context=True (e.g., agent placed in an unknown evaluation context room
        without prior episodes in that room), all existing relations start UNTESTED_IN_CONTEXT
        while preserving knowledge_exists=True.
        """
        self.ensure_discovered(learner)
        ep_tracker = deepcopy(self)
        if fresh_context:
            ep_tracker.context_epoch += 1
            for si, st in ep_tracker.states.items():
                if st['knowledge_exists']:
                    st['status'] = STATUS_UNTESTED
                    st['p_valid'] = 0.50
                    st['context_epoch'] = int(ep_tracker.context_epoch)
                    st['supporting_evidence'] = 0.0
                    st['contradicting_evidence'] = 0.0
                    st['n_active_obs_in_epoch'] = 0
        return ep_tracker

    def update_from_transition(self, learner, x_prev, prev_action, curr_action, actual):
        """Strictly blind single-transition validity update from an observed physical step.

        Used identically during Probe-Assisted verification and Closed-Loop Execution Feedback.
        Returns dict with update outcome (or None if no active relation transition occurred).
        """
        if prev_action < 0 or prev_action == curr_action or not getattr(learner, 'use_outcome_node', False):
            return None
        s = 5 + 5 * int(prev_action) + int(curr_action)
        key = str(s)
        if s not in learner.discovered or key not in learner.net.blocks:
            return None
        w = learner.net.blocks[key].detach().numpy()
        if float(np.linalg.norm(w)) < 1e-6:
            return None
        d = _infer_target_axis(learner, s, w)
        rel_d = float(learner._eval_block(x_prev[None], w)[0, d])
        if abs(rel_d) <= 0.06:
            return None
        x6 = x_prev[:6]
        y_node_d = float(
            learner.gamma[d] * x6[d]
            + learner._lut_lookup(x6[None, :], np.array([int(curr_action)]))[0, d]
        )
        act_d = float(actual[d])
        err_with = abs(act_d - (y_node_d + rel_d))
        err_without = abs(act_d - y_node_d)

        if s not in self.states:
            self.states[s] = self._init_slot(s)
        st = self.states[s]
        prev_status = st['status']
        event_kind = 'ambiguous'

        if err_without + self.ep_refute_margin < err_with and err_with > self.ep_refute_min_err:
            st['status'] = STATUS_CONTRADICTED
            st['p_valid'] = 0.05
            st['contradicting_evidence'] += 4.0
            st['total_contradictions'] += 1
            st['n_active_obs_in_epoch'] += 1
            event_kind = 'refuted'
        elif err_with + self.ep_refute_margin < err_without and err_without > self.ep_refute_min_err:
            st['status'] = STATUS_CONFIRMED
            st['p_valid'] = 0.95
            st['supporting_evidence'] += 4.0
            st['total_confirmations'] += 1
            st['n_active_obs_in_epoch'] += 1
            event_kind = 'confirmed'

        return dict(
            slot=int(s),
            d=int(d),
            rel_d=round(rel_d, 5),
            err_with=round(err_with, 5),
            err_without=round(err_without, 5),
            prev_status=prev_status,
            new_status=st['status'],
            event_kind=event_kind,
        )

    def gate_maps(self, learner):
        """Return the three explicit hypothesis gate maps derived from separated validity states."""
        self.ensure_discovered(learner)
        confirmed = {}
        non_contradicted = {}
        full = {}
        for s in sorted(learner.discovered):
            si = int(s)
            st = self.states[si]
            full[si] = 1.0
            confirmed[si] = 1.0 if st['status'] == STATUS_CONFIRMED else 0.0
            non_contradicted[si] = 0.0 if st['status'] == STATUS_CONTRADICTED else 1.0
        return confirmed, non_contradicted, full

    def summary(self, learner):
        self.ensure_discovered(learner)
        return {
            str(s): dict(
                knowledge_exists=bool(self.states[int(s)]['knowledge_exists']),
                status=self.states[int(s)]['status'],
                p_valid=float(self.states[int(s)]['p_valid']),
                context_epoch=int(self.states[int(s)]['context_epoch']),
                last_alpha=self.states[int(s)]['last_alpha'],
            )
            for s in sorted(learner.discovered)
        }
