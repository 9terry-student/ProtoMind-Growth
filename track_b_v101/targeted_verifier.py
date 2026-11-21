"""Strictly blind Targeted Active Context Verification for ProtoMind Track B v0.10.7.

Information & safety boundaries:
- Never imports worlds, experiment, evaluation, or oracle modules.
- Never reads learner.hold (fit-only evidence strictly disjoint from hold).
- Never erases or alters learned relation weights (net.blocks) or discovered_specs.
- Maintains strictly zero self-transitions across all verification policies.
- Enforces hard rolling-window and per-episode probe budgets with full action/decision logging.
"""
import numpy as np

from track_b_v101.contextual_gate import _infer_target_axis
from track_b_v101.explorer import (
    CausalExcitationExplorer,
    _NON_SELF_NEXT,
    _SEQS_1,
    _SEQS_2,
    _SEQS_3_NO_SELF,
)


class TargetedContextVerifier:
    """Tracks per-slot blind verification staleness, uncertainty, and debounced regime-shift signals.

    Operates strictly on learner.fit (never reads learner.hold) and learner.discovered_specs.
    Uses a rolling-window episode budget (max_probes_per_window per window_eps) so probing
    remains low-cost across stationary regimes while never exhausting budget before late switches.
    """

    def __init__(
        self,
        gate,
        stale_fit_eps_off=7,
        stale_fit_eps_on=9,
        act_thresh=0.05,
        min_active_margin=0.06,
        max_ep_targets=2,
        window_eps=16,
        max_probes_per_window=5,
        shift_cooldown_eps=4,
        seed=0,
    ):
        self.gate = gate
        self.stale_fit_eps_off = int(stale_fit_eps_off)
        self.stale_fit_eps_on = int(stale_fit_eps_on)
        self.act_thresh = float(act_thresh)
        self.min_active_margin = float(min_active_margin)
        self.max_ep_targets = int(max_ep_targets)
        self.window_eps = int(window_eps)
        self.max_probes_per_window = int(max_probes_per_window)
        self.shift_cooldown_eps = int(shift_cooldown_eps)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed + 10711)

        # Per-slot blind tracking state
        self.last_active_fit_len = {}
        self.last_alpha = {}
        self.uncertainty = {}
        self.needs_verify = set()
        self._last_fit_len_seen = 0
        self._last_gate_map = {}
        self._last_shift_ep = -100
        self._probe_ep_indices = []

        # Audit counters
        self.total_episodes_seen = 0
        self.shift_triggers = 0
        self.stale_triggers = 0
        self.probe_episodes = 0
        self.probe_target_assignments = 0
        self.probe_verified_hits = 0
        self.probe_actions_steered = 0
        self.probe_log = []

    def observe_after_update(self, learner, ep_num=None):
        """Update per-slot staleness, uncertainty, and debounced shift triggers strictly from learner.fit."""
        ep_num = len(learner.curves) if ep_num is None else int(ep_num)
        self.total_episodes_seen = max(self.total_episodes_seen, ep_num)
        fit_len = len(learner.fit)
        discovered = sorted(learner.discovered)
        if not discovered or not getattr(learner, 'use_outcome_node', False):
            self._last_fit_len_seen = fit_len
            return

        flipped_slots = []
        for s in discovered:
            cur_g = float(learner.slot_gate.get(s, 1.0))
            prev_g = self._last_gate_map.get(s)
            if prev_g is not None and abs(cur_g - prev_g) > 0.5:
                flipped_slots.append(s)
            self._last_gate_map[s] = cur_g
            if s not in self.last_active_fit_len:
                self.last_active_fit_len[s] = fit_len
                self.uncertainty[s] = 0.0

        verified_this_ep = set()
        contradiction_detected = False
        if fit_len > self._last_fit_len_seen and fit_len >= 1:
            e = learner.fit[-1]
            eid = e[4]
            if eid in learner.ep_base:
                gamma = learner.gamma
                for s in discovered:
                    key = str(s)
                    if key not in learner.net.blocks:
                        continue
                    w = learner.net.blocks[key].detach().numpy()
                    if float(np.linalg.norm(w)) < 1e-6:
                        continue
                    m = e[3][:, s] > 0
                    if not m.any():
                        continue
                    x_e = e[0][m]
                    a_e = e[1][m]
                    d = _infer_target_axis(learner, s, w)
                    pred_d = learner._eval_block(x_e, w)[:, d]
                    act = np.abs(pred_d) > self.act_thresh
                    if not act.any():
                        continue
                    y_actual = learner.ep_base[eid][m] + e[2][m]
                    y_node = gamma[None, :] * x_e[:, :6] + learner._lut_lookup(x_e[:, :6], a_e)
                    r_d = (y_actual - y_node)[:, d][act].astype(np.float64)
                    p_d = pred_d[act].astype(np.float64)
                    p_en = float(np.sum(p_d ** 2))
                    if p_en < 0.004:
                        continue
                    alpha_ep = float(np.sum(r_d * p_d) / (p_en + 1e-6))
                    self.last_alpha[s] = alpha_ep
                    self.last_active_fit_len[s] = fit_len
                    verified_this_ep.add(s)
                    self.needs_verify.discard(s)
                    cur_g = float(learner.slot_gate.get(s, 1.0))
                    if (cur_g >= 0.5 and alpha_ep < 0.25) or (cur_g < 0.5 and alpha_ep > 0.70):
                        contradiction_detected = True
                    if 0.25 <= alpha_ep <= 0.55:
                        self.uncertainty[s] = 0.85
                        self.needs_verify.add(s)
                    else:
                        self.uncertainty[s] = 0.05

        self._last_fit_len_seen = fit_len

        # Debounced shift trigger: only fire when a known slot flipped or contradicted and cooldown elapsed
        if (flipped_slots or contradiction_detected) and (ep_num - self._last_shift_ep >= self.shift_cooldown_eps):
            self.shift_triggers += 1
            self._last_shift_ep = ep_num
            for s in discovered:
                if s not in verified_this_ep and (fit_len - self.last_active_fit_len.get(s, 0)) >= 2:
                    self.needs_verify.add(s)
                    self.uncertainty[s] = max(self.uncertainty.get(s, 0.0), 0.75)

        # Asymmetric staleness safety net: prevents False Deactivation in ABC and residual FA in OLD
        for s in discovered:
            age = fit_len - self.last_active_fit_len.get(s, 0)
            is_off = float(learner.slot_gate.get(s, 1.0)) < 0.5
            thr = self.stale_fit_eps_off if is_off else self.stale_fit_eps_on
            if age >= thr:
                if s not in self.needs_verify:
                    self.stale_triggers += 1
                self.needs_verify.add(s)
                off_bonus = 0.20 if is_off else 0.0
                self.uncertainty[s] = min(1.0, max(self.uncertainty.get(s, 0.0), 0.50 + 0.04 * age + off_bonus))

    def _window_probes_used(self, ep_index):
        cutoff = ep_index - self.window_eps
        return sum(1 for p_ep in self._probe_ep_indices if p_ep > cutoff)

    def select_episode_targets(self, learner, obs0, ep_index):
        """Select up to max_ep_targets feasible unverified slots subject to rolling-window budget."""
        if not self.needs_verify or not getattr(learner, 'use_outcome_node', False):
            return {}
        if self._window_probes_used(ep_index) >= self.max_probes_per_window:
            return {}

        obs0 = np.asarray(obs0, dtype=np.float32)[:6]
        const_axes = learner.gamma > 0.92
        specs = getattr(learner, 'discovered_specs', {})
        fit_len = len(learner.fit)

        candidates = []
        for s in sorted(self.needs_verify):
            if s not in learner.discovered or str(s) not in learner.net.blocks:
                continue
            sp = specs.get(s)
            if sp is None:
                continue
            k = int(sp['k'])
            s_dir = float(sp['s_dir'])
            th = float(sp['th'])
            if const_axes[k]:
                margin = s_dir * float(obs0[k]) - th
                if margin <= self.min_active_margin:
                    continue
                cost_bonus = 0.25
            else:
                cost_bonus = 0.0
            age = fit_len - self.last_active_fit_len.get(s, 0)
            off_prio = 0.25 if float(learner.slot_gate.get(s, 1.0)) < 0.5 else 0.0
            score = self.uncertainty.get(s, 0.5) + 0.03 * age + off_prio + cost_bonus
            candidates.append((score, s, k, s_dir, th))

        if not candidates:
            return {}
        candidates.sort(key=lambda x: (-x[0], x[1]))
        chosen = {}
        for _, s, k, s_dir, th in candidates[:self.max_ep_targets]:
            chosen[int(s)] = dict(k=k, s_dir=s_dir, th=th, is_const=bool(const_axes[k]))
        self._probe_ep_indices.append(int(ep_index))
        self.probe_episodes += 1
        self.probe_target_assignments += len(chosen)
        self.probe_log.append(dict(ep=int(ep_index + 1), targets=sorted(chosen.keys())))
        return chosen


class TargetedVerifierExplorer(CausalExcitationExplorer):
    """MSCEP (mscep_nsp_no_chain, zero self-transitions) augmented with TargetedContextVerifier.

    Modes:
    - 'targeted': steers ONLY unverified/stale/uncertain discovered slots into their learned
      active hinge region (s_dir * x[k] > th + margin), stopping immediately upon 1 active hit.
    - 'matched_budget_random': matched-budget causal control (A4). Triggers on the exact same
      rolling-window budget & episode count, picking random discovered slots WITHOUT
      uncertainty/staleness priority and WITHOUT learned-hinge active steering.
    """

    def __init__(
        self,
        verifier,
        mode='targeted',
        seed=0,
        target_bonus=18.0,
        max_steered_steps_per_ep=4,
    ):
        super().__init__(policy='mscep_nsp_no_chain', seed=seed)
        if mode not in ('targeted', 'matched_budget_random'):
            raise ValueError(f'Unknown TargetedVerifierExplorer mode: {mode}')
        self.verifier = verifier
        self.mode = mode
        self.target_bonus = float(target_bonus)
        self.max_steered_steps_per_ep = int(max_steered_steps_per_ep)
        self._ep_targets = {}
        self._ep_steered_steps = 0
        self._ctrl_rng = np.random.default_rng(int(seed) + 9071)

    def begin_episode(self, learner, obs0, ep_index, length=16):
        super().begin_episode(learner, obs0, ep_index, length)
        self._ep_steered_steps = 0
        self._ep_targets = {}
        if self.verifier is None:
            return
        targets = self.verifier.select_episode_targets(learner, obs0, ep_index)
        if not targets:
            return
        if self.mode == 'targeted':
            self._ep_targets = targets
        else:
            disc = sorted(int(s) for s in learner.discovered if 5 <= int(s) < 30)
            if not disc:
                return
            k_pick = min(len(targets), len(disc))
            picks = self._ctrl_rng.choice(disc, size=k_pick, replace=False)
            for s in picks:
                self._ep_targets[int(s)] = dict(k=None, s_dir=None, th=None, is_const=False)

    def record_transition(self, prev_action, action, obs_before):
        super().record_transition(prev_action, action, obs_before)
        if prev_action < 0 or prev_action == action or not self._ep_targets:
            return
        s = 5 + 5 * int(prev_action) + int(action)
        if s not in self._ep_targets:
            return
        info = self._ep_targets[s]
        x6 = np.asarray(obs_before, dtype=np.float32)[:6]
        if self.mode == 'targeted':
            if info['s_dir'] * float(x6[info['k']]) > info['th'] + self.verifier.min_active_margin:
                del self._ep_targets[s]
                self.verifier.probe_verified_hits += 1
        else:
            del self._ep_targets[s]
            self.verifier.probe_verified_hits += 1

    def _target_verification_bonus(self, slots, states):
        bonus = np.zeros(len(slots), dtype=np.float32)
        if not self._ep_targets or self._ep_steered_steps >= self.max_steered_steps_per_ep:
            return bonus
        for s_tgt, info in self._ep_targets.items():
            m = (slots == s_tgt)
            if not m.any():
                continue
            if self.mode == 'targeted':
                k = info['k']
                s_dir = info['s_dir']
                th = info['th']
                margin = s_dir * states[m, k] - th
                active = margin > self.verifier.min_active_margin
                if active.any():
                    idx_m = np.flatnonzero(m)[active]
                    bonus[idx_m] += self.target_bonus * (1.0 + 0.5 * np.minimum(margin[active], 0.6))
            else:
                bonus[m] += self.target_bonus
        return bonus

    def choose_action(self, learner, obs, prev_action, step, length=16):
        if not self._ep_targets or self._ep_steered_steps >= self.max_steered_steps_per_ep:
            return super().choose_action(learner, obs, prev_action, step, length)
        use_node = bool(getattr(learner, 'use_outcome_node', False))
        if not use_node:
            return super().choose_action(learner, obs, prev_action, step, length)

        x_cur = np.asarray(obs, dtype=np.float32)[:6]
        remaining = length - step
        horizon = min(3, remaining)
        if horizon == 1:
            seqs = _NON_SELF_NEXT[int(prev_action)][:, None] if prev_action >= 0 else _SEQS_1
        elif horizon == 2:
            seqs = np.asarray(
                [s for s in _SEQS_2 if s[0] != s[1] and (prev_action < 0 or s[0] != prev_action)],
                dtype=np.int64,
            )
        else:
            seqs = _SEQS_3_NO_SELF[_SEQS_3_NO_SELF[:, 0] != int(prev_action)] if prev_action >= 0 else _SEQS_3_NO_SELF

        n_seq = len(seqs)
        x_state = np.repeat(x_cur[None, :], n_seq, axis=0)
        prev_cur = np.full(n_seq, int(prev_action), dtype=np.int64)
        best_peak = np.zeros(n_seq, dtype=np.float32)
        sum_bonus = np.zeros(n_seq, dtype=np.float32)
        verify_peak = np.zeros(n_seq, dtype=np.float32)
        seen_slots = []

        for tau in range(horizon):
            act_tau = seqs[:, tau]
            slot_tau = np.where(prev_cur >= 0, 5 + 5 * prev_cur + act_tau, 0)
            pk_tau, bs_tau = self._score_slot_states(slot_tau, x_state)
            vb_tau = self._target_verification_bonus(slot_tau, x_state)
            if seen_slots:
                dup = np.zeros(n_seq, dtype=bool)
                for prev_s in seen_slots:
                    dup |= (slot_tau == prev_s) & (slot_tau >= 5)
                pk_tau = np.where(dup, 0.10 * pk_tau, pk_tau)
                bs_tau = np.where(dup, 0.10 * bs_tau, bs_tau)
            seen_slots.append(slot_tau)
            disc_tau = float(self.discount ** tau)
            best_peak = np.maximum(best_peak, disc_tau * (pk_tau + bs_tau))
            sum_bonus += disc_tau * (0.20 * pk_tau + 0.50 * bs_tau)
            verify_peak = np.maximum(verify_peak, disc_tau * vb_tau)
            x_state = self._predict_step(learner, x_state, act_tau, prev_cur)
            prev_cur = act_tau

        if remaining > horizon:
            next_acts = _NON_SELF_NEXT[prev_cur]
            term_slots = (5 + 5 * prev_cur[:, None] + next_acts).reshape(-1)
            term_x = np.repeat(x_state, 4, axis=0)
            pk_t, bs_t = self._score_slot_states(term_slots, term_x)
            vb_t = self._target_verification_bonus(term_slots, term_x).reshape(n_seq, 4)
            pk_t = pk_t.reshape(n_seq, 4)
            bs_t = bs_t.reshape(n_seq, 4)
            if seen_slots:
                t_slots_2d = term_slots.reshape(n_seq, 4)
                dup_t = np.zeros((n_seq, 4), dtype=bool)
                for prev_s in seen_slots:
                    dup_t |= (t_slots_2d == prev_s[:, None]) & (t_slots_2d >= 5)
                pk_t = np.where(dup_t, 0.10 * pk_t, pk_t)
                bs_t = np.where(dup_t, 0.10 * bs_t, bs_t)
            disc_h = float(self.discount ** horizon)
            best_peak = np.maximum(best_peak, disc_h * np.max(pk_t + bs_t, axis=1))
            sum_bonus += disc_h * np.max(0.20 * pk_t + 0.50 * bs_t, axis=1)
            verify_peak = np.maximum(verify_peak, disc_h * np.max(vb_t, axis=1))

        base_total = best_peak + sum_bonus
        full_total = base_total + verify_peak + self.rng.uniform(0.0, 1e-4, size=n_seq).astype(np.float32)
        best_idx = int(np.argmax(full_total))
        base_idx = int(np.argmax(base_total))
        a_chosen = int(seqs[best_idx, 0])
        if a_chosen != int(seqs[base_idx, 0]) and float(verify_peak[best_idx]) > 0.0:
            self._ep_steered_steps += 1
            self.verifier.probe_actions_steered += 1
        return a_chosen
