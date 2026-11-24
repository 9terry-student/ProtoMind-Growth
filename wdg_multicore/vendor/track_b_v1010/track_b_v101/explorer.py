"""Blind Multi-Step Causal Excitation Planner (MSCEP) for active relation discovery.

Strictly blind: never imports worlds, experiment, evaluation, or environment modules,
and never accepts truth, regime, phase, or oracle arguments. Uses only numeric
observations, anonymous action indices, and the learner's own fit-only learned dynamics
(gamma, node_lut, and live discovered sparse relation blocks).
"""
from itertools import product
import numpy as np


_SEQS_1 = np.asarray([[a] for a in range(5)], dtype=np.int64)
_SEQS_2 = np.asarray(list(product(range(5), repeat=2)), dtype=np.int64)
_SEQS_3 = np.asarray(list(product(range(5), repeat=3)), dtype=np.int64)
_SEQS_3_NO_SELF = np.asarray(
    [seq for seq in product(range(5), repeat=3) if seq[1] != seq[0] and seq[2] != seq[1]],
    dtype=np.int64,
)
_NON_SELF_NEXT = np.asarray([[b for b in range(5) if b != a] for a in range(5)], dtype=np.int64)
_NON_SELF_MASK = np.zeros(30, dtype=bool)
for _s in range(5, 30):
    if (_s - 5) // 5 != (_s - 5) % 5:
        _NON_SELF_MASK[_s] = True

_LEVELS = np.asarray([0.20, 0.32, 0.44, 0.56], dtype=np.float32)
_BAND_WEIGHTS = np.asarray([0.60, 1.80, 4.00, 7.00], dtype=np.float32)
_TARGET_QUOTA = 4.0

POLICIES = (
    'passive_random',
    'balanced_pair_explore',
    'mscep_t1_only',
    'mscep_no_self_pump',
    'mscep_no_chain',
    'mscep_no_surprise',
    'mscep_full',
    'mscep_nsp_no_chain',
    'mscep_nsp_no_surprise',
    'mscep_nsp_one_sided',
)


def _extract_live_relations(learner, recent_fit_n=6):
    """Identify which previously discovered relations are currently active on recent fit episodes."""
    if not getattr(learner, 'use_outcome_node', False):
        return {}
    discovered = getattr(learner, 'discovered', None)
    if not discovered:
        return {}
    recent = learner.fit[-recent_fit_n:]
    if len(recent) < 2:
        return {}
    live = {}
    gamma = learner.gamma
    for slot in sorted(discovered):
        key = str(slot)
        if key not in learner.net.blocks:
            continue
        w = learner.net.blocks[key].detach().numpy()
        if float(np.linalg.norm(w)) < 1e-6:
            continue
        xs, res_list = [], []
        for e in recent:
            m = e[3][:, slot] > 0
            if not m.any():
                continue
            eid = e[4]
            if eid not in learner.ep_base:
                continue
            x_e = e[0][m]
            a_e = e[1][m]
            y_actual = learner.ep_base[eid][m] + e[2][m]
            y_node = gamma[None, :] * x_e[:, :6] + learner._lut_lookup(x_e[:, :6], a_e)
            xs.append(x_e)
            res_list.append(y_actual - y_node)
        if not xs:
            continue
        x_cat = np.concatenate(xs, axis=0)
        if len(x_cat) < 2:
            continue
        r_cat = np.concatenate(res_list, axis=0)
        pred = learner._eval_block(x_cat, w)
        if float(np.max(np.abs(pred))) <= 0.05:
            continue
        mse_before = float(np.mean(r_cat ** 2))
        mse_after = float(np.mean((r_cat - pred) ** 2))
        if mse_before > 0.0005 and mse_after < 0.45 * mse_before:
            live[int(slot)] = w.astype(np.float32, copy=True)
    return live


def _compute_unexplained_peaks(learner, recent_fit):
    """Compute max unexplained node-baseline residual per undiscovered slot on recent fit episodes."""
    peaks = np.zeros(30, dtype=np.float32)
    if not getattr(learner, 'use_outcome_node', False) or not recent_fit:
        return peaks
    discovered = getattr(learner, 'discovered', {})
    gamma = learner.gamma
    for e in recent_fit:
        eid = e[4]
        if eid not in learner.ep_base:
            continue
        x_e = e[0][:, :6]
        a_e = e[1]
        rt = e[3]
        y_actual = learner.ep_base[eid] + e[2]
        y_node = gamma[None, :] * x_e + learner._lut_lookup(x_e, a_e)
        res_abs = np.max(np.abs(y_actual - y_node), axis=1)
        for s in range(5, 30):
            if not _NON_SELF_MASK[s] or s in discovered:
                continue
            m = rt[:, s] > 0
            if m.any():
                val = float(np.max(res_abs[m]))
                if val > peaks[s]:
                    peaks[s] = val
    return peaks


def _eval_hinge_batch(x6, w):
    """Fast vectorized evaluation of a single sparse hinge block w (19, 6) on x6 (N, 6)."""
    x_exp = x6[:, :, None]
    shift = w[13:19, :][None, :, :]
    pos_act = np.maximum(x_exp + shift, 0.0)
    neg_act = np.maximum(-x_exp + shift, 0.0)
    return (w[0:1, :] + (w[1:7, :][None] * pos_act + w[7:13, :][None] * neg_act).sum(axis=1)).astype(np.float32)


class CausalExcitationExplorer:
    """Blind receding-horizon Multi-Step Causal Excitation Planner (MSCEP).

    Operates strictly on fit-only learner state (never reads learner.hold).
    Uses MAX-dominated multi-step lookahead (H=3 + 1-step terminal slot evaluation),
    quota-capped symmetric two-sided tail excitation deficits, constructive self-transition
    pumping, live discovered-relation chaining, and blind unexplained-residual surprise focus.
    """

    def __init__(self, policy='mscep_full', seed=0, window_fit=12, discount=0.92):
        if policy not in POLICIES:
            raise ValueError(f'Unknown exploration policy: {policy}')
        self.policy = policy
        self.seed = int(seed)
        self.window_fit = int(window_fit)
        self.discount = float(discount)
        self.rng = np.random.default_rng(self.seed + 131)
        self._euler = [0, 1, 2, 3, 4, 0, 2, 4, 1, 3, 0, 3, 1, 4, 2, 0, 4, 3, 2, 1]
        self._reset_episode_state()

    def _reset_episode_state(self):
        self.ep_vis = np.zeros(30, dtype=np.int32)
        self.ep_max_pos = np.full((30, 6), -10.0, dtype=np.float32)
        self.ep_max_neg = np.full((30, 6), -10.0, dtype=np.float32)
        self.pos_def = None
        self.neg_def = None
        self.vis_def = None
        self.const_axes = np.zeros(6, dtype=bool)
        self.live_relations = {}
        self.ep_actions_plan = None

    def begin_episode(self, learner, obs0, ep_index, length=16):
        """Prepare fit-only excitation deficit tables at episode start (t=0)."""
        self._reset_episode_state()
        obs0 = np.asarray(obs0, dtype=np.float32)[:6]

        if self.policy == 'passive_random':
            ep_rng = np.random.default_rng(self.seed + 1000 + ep_index * 53 + 97)
            self.ep_actions_plan = ep_rng.integers(5, size=length)
            return

        if self.policy == 'balanced_pair_explore':
            ep_rng = np.random.default_rng(self.seed + 1000 + ep_index * 53 + 97)
            shift = (ep_index * 7) % 20
            perm = ep_rng.permutation(5) if (ep_index % 8 >= 4) else np.arange(5)
            seq_idx = [(self._euler[(shift + t) % 20] + (ep_index % 5)) % 5 for t in range(length)]
            actions = [int(perm[seq_idx[0]])]
            for t in range(1, length):
                cand = int(perm[seq_idx[t]])
                if cand == actions[-1]:
                    cand = (cand + 1) % 5
                actions.append(cand)
            self.ep_actions_plan = np.asarray(actions, dtype=np.int64)
            return

        # MSCEP family: compute fit-only excitation deficit tables
        fit_list = getattr(learner, 'fit', [])
        recent_fit = fit_list[-self.window_fit:]
        discovered = getattr(learner, 'discovered', {})
        specs = getattr(learner, 'discovered_specs', {})
        use_surprise = self.policy in (
            'mscep_full', 'mscep_no_chain', 'mscep_no_self_pump',
            'mscep_nsp_no_chain', 'mscep_nsp_one_sided',
        )
        unexplained = _compute_unexplained_peaks(learner, recent_fit[-9:]) if use_surprise else np.zeros(30, dtype=np.float32)

        slot_priority = np.zeros(30, dtype=np.float32)
        for s in range(5, 30):
            if not _NON_SELF_MASK[s]:
                continue
            if s not in discovered:
                if unexplained[s] > 0.085:
                    # Undiscovered slot already showing unexplained causal residual -> focus two-sided pumping
                    slot_priority[s] = 2.8
                else:
                    slot_priority[s] = 1.0
            else:
                sp = specs.get(s)
                if sp is not None and sp.get('fit_active', 0) >= 4 and sp.get('fit_inactive', 0) >= 2:
                    slot_priority[s] = 0.08
                else:
                    slot_priority[s] = 0.45

        vis_count = np.zeros(30, dtype=np.float32)
        pos_count = np.zeros((30, 6, len(_LEVELS)), dtype=np.float32)
        neg_count = np.zeros((30, 6, len(_LEVELS)), dtype=np.float32)

        n_rec = len(recent_fit)
        for idx_e, e in enumerate(recent_fit):
            decay = float(0.92 ** (n_rec - 1 - idx_e))
            rt = e[3]
            x_e = e[0][:, :6]
            for s in range(5, 30):
                if not _NON_SELF_MASK[s]:
                    continue
                m = rt[:, s] > 0
                if not m.any():
                    continue
                vis_count[s] += decay
                x_s = x_e[m]
                max_p = np.max(x_s, axis=0)
                max_n = np.max(-x_s, axis=0)
                pos_count[s] += decay * (max_p[:, None] > _LEVELS[None, :])
                neg_count[s] += decay * (max_n[:, None] > _LEVELS[None, :])

        # Quota-capped deficit: once a (slot, axis, polarity, band) reaches TARGET_QUOTA recent episodes,
        # its deficit drops cleanly to 0 so hard-to-excite intermediate axes get undivided attention.
        pos_rem = np.maximum(0.0, (_TARGET_QUOTA - pos_count) / _TARGET_QUOTA) ** 1.5
        neg_rem = np.maximum(0.0, (_TARGET_QUOTA - neg_count) / _TARGET_QUOTA) ** 1.5

        self.pos_def = (slot_priority[:, None, None] * _BAND_WEIGHTS[None, None, :] * pos_rem).astype(np.float32)
        self.neg_def = (slot_priority[:, None, None] * _BAND_WEIGHTS[None, None, :] * neg_rem).astype(np.float32)
        if self.policy == 'mscep_nsp_one_sided':
            self.neg_def[:] = 0.0
        self.vis_def = (slot_priority * 0.60 * np.maximum(0.0, (5.0 - vis_count) / 5.0)).astype(np.float32)

        use_node = bool(getattr(learner, 'use_outcome_node', False))
        if use_node:
            self.const_axes = (learner.gamma > 0.92)
            # Boost rare extreme-driver episodes on constant axes so they are never wasted
            for k in np.flatnonzero(self.const_axes):
                if abs(float(obs0[k])) > 0.38:
                    self.pos_def[:, k, 2:] *= 2.0
                    self.neg_def[:, k, 2:] *= 2.0
        else:
            self.const_axes = np.zeros(6, dtype=bool)

        if self.policy in (
            'mscep_full', 'mscep_no_self_pump', 'mscep_no_surprise',
            'mscep_nsp_no_surprise', 'mscep_nsp_one_sided',
        ) and use_node:
            self.live_relations = _extract_live_relations(learner, recent_fit_n=6)
        else:
            self.live_relations = {}

    def record_transition(self, prev_action, action, obs_before):
        """Update within-episode visitation state after taking an action."""
        if prev_action >= 0 and prev_action != action:
            s = 5 + 5 * int(prev_action) + int(action)
            x6 = np.asarray(obs_before, dtype=np.float32)[:6]
            self.ep_vis[s] += 1
            self.ep_max_pos[s] = np.maximum(self.ep_max_pos[s], x6)
            self.ep_max_neg[s] = np.maximum(self.ep_max_neg[s], -x6)

    def _score_slot_states(self, slots, states):
        """Vectorized symmetric two-sided tail excitation score for batch (N,) slots and (N, 6) states.

        Returns (peak_score, base_score) where peak_score captures high-leverage tail excitation
        and base_score captures baseline visit diversity.
        """
        valid = _NON_SELF_MASK[slots]
        peak_scores = np.zeros(len(slots), dtype=np.float32)
        base_scores = np.zeros(len(slots), dtype=np.float32)
        if not valid.any():
            return peak_scores, base_scores

        v_idx = np.flatnonzero(valid)
        s_v = slots[v_idx]
        x_v = states[v_idx]  # (M, 6)

        vis_v = self.ep_vis[s_v]  # (M,)
        ep_p = self.ep_max_pos[s_v]  # (M, 6)
        ep_n = self.ep_max_neg[s_v]  # (M, 6)

        # Within-episode novelty multiplier per (M, 6)
        new_p = x_v > (ep_p + 0.04)
        new_n = (-x_v) > (ep_n + 0.04)
        rep_mult = np.where(vis_v < 2, 0.08, 0.01).astype(np.float32)[:, None]
        mult_p = np.where(new_p, 1.0, rep_mult).astype(np.float32)
        mult_n = np.where(new_n, 1.0, rep_mult).astype(np.float32)

        if self.const_axes.any():
            first_visit = (vis_v == 0).astype(np.float32)[:, None]
            mult_p[:, self.const_axes] = first_visit
            mult_n[:, self.const_axes] = first_visit

        # Positive tail excitation across bands + smooth excess push
        diff_p = x_v[:, :, None] - _LEVELS[None, None, :]  # (M, 6, L)
        hit_p = (diff_p > 0.0).astype(np.float32)
        exc_p = np.maximum(diff_p, 0.0)
        gain_p = ((hit_p + 0.80 * exc_p) * self.pos_def[s_v]).sum(axis=2)  # (M, 6)

        # Negative tail excitation across bands + smooth excess push
        diff_n = (-x_v)[:, :, None] - _LEVELS[None, None, :]
        hit_n = (diff_n > 0.0).astype(np.float32)
        exc_n = np.maximum(diff_n, 0.0)
        gain_n = ((hit_n + 0.80 * exc_n) * self.neg_def[s_v]).sum(axis=2)  # (M, 6)

        # Peak score focuses on the strongest newly excited tail axis (prevents dilution across saturated axes)
        axis_gains = gain_p * mult_p + gain_n * mult_n  # (M, 6)
        peak_scores[v_idx] = np.max(axis_gains, axis=1) + 0.25 * np.sum(axis_gains, axis=1)
        base_scores[v_idx] = self.vis_def[s_v] * np.where(vis_v == 0, 1.0, 0.03).astype(np.float32)
        return peak_scores, base_scores

    def _predict_step(self, learner, x_batch, actions, prev_actions):
        """Blind vectorized 1-step forward rollout using learned gamma, node_lut, and live relations."""
        y = learner.gamma[None, :] * x_batch + learner._lut_lookup(x_batch, actions)
        if self.live_relations:
            slots = np.where(prev_actions >= 0, 5 + 5 * prev_actions + actions, 0)
            for s_live, w_live in self.live_relations.items():
                m = (slots == s_live)
                if m.any():
                    y[m] += _eval_hinge_batch(x_batch[m], w_live)
        return y.astype(np.float32)

    def choose_action(self, learner, obs, prev_action, step, length=16):
        """Select next action at step `step` strictly from blind observations and fit-only learner."""
        if self.policy in ('passive_random', 'balanced_pair_explore'):
            return int(self.ep_actions_plan[step])

        x_cur = np.asarray(obs, dtype=np.float32)[:6]
        remaining = length - step
        use_node = bool(getattr(learner, 'use_outcome_node', False))

        # Cold-start fallback before learner has fitted node dynamics
        if not use_node:
            if prev_action < 0:
                return int(self.rng.integers(5))
            cands = _NON_SELF_NEXT[int(prev_action)]
            slots = 5 + 5 * int(prev_action) + cands
            pk, bs = self._score_slot_states(slots, np.repeat(x_cur[None, :], len(cands), axis=0))
            sc = pk + bs + self.rng.uniform(0.0, 1e-4, size=len(cands)).astype(np.float32)
            return int(cands[int(np.argmax(sc))])

        # Ablation: mscep_t1_only (reset-state 2-step lookahead at t=0 only; 1-step myopic non-self for t>=1)
        if self.policy == 'mscep_t1_only':
            if step == 0 and remaining >= 2:
                seqs = np.asarray([s for s in _SEQS_2 if s[0] != s[1]], dtype=np.int64)
                x0 = np.repeat(x_cur[None, :], len(seqs), axis=0)
                x1 = self._predict_step(learner, x0, seqs[:, 0], np.full(len(seqs), -1, dtype=np.int64))
                s1 = 5 + 5 * seqs[:, 0] + seqs[:, 1]
                pk, bs = self._score_slot_states(s1, x1)
                total = pk + bs + self.rng.uniform(0.0, 1e-4, size=len(seqs)).astype(np.float32)
                return int(seqs[int(np.argmax(total)), 0])
            cands = _NON_SELF_NEXT[int(prev_action)] if prev_action >= 0 else np.arange(5, dtype=np.int64)
            slots = np.where(prev_action >= 0, 5 + 5 * int(prev_action) + cands, 0)
            pk, bs = self._score_slot_states(slots, np.repeat(x_cur[None, :], len(cands), axis=0))
            sc = pk + bs + self.rng.uniform(0.0, 1e-4, size=len(cands)).astype(np.float32)
            return int(cands[int(np.argmax(sc))])

        # Multi-step rollout policies: mscep_full, mscep_no_chain, mscep_no_self_pump, mscep_no_surprise, and nsp ablations
        no_self = self.policy in (
            'mscep_no_self_pump', 'mscep_nsp_no_chain', 'mscep_nsp_no_surprise', 'mscep_nsp_one_sided',
        )
        horizon = min(3, remaining)
        if horizon == 1:
            seqs = _NON_SELF_NEXT[int(prev_action)][:, None] if (no_self and prev_action >= 0) else _SEQS_1
        elif horizon == 2:
            if no_self:
                seqs = np.asarray(
                    [s for s in _SEQS_2 if s[0] != s[1] and (prev_action < 0 or s[0] != prev_action)],
                    dtype=np.int64,
                )
            else:
                seqs = _SEQS_2
        else:
            if no_self:
                if prev_action >= 0:
                    seqs = _SEQS_3_NO_SELF[_SEQS_3_NO_SELF[:, 0] != int(prev_action)]
                else:
                    seqs = _SEQS_3_NO_SELF
            else:
                seqs = _SEQS_3

        n_seq = len(seqs)
        x_state = np.repeat(x_cur[None, :], n_seq, axis=0)
        prev_cur = np.full(n_seq, int(prev_action), dtype=np.int64)
        best_peak = np.zeros(n_seq, dtype=np.float32)
        sum_bonus = np.zeros(n_seq, dtype=np.float32)
        seen_slots = []

        for tau in range(horizon):
            act_tau = seqs[:, tau]
            slot_tau = np.where(prev_cur >= 0, 5 + 5 * prev_cur + act_tau, 0)
            pk_tau, bs_tau = self._score_slot_states(slot_tau, x_state)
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
            x_state = self._predict_step(learner, x_state, act_tau, prev_cur)
            prev_cur = act_tau

        # Exact 1-step terminal slot evaluation (gives effective H=4 lookahead at H=3 cost)
        if remaining > horizon:
            next_acts = _NON_SELF_NEXT[prev_cur]  # (N, 4)
            term_slots = (5 + 5 * prev_cur[:, None] + next_acts).reshape(-1)
            term_x = np.repeat(x_state, 4, axis=0)
            pk_t, bs_t = self._score_slot_states(term_slots, term_x)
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

        total = best_peak + sum_bonus + self.rng.uniform(0.0, 1e-4, size=n_seq).astype(np.float32)
        best_idx = int(np.argmax(total))
        return int(seqs[best_idx, 0])
