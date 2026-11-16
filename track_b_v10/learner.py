"""Learner consumes only numeric histories, anonymous actions and observations.

Frozen inherited cells route residual experts. Candidate pair additions are gated
on episode-disjoint observations, fit with observation-state conditioned sparse
basis selection, preserved in an active-episode relational bank across regimes,
and rolled out via multi-step state-shift propagation. No task/regime identifier
or oracle is accepted.
"""
import hashlib
from time import perf_counter
import numpy as np
import torch
from torch import nn
from track_b_origin.representation import advance
from track_b_v05.core import features
from track_b_v05.planning import Prediction

CONDITIONS = (
    'fixed',
    'neural',
    'neural_small',
    'static',
    'v09_growth',
    'v09_all_pairs',
    'v09_no_gate',
    'growth',
    'all_pairs',
    'no_gate',
    'no_preserve',
    'no_cond_fit',
    'no_chain_rollout',
    'no_relations',
    'no_plan_use',
)

V09_CONDITIONS = ('neural', 'neural_small', 'static', 'v09_growth', 'v09_all_pairs', 'v09_no_gate')
V10_CONDITIONS = ('growth', 'all_pairs', 'no_gate', 'no_preserve', 'no_cond_fit', 'no_chain_rollout', 'no_relations', 'no_plan_use')


class Dense(nn.Module):
    # 33*85+85+85*6+6+20 = 3426 trainable coefficients.
    def __init__(self, parameters=3426):
        super().__init__()
        width = (parameters - 6) // 40
        extra = parameters - (40 * width + 6)
        self.scale = nn.Parameter(torch.ones(min(extra, 33)))
        self.output_scale = nn.Parameter(torch.ones(max(0, extra - 33)))
        self.net = nn.Sequential(nn.Linear(33, width), nn.SiLU(), nn.Linear(width, 6))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, a):
        z = torch.cat((x, nn.functional.one_hot(a, 5).float()), -1)
        n = len(self.scale)
        m = len(self.output_scale)
        result = self.net(torch.cat((z[:, :n] * self.scale, z[:, n:]), -1))
        return torch.cat((result[:, :m] * self.output_scale, result[:, m:]), -1)


class Sparse(nn.Module):
    def __init__(self, slots):
        super().__init__()
        self.blocks = nn.ParameterDict({str(s): nn.Parameter(torch.zeros(19, 6)) for s in sorted(slots)})
        self.bias = nn.Parameter(torch.zeros(6))

    def add(self, s):
        if str(s) not in self.blocks:
            self.blocks[str(s)] = nn.Parameter(torch.zeros(19, 6))

    def forward(self, f, route):
        # All conditions evaluate 30 slots: same padded contraction work, real active allocation differs.
        zero = torch.zeros(19, 6)
        weights = torch.stack([self.blocks[str(s)] if str(s) in self.blocks else zero for s in range(30)])
        eff_w = torch.matmul(route, weights.reshape(30, 114)).reshape(-1, 19, 6)
        return torch.einsum('nf,nfo->no', f, eff_w) + self.bias


class Learner:
    def __init__(self, condition, model, cells, edges, seed):
        if condition not in CONDITIONS:
            raise ValueError(condition)
        self.condition = condition
        self.base = Prediction(model, cells, edges)
        self.cells = tuple(cells)
        self.map = {c.identity: c.action for c in cells}
        self.initial_slots = set(range(5)) | {5 + self.map[e.source[0]] * 5 + self.map[e.target[0]] for e in edges}
        if condition == 'no_relations':
            self.initial_slots = set(range(5))
        slots = set(range(30)) if condition in ('v09_all_pairs', 'all_pairs') else set(self.initial_slots)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.neural = condition in ('neural', 'neural_small')
        self.v10_mode = condition in V10_CONDITIONS
        self.use_chain_rollout = condition in ('growth', 'all_pairs', 'no_gate', 'no_preserve', 'no_cond_fit')
        self.net = Dense(6 + 114 * len(slots) if condition == 'neural_small' else 3426) if self.neural else Sparse(slots)
        self.sgd_head = Sparse(slots) if self.v10_mode else None
        self.initial_parameters = sum(p.numel() for p in self.net.parameters())
        target_params = self.sgd_head.parameters() if self.v10_mode else self.net.parameters()
        self.optimizer = torch.optim.Adam(target_params, lr=.006)
        self.fit = []
        self.hold = []
        self.events = []
        self.curves = []
        self.updates = 0
        self.train_rows = 0
        self.predict_rows = 0
        self.train_seconds = 0.
        self.gate_rows = 0
        self.knowledge = []
        self.discovered = {}
        self.active_ep_bank = {}
        self.slot_gate = {}
        self.ep_base = {}
        self.use_outcome_node = False
        self.node_bank_x = {act: np.zeros((0, 6), dtype=np.float32) for act in range(5)}
        self.node_bank_r = {act: np.zeros((0, 6), dtype=np.float32) for act in range(5)}
        self.node_lut = np.zeros((5, 4097, 6), dtype=np.float32)
        self.gamma = np.array([1., .35, .16, .32, .22, .38], dtype=np.float32)
        self.plan_delta = np.zeros(6, dtype=np.float32)

    def prepare(self, x, a, source):
        base, target, _ = self.base.predict(x, a, source)
        target_action = np.asarray([self.map.get(int(t), int(v)) for t, v in zip(target, a)])
        prior = np.asarray([self.map.get(int(s), -1) for s in source])
        route = np.zeros((len(a), 30), np.float32)
        route[np.arange(len(a)), target_action] = 1
        valid = prior >= 0
        route[np.flatnonzero(valid), 5 + 5 * prior[valid] + target_action[valid]] = 1
        return base, target, route

    def _lut_lookup(self, x_obs, act_arr):
        pos = np.clip((x_obs[:, 0] + 2.5) * (4096.0 / 5.0), 0.0, 4095.999).astype(np.float32)
        idx = pos.astype(np.int32)
        frac = (pos - idx)[:, None]
        return ((1.0 - frac) * self.node_lut[act_arr, idx] + frac * self.node_lut[act_arr, idx + 1]).astype(np.float32)

    def node_correction(self, x_obs, act_arr, base_pred=None, planning=False):
        if not self.v10_mode:
            return np.zeros((len(act_arr), 6), dtype=np.float32)
        g_val = self._lut_lookup(x_obs, act_arr)
        if self.use_outcome_node and base_pred is not None and (not planning or self.use_chain_rollout):
            y_node = self.gamma[None, :] * x_obs[:, :6] + g_val
            return (y_node - base_pred).astype(np.float32)
        return g_val

    def correction(self, x, a, route, planning=False, base_pred=None):
        if self.neural:
            return self.net(torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(a, dtype=torch.long))
        f_t = torch.as_tensor(features(x), dtype=torch.float32)
        if not self.v10_mode:
            return self.net(f_t, torch.as_tensor(route))
        gated_route = route.copy()
        if not planning and self.condition != 'no_preserve':
            for s_idx in range(5, 30):
                if s_idx not in self.initial_slots and s_idx in self.slot_gate:
                    gated_route[:, s_idx] *= self.slot_gate[s_idx]
        rel_corr = self.net(f_t, torch.as_tensor(gated_route))
        n_corr = torch.as_tensor(
            self.node_correction(x[:, :6], np.asarray(a), base_pred=base_pred, planning=planning),
            dtype=torch.float32,
        )
        return rel_corr + n_corr

    def predict(self, x, a, source, planning=False):
        base, target, route = self.prepare(x, a, source)
        self.predict_rows += len(a)
        if self.condition == 'fixed' or (planning and self.condition == 'no_plan_use'):
            if planning and len(a) == 1:
                self.plan_delta = np.zeros(6, dtype=np.float32)
            return base, target
        if planning and len(a) == 1 and self.use_chain_rollout:
            if int(source[0]) < 0 or np.all(x[0, 18:23] == 0):
                self.plan_delta = np.zeros(6, dtype=np.float32)
            h_b = x.copy()
            if np.linalg.norm(self.plan_delta) > 0:
                h_b[0, :6] -= self.plan_delta
            base_b, target_b, route_b = self.prepare(h_b, a, source)
            n_corr = self.node_correction(h_b[:, :6], np.asarray(a), base_pred=base_b, planning=True)
            f_c = torch.as_tensor(features(x), dtype=torch.float32)
            rel_route = route_b.copy()
            rel_route[:, :5] = 0
            with torch.no_grad():
                rel_d = (self.net(f_c, torch.as_tensor(rel_route)) - self.net.bias).numpy()[0]
            self.plan_delta = self.plan_delta * self.gamma + rel_d
            pred_single = (base_b + n_corr + self.plan_delta[None, :]).astype(np.float32)
            return pred_single, target_b
        with torch.no_grad():
            corr = self.correction(x, a, route, planning=planning, base_pred=base).numpy()
        return (base + corr).astype(np.float32), target

    def rollout_sequences(self, history, seq, source=-1):
        if int(source) < 0 or np.all(history[18:23] == 0):
            self.plan_delta = np.zeros(6, dtype=np.float32)
        delta_init = self.plan_delta.copy()
        h_base = np.repeat(history[None], len(seq), axis=0)
        if np.linalg.norm(delta_init) > 0:
            h_base[:, :6] -= delta_init[None]
        s_cur = np.full(len(seq), source)
        delta_state = np.repeat(delta_init[None], len(seq), axis=0)
        pred_comp = None
        for act in seq.T:
            base_pred, s_cur, route_cur = self.prepare(h_base, act, s_cur)
            self.predict_rows += len(act)
            n_corr = self.node_correction(h_base[:, :6], act, base_pred=base_pred, planning=True)
            base_step = base_pred + n_corr
            x_comp = h_base.copy()
            x_comp[:, :6] += delta_state
            f_comp = torch.as_tensor(features(x_comp), dtype=torch.float32)
            rel_route = route_cur.copy()
            rel_route[:, :5] = 0
            with torch.no_grad():
                rel_delta = (self.net(f_comp, torch.as_tensor(rel_route)) - self.net.bias).numpy()
            delta_state = delta_state * self.gamma[None, :] + rel_delta
            pred_comp = (base_step + delta_state).astype(np.float32)
            h_base = advance(h_base, act, base_step)
        return pred_comp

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
        self.curves.append(dict(episode=len(self.curves), mse=err, rows=len(a), novel=bool(err > max(.002, 2 * reference))))
        row = (x, a, y - base, route, episode.identity)
        (self.hold if len(self.curves) % 4 == 0 else self.fit).append(row)
        if self.condition == 'fixed':
            return
        began = perf_counter()
        if len(self.curves) % 4 == 0:
            self.grow()
        # Identical 8x32 sampled rows and updates for every trainable condition.
        if self.fit:
            pool = self.fit[-12:] if self.condition == 'no_preserve' else self.fit
            recent = self.fit[-6:]
            for _ in range(8):
                rows = []
                for j in range(32):
                    choices = recent if j < 16 else pool
                    ep = choices[int(self.rng.integers(len(choices)))]
                    i = int(self.rng.integers(len(ep[1])))
                    rows.append((ep[0][i], ep[1][i], ep[2][i], ep[3][i]))
                bx, ba, by, br = map(np.asarray, zip(*rows))
                if self.v10_mode:
                    pred_sgd = self.sgd_head(torch.as_tensor(features(bx), dtype=torch.float32), torch.as_tensor(br))
                    loss = (pred_sgd - torch.as_tensor(by)).square().mean()
                else:
                    loss = (self.correction(bx, ba, br) - torch.as_tensor(by)).square().mean()
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                target_params = self.sgd_head.parameters() if self.v10_mode else self.net.parameters()
                nn.utils.clip_grad_norm_(target_params, 3.)
                self.optimizer.step()
                self.updates += 1
                self.train_rows += 32
            if self.v10_mode:
                with torch.no_grad():
                    self.net.bias.copy_(1e-5 * self.sgd_head.bias.detach())
        self.train_seconds += perf_counter() - began

    def grow_v09(self):
        if not self.fit or not self.hold:
            return
        train = self.fit[-36:]
        hold = self.hold[-12:]
        x, a, y, r = map(np.concatenate, zip(*(e[:4] for e in train)))
        hx, ha, hy, hr = map(np.concatenate, zip(*(e[:4] for e in hold)))
        with torch.no_grad():
            res = y - self.correction(x, a, r).numpy()
            hres = hy - self.correction(hx, ha, hr).numpy()
        f = features(x)
        hf = features(hx)
        for s in range(5, 30):
            if str(s) in self.net.blocks:
                continue
            take = r[:, s] > 0
            check = hr[:, s] > 0
            if take.sum() < 12 or check.sum() < 6:
                continue
            if sum(np.any(e[3][:, s]) for e in train) < 3 or sum(np.any(e[3][:, s]) for e in hold) < 3:
                continue
            coef = np.linalg.solve(f[take].T @ f[take] + .4 * np.eye(19), f[take].T @ res[take])
            before = float(np.square(hres[check]).mean())
            after = float(np.square(hres[check] - hf[check] @ coef).mean())
            self.gate_rows += int(take.sum() + check.sum())
            approved = self.condition == 'v09_no_gate' or before - after > max(.0002, .08 * before)
            event = dict(
                at=len(self.curves), slot=s, fit_ids=[e[4] for e in train], hold_ids=[e[4] for e in hold],
                fit_rows=int(take.sum()), hold_rows=int(check.sum()), before=before, after=after, approved=approved,
            )
            self.events.append(event)
            if approved:
                self.net.add(s)
                self.optimizer.add_param_group({'params': [self.net.blocks[str(s)]]})

    def _build_node_bank(self, all_rows, excl_slots):
        has_base = len(self.ep_base) >= 6 and all(e[4] in self.ep_base for e in all_rows)
        if has_base:
            xs, as_, ys = [], [], []
            for x_e, a_e, r_e, rt_e, eid in all_rows:
                y_e = self.ep_base[eid] + r_e
                mask = (
                    (rt_e[:, 7] == 0)
                    & (np.max(np.abs(r_e), axis=1) < 0.24)
                    & (np.max(np.abs(x_e[:, :6]), axis=1) <= 0.82)
                )
                for s_ex in excl_slots:
                    mask &= (rt_e[:, s_ex] == 0)
                if mask.any():
                    xs.append(x_e[mask, :6])
                    as_.append(a_e[mask])
                    ys.append(y_e[mask])
            if xs:
                X = np.concatenate(xs)
                A = np.concatenate(as_)
                Y = np.concatenate(ys)
                centers = np.linspace(-0.8, 0.8, 9)[None, :]
                rbf = np.exp(-0.5 * ((X[:, 0:1] - centers) / 0.18) ** 2)
                act_rbf = np.hstack([(A == act)[:, None] * rbf for act in range(5)])
                self.gamma[0] = 1.0
                for d_ax in range(1, 6):
                    des = np.column_stack((X[:, d_ax], act_rbf))
                    self.gamma[d_ax] = float(np.clip(np.linalg.lstsq(des, Y[:, d_ax], rcond=None)[0][0], 0.0, 0.95))
                G = (Y - self.gamma[None, :] * X).astype(np.float32)
                bank_x = {act: X[A == act] if (A == act).any() else np.zeros((0, 6), np.float32) for act in range(5)}
                bank_r = {act: G[A == act] if (A == act).any() else np.zeros((0, 6), np.float32) for act in range(5)}
                self.use_outcome_node = True
                return bank_x, bank_r

        self.use_outcome_node = False
        x_nr = {act: [] for act in range(5)}
        r_nr = {act: [] for act in range(5)}
        for x_e, a_e, r_e, rt_e, _ in all_rows:
            for act in range(5):
                mask = (
                    (a_e == act)
                    & (rt_e[:, 7] == 0)
                    & (np.max(np.abs(r_e), axis=1) < 0.24)
                    & (np.max(np.abs(x_e[:, :6]), axis=1) <= 0.82)
                )
                for s_ex in excl_slots:
                    mask &= (rt_e[:, s_ex] == 0)
                if mask.any():
                    x_nr[act].append(x_e[mask, :6])
                    r_nr[act].append(r_e[mask])
        bank_x = {act: np.concatenate(x_nr[act]) if x_nr[act] else np.zeros((0, 6), np.float32) for act in range(5)}
        bank_r = {act: np.concatenate(r_nr[act]) if r_nr[act] else np.zeros((0, 6), np.float32) for act in range(5)}
        return bank_x, bank_r

    def _eval_node_bank(self, bank_x, bank_r, x_obs, act_arr, base_obs=None):
        out = np.zeros((len(act_arr), 6), dtype=np.float32)
        for act in range(5):
            xref = bank_x[act]
            rref = bank_r[act]
            if len(xref) == 0:
                continue
            m_a = (act_arr == act)
            if not m_a.any():
                continue
            xq = x_obs[m_a, 0:1]
            xr = xref[:, 0][None, :]
            w = np.exp(-0.5 * ((xq - xr) / 0.05) ** 2)
            w /= (np.sum(w, axis=1, keepdims=True) + 1e-8)
            out[m_a] = (w @ rref).astype(np.float32)
        if self.use_outcome_node and base_obs is not None:
            y_node = self.gamma[None, :] * x_obs[:, :6] + out
            return (y_node - base_obs).astype(np.float32)
        return out

    def _clean_ep_residual(self, e, bank_x, bank_r):
        base_e = self.ep_base.get(e[4])
        return e[2] - self._eval_node_bank(bank_x, bank_r, e[0][:, :6], e[1], base_obs=base_e)

    def _fit_slot_sparse(self, ep_list, s, bank_x, bank_r, noise_std):
        if len(ep_list) < 2:
            return None, 0., 0.
        x_all = np.concatenate([e[0][e[3][:, s] > 0] for e in ep_list])
        r_all = np.concatenate([self._clean_ep_residual(e, bank_x, bank_r)[e[3][:, s] > 0] for e in ep_list])
        f_s = features(x_all)
        if self.condition == 'no_cond_fit':
            # Ablation of Core #2: unconditioned 19-feature Ridge (lambda=0.4)
            for d in range(6):
                yd = r_all[:, d]
                if np.max(np.abs(yd)) >= max(0.15, 3.1 * noise_std[d]):
                    w_ridge = np.linalg.solve(f_s.T @ f_s + 0.4 * np.eye(19), f_s.T @ r_all).astype(np.float32)
                    before = float(np.mean(r_all ** 2))
                    after = float(np.mean((r_all - f_s @ w_ridge) ** 2))
                    return w_ridge, before, after
            return None, 0., 0.
        if self.condition in ('all_pairs', 'no_gate'):
            # Unvalidated / pre-allocated fitting: fits 19-feature ridge whenever signal > 0.06
            if np.max(np.abs(r_all)) >= 0.06:
                w_perm = np.linalg.solve(f_s.T @ f_s + 0.20 * np.eye(19), f_s.T @ r_all).astype(np.float32)
                before = float(np.mean(r_all ** 2))
                after = float(np.mean((r_all - f_s @ w_perm) ** 2))
                return w_perm, before, after
            return None, 0., 0.

        n_eps = len(ep_list)
        for d in range(6):
            yd = r_all[:, d]
            if np.max(np.abs(yd)) < max(0.15, 3.1 * noise_std[d]):
                continue
            best_w = None
            best_mse = float(np.mean(yd ** 2))
            init_mse = best_mse
            for k in range(6):
                xk = x_all[:, k]
                # 1. Unshifted rectified basis: max(x_k, 0)
                phi0 = f_s[:, 7 + k]
                act0 = (phi0 > 0.05) & (yd > 0.08)
                inact0 = phi0 <= 0.01
                if act0.sum() >= 1 and (inact0.sum() >= 1 or act0.sum() >= 2) and n_eps >= 2:
                    if inact0.sum() == 0 or np.sqrt(np.mean(yd[inact0] ** 2)) <= max(0.05, 1.8 * noise_std[d]):
                        valid0 = (phi0 <= 0.05) | (yd >= 0.08)
                        c0 = float((phi0[act0] @ yd[act0]) / (phi0[act0] @ phi0[act0] + 1e-4))
                        if 0.40 < c0 < 2.15:
                            mse0 = float(np.mean((yd[valid0] - c0 * phi0[valid0]) ** 2))
                            if init_mse - mse0 >= max(0.015, 0.80 * init_mse) and mse0 < best_mse:
                                best_mse = mse0
                                w = np.zeros((19, 6), np.float32)
                                w[7 + k, d] = c0
                                best_w = w
                # 2. Shifted hinge basis: max(x_k + 0.3, 0)
                phi1 = np.maximum(xk + 0.3, 0.0)
                act1 = (phi1 > 0.10) & (yd > 0.10)
                inact1 = xk <= -0.32
                subzero = (xk > -0.26) & (xk <= 0.02) & (yd > 0.08)
                if act1.sum() >= 2 and np.ptp(xk[act1]) >= 0.15:
                    if inact1.sum() == 0 or np.sqrt(np.mean(yd[inact1] ** 2)) <= max(0.05, 1.8 * noise_std[d]):
                        valid1 = (phi1 <= 0.08) | (yd >= 0.10)
                        c1 = float((phi1[act1] @ yd[act1]) / (phi1[act1] @ phi1[act1] + 1e-4))
                        mse1_act = float(np.mean((yd[act1] - c1 * phi1[act1]) ** 2))
                        c0_alt = float((f_s[act1, 7 + k] @ yd[act1]) / (f_s[act1, 7 + k] @ f_s[act1, 7 + k] + 1e-4)) if (f_s[act1, 7 + k] > 0).any() else 0.0
                        mse0_act = float(np.mean((yd[act1] - c0_alt * f_s[act1, 7 + k]) ** 2))
                        if 0.85 < c1 < 2.15 and (subzero.sum() >= 1 or mse1_act < 0.35 * mse0_act):
                            mse1 = float(np.mean((yd[valid1] - c1 * phi1[valid1]) ** 2))
                            if init_mse - mse1 >= max(0.020, 0.82 * init_mse) and mse1 < best_mse * 0.85:
                                best_mse = mse1
                                w = np.zeros((19, 6), dtype=np.float32)
                                w[0, d] = 0.3 * c1
                                w[7 + k, d] = c1
                                w[13 + k, d] = 0.55 * c1
                                best_w = w
            if best_w is not None:
                return best_w, init_mse, best_mse
        return None, 0., 0.

    def grow(self):
        if self.condition in ('v09_growth', 'v09_no_gate'):
            self.grow_v09()
        elif self.v10_mode:
            self.grow_v10()

    def grow_v10(self):
        if not self.fit or not self.hold:
            return
        all_rows = self.fit + self.hold
        self.node_bank_x, self.node_bank_r = self._build_node_bank(all_rows, set(self.discovered.keys()))
        if not self.use_outcome_node:
            valid_seq = [e for e in all_rows if len(e[0]) > 1 and np.allclose(e[0][1:, 6:12], e[0][:-1, :6], atol=1e-5)]
            if valid_seq:
                x_chron = np.concatenate([e[0][:-1, :6] for e in valid_seq])
                a_chron = np.concatenate([e[1][:-1] for e in valid_seq])
                y_chron = np.concatenate([e[0][1:, :6] for e in valid_seq])
                for d_ax in range(1, 6):
                    design = np.column_stack((x_chron[:, d_ax], np.ones(len(x_chron)), x_chron[:, 0], np.eye(5)[a_chron]))
                    coef = np.linalg.lstsq(design, y_chron[:, d_ax], rcond=None)[0]
                    self.gamma[d_ax] = float(np.clip(coef[0], 0.0, 0.95))

        if len(all_rows) < 6 or (0 < len(self.curves) < 12) or self.condition == 'no_relations':
            self.node_lut = self._compile_node_lut(self.node_bank_x, self.node_bank_r)
            return

        rec_fit = self.fit[-12:]
        rec_hold = self.hold[-4:]
        rec_all = rec_fit + rec_hold
        x_win = np.concatenate([e[0] for e in rec_all])
        r_win = np.concatenate([self._clean_ep_residual(e, self.node_bank_x, self.node_bank_r) for e in rec_all])
        rt_win = np.concatenate([e[3] for e in rec_all])

        # Context gate for inherited relation slot 7 (0 -> 2)
        if '7' in self.net.blocks:
            w7 = np.zeros((19, 6), dtype=np.float32)
            if self.condition not in ('no_cond_fit', 'no_preserve'):
                m7_win = rt_win[:, 7] > 0
                if m7_win.sum() >= 2:
                    f7 = features(x_win[m7_win])[:, 7]
                    y7 = r_win[m7_win, 2]
                    if (f7 > 0.08).sum() >= 1:
                        c7 = float((f7 @ y7) / (f7 @ f7 + 1e-4))
                        if abs(c7) > 0.45:
                            w7[7, 2] = c7
            with torch.no_grad():
                self.net.blocks['7'].copy_(torch.as_tensor(w7))

        any_novel_active = False
        window_alphas = {}
        for s in range(5, 30):
            src_a, tgt_a = (s - 5) // 5, (s - 5) % 5
            if src_a == tgt_a or s in self.initial_slots:
                continue
            other_mask = (rt_win[:, tgt_a] > 0) & (rt_win[:, s] == 0) & (rt_win[:, 7] == 0)
            for d_s in self.discovered:
                if d_s != s:
                    other_mask &= (rt_win[:, d_s] == 0)
            r_other = r_win[other_mask]
            other_std = np.sqrt(np.mean(r_other ** 2, axis=0)) if len(r_other) >= 3 else np.full(6, 0.035)
            noise_std = np.maximum(other_std, 0.032)

            f_eps = [e for e in rec_fit if np.any(e[3][:, s] > 0)]
            h_eps = [e for e in rec_hold if np.any(e[3][:, s] > 0)]
            all_eps = f_eps + h_eps
            if len(all_eps) < 2:
                continue
            fit_rows_cnt = int(sum((e[3][:, s] > 0).sum() for e in f_eps))
            hold_rows_cnt = int(sum((e[3][:, s] > 0).sum() for e in h_eps))
            self.gate_rows += fit_rows_cnt + hold_rows_cnt

            bx_s, br_s = self._build_node_bank(all_rows, set(self.discovered.keys()) | {s})
            w_win, before, after = self._fit_slot_sparse(all_eps, s, bx_s, br_s, noise_std)
            if w_win is not None and self.condition != 'no_gate' and len(h_eps) >= 2 and hold_rows_cnt >= 6:
                w_fit_only, _, _ = self._fit_slot_sparse(f_eps, s, bx_s, br_s, noise_std)
                w_check = w_fit_only if w_fit_only is not None else w_win
                xh_s = np.concatenate([e[0][e[3][:, s] > 0] for e in h_eps])
                rh_s = np.concatenate([self._clean_ep_residual(e, bx_s, br_s)[e[3][:, s] > 0] for e in h_eps])
                h_before = float(np.mean(rh_s ** 2))
                h_after = float(np.mean((rh_s - features(xh_s) @ w_check) ** 2))
                if h_before - h_after <= max(0.0002, 0.08 * h_before):
                    w_win = None
            approved = w_win is not None

            if s not in self.discovered and (approved or (fit_rows_cnt >= 2 and hold_rows_cnt >= 1)):
                event = dict(
                    at=len(self.curves),
                    slot=s,
                    fit_ids=[e[4] for e in rec_fit],
                    hold_ids=[e[4] for e in rec_hold],
                    fit_rows=fit_rows_cnt,
                    hold_rows=hold_rows_cnt,
                    before=float(before),
                    after=float(after),
                    approved=bool(approved),
                )
                self.events.append(event)

            if approved:
                any_novel_active = True
                if s not in self.discovered:
                    self.discovered[s] = len(self.curves)
                    self.active_ep_bank[s] = {}
                    if str(s) not in self.net.blocks:
                        self.net.add(s)
                        self.sgd_head.add(s)
                        self.optimizer.add_param_group({'params': [self.sgd_head.blocks[str(s)]]})
                if self.condition == 'no_preserve':
                    w_final = w_win
                else:
                    for e in all_eps:
                        ms = e[3][:, s] > 0
                        xe_s = e[0][ms]
                        re_s = self._clean_ep_residual(e, bx_s, br_s)[ms]
                        pe_s = features(xe_s) @ w_win
                        if np.max(np.abs(pe_s)) <= 0.10 or float(np.sum(pe_s * re_s)) >= 0.45 * float(np.sum(pe_s ** 2)):
                            self.active_ep_bank[s][e[4]] = e
                    bank_eps = list(self.active_ep_bank[s].values())
                    w_bank, _, _ = self._fit_slot_sparse(bank_eps, s, bx_s, br_s, noise_std)
                    w_final = w_bank if w_bank is not None else w_win
                with torch.no_grad():
                    self.net.blocks[str(s)].copy_(torch.as_tensor(w_final))
                window_alphas[s] = 1.0
            elif s in self.discovered and str(s) in self.net.blocks:
                x_rec_s = np.concatenate([e[0][e[3][:, s] > 0] for e in all_eps])
                r_rec_s = np.concatenate([self._clean_ep_residual(e, bx_s, br_s)[e[3][:, s] > 0] for e in all_eps])
                if self.condition == 'no_preserve':
                    f_rec = features(x_rec_s)
                    w_decay = np.linalg.solve(f_rec.T @ f_rec + 0.8 * np.eye(19), f_rec.T @ r_rec_s).astype(np.float32)
                    with torch.no_grad():
                        self.net.blocks[str(s)].copy_(torch.as_tensor(w_decay))
                else:
                    w_cur = self.net.blocks[str(s)].detach().numpy()
                    preds_rec = features(x_rec_s) @ w_cur
                    if np.sum(preds_rec ** 2) > 0.15:
                        alpha = float(np.sum(preds_rec * r_rec_s) / (np.sum(preds_rec ** 2) + 1e-4))
                        window_alphas[s] = float(np.clip(alpha, 0.0, 1.0))
                        if window_alphas[s] >= 0.35:
                            any_novel_active = True

        # Keep preserved compositional relations enabled while in novel regimes; gate down when all novel relations turn off
        for s in self.discovered:
            if any_novel_active:
                self.slot_gate[s] = 1.0
            else:
                self.slot_gate[s] = window_alphas.get(s, 0.0)

        self.node_bank_x, self.node_bank_r = self._build_node_bank(all_rows, set(self.discovered.keys()))
        self.node_lut = self._compile_node_lut(self.node_bank_x, self.node_bank_r)

    @staticmethod
    def _compile_node_lut(bank_x, bank_r):
        lut = np.zeros((5, 4097, 6), dtype=np.float32)
        grid = np.linspace(-2.5, 2.5, 4097, dtype=np.float32)[:, None]
        for act in range(5):
            xref = bank_x.get(act)
            rref = bank_r.get(act)
            if xref is None or len(xref) == 0:
                continue
            xr = xref[:, 0][None, :]
            w = np.exp(-0.5 * ((grid - xr) / 0.05) ** 2)
            w /= (np.sum(w, axis=1, keepdims=True) + 1e-8)
            lut[act] = (w @ rref).astype(np.float32)
        return lut

    def snapshot(self, step):
        weights = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
        metadata = dict(
            step=step,
            parameters=sum(p.numel() for p in self.net.parameters()),
            sha256=hashlib.sha256(b''.join(k.encode() + v.numpy().tobytes() for k, v in weights.items())).hexdigest(),
            blocks=[] if self.neural else [dict(slot=int(k), norm=float(v.detach().norm())) for k, v in self.net.blocks.items()],
        )
        self.knowledge.append(dict(
            metadata=metadata,
            weights=weights,
            slot_gate=dict(self.slot_gate),
            node_bank_x={k: v.copy() for k, v in self.node_bank_x.items()},
            node_bank_r={k: v.copy() for k, v in self.node_bank_r.items()},
            gamma=self.gamma.copy(),
            use_outcome_node=bool(self.use_outcome_node),
        ))

    def budget(self):
        return dict(
            parameters=sum(p.numel() for p in self.net.parameters()),
            trainable_parameters=0 if self.condition == 'fixed' else sum(p.numel() for p in self.net.parameters()),
            initial_parameters=self.initial_parameters,
            active_relations=0 if self.neural else sum(int(s) >= 5 for s in self.net.blocks),
            updates=self.updates,
            train_rows=self.train_rows,
            predict_rows=self.predict_rows,
            train_seconds=self.train_seconds,
            gate_rows=self.gate_rows,
            replay_rows=sum(len(e[1]) for e in self.fit),
            reserved_hold_rows=sum(len(e[1]) for e in self.hold),
        )
