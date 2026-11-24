"""Number-only Core worker for H-B-INQUIRY-006: Decoupled Two-Horizon Inquiry Control."""
import itertools
import json
import math
from pathlib import Path
from random import Random
import sys
import time

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from prior import ACTIONS, Cells, MASKS, mix
    from gate import assess, still_possible
else:
    from world_discovery_b.core import ACTIONS, Cells, MASKS, mix
    from inquiry_003.gate import assess, still_possible


GRID = [(a, b, 0, 0) for a in range(2) for b in range(2)]
COMMANDS = tuple(itertools.product(range(3), repeat=2))
MASK_KEYS = [[tuple(GRID[c][k] for k in mask) for mask in MASKS] for c in range(4)]
N_MASKS = len(MASKS)
FULL_MASK_IDX = MASKS.index((0, 1))


def non_dogmatic_weights(w, eps):
    """Mix a small structural floor onto the finest partition so untested contexts aren't erased by Occam."""
    out = [(1.0 - eps) * wi for wi in w]
    out[FULL_MASK_IDX] += eps
    return out


def normalized_logits(evidence, offset):
    logits = [(a + b) / 2.0 for a, b in zip(evidence, offset)]
    maximum = max(logits)
    values = [math.exp(x - maximum) for x in logits]
    total = sum(values)
    return [x / total for x in values]


def normalized(learner, offset):
    return normalized_logits(learner.evidence, offset)


def expected_brier_reduction_grid(learner, offset):
    """Exact 1-step expected whole-panel (16-cell) Brier reduction under Cells.observe."""
    w = normalized(learner, offset)
    members = [[learner.member_predictions(GRID[c])[a] for a in ACTIONS] for c in range(4)]
    counts = [[learner.counts(GRID[c], a) for a in ACTIONS] for c in range(4)]
    p_cur = [[sum(w[m] * members[c][a][m] for m in range(N_MASKS)) for a in ACTIONS] for c in range(4)]

    voi = [[0.0] * 4 for _ in range(4)]
    for t in range(4):
        k_t = MASK_KEYS[t]
        for a in ACTIONS:
            p_bar = p_cur[t][a]
            m_ta = members[t][a]
            c_ta = counts[t][a]
            exp_sq = 0.0
            for y in (0, 1):
                py_outcome = p_bar if y else (1.0 - p_bar)
                e_y = [
                    learner.evidence[m] + math.log(m_ta[m] if y else (1.0 - m_ta[m]))
                    for m in range(N_MASKS)
                ]
                w_y = normalized_logits(e_y, offset)
                upd_m = [(c_ta[m][1] + y + 0.5) / (c_ta[m][0] + 2.0) for m in range(N_MASKS)]
                sq_sum = 0.0
                for c in range(4):
                    k_c = MASK_KEYS[c]
                    for a2 in ACTIONS:
                        if a2 != a:
                            row = members[c][a2]
                            p_new = sum(w_y[m] * row[m] for m in range(N_MASKS))
                        else:
                            row = members[c][a]
                            p_new = sum(
                                w_y[m] * (upd_m[m] if k_c[m] == k_t[m] else row[m])
                                for m in range(N_MASKS)
                            )
                        diff = p_new - p_cur[c][a2]
                        sq_sum += diff * diff
                exp_sq += py_outcome * (sq_sum / 16.0)
            voi[t][a] = exp_sq
    return voi, members, counts, w, p_cur


def cell_cum_brier_reduction(row_m, counts_m, w, k_hits):
    """Expected whole-panel (1/16) Brier reduction for one cell after k_hits realized observations."""
    if k_hits <= 0.0:
        return 0.0
    mean_p = sum(wi * pi for wi, pi in zip(w, row_m))
    between_var = sum(wi * (pi - mean_p) ** 2 for wi, pi in zip(w, row_m))
    within_red = 0.0
    for wi, pi, (n, _) in zip(w, row_m, counts_m):
        var0 = pi * (1.0 - pi) / (n + 2.0)
        within_red += wi * var0 * (k_hits / (n + k_hits + 2.0))
    between_red = between_var * (k_hits / (k_hits + 2.0))
    return (within_red + between_red) / 16.0


def long_horizon_residual_value(members, counts, w, cal_reach, remaining_slots, lh_cfg, min_normal_reach, ctx_totals=None):
    """Multi-step greedy finite-budget rollout estimating cumulative reducible whole-panel Brier.

    Uses calibrated posterior mean reachability, non-dogmatic structural extrapolation weights
    (stronger floor for completely untested contexts so Occam cannot erase unseen conditions),
    and respects finite remaining budget.
    """
    horizon = min(max(0, remaining_slots), lh_cfg["planning_horizon_slots"])
    c_slot = lh_cfg["marginal_slot_cost"]
    w_nd_obs = non_dogmatic_weights(w, lh_cfg["structural_extrap_floor"])
    w_nd_unseen = non_dogmatic_weights(w, lh_cfg["unseen_context_extrap_floor"])
    k_alloc = [[0.0] * 4 for _ in range(4)]
    cur_gain = [[0.0] * 4 for _ in range(4)]
    total_gain = 0.0
    profitable_slots = 0

    for _ in range(horizon):
        best_dg = -1.0
        best_cell = None
        for t in range(4):
            r_m = cal_reach[t]["mean"]
            if r_m < min_normal_reach:
                continue
            w_t = w_nd_unseen if (ctx_totals is not None and ctx_totals[t] == 0) else w_nd_obs
            for a in ACTIONS:
                g_next = cell_cum_brier_reduction(members[t][a], counts[t][a], w_t, k_alloc[t][a] + r_m)
                dg = g_next - cur_gain[t][a]
                if dg > best_dg:
                    best_dg = dg
                    best_cell = (t, a, g_next, r_m)
        if best_cell is None or best_dg < c_slot:
            break
        t, a, g_next, r_m = best_cell
        total_gain += best_dg
        k_alloc[t][a] += r_m
        cur_gain[t][a] = g_next
        profitable_slots += 1

    return {
        "predicted_residual_brier": total_gain,
        "profitable_slots": profitable_slots,
        "horizon_evaluated": horizon,
        "stop_recommended": total_gain < lh_cfg["min_residual_brier_total"],
    }


class Actuation:
    def __init__(self):
        self.local = [[[0] * 4 for _ in range(4)] for _ in range(3)]
        self.pooled = [[0] * 4 for _ in range(3)]

    def observe(self, command, source, result):
        a, b = GRID.index(tuple(source)), GRID.index(tuple(result))
        self.local[command][a][a ^ b] += 1
        self.pooled[command][a ^ b] += 1

    def predict(self, command, state, end):
        base = self.pooled[command]
        prior = (base[state ^ end] + 0.25) / (sum(base) + 1)
        row = self.local[command][state]
        return (row[state ^ end] + 1.5 * prior) / (sum(row) + 1.5)

    def routes(self):
        estimates = {
            path: [
                sum(self.predict(path[0], 0, mid) * self.predict(path[1], mid, end) for mid in range(4))
                for end in range(4)
            ]
            for path in COMMANDS
        }
        chosen = [
            max(COMMANDS, key=lambda p: (estimates[p][i], -sum(x != 0 for x in p)))
            for i in range(4)
        ]
        return [(list(path), estimates[path][i]) for i, path in enumerate(chosen)]


class DirectReach:
    """Separates calibrated posterior mean reachability from time-growing uncertainty upper bound."""

    def __init__(self, cfg, slots_per_epoch):
        self.m0 = cfg["prior_strength"]
        self.gamma = cfg["forgetting"]
        self.gamma_short = cfg["short_forgetting"]
        self.rho = cfg["idle_decay_per_epoch"]
        self.kappa = cfg["ucb_kappa"]
        self.drift_var = cfg["drift_var_per_epoch"]
        self.ucb_z = cfg["ucb_z"]
        self.drift_gap = cfg["drift_gap_threshold"]
        self.drift_min_att = cfg["drift_min_attempts"]
        self.slots = slots_per_epoch

        self.leg_s = [0.0] * 4
        self.leg_f = [0.0] * 4
        self.s = [0.0] * 4
        self.f = [0.0] * 4
        self.short_s = [0.0] * 4
        self.short_f = [0.0] * 4
        self.last_step = [None] * 4
        self.attempts = [0] * 4
        self.hits = [0] * 4

    def observe_target(self, target_idx, hit, step):
        if self.last_step[target_idx] is not None:
            dt = max(0, step - self.last_step[target_idx])
            lam = self.rho ** (dt / self.slots)
            self.leg_s[target_idx] *= lam
            self.leg_f[target_idx] *= lam
        h = 1.0 if hit else 0.0
        m = 1.0 - h
        self.leg_s[target_idx] = self.gamma * self.leg_s[target_idx] + h
        self.leg_f[target_idx] = self.gamma * self.leg_f[target_idx] + m
        self.s[target_idx] = self.gamma * self.s[target_idx] + h
        self.f[target_idx] = self.gamma * self.f[target_idx] + m
        self.short_s[target_idx] = self.gamma_short * self.short_s[target_idx] + h
        self.short_f[target_idx] = self.gamma_short * self.short_f[target_idx] + m
        self.last_step[target_idx] = step
        self.attempts[target_idx] += 1
        self.hits[target_idx] += int(hit)

    def drift_suspected(self, target_idx):
        att = self.attempts[target_idx]
        if att < self.drift_min_att:
            return False
        long_rate = self.hits[target_idx] / att
        short_tot = self.short_s[target_idx] + self.short_f[target_idx]
        short_rate = self.short_s[target_idx] / short_tot if short_tot > 0 else long_rate
        return abs(short_rate - long_rate) >= self.drift_gap

    def estimate_calibrated(self, target_idx, p_comp, step):
        p_prior = min(max(p_comp, 0.05), 0.95)
        alpha = self.m0 * p_prior + self.s[target_idx]
        beta = self.m0 * (1.0 - p_prior) + self.f[target_idx]
        mean = alpha / (alpha + beta)
        base_var = mean * (1.0 - mean) / (alpha + beta + 1.0)
        dt = 0 if self.last_step[target_idx] is None else max(0, step - self.last_step[target_idx])
        drift_v = self.drift_var * (dt / self.slots) if self.last_step[target_idx] is not None else 0.0
        std = math.sqrt(min(0.25, base_var + drift_v))
        ucb = min(1.0, mean + self.ucb_z * std)
        return {
            "mean": mean,
            "std": std,
            "ucb": ucb,
            "attempts": self.attempts[target_idx],
            "hits": self.hits[target_idx],
            "dt": dt,
            "drift_suspected": self.drift_suspected(target_idx),
        }

    def estimate_legacy(self, target_idx, p_comp, step):
        p_prior = min(max(p_comp, 0.05), 0.95)
        if self.last_step[target_idx] is None:
            lam = 1.0
            dt = 0
        else:
            dt = max(0, step - self.last_step[target_idx])
            lam = self.rho ** (dt / self.slots)
        s_eff = lam * self.leg_s[target_idx]
        f_eff = lam * self.leg_f[target_idx]
        alpha = self.m0 * p_prior + s_eff
        beta = self.m0 * (1.0 - p_prior) + f_eff
        mean = alpha / (alpha + beta)
        std = math.sqrt(mean * (1.0 - mean) / (alpha + beta + 1.0))
        ucb = min(1.0, mean + self.kappa * std)
        return {
            "mean": mean,
            "std": std,
            "ucb": ucb,
            "attempts": self.attempts[target_idx],
            "hits": self.hits[target_idx],
            "dt": dt,
            "drift_suspected": self.drift_suspected(target_idx),
        }


def pair_record(i, j, w, target, anchor):
    ids = sorted((i, j), key=lambda k: (-w[k], k))
    return ids, [[target[k], anchor[k]] for k in ids]


class Inquiry:
    def __init__(self, arm, contract):
        self.arm = arm
        # (policy, short_route, long_stop, use_pair_brier, use_rare_protect, allow_stop)
        specs = {
            "Q-R-STOP": ("Q", False, False, False, False, True),
            "Q-ROUTE":  ("Q", True,  False, False, False, True),
            "Q-STOP":   ("Q", False, True,  False, False, True),
            "Q-2H":     ("Q", True,  True,  False, False, True),
            "Q-2H-PB":  ("Q", True,  True,  True,  False, True),
            "Q-2H-P":   ("Q", True,  True,  False, True,  True),
            "A-2H-P":   ("A", True,  True,  False, True,  True),
            "Q-R":      ("Q", False, False, False, False, False),
        }
        if arm not in specs:
            raise ValueError(f"unknown arm: {arm}")
        (
            self.policy,
            self.use_short_route,
            self.use_long_stop,
            self.use_pair_brier,
            self.use_rare_protect,
            self.allow_stop,
        ) = specs[arm]
        self.contract = contract
        self.learner = Cells()
        self.offset = [0.0] * N_MASKS
        self.routes = Actuation()
        self.reach = DirectReach(contract["reachability"], contract["slots"])
        self.counts = [[0] * 4 for _ in GRID]
        self.total = 0
        self.active_epochs_opened = 0
        self.theory = None
        self.early = None
        self.stopped_epoch = False
        self.previous_review = None
        self.samples = [[], []]
        self.scope_serial = 0
        self.pending = None
        self.readout_started = False
        self.snapshots = {0: self.snapshot()}
        self.rng = Random(660019)
        self.cutoff = contract["alpha"] / (contract["epochs"] * len(contract["looks"]))

        self.recheck_used = [0] * 4
        self.consec_failed_bursts = [0] * 4
        self.active_burst = None

    def snapshot(self):
        return (self.learner.snapshot(), self.offset.copy())

    def forecast(self, context):
        return mix(self.learner.member_predictions(context), normalized(self.learner, self.offset))

    def _legacy_epistemic(self, target, action, members, counts, w):
        novelty = sum(self.counts[target]) == 0
        row = members[target][action]
        mean_p = sum(wi * pi for wi, pi in zip(w, row))
        between_var = sum(wi * (pi - mean_p) ** 2 for wi, pi in zip(w, row))
        within_var = sum(wi * pi * (1.0 - pi) / (n + 2.0) for wi, pi, (n, _) in zip(w, row, counts[target][action]))
        return within_var + between_var, novelty

    def _recheck_cooldown(self, target_idx):
        rp = self.contract["rare_protection"]
        if self.reach.drift_suspected(target_idx):
            return rp["cooldown_drift"]
        if self.reach.hits[target_idx] == 0 and self.consec_failed_bursts[target_idx] >= 1:
            return min(rp["cooldown_max"], rp["cooldown_base"] * (2 ** (self.consec_failed_bursts[target_idx] - 1)))
        return rp["cooldown_base"]

    def _pick_rare_recheck(self, routes, cal_reach, voi_grid, members, w, lh_info):
        if not self.use_rare_protect:
            return None
        rp = self.contract["rare_protection"]
        anchors = [i for i in range(4) if sum(self.counts[i])]

        chosen_target = None
        if self.active_burst is not None and self.active_burst["remaining"] > 0:
            t = self.active_burst["target"]
            if self.recheck_used[t] < rp["max_recheck_probes_per_condition"]:
                chosen_target = t
            else:
                self.active_burst = None

        if chosen_target is None:
            best_score = -1.0
            w_nd_obs = non_dogmatic_weights(w, self.contract["long_horizon"]["structural_extrap_floor"])
            w_nd_unseen = non_dogmatic_weights(w, self.contract["long_horizon"]["unseen_context_extrap_floor"])
            for t in range(4):
                if self.recheck_used[t] >= rp["max_recheck_probes_per_condition"]:
                    continue
                rc = cal_reach[t]
                unseen = sum(self.counts[t]) == 0
                if rc["attempts"] == 0 and not unseen:
                    continue
                if rc["attempts"] > 0 and rc["dt"] < self._recheck_cooldown(t):
                    continue
                w_t = w_nd_unseen if unseen else w_nd_obs
                best_voi_t = max(
                    max(voi_grid[t][a], cell_cum_brier_reduction(members[t][a], self.learner.counts(GRID[t], a), w_t, 4.0))
                    for a in ACTIONS
                )
                if best_voi_t < rp["min_rare_voi_brier"] or rc["ucb"] < rp["min_ucb_reach"]:
                    continue
                sc = rc["ucb"] * best_voi_t
                if sc > best_score:
                    best_score = sc
                    chosen_target = t
            if chosen_target is None:
                return None
            burst_len = min(rp["burst_probes"], rp["max_recheck_probes_per_condition"] - self.recheck_used[chosen_target])
            self.active_burst = {"target": chosen_target, "remaining": burst_len, "hits_in_burst": 0}

        t = chosen_target
        action = max(ACTIONS, key=lambda a: voi_grid[t][a])
        choices = [i for i in anchors if i != t]
        row_t = members[t][action]
        anchor, i, j = max(
            itertools.product(choices, range(N_MASKS), range(N_MASKS)),
            key=lambda v: math.sqrt(w[v[1]] * w[v[2]])
            * abs(
                (row_t[v[1]] - members[v[0]][action][v[1]])
                - (row_t[v[2]] - members[v[0]][action][v[2]])
            )
            if v[1] < v[2]
            else -1.0,
        )
        pair, probabilities = pair_record(i, j, w, row_t, members[anchor][action])
        rc_t, rc_a = cal_reach[t], cal_reach[anchor]
        return {
            "contexts": [list(GRID[t]), list(GRID[anchor])],
            "paths": [routes[t][0], routes[anchor][0]],
            "reach": [rc_t["ucb"], rc_a["ucb"]],
            "reach_mean": [rc_t["mean"], rc_a["mean"]],
            "reach_std": [rc_t["std"], rc_a["std"]],
            "reach_attempts": [rc_t["attempts"], rc_a["attempts"]],
            "reach_hits": [rc_t["hits"], rc_a["hits"]],
            "drift_suspected": rc_t["drift_suspected"],
            "action": action,
            "pair": pair,
            "pair_probabilities": probabilities,
            "origin": "RARE_RECHECK",
            "score": rc_t["ucb"] * voi_grid[t][action] / 4.0,
            "predicted_voi_brier": voi_grid[t][action],
            "short_value_per_action": rc_t["mean"] * voi_grid[t][action] / 4.0,
            "predicted_residual_brier": lh_info["predicted_residual_brier"],
            "profitable_slots": lh_info["profitable_slots"],
            "prior_weights": [w[k] for k in pair],
            "target_gap": abs(probabilities[0][0] - probabilities[1][0]),
            "novel_target": sum(self.counts[t]) == 0,
            "recheck_used_before": self.recheck_used[t],
        }

    def candidate(self, reallocated):
        routes = self.routes.routes()
        voi_grid, members, counts, w, _ = expected_brier_reduction_grid(self.learner, self.offset)
        cal_reach = [self.reach.estimate_calibrated(i, routes[i][1], self.total) for i in range(4)]
        leg_reach = [self.reach.estimate_legacy(i, routes[i][1], self.total) for i in range(4)]
        opts = self.contract["objective"]
        sh_cfg = self.contract["short_horizon"]
        lh_cfg = self.contract["long_horizon"]
        remaining = self.contract["checkpoints"][-1] - self.total
        ctx_totals = [sum(row) for row in self.counts]
        lh_info = long_horizon_residual_value(
            members, counts, w, cal_reach, remaining, lh_cfg, sh_cfg["min_normal_reach_mean"], ctx_totals
        )
        anchors = [i for i in range(4) if sum(self.counts[i])]

        # Compute legacy stopping metric for arms with use_long_stop=False
        leg_best_ev = -1.0
        leg_ranked = []
        for t in range(4):
            r_eff = leg_reach[t]["ucb"]
            for a in ACTIONS:
                support = self.counts[t][a]
                epi, novelty = self._legacy_epistemic(t, a, members, counts, w)
                ev = r_eff * epi
                if ev > leg_best_ev:
                    leg_best_ev = ev
                sc = ev * (1.2 if (reallocated and support == 0) else 1.0)
                q_fac = r_eff / math.sqrt(1 + support / 4)
                leg_ranked.append([sc, t, a, novelty, q_fac, epi])

        if self.use_short_route:
            # SHORT-HORIZON ROUTING: exact 1-step expected Brier reduction per physical action
            min_r = sh_cfg["min_normal_reach_mean"]
            rel_floor = sh_cfg["question_rel_floor"]
            best_g = None
            w_nd_obs = non_dogmatic_weights(w, lh_cfg["structural_extrap_floor"])
            w_nd_unseen = non_dogmatic_weights(w, lh_cfg["unseen_context_extrap_floor"])
            for t in range(4):
                r_m = cal_reach[t]["mean"]
                feasible = r_m >= min_r
                w_t = w_nd_unseen if ctx_totals[t] == 0 else w_nd_obs
                for a in ACTIONS:
                    eff_voi = max(voi_grid[t][a], cell_cum_brier_reduction(members[t][a], counts[t][a], w_t, 1.0))
                    val = (r_m * eff_voi / 4.0) if feasible else -1.0
                    if best_g is None or val > best_g[0]:
                        best_g = (val, t, a, voi_grid[t][a])
            if best_g[0] < 0:
                best_g = max(
                    ((cal_reach[t]["mean"] * voi_grid[t][a] / 4.0, t, a, voi_grid[t][a]) for t in range(4) for a in ACTIONS),
                    key=lambda x: x[0],
                )

            best_q = None
            if self.policy == "Q":
                for t in range(4):
                    r_m = cal_reach[t]["mean"]
                    if r_m < min_r:
                        continue
                    w_t = w_nd_unseen if ctx_totals[t] == 0 else w_nd_obs
                    for a in ACTIONS:
                        eff_voi = max(voi_grid[t][a], cell_cum_brier_reduction(members[t][a], counts[t][a], w_t, 1.0))
                        base_val = r_m * eff_voi / 4.0
                        row_t = members[t][a]
                        for anchor in anchors:
                            if t == anchor or self.counts[anchor][a] < 2:
                                continue
                            row_a = members[anchor][a]
                            for i, j in itertools.combinations(range(N_MASKS), 2):
                                t_gap = abs(row_t[i] - row_t[j])
                                if (
                                    min(w[i], w[j]) < opts["min_weight"]
                                    or t_gap < opts["target_min_gap"]
                                    or abs(row_a[i] - row_a[j]) > opts["anchor_max_gap"]
                                ):
                                    continue
                                bonus = (r_m * (0.5 * w[i] * w[j] * (t_gap * t_gap) / 16.0) / 4.0) if self.use_pair_brier else 0.0
                                q_val = base_val + bonus
                                if best_q is None or q_val > best_q[0]:
                                    pair, probs = pair_record(i, j, w, row_t, row_a)
                                    best_q = (q_val, base_val, t, a, anchor, pair, probs, voi_grid[t][a])

            admit_q = best_q is not None and (
                (best_q[0] >= best_g[0]) if self.use_pair_brier else (best_q[0] >= rel_floor * best_g[0])
            )
            if admit_q:
                q_val, base_val, target, action, anchor, pair, probs, pred_voi = best_q
                origin = "CORE_COMPETING_PREDICTIONS"
                score = q_val
            else:
                val_g, target, action, pred_voi = best_g
                base_val = val_g
                score = val_g
                choices = [i for i in anchors if i != target]
                row_t = members[target][action]
                anchor, i, j = max(
                    itertools.product(choices, range(N_MASKS), range(N_MASKS)),
                    key=lambda v: math.sqrt(w[v[1]] * w[v[2]])
                    * abs(
                        (row_t[v[1]] - members[v[0]][action][v[1]])
                        - (row_t[v[2]] - members[v[0]][action][v[2]])
                    )
                    if v[1] < v[2]
                    else -1.0,
                )
                pair, probs = pair_record(i, j, w, row_t, members[anchor][action])
                origin = "GENERIC_ACQUISITION"
            novelty = sum(self.counts[target]) == 0
        else:
            # LEGACY 004 ROUTING (for Q-R-STOP, Q-STOP, Q-R)
            point = max(leg_ranked, key=lambda row: row[0])
            question = None
            if self.policy == "Q":
                best = -1.0
                for _, t, a, nov, q_fac, _ in leg_ranked:
                    row_t = members[t][a]
                    for anchor in anchors:
                        if t == anchor or self.counts[anchor][a] < 2:
                            continue
                        row_a = members[anchor][a]
                        for i, j in itertools.combinations(range(N_MASKS), 2):
                            t_gap = abs(row_t[i] - row_t[j])
                            if (
                                min(w[i], w[j]) < opts["min_weight"]
                                or t_gap < opts["target_min_gap"]
                                or abs(row_a[i] - row_a[j]) > opts["anchor_max_gap"]
                            ):
                                continue
                            gap = abs((row_t[i] - row_a[i]) - (row_t[j] - row_a[j]))
                            sc = q_fac * gap * math.sqrt(w[i] * w[j])
                            if sc > best:
                                best = sc
                                pair, probs = pair_record(i, j, w, row_t, row_a)
                                question = (t, a, anchor, pair, probs, sc, nov)
            if question is not None:
                target, action, anchor, pair, probs, score, novelty = question
                origin = "CORE_COMPETING_PREDICTIONS"
            else:
                score, target, action, novelty, _, _ = point
                choices = [i for i in anchors if i != target]
                row_t = members[target][action]
                anchor, i, j = max(
                    itertools.product(choices, range(N_MASKS), range(N_MASKS)),
                    key=lambda v: math.sqrt(w[v[1]] * w[v[2]])
                    * abs(
                        (row_t[v[1]] - members[v[0]][action][v[1]])
                        - (row_t[v[2]] - members[v[0]][action][v[2]])
                    )
                    if v[1] < v[2]
                    else -1.0,
                )
                pair, probs = pair_record(i, j, w, row_t, members[anchor][action])
                origin = "GENERIC_ACQUISITION"
            pred_voi = voi_grid[target][action]
            base_val = cal_reach[target]["mean"] * pred_voi / 4.0

        stop_rec = lh_info["stop_recommended"] if self.use_long_stop else (leg_best_ev < lh_cfg["legacy_voi_hurdle"])
        rc_t, rc_a = cal_reach[target], cal_reach[anchor]
        return {
            "contexts": [list(GRID[target]), list(GRID[anchor])],
            "paths": [routes[target][0], routes[anchor][0]],
            "reach": [rc_t["ucb"], rc_a["ucb"]],
            "reach_mean": [rc_t["mean"], rc_a["mean"]],
            "reach_std": [rc_t["std"], rc_a["std"]],
            "reach_attempts": [rc_t["attempts"], rc_a["attempts"]],
            "reach_hits": [rc_t["hits"], rc_a["hits"]],
            "drift_suspected": rc_t["drift_suspected"],
            "action": action,
            "pair": pair,
            "pair_probabilities": probs,
            "origin": origin,
            "score": score,
            "predicted_voi_brier": pred_voi,
            "short_value_per_action": base_val,
            "predicted_residual_brier": lh_info["predicted_residual_brier"],
            "profitable_slots": lh_info["profitable_slots"],
            "legacy_best_ev": leg_best_ev,
            "stop_recommended": stop_rec,
            "prior_weights": [w[k] for k in pair],
            "target_gap": abs(probs[0][0] - probs[1][0]),
            "novel_target": novelty,
        }, routes, cal_reach, voi_grid, members, w, lh_info

    def _should_stop(self, proposal, is_epoch_start):
        if not self.allow_stop:
            return False
        cfg = self.contract["long_horizon"]
        if is_epoch_start and self.active_epochs_opened < cfg["min_active_epochs_before_full_stop"]:
            return False
        return bool(proposal["stop_recommended"])

    def intent(self):
        c = self.contract
        if self.pending is not None or self.total >= c["checkpoints"][-1]:
            raise ValueError("invalid intent stage")
        index = self.total - c["warmup"]
        epoch, slot = divmod(index, c["slots"])
        proposal = new_theory = None
        reallocated = False
        stopped = False
        is_recheck = False

        if index < 0:
            commands = ((0, 0), (1, 0), (2, 0))[(self.total // 4) % 3]
            target = None
            action = self.total % 4
            decision_mode, condition = "WARMUP", None
        else:
            if slot == 0:
                self.samples = [[], []]
                self.early = None
                self.stopped_epoch = False
                cand, routes, cal_reach, voi_grid, members, w, lh_info = self.candidate(reallocated=False)
                if self._should_stop(cand, is_epoch_start=True):
                    self.stopped_epoch = True
                    self.theory = None
                    recheck = self._pick_rare_recheck(routes, cal_reach, voi_grid, members, w, lh_info)
                    if recheck is not None:
                        proposal = recheck
                        is_recheck = True
                        decision_mode = "RARE_RECHECK"
                        condition = 0
                    else:
                        proposal = cand
                        stopped = True
                        decision_mode = "STOP_INQUIRY"
                        condition = None
                else:
                    self.active_burst = None
                    self.active_epochs_opened += 1
                    self.theory = cand
                    self.scope_serial += 1
                    new_theory = self.theory
                    proposal = self.theory
                    condition = 0
                    decision_mode = "CONTINUE"
            elif self.stopped_epoch:
                cand, routes, cal_reach, voi_grid, members, w, lh_info = self.candidate(reallocated=False)
                recheck = self._pick_rare_recheck(routes, cal_reach, voi_grid, members, w, lh_info)
                if recheck is not None:
                    proposal = recheck
                    is_recheck = True
                    decision_mode = "RARE_RECHECK"
                    condition = 0
                else:
                    proposal = cand
                    stopped = True
                    decision_mode = "STOP_INQUIRY"
                    condition = None
            elif self.early is None:
                proposal = self.theory
                condition = slot % 2
                decision_mode = "CONTINUE"
            else:
                cand, routes, cal_reach, voi_grid, members, w, lh_info = self.candidate(reallocated=True)
                reallocated = True
                if self._should_stop(cand, is_epoch_start=False):
                    recheck = self._pick_rare_recheck(routes, cal_reach, voi_grid, members, w, lh_info)
                    if recheck is not None:
                        proposal = recheck
                        is_recheck = True
                        decision_mode = "RARE_RECHECK"
                        condition = 0
                    else:
                        proposal = cand
                        stopped = True
                        decision_mode = "STOP_INQUIRY"
                        condition = None
                else:
                    proposal = cand
                    condition = 0
                    decision_mode = "EXPLORE_OTHER"

            if stopped:
                target = None
                commands = None
                action = None
            else:
                target = proposal["contexts"][condition]
                commands = proposal["paths"][condition]
                action = proposal["action"]

        step_reach_mean = step_voi_brier = step_residual_brier = None
        if index >= 0:
            step_residual_brier = proposal["predicted_residual_brier"]
            if not stopped and target is not None:
                t_idx = GRID.index(tuple(target))
                cur_routes = self.routes.routes()
                step_reach_mean = self.reach.estimate_calibrated(t_idx, cur_routes[t_idx][1], self.total)["mean"]
                step_voi_brier = expected_brier_reduction_grid(self.learner, self.offset)[0][t_idx][action]

        self.pending = {
            "index": self.total,
            "epoch": epoch if index >= 0 else None,
            "slot": slot if index >= 0 else None,
            "decision_mode": decision_mode,
            "stopped": stopped,
            "is_recheck": is_recheck,
            "theory": new_theory,
            "decision": proposal,
            "commands": commands,
            "target": target,
            "probe": action,
            "reallocated": reallocated,
            "condition": condition,
            "parent": self.previous_review,
            "step_reach_mean": step_reach_mean,
            "step_voi_brier": step_voi_brier,
            "step_residual_brier": step_residual_brier,
            "predicted_target_p": self.forecast(target)[action] if target is not None else None,
        }
        return self.pending

    def prepare_probe(self, events, context):
        p = self.pending
        if p["stopped"]:
            raise ValueError("cannot probe on stopped slot")
        for command, before, after in events:
            self.routes.observe(command, before, after)
        if p["target"] is not None:
            t_idx = GRID.index(tuple(p["target"]))
            hit = context == p["target"]
            self.reach.observe_target(t_idx, hit, p["index"])
            if p["is_recheck"]:
                self.recheck_used[t_idx] += 1
                if self.active_burst is not None and self.active_burst["target"] == t_idx:
                    self.active_burst["remaining"] -= 1
                    self.active_burst["hits_in_burst"] += int(hit)
                    if hit:
                        self.consec_failed_bursts[t_idx] = 0
                    if self.active_burst["remaining"] <= 0:
                        if self.active_burst["hits_in_burst"] == 0:
                            self.consec_failed_bursts[t_idx] += 1
                        self.active_burst = None
            elif hit:
                self.consec_failed_bursts[t_idx] = 0

        action = p["probe"]
        row = self.learner.member_predictions(context)[action]
        pair = p["decision"]["pair"] if p["decision"] is not None else None
        w = normalized(self.learner, self.offset)
        p["realized"] = context
        p["realized_new"] = sum(self.counts[GRID.index(tuple(context))]) == 0
        return {
            "context": context,
            "action": action,
            "mixed_p": self.forecast(context)[action],
            "pair_p": [row[i] for i in pair] if pair else None,
            "pair_weights": [w[i] for i in pair] if pair else None,
            "fixed_pair_p": [r[p["condition"]] for r in p["decision"]["pair_probabilities"]]
            if p["target"] == context and pair and p["condition"] is not None
            else None,
            "realized_new": p["realized_new"],
        }

    def observe_stop(self):
        c, p = self.contract, self.pending
        if not p["stopped"]:
            raise ValueError("observe_stop called on active slot")
        self.total += 1
        if self.total in c["checkpoints"]:
            self.snapshots[self.total] = self.snapshot()
        self.pending = None
        return {
            "review": None,
            "stopped": True,
            "cells": self.learner.storage(),
            "counts": self.counts,
        }

    def observe(self, outcome):
        c, p = self.contract, self.pending
        if p["stopped"]:
            raise ValueError("observe called on stopped slot")
        x, a = p["realized"], p["probe"]
        self.learner.observe(x, a, outcome)
        self.counts[GRID.index(tuple(x))][a] += 1
        theory = p["decision"]
        pair = theory["pair"] if theory else None
        review = None
        if p["epoch"] is not None and not p["reallocated"] and not self.stopped_epoch and not p["is_recheck"]:
            if p["target"] == x:
                self.samples[p["condition"]].append(outcome)
            look = p["slot"] + 1
            if look == c["slots"] or look in c["looks"]:
                review = assess(self.theory, self.samples, c["gate"], self.cutoff)
                stop = "HORIZON" if look == c["slots"] else None
                if review["winner"] is not None:
                    stop = "VERIFIED" if look < c["slots"] else "HORIZON"
                    self.offset[review["winner"]] += min(review["ll_margin"], 2.0)
                elif look < c["slots"] and any(not side for side in self.samples):
                    stop = "ACCESS_FUTILITY"
                elif look < c["slots"] and not still_possible(
                    self.samples, (c["slots"] - look) // 2, c["gate"], self.cutoff
                ):
                    stop = "EVIDENCE_FUTILITY"
                review.update(
                    look=look,
                    stop=stop,
                    scope_serial=self.scope_serial,
                    decision=review["verdict"] if stop else "CONTINUE",
                )
                if stop:
                    self.previous_review = {
                        "epoch": p["epoch"],
                        "look": look,
                        "verdict": review["verdict"],
                        "reason": stop,
                        "winner": review["winner"],
                    }
                    if look < c["slots"]:
                        self.early = review
        self.total += 1
        if self.total in c["checkpoints"]:
            self.snapshots[self.total] = self.snapshot()
        self.pending = None
        w = normalized(self.learner, self.offset)
        return {
            "review": review,
            "stopped": False,
            "mixed_after": self.forecast(x)[a],
            "pair_weights_after": [w[i] for i in pair] if pair else None,
            "cells": self.learner.storage(),
            "counts": self.counts,
        }

    def readout(self, contexts):
        if self.total != self.contract["checkpoints"][-1] or self.readout_started:
            raise ValueError("readout must occur once after learning")
        self.readout_started = True
        return {
            t: [mix(model.member_predictions(x), normalized(model, offset)) for x in contexts]
            for t, (model, offset) in self.snapshots.items()
        }


def worker():
    model = None
    start = time.process_time()
    for line in sys.stdin:
        request = json.loads(line)
        op = request.pop("op")
        if op == "finish":
            print(json.dumps({"cpu_seconds": time.process_time() - start}), flush=True)
            return
        if model is not None and model.readout_started:
            raise ValueError("readout terminated learning")
        if op == "init":
            model = Inquiry(**request)
            result = model.learner.storage()
        else:
            handlers = {
                "intent": model.intent,
                "prepare_probe": model.prepare_probe,
                "observe": model.observe,
                "observe_stop": model.observe_stop,
                "readout": model.readout,
            }
            result = handlers[op](**request)
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    worker()
