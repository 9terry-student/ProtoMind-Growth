"""Number-only Core worker with separate physical reachability learning and stopping."""
import itertools
import json
import math
from pathlib import Path
from random import Random
import sys
import time

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from prior import ACTIONS, Cells, information, mix
    from gate import assess, still_possible
else:
    from world_discovery_b.core import ACTIONS, Cells, information, mix
    from inquiry_003.gate import assess, still_possible


GRID = [(a, b, 0, 0) for a in range(2) for b in range(2)]
COMMANDS = tuple(itertools.product(range(3), repeat=2))


def normalized(learner, offset):
    logits = [(a + b) / 2 for a, b in zip(learner.evidence, offset)]
    maximum = max(logits)
    values = [math.exp(x - maximum) for x in logits]
    return [x / sum(values) for x in values]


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
    """Discounted Beta reachability estimator with time-based uncertainty regrowth.

    Never permanently clamps any condition's reachability to 0.
    """

    def __init__(self, cfg, slots_per_epoch):
        self.m0 = cfg["prior_strength"]
        self.gamma = cfg["forgetting"]
        self.rho = cfg["idle_decay_per_epoch"]
        self.kappa = cfg["ucb_kappa"]
        self.slots = slots_per_epoch
        self.s = [0.0] * 4
        self.f = [0.0] * 4
        self.last_step = [None] * 4
        self.attempts = [0] * 4
        self.hits = [0] * 4

    def observe_target(self, target_idx, hit, step):
        if self.last_step[target_idx] is not None:
            dt = max(0, step - self.last_step[target_idx])
            lam = self.rho ** (dt / self.slots)
            self.s[target_idx] *= lam
            self.f[target_idx] *= lam
        self.s[target_idx] = self.gamma * self.s[target_idx] + (1.0 if hit else 0.0)
        self.f[target_idx] = self.gamma * self.f[target_idx] + (0.0 if hit else 1.0)
        self.last_step[target_idx] = step
        self.attempts[target_idx] += 1
        self.hits[target_idx] += int(hit)

    def estimate(self, target_idx, p_comp, step):
        p_prior = min(max(p_comp, 0.05), 0.95)
        if self.last_step[target_idx] is None:
            lam = 1.0
        else:
            dt = max(0, step - self.last_step[target_idx])
            lam = self.rho ** (dt / self.slots)
        s_eff = lam * self.s[target_idx]
        f_eff = lam * self.f[target_idx]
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
            "s_eff": s_eff,
            "f_eff": f_eff,
        }


def pair_record(i, j, w, target, anchor):
    ids = sorted((i, j), key=lambda k: (-w[k], k))
    return ids, [[target[k], anchor[k]] for k in ids]


class Inquiry:
    def __init__(self, arm, contract):
        self.arm = arm
        if arm == "Q-O-S":
            self.policy, self.use_reach, self.allow_stop = "Q", False, False
        elif arm == "Q-R":
            self.policy, self.use_reach, self.allow_stop = "Q", True, False
        elif arm == "Q-R-STOP":
            self.policy, self.use_reach, self.allow_stop = "Q", True, True
        elif arm == "A-R-STOP":
            self.policy, self.use_reach, self.allow_stop = "A", True, True
        else:
            raise ValueError(f"unknown arm: {arm}")
        self.contract = contract
        self.learner = Cells()
        self.offset = [0.0] * len(self.learner.evidence)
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
        self.rng = Random(440019)
        self.cutoff = contract["alpha"] / (contract["epochs"] * len(contract["looks"]))

    def snapshot(self):
        return (self.learner.snapshot(), self.offset.copy())

    def forecast(self, context):
        return mix(self.learner.member_predictions(context), normalized(self.learner, self.offset))

    def _reach_info(self, routes):
        if not self.use_reach:
            return [
                {"mean": r, "std": 0.0, "ucb": r, "attempts": 0, "hits": 0, "s_eff": 0.0, "f_eff": 0.0}
                for _, r in routes
            ]
        return [self.reach.estimate(i, routes[i][1], self.total) for i in range(4)]

    def _epistemic_voi(self, target, action, members, w):
        """Exact Law of Total Variance of latent P(Y=1|x,a) under the mask mixture."""
        novelty = sum(self.counts[target]) == 0
        row = members[target][action]
        mean_p = sum(wi * pi for wi, pi in zip(w, row))
        between_var = sum(wi * (pi - mean_p) ** 2 for wi, pi in zip(w, row))
        cell_counts = self.learner.counts(GRID[target], action)
        within_var = sum(
            wi * pi * (1.0 - pi) / (n + 2.0)
            for wi, pi, (n, _) in zip(w, row, cell_counts)
        )
        total_var = within_var + between_var
        return total_var, between_var, within_var, novelty

    def candidate(self, reallocated):
        routes = self.routes.routes()
        reach_info = self._reach_info(routes)
        members = [self.learner.member_predictions(x) for x in GRID]
        w = normalized(self.learner, self.offset)
        opts = self.contract["objective"]

        ranked = []
        best_ev = -1.0
        best_ev_cell = None
        for target in range(4):
            r_eff = reach_info[target]["ucb"]
            for action in ACTIONS:
                support = self.counts[target][action]
                epi, bald, param, novelty = self._epistemic_voi(target, action, members, w)
                ev = r_eff * epi
                if ev > best_ev:
                    best_ev = ev
                    best_ev_cell = (target, action, epi, reach_info[target])
                if not self.use_reach:
                    bald = information(members[target][action], w)
                    factor = r_eff * (1.6 if novelty else 1.0) / math.sqrt(1 + support / 4)
                    if reallocated:
                        factor *= 1.5 if support == 0 else 1.0
                    score = factor * (bald + 0.05)
                    q_factor = factor
                else:
                    # Strictly separated physical reachability (r_eff) and info value (epi / q_voi)
                    score = ev * (1.2 if (reallocated and support == 0) else 1.0)
                    q_factor = r_eff / math.sqrt(1 + support / 4)
                ranked.append([score, target, action, novelty, q_factor, epi, bald, param])

        point = max(ranked, key=lambda row: row[0])
        question = None
        anchors = [i for i in range(4) if sum(self.counts[i])]
        if self.policy == "Q":
            best = -1.0
            for _, target, action, novelty, q_factor, epi, bald, param in ranked:
                t = members[target][action]
                for anchor in anchors:
                    if target == anchor or self.counts[anchor][action] < 2:
                        continue
                    a = members[anchor][action]
                    for i, j in itertools.combinations(range(len(w)), 2):
                        target_gap = abs(t[i] - t[j])
                        if (
                            min(w[i], w[j]) < opts["min_weight"]
                            or target_gap < opts["target_min_gap"]
                            or abs(a[i] - a[j]) > opts["anchor_max_gap"]
                        ):
                            continue
                        gap = abs((t[i] - a[i]) - (t[j] - a[j]))
                        info_val = gap * math.sqrt(w[i] * w[j])
                        score = q_factor * info_val
                        if score > best:
                            best = score
                            pair, probabilities = pair_record(i, j, w, t, a)
                            question = (target, action, anchor, pair, probabilities, score, novelty, info_val)

        if question is not None:
            target, action, anchor, pair, probabilities, score, novelty, info_val = question
            origin = "CORE_COMPETING_PREDICTIONS"
        else:
            score, target, action, novelty, _, epi, _, _ = point
            info_val = epi
            choices = [i for i in anchors if i != target]
            if not choices:
                raise ValueError("warmup did not provide two observed settings")
            t = members[target][action]
            anchor, i, j = max(
                itertools.product(choices, range(len(w)), range(len(w))),
                key=lambda v: math.sqrt(w[v[1]] * w[v[2]])
                * abs(
                    (t[v[1]] - members[v[0]][action][v[1]])
                    - (t[v[2]] - members[v[0]][action][v[2]])
                )
                if v[1] < v[2]
                else -1.0,
            )
            pair, probabilities = pair_record(i, j, w, t, members[anchor][action])
            origin = "GENERIC_ACQUISITION"

        return {
            "contexts": [list(GRID[target]), list(GRID[anchor])],
            "paths": [routes[target][0], routes[anchor][0]],
            "reach": [reach_info[target]["ucb"], reach_info[anchor]["ucb"]],
            "reach_mean": [reach_info[target]["mean"], reach_info[anchor]["mean"]],
            "reach_std": [reach_info[target]["std"], reach_info[anchor]["std"]],
            "reach_attempts": [reach_info[target]["attempts"], reach_info[anchor]["attempts"]],
            "reach_hits": [reach_info[target]["hits"], reach_info[anchor]["hits"]],
            "action": action,
            "pair": pair,
            "pair_probabilities": probabilities,
            "origin": origin,
            "score": score,
            "info_value": info_val,
            "best_expected_voi": best_ev,
            "best_ev_target": list(GRID[best_ev_cell[0]]),
            "best_ev_action": best_ev_cell[1],
            "prior_weights": [w[k] for k in pair],
            "target_gap": abs(probabilities[0][0] - probabilities[1][0]),
            "novel_target": novelty,
        }

    def _should_stop(self, proposal, is_epoch_start):
        if not self.allow_stop:
            return False
        cfg = self.contract["stopping"]
        if is_epoch_start and self.active_epochs_opened < cfg["min_active_epochs_before_full_stop"]:
            return False
        return proposal["best_expected_voi"] < cfg["voi_cost_hurdle"]

    def intent(self):
        c = self.contract
        if self.pending is not None or self.total >= c["checkpoints"][-1]:
            raise ValueError("invalid intent stage")
        index = self.total - c["warmup"]
        epoch, slot = divmod(index, c["slots"])
        proposal = new_theory = None
        reallocated = False
        stopped = False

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
                cand = self.candidate(reallocated=False)
                if self._should_stop(cand, is_epoch_start=True):
                    self.stopped_epoch = True
                    self.theory = None
                    proposal = cand
                    stopped = True
                    decision_mode = "STOP_INQUIRY"
                    condition = None
                else:
                    self.active_epochs_opened += 1
                    self.theory = cand
                    self.scope_serial += 1
                    new_theory = self.theory
                    proposal = self.theory
                    condition = 0
                    decision_mode = "CONTINUE"
            elif self.stopped_epoch:
                cand = self.candidate(reallocated=False)
                proposal = cand
                stopped = True
                decision_mode = "STOP_INQUIRY"
                condition = None
            elif self.early is None:
                proposal = self.theory
                condition = slot % 2
                decision_mode = "CONTINUE"
            else:
                cand = self.candidate(reallocated=True)
                proposal = cand
                reallocated = True
                if self._should_stop(cand, is_epoch_start=False):
                    stopped = True
                    decision_mode = "STOP_INQUIRY"
                    condition = None
                else:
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

        self.pending = {
            "index": self.total,
            "epoch": epoch if index >= 0 else None,
            "slot": slot if index >= 0 else None,
            "decision_mode": decision_mode,
            "stopped": stopped,
            "theory": new_theory,
            "decision": proposal,
            "commands": commands,
            "target": target,
            "probe": action,
            "reallocated": reallocated,
            "condition": condition,
            "parent": self.previous_review,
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
            self.reach.observe_target(t_idx, context == p["target"], p["index"])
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
            if p["target"] == context and pair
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
        if p["epoch"] is not None and not p["reallocated"] and not self.stopped_epoch:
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
