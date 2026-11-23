"""One-step dispatch, live evidence checks, and bounded steering composition."""
import copy
from collections import defaultdict, deque
from itertools import product

import numpy as np

from p18_m0_unified.core_unified import digest
from p18_m1b.core import DEFAULT_OBSERVATION_SPACE
from p18_m1b.legacy_sequence import SequenceQualifiedLegacyCore

from .evidence import advance, analyze_local, choose_experiment, lower_binomial


def within(obs, bounds, slack=0.0):
    return all(lo - slack <= x <= hi + slack
               for x, lo, hi in zip(obs, bounds["lo"], bounds["hi"], strict=True))


class GroundedPlanner(SequenceQualifiedLegacyCore):
    def __init__(self, width, actions, *, targeted=False, expansion=False, composition=False, **kwargs):
        super().__init__(width, actions, **kwargs)
        self.targeted, self.expansion, self.composition = targeted, expansion, composition
        self.local_records = []
        self.rejections = []
        self.active_local = None
        self.progress = 0
        self.last_violation = None
        self.live_interface = None
        self.primitives = {}
        self.witnessed_prefixes = set()

    def checkpoint(self):
        result = super().checkpoint()
        keys = ("targeted", "expansion", "composition", "local_records", "rejections", "primitives")
        evidence = {name: copy.deepcopy(getattr(self, name)) for name in keys}
        evidence["primitives"] = {str(k): v for k, v in evidence["primitives"].items()}
        evidence["witnessed_prefixes"] = [list(x) for x in sorted(self.witnessed_prefixes)]
        result["m1c_evidence"] = {"state": evidence, "sha256": digest(evidence)}
        return result

    @classmethod
    def restore(cls, checkpoint):
        data = checkpoint["m1c_evidence"]
        if digest(data["state"]) != data["sha256"]:
            raise ValueError("M1c evidence hash mismatch")
        core = super().restore(checkpoint)
        evidence = copy.deepcopy(data["state"])
        evidence["primitives"] = {int(k): v for k, v in evidence["primitives"].items()}
        evidence["witnessed_prefixes"] = {tuple(x) for x in evidence["witnessed_prefixes"]}
        core.__dict__.update(evidence)
        core.open_goal(interface=None)
        return core

    def open_goal(self, *, interface):
        self.live_interface = interface
        self.active_local = None
        self.progress = 0
        self.last_violation = None

    def design(self, obs, goal, budget):
        if not self.live_interface or not (self.targeted or self.expansion):
            return None
        plan, rejected = choose_experiment(self, obs, goal, budget,
                                           targeted=self.targeted, expansion=self.expansion)
        self.rejections.append({"goal": goal, "state": obs, "proposals_rejected": rejected, "selected": plan})
        return plan

    def receive(self, plan, blocks):
        evaluation = analyze_local(self, plan, blocks)
        info = {"plan": plan, "blocks": blocks, "evaluation": evaluation}
        self.local_records.append(info)
        permitted = evaluation["qualified"] and (self.expansion or plan["observed_scope_exists_at_projected_end"])
        if permitted:
            self.active_local = info
            self.progress = 0
        return evaluation

    def build_primitives(self):
        """Use randomized, matched old steering transitions, with block as the unit."""
        by_action = defaultdict(dict)
        for experiment_index, trial in enumerate(self.trial_log):
            locked = trial["locked_design"]
            direct = {p[0]: (int(s), int(direction))
                      for s, dirs in locked["steering"].items() if len(dirs) == 2
                      for direction, p in dirs.items()}
            for block_index, block in enumerate(trial["blocks"]):
                left, right = block["0:1"], block["1:1"]
                self.witnessed_prefixes.update(tuple(step["action"] for step in path[:-1]) for path in (left, right))
                for idx, (l, r) in enumerate(zip(left[:-1], right[:-1])):
                    if l["action"] == r["action"]:
                        continue
                    if idx and [p["action"] for p in left[:idx]] != [p["action"] for p in right[:idx]]:
                        continue
                    if max(abs(x-y) for x,y in zip(l["pre"], r["pre"])) > 0.12:
                        continue
                    for actual, ctrl in ((l, r), (r, l)):
                        a = actual["action"]
                        if a not in direct:
                            continue
                        sensor, direction = direct[a]
                        est = advance(locked["dynamics"], a, actual["pre"])
                        witness = {"pre": actual["pre"], "post": actual["post"], "parameters": locked["dynamics"][a],
                                   "error": np.abs(np.asarray(actual["post"])-est).tolist(),
                                   "hit": direction * (actual["post"][sensor]-ctrl["post"][sensor]) > 0.30}
                        by_action[a].setdefault((experiment_index, block_index), witness)
        self.primitives = {}
        for action, items in by_action.items():
            samples = list(items.values())
            lower = lower_binomial(sum(w["hit"] for w in samples), len(samples))
            if lower < 0.60:
                continue
            x = np.asarray([w["pre"] for w in samples])
            self.primitives[action] = {"lo": x.min(axis=0).tolist(), "hi": x.max(axis=0).tolist(),
                                       "witness_starts": x.tolist(), "n_blocks": len(samples),
                                       "directional_lower": lower, "parameters": samples[-1]["parameters"],
                                       "radius": (np.max([w["error"] for w in samples], axis=0) + 0.025).tolist()}

    def _composed(self, obs, target, sign, floor):
        """The complete path need not be in the ledger. Every edge must be supported."""
        if not self.primitives or self.goal_horizon_remaining < 2:
            return None
        queue = deque([(list(obs), [0.0] * self.width, [], [])])
        while queue:
            cur, radius, route, bounds = queue.popleft()
            if route:
                for claim, node in self.records.items():
                    if node["target"] != target or not self._available(node) or node["epistemic_status"] != "CAUSAL_VERIFIED":
                        continue
                    dims = self.raw_inputs(node)
                    corners = []
                    for bits in product((-1, 1), repeat=len(dims)):
                        corner = cur.copy()
                        for i, d in zip(dims, bits):
                            corner[i] += d * radius[i]
                        corners.append(corner)
                    if all(self._within_scope(node, p, sign, floor) and sign*self.predict_record(node,p) >= floor
                           for p in corners + [cur]):
                        # Componentwise corners do not enclose arbitrary learned maps.
                        # Composition claims are restricted to partition/threshold response models.
                        if node["model"]["op"] not in ("PARTITION_2D", "THRESHOLD_1D") or node["depends_on"]:
                            continue
                        if len({self.cell(node, p) for p in corners+[cur]}) != 1:
                            continue
                        return {"action": route[0], "decision_mode": "COMPOSED_STEERING", "claim": claim,
                                "revision_id": node["revision_id"], "rule_id": node["rule_id"],
                                "depends_on": node["depends_on"], "sequence": route + [node["action"]],
                                "new_prefix": tuple(route) not in self.witnessed_prefixes,
                                "first_step_bounds": bounds[0], "cumulative_radius": radius}
            if len(route) >= min(3, self.goal_horizon_remaining - 1):
                continue
            for a, rules in sorted(self.primitives.items()):
                near = min(max(abs(u-v) for u,v in zip(cur,s)) for s in rules["witness_starts"])
                if near > 0.50 or not within([x-r for x,r in zip(cur,radius)], rules, 0.08) or not within(
                        [x+r for x,r in zip(cur,radius)], rules, 0.08):
                    continue
                nxt = advance({a: rules["parameters"]}, a, cur)
                next_r = [abs(al)*r+e for (al,_,_),r,e in zip(rules["parameters"],radius,rules["radius"])]
                if max(next_r) > 0.25:
                    continue
                tube = {"lo": [x-v for x,v in zip(nxt,next_r)], "hi": [x+v for x,v in zip(nxt,next_r)]}
                queue.append((nxt, next_r, route+[a], bounds+[tube]))
        return None

    def plan_goal(self, obs, target, sign, minimum, *, observation_space=None, diagnostic=None):
        if self.live_interface != DEFAULT_OBSERVATION_SPACE or observation_space != self.live_interface:
            return {"action": None, "decision_mode": "ABSTAIN", "reason": "INTERFACE_UNVERIFIED"}
        if self.last_violation is not None:
            return {"action": None, "decision_mode": "ABSTAIN", "reason": self.last_violation}
        if diagnostic is not None:
            return super().plan_goal(obs, target, sign, minimum,
                                     observation_space=observation_space, diagnostic=diagnostic)
        if self.active_local:
            info = self.active_local
            plan, proof = info["plan"], info["evaluation"]
            node = self.records[plan["claim"]]
            route = plan["routes"][0]
            if node["revision_id"] != plan["revision"] or not self._available(node) or list((target,sign,minimum)) != plan["goal"]:
                return {"action": None, "decision_mode": "ABSTAIN", "reason": "LOCAL_EVIDENCE_REVOKED"}
            if self.progress == 0:
                supported = list(obs) == plan["start"]
            else:
                supported = within(obs, proof["path_bounds"][self.progress-1], 0.015)
            if not supported or self.goal_horizon_remaining < len(route) - self.progress + 1:
                return {"action": None, "decision_mode": "ABSTAIN", "reason": "STATE_OUTSIDE_LOCAL_SCOPE"}
            if self.progress < len(route):
                action = route[self.progress]
                step_bounds = proof["path_bounds"][self.progress]
                mode = "LOCAL_WITNESSED_STEERING"
            else:
                if not within(obs, proof["terminal"], 0.015):
                    return {"action": None, "decision_mode": "ABSTAIN", "reason": "TERMINAL_OUTSIDE_LOCAL_SCOPE"}
                action, step_bounds, mode = plan["action"], None, "LOCAL_QUALIFIED_GOAL"
            return {"action": action, "decision_mode": mode, "claim": plan["claim"], "rule_id": node["rule_id"],
                    "revision_id": node["revision_id"], "depends_on": node["depends_on"], "sequence": route+[plan["action"]],
                    "first_step_bounds": step_bounds, "proof": proof["plan_sha256"]}
        native = super().plan_goal(obs,target,sign,minimum,observation_space=observation_space)
        if native["decision_mode"] == "QUALIFIED_GOAL" or not self.composition:
            return native
        return self._composed(obs,target,sign,minimum) or native

    def observe(self, next_obs):
        decision = self._decision
        update = super().observe(next_obs)
        if decision:
            mode = decision["decision_mode"]
            if mode in ("COMPOSED_STEERING", "LOCAL_WITNESSED_STEERING"):
                if not within(next_obs, decision["first_step_bounds"], 0.015):
                    self.last_violation = "INTERMEDIATE_PREDICTION_VIOLATION"
                    self.active_local = None
                    self._event("INTERMEDIATE_STATE_REJECTED", decision["claim"], decision=decision)
                else:
                    self.progress += int(mode == "LOCAL_WITNESSED_STEERING")
            if mode == "LOCAL_QUALIFIED_GOAL":
                self.active_local = None
        return update
