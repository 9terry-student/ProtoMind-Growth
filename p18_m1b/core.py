"""Online numerical discovery, scoped action qualification and revision in one Core."""
from __future__ import annotations

import copy

import numpy as np

from p18_m01_safety.core_m01 import SafeUnifiedInquiryCore
from p18_m0_unified.core_unified import digest, eval_model_delta
from p18_m1a.concepts import TWO_D, fit_candidate, model_inputs

from .intervention import BLOCKS, STEPS_PER_BLOCK, analyze, choose_paths


DEFAULT_OBSERVATION_SPACE = "local-numeric-session"


class UnifiedCausalConceptCore(SafeUnifiedInquiryCore):
    """The authorizing graph and action policy stay on the observation loop."""

    def __init__(self, width, actions, *, seed=0, reuse=True, qualification_required=True, episodic=True,
                 observation_space=DEFAULT_OBSERVATION_SPACE, legacy_matched=False):
        super().__init__(width, actions)
        self.config = {"seed": seed, "reuse": reuse, "qualification_required": qualification_required,
                       "episodic": episodic, "observation_space": observation_space, "legacy_matched": legacy_matched}
        self.rng = np.random.default_rng(seed)
        self.records = {}
        self.snapshots = {}
        self.pending = {}
        self.rows = {str(a): [] for a in range(actions)}
        self.gates = {str(a): 0 for a in range(actions)}
        self.probe_counts = [0] * actions
        self.events = []
        self.evaluations = 0
        self.trial = None
        self.trial_log = []
        self.attempted = []
        self.counts = {"DISCOVERY": 0, "INTERVENTION": 0, "GOAL": 0}
        self._decision = None

    def _maybe_propose_and_lock(self, step):
        # In the episodic interface the same frozen fit grammar is scheduled by online windows.
        return [] if self.config["episodic"] else super()._maybe_propose_and_lock(step)

    def _event(self, tag, claim=None, **fields):
        self.events.append({"event": tag, "step": self._last_step, "claim": claim, **fields})

    def _dependencies_live(self, record):
        return all(self.records.get(key, {}).get("status") == "LIVE"
                   and self.records[key]["revision_id"] == rev
                   for key, rev in record["depends_on"])

    def _available(self, record):
        return record["status"] == "LIVE" and self._dependencies_live(record)

    def _project(self, record, obs, overrides=None):
        projected = list(obs)
        for i, (key, revision) in enumerate(record["feature_slots"]):
            node = self.records[key]
            if not self._available(node) or node["revision_id"] != revision:
                raise ValueError("the pinned virtual feature is unavailable")
            replacement = None if overrides is None else overrides.get(key)
            projected.append(eval_model_delta(node["model"], obs) if replacement is None else replacement)
        return projected

    def predict_record(self, record, obs, *, overrides=None):
        return eval_model_delta(record["model"], self._project(record, obs, overrides))

    def raw_inputs(self, record):
        raw = []
        for slot in model_inputs(record["model"]):
            if slot < self.width:
                raw.append(slot)
            else:
                source = self.records[record["feature_slots"][slot - self.width][0]]
                raw.extend(model_inputs(source["model"]))
        return sorted(set(raw))

    def cell(self, record, obs):
        model = record["model"]
        vector = self._project(record, obs)
        return "".join(str(int(vector[model[s]] >= model.get(c, 0.0))) for s, c in
                       (("s1", "cut1"), ("s2", "cut2")) if s in model)

    def _invalidate(self, claim, reason, *, clear_rows=True):
        node = self.records[claim]
        if node["status"] != "LIVE":
            return
        node["status"] = "HOLD"
        node["epistemic_status"] = "CAUSAL_UNRESOLVED"
        self._event("HOLD", claim, revision=node["revision_id"], reason=reason)
        a = str(node["action"])
        if clear_rows:
            self.rows[a] = []
            self.pending.pop(a, None)
            self.gates[a] = 0
        for dependent, other in list(self.records.items()):
            if [claim, node["revision_id"]] in other["depends_on"]:
                self._invalidate(dependent, "DEPENDENCY_HOLD", clear_rows=clear_rows)

    def _register(self, claim, action, target, model, refs, evidence, *, reified=False):
        old = self.records.get(claim)
        if old is not None:
            self._invalidate(claim, "SUPERSEDED", clear_rows=False)
            self.snapshots.setdefault(claim, []).append(copy.deepcopy(old))
        revision = old["revision_id"] + 1 if old else 1
        used = set(model_inputs(model))
        dependencies = [ref for i, ref in enumerate(refs, self.width) if i in used]
        # Only referenced virtual columns are stored. Remap local numerical indices.
        compact = {self.width + i: self.width + dependencies.index(ref) for i, ref in enumerate(refs)
                   if ref in dependencies}
        model = copy.deepcopy(model)
        for field in ("s1", "s2"):
            if model.get(field) in compact:
                model[field] = compact[model[field]]
        node = {
            "concept_id": "c:" + claim, "rule_id": f"r:{claim}:{revision}", "revision_id": revision,
            "status": "LIVE", "epistemic_status": "PREDICTIVE_ONLY", "qualification_scope": None,
            "sensor_mediation": "CAUSAL_UNRESOLVED", "action": action, "target": target, "model": model,
            "feature_slots": dependencies, "depends_on": dependencies, "reified": reified, "reuse_log": [],
            "evidence": evidence, "validation_context": evidence["context"], "qualification_history": [],
            "recent_errors": [], "source": "PROTOMIND_CORE_GENERATED",
        }
        if not self._dependencies_live(node):
            raise ValueError("cannot publish against a stale concept revision")
        self.records[claim] = node
        self._event("PREDICTIVE_REVISION" if old else "PREDICTIVE_APPROVAL", claim, revision=revision,
                    model=model, depends_on=dependencies, evidence=evidence)
        if reified:
            self._event("REIFIED", claim, revision=revision, concept_id=node["concept_id"])
        return node

    def _learn_episodic(self, obs, action, nxt):
        a = str(action)
        for claim, node in list(self.records.items()):
            if node["action"] != action or not self._available(node):
                continue
            true = nxt[node["target"]] - obs[node["target"]]
            error = abs(true - self.predict_record(node, obs))
            recent = node["recent_errors"]
            recent.append(round(error, 6))
            del recent[:-6]
            if len(recent) >= 4 and sum(v >= 0.33 for v in recent) >= 3:
                self._invalidate(claim, "FORWARD_PREDICTION_COUNTEREXAMPLES")
        self.probe_counts[action] += 1
        # Episode assignment is fixed before outcomes. Candidate fitting never uses validation rows.
        validation = self.probe_counts[action] % 3 == 0
        if validation and a in self.pending:
            self._validate_candidates(a, obs, nxt)
        if not validation:
            self.rows[a].append([self._last_step, list(obs), list(nxt)])
            del self.rows[a][:-120]
            n = len(self.rows[a])
            if a not in self.pending and n >= 32 and self.probe_counts[action] - self.gates[a] >= 18:
                self.gates[a] = self.probe_counts[action]
                self._lock_candidates(a)

    def _feature_refs(self, claim, target):
        if not self.config["reuse"]:
            return []
        return [[key, rec["revision_id"]] for key, rec in sorted(self.records.items())
                if key != claim and rec["target"] != target and rec["reified"] and self._available(rec)]

    def _lock_candidates(self, a):
        action = int(a)
        raw_x = np.asarray([r[1] for r in self.rows[a]])
        raw_y = np.asarray([r[2] for r in self.rows[a]]) - raw_x
        steer = self.direct_controllable_sensors()
        pending = {}
        for target in range(self.width):
            claim = f"{a}:{target}"
            old = self.records.get(claim)
            if target in steer or raw_y[:, target].std() < 0.14 or (old and self._available(old)):
                continue
            y = raw_y[:, target]
            previous = old["model"] if old and not old["depends_on"] else None
            raw, lower, n = fit_candidate(raw_x, y, target, preferred=previous)
            self.evaluations += n
            refs = self._feature_refs(claim, target)
            candidates = [{"model": raw, "refs": []}] if raw["op"] != "CONSTANT" else []
            if refs:
                shifted = np.column_stack((raw_x, *[[self.predict_record(self.records[key], row) for row in raw_x]
                                                     for key, _ in refs]))
                pairs = [(i, j) for i in range(self.width) if i != target
                         for j in range(self.width, shifted.shape[1])]
                preferred = self._remap_prior(old, refs)
                aug, _, n = fit_candidate(shifted, y, target, pairs=pairs, preferred=preferred)
                self.evaluations += n
                used = model_inputs(aug)
                if any(i >= self.width for i in used):
                    candidates.append({"model": aug, "refs": refs})
            if candidates:
                pending[claim] = {"count": 0, "candidates": candidates, "lower": lower, "constant": float(y.mean()),
                                  "target": target, "lock_step": self._last_step, "fit_count": len(y),
                                  "fit_hash": digest(self.rows[a]), "validation_steps": []}
                self._event("LOCKED_CANDIDATES", claim, count=len(candidates), refs=refs, fit_count=len(y))
        if pending:
            self.pending[a] = pending

    def _remap_prior(self, old, refs):
        if not old or not old["depends_on"]:
            return None
        names = [key for key, _ in refs]
        prior = old["model"].copy()
        for field in ("s1", "s2"):
            slot = prior.get(field, -1)
            if slot >= self.width:
                name = old["feature_slots"][slot - self.width][0]
                if name not in names:
                    return None
                prior[field] = self.width + names.index(name)
        return prior

    def _validate_candidates(self, a, obs, nxt):
        pending = self.pending.get(a, {})
        for claim, lock in list(pending.items()):
            y = nxt[lock["target"]] - obs[lock["target"]]
            lock["validation_steps"].append(self._last_step)
            lock["count"] += 1
            lock.setdefault("base_errors", []).append((y - lock["constant"]) ** 2)
            lock.setdefault("lower_errors", []).append((y - eval_model_delta(lock["lower"], obs)) ** 2)
            current = []
            for candidate in lock["candidates"]:
                if not self._dependencies_live({"depends_on": candidate["refs"]}):
                    continue
                pred = self.predict_record({"model": candidate["model"], "feature_slots": candidate["refs"]}, obs)
                candidate.setdefault("errors", []).append((y - pred) ** 2)
                current.append(candidate)
            lock["candidates"] = current
            if lock["count"] < 10 and current:
                continue
            if current:
                best = min(current, key=lambda r: float(np.mean(r["errors"])))
                err = float(np.mean(best["errors"]))
                base = float(np.mean(lock["base_errors"]))
                lower = float(np.mean(lock["lower_errors"]))
                if err < min(0.042, 0.55 * base):
                    model = best["model"]
                    reified = not best["refs"] and model["op"] in TWO_D and err < 0.55 * lower
                    info = {"context": "EPISODIC_NATURAL_OBSERVATION", "lock_step": lock["lock_step"],
                            "fit_count": lock["fit_count"], "fit_hash": lock["fit_hash"], "mse": err,
                            "constant_mse": base, "lower_mse": lower, "validation_steps": lock["validation_steps"]}
                    if "rollback_of" in lock:
                        info["rollback_of"] = lock["rollback_of"]
                    self._register(claim, int(a), lock["target"], model, best["refs"], info, reified=reified)
                else:
                    self._event("PREDICTIVE_GATE_FAILED", claim, validation_mse=err, constant_mse=base)
            pending.pop(claim, None)
        if not pending:
            self.pending.pop(a, None)

    def request_rollback(self, claim):
        """Propose a retired model using upcoming holdout probes and no old action authority."""
        old = self.snapshots.get(claim, [])
        if not old or not self._dependencies_live(old[-1]):
            return False
        snapshot = old[-1]
        action = str(snapshot["action"])
        target = snapshot["target"]
        if not self.rows[action] or self._available(self.records[claim]):
            return False
        current_rows = self.rows[action]
        mean = float(np.mean([r[2][target] - r[1][target] for r in current_rows]))
        constant = {"op": "CONSTANT", "mean": mean}
        self.pending.setdefault(action, {})[claim] = {
            "count": 0, "candidates": [{"model": snapshot["model"], "refs": snapshot["feature_slots"]}],
            "lower": constant, "constant": mean, "target": target, "lock_step": self._last_step,
            "fit_count": len(current_rows), "fit_hash": digest(current_rows), "validation_steps": [],
            "rollback_of": snapshot["revision_id"],
        }
        self._event("ROLLBACK_PROPOSED", claim, revision=snapshot["revision_id"])
        return True

    def _inherit_online_records(self):
        for claim, old in self.memory.items():
            latest = self.records.get(claim)
            if old["status"] not in ("APPROVED", "REVISED", "RESTORED") or old.get("live_model") is None:
                if latest and self._available(latest):
                    self._invalidate(claim, "M01_COUNTEREXAMPLE", clear_rows=False)
                continue
            model = old["live_model"]
            if latest and self._available(latest) and latest["model"] == model:
                continue
            self._register(claim, old["action"], old["target"], model, [],
                           {"context": "M01_ONLINE_COMPATIBILITY", "inherited_evidence": old["prospective_evidence"]},
                           reified=model["op"] in TWO_D)

    def _has_matched_protocol(self):
        return self.config["episodic"] or self.config.get("legacy_matched", False)

    def request_experiment(self, remaining):
        """The runner supplies repeatable starts. The Core selects claim and actions."""
        steps = STEPS_PER_BLOCK + (0 if self.config["episodic"] else 2)
        if not self._has_matched_protocol() or self.trial or remaining < BLOCKS * steps:
            return False
        mapping = self.learned_steering_map()
        if sum(len(directions) == 2 for directions in mapping.values()) < 2:
            return False
        ready = []
        for key, rec in self.records.items():
            if (self._available(rec) and rec["epistemic_status"] in ("PREDICTIVE_ONLY", "CAUSAL_UNRESOLVED")
                    and any(len(mapping.get(s, {})) == 2 for s in self.raw_inputs(rec))
                    and [key, rec["revision_id"]] not in self.attempted):
                ready.append((bool(rec["depends_on"]), key, rec))
        if not ready:
            return False
        _, anchor, rec = max(ready, key=lambda x: (x[0], -x[2]["action"], x[1]))
        action = rec["action"]
        group = [key for _, key, item in ready if item["action"] == action]
        controls = [a for a in range(self.actions) if a != action and len(self.rows[str(a)]) >= 6]
        if not controls:
            return False
        def control_cost(a):
            rows = self.rows[str(a)]
            return max(float(np.mean([abs(r[2][self.records[key]["target"]] -
                                         self.records[key]["model"].get("decay_alpha", 1.0) *
                                         r[1][self.records[key]["target"]]) for r in rows])) for key in group)
        control = min(controls, key=control_cost)
        locked_design = {"steering": {str(s): {str(d): list(item) for d, item in directions.items()}
                                      for s, directions in mapping.items()},
                         "dynamics": [[list(self._dyn_fit(a, s)) for s in range(self.width)]
                                      for a in range(self.actions)]}
        self.trial = {"anchor": anchor, "claims": group, "action": action, "control": control, "blocks": [],
                      "locked_design": locked_design,
                      "locked_revisions": {key: self.records[key]["revision_id"] for key in group},
                      "remaining_paths": [], "current": []}
        for claim in group:
            node = self.records[claim]
            node["epistemic_status"] = "INTERVENTION_ELIGIBLE"
            self.attempted.append([claim, node["revision_id"]])
        self._event("INTERVENTION_DESIGNED", anchor, claims=group, control=control,
                    locked_revisions=self.trial["locked_revisions"], blocks=BLOCKS)
        return True

    def start_block(self, start):
        trial = self.trial
        paths = choose_paths(self, self.records[trial["anchor"]], start, trial["locked_design"])
        if paths is None:
            raise ValueError("candidate lost both feasible steering paths")
        assignments = [[f"{route}:{arm}", steering + [trial["action"] if arm else trial["control"]]]
                       for route, steering in enumerate(paths) for arm in (0, 1)]
        if not self.config["episodic"]:
            assignments.extend([[f"N:{arm}", [trial["action"] if arm else trial["control"]]] for arm in (0, 1)])
        trial["remaining_paths"] = [assignments[k] for k in self.rng.permutation(len(assignments))]
        trial["current"] = []
        trial["block"] = {}
        return len(assignments)

    def _consume_intervention(self, pre, action, nxt):
        trial = self.trial
        key, path = trial["remaining_paths"][0]
        current = trial["current"]
        if path[len(current)] != action:
            raise RuntimeError("intervention action differs from allocation")
        current.append({"step": self._last_step, "action": action, "pre": pre, "post": nxt})
        if len(current) != len(path):
            return
        trial["block"][key] = current
        trial["current"] = []
        trial["remaining_paths"].pop(0)
        if trial["remaining_paths"]:
            return
        trial["blocks"].append(trial.pop("block"))
        if len(trial["blocks"]) == BLOCKS:
            for claim in trial["claims"]:
                record = self.records[claim]
                assert record["revision_id"] == trial["locked_revisions"][claim] and self._available(record)
                result = analyze(self, record, trial["blocks"], trial["control"], trial["locked_design"]["steering"],
                                 dynamics=None if self.config["episodic"] else trial["locked_design"]["dynamics"])
                result["observation_space"] = self.config["observation_space"]
                record["epistemic_status"] = "CAUSAL_VERIFIED" if result["qualified"] else "CAUSAL_UNRESOLVED"
                record["qualification_scope"] = result if result["qualified"] else None
                record["qualification_history"].append(result)
                self._event("ACTION_QUALIFICATION", claim, result=result, revision=record["revision_id"])
            self.trial_log.append(trial)
            self.trial = None

    def _within_scope(self, node, obs, goal_sign, minimum):
        if node["epistemic_status"] != "CAUSAL_VERIFIED" or not node["qualification_scope"]:
            return False
        scope = node["qualification_scope"]
        if scope["observation_space"] != self.config["observation_space"]:
            return False
        supported = scope["support"].get(self.cell(node, obs))
        if supported is None:
            return False
        return (supported["sign"] == goal_sign and minimum <= supported["min_signed_effect"] - 0.08
                and all(lo - 0.19 <= obs[i] <= hi + 0.19 for i, lo, hi in
                        zip(scope["raw_inputs"], supported["min"], supported["max"])))

    def plan_goal(self, obs, target, sign, minimum, *, observation_space=None, diagnostic=None):
        choices, predictive = [], []
        if not self._has_matched_protocol():
            # Historical worlds without a repeated-start provider retain predictive access only.
            return {"action": None, "decision_mode": "ABSTAIN", "reason": "NO_MATCHED_RESET_PROTOCOL"}
        if observation_space is None or observation_space != self.config["observation_space"]:
            return {"action": None, "decision_mode": "ABSTAIN", "reason": "OBSERVATION_SPACE_UNVERIFIED"}
        for claim, node in self.records.items():
            if node["target"] != target or not self._available(node):
                continue
            replacements = None if diagnostic is None else diagnostic["replacements"]
            predicted = sign * self.predict_record(node, obs, overrides=replacements)
            if predicted < minimum:
                continue
            predictive.append(claim)
            if (diagnostic is not None or not self.config["qualification_required"]
                    or self._within_scope(node, obs, sign, minimum)):
                choices.append((predicted, claim, node))
        if not choices:
            return {"action": None, "decision_mode": "ABSTAIN",
                    "reason": "UNQUALIFIED_OR_OUT_OF_SCOPE" if predictive else "NO_SUPPORTED_MODEL",
                    "query_candidates": predictive}
        value, claim, node = max(choices, key=lambda choice: (choice[0], choice[1]))
        mode = ("DIAGNOSTIC_OVERRIDE" if diagnostic is not None else
                "QUALIFIED_GOAL" if self.config["qualification_required"] else "UNQUALIFIED_GOAL_ABLATION")
        return {"action": node["action"], "decision_mode": mode, "claim": claim, "rule_id": node["rule_id"],
                "revision_id": node["revision_id"], "forecast_signed": value,
                "depends_on": copy.deepcopy(node["depends_on"]), "epistemic_status": node["epistemic_status"]}

    def predict_next_state(self, obs, action, **kwargs):
        if not self.config["episodic"]:
            return super().predict_next_state(obs, action, **kwargs)
        output = []
        for target, value in enumerate(obs):
            claim = f"{action}:{target}"
            node = self.records.get(claim)
            if node is not None and self._available(node):
                output.append(float(value + self.predict_record(node, obs)))
            else:
                alpha, beta, _ = self._dyn_fit(action, target)
                output.append(float(alpha * value + beta))
        return output

    def plan_goal_action(self, obs, target_sensor, desired_sign, min_delta, *, observation_space=None, **_unused):
        return self.plan_goal(obs, target_sensor, desired_sign, min_delta, observation_space=observation_space)

    def prepare(self, obs, *, step, goal=None, observation_space=None):
        self._decision = None
        if not self.config["episodic"] and goal is None and self.trial is None:
            prepared = super().prepare(obs, step=step)
            self._goal = None
            return prepared
        self._last_step, self._last_obs, self._goal = step, list(obs), goal
        self._goal_observation_space = observation_space
        if goal is not None:
            return {"selected": self.plan_goal(obs, *goal, observation_space=observation_space), "alternatives": []}
        if self.trial:
            return {"selected": {"kind": "PROSPECTIVE_RANDOMIZED_EXPERIMENT", "claim": self.trial["anchor"]},
                    "alternatives": []}
        return {"selected": {"kind": "BALANCED_EXPLORATION"}, "alternatives": []}

    def act(self, *, draw=0, effective_question=None):
        if self._goal is not None:
            self._decision = self.plan_goal(self._last_obs, *self._goal, observation_space=self._goal_observation_space)
            self._event("GOAL_DECISION", self._decision.get("claim"), decision=copy.deepcopy(self._decision))
            if self._decision["action"] is None:
                self._last_action = None
                return self._decision
        elif self.trial:
            _, path = self.trial["remaining_paths"][0]
            self._decision = {"action": path[len(self.trial["current"])], "decision_mode": "INTERVENTION"}
        elif not self.config["episodic"]:
            self._decision = super().act(draw=draw, effective_question=effective_question)
        else:
            smallest = min(self.probe_counts)
            options = [a for a in range(self.actions) if self.probe_counts[a] == smallest]
            self._decision = {"action": options[int(draw) % len(options)], "decision_mode": "DISCOVERY"}
        self._last_action = self._decision["action"]
        return self._decision

    def observe(self, next_obs):
        if self._decision is None or self._last_action is None:
            raise RuntimeError("observe requires an executed decision")
        action, obs, nxt = self._last_action, self._last_obs, list(next_obs)
        if self._goal is not None:
            self.counts["GOAL"] += 1
            node = self.records[self._decision["claim"]]
            trace = {"step": self._last_step, "rule_id": node["rule_id"], "action": action,
                     "goal": list(self._goal), "actual_delta": nxt[node["target"]] - node["model"].get("decay_alpha", 1.0) * obs[node["target"]],
                     "depends_on": copy.deepcopy(node["depends_on"])}
            node["reuse_log"].append(trace)
            for claim, _ in node["depends_on"]:
                self.records[claim]["reuse_log"].append(trace)
            self._event("GOAL_OBSERVED", self._decision["claim"], result=trace)
            if self._decision["decision_mode"] == "QUALIFIED_GOAL" and self._goal[1] * trace["actual_delta"] <= 0:
                self._invalidate(self._decision["claim"], "QUALIFIED_GOAL_SIGN_COUNTEREXAMPLE")
            update = {"updates": []}
        elif self.trial:
            self.counts["INTERVENTION"] += 1
            self._consume_intervention(obs, action, nxt)
            update = {"updates": []}
        else:
            update = super().observe(nxt)
            self.counts["DISCOVERY"] += 1
            if self.config["episodic"]:
                self._learn_episodic(obs, action, nxt)
            else:
                self._inherit_online_records()
                if self.config.get("legacy_matched", False):
                    rows = self.rows[str(action)]
                    rows.append([self._last_step, obs, nxt])
                    del rows[:-120]
        self._decision = None
        return update

    def checkpoint(self):
        base = super().checkpoint()
        keys = ("config", "records", "snapshots", "pending", "rows", "gates", "probe_counts", "events",
                "evaluations", "trial", "trial_log", "attempted", "counts")
        state = {key: copy.deepcopy(getattr(self, key)) for key in keys}
        state["rng"] = copy.deepcopy(self.rng.bit_generator.state)
        base["m1b"] = {"state": state, "sha256": digest(state)}
        return base

    @classmethod
    def restore(cls, checkpoint):
        base = SafeUnifiedInquiryCore.restore(checkpoint)
        payload = checkpoint["m1b"]
        if digest(payload["state"]) != payload["sha256"]:
            raise ValueError("integration checkpoint digest mismatch")
        state = copy.deepcopy(payload["state"])
        rng = state.pop("rng")
        core = cls(base.width, base.actions, **state["config"])
        core.__dict__.update(base.__dict__)
        core.__dict__.update(state)
        core.rng.bit_generator.state = rng
        if not all(node["status"] != "LIVE" or core._dependencies_live(node) for node in core.records.values()):
            raise ValueError("checkpoint has a stale live dependency")
        return core
