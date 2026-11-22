"""Sandbox attestation, scoped goal leases, and cold reidentification in the same Core."""
from __future__ import annotations

import copy

import numpy as np

from p18_m0_unified.core_unified import digest

from .core import DEFAULT_OBSERVATION_SPACE, UnifiedCausalConceptCore


class AttestedConceptCore(UnifiedCausalConceptCore):
    """Grant one goal decision after a fresh numerical action-signature challenge."""

    def __init__(self, width, actions, **parameters):
        super().__init__(width, actions, **parameters)
        self.interface_epoch = 1
        self.interface_state = "UNKNOWN"
        self.interface_history = []
        self.interface_events = []
        self.certificate = None
        self.challenge = None
        self.challenge_actions = 0
        self.goal_lease = None

    def _register(self, *args, **kwargs):
        node = super()._register(*args, **kwargs)
        node["interface_epoch"] = self.interface_epoch
        node["concept_id"] = f"{self.interface_epoch}:" + node["concept_id"]
        node["rule_id"] = f"{self.interface_epoch}:" + node["rule_id"]
        return node

    def seal_interface(self, *, step):
        """Freeze the calibrated dynamics and live prediction witnesses from this epoch."""
        if self.certificate is not None or self.interface_state == "REQUALIFICATION_REQUIRED" or self.challenge:
            return False
        if not any(n["epistemic_status"] == "CAUSAL_VERIFIED" and n["depends_on"] for n in self.records.values()):
            return False
        steering = self.learned_steering_map()
        if sum(len(d) == 2 for d in steering.values()) < 2:
            return False
        models = {}
        for action in range(self.actions):
            reliable = {}
            for target in range(self.width):
                key = f"{action}:{target}"
                node = self.records.get(key)
                alpha, beta, var = self._dyn_fit(action, target)
                if node and self._available(node):
                    reliable[str(target)] = {"claim": key, "revision": node["revision_id"]}
                elif self.action_counts[action] >= 12 and var < 0.022:
                    reliable[str(target)] = {"alpha": alpha, "beta": beta}
            if not reliable or not any(
                "claim" in witness or abs(witness.get("beta", 0.0)) >= 0.40
                for witness in reliable.values()
            ):
                return False
            models[str(action)] = reliable
        data = {"epoch": self.interface_epoch, "created_step": step, "space": self.config["observation_space"],
                "steering": {str(s): {str(k): list(v) for k, v in d.items()} for s, d in steering.items()},
                "action_witnesses": models}
        self.certificate = {**data, "sha256": digest(data)}
        self.interface_state = "REQUALIFICATION_REQUIRED"  # a fresh challenge is still mandatory
        self.interface_events.append({"event": "CERTIFICATE_LOCKED", "certificate": copy.deepcopy(self.certificate)})
        return True

    def start_challenge(self, *, space, block_id, goal, goal_observation, step):
        self.goal_lease = None
        cert = self.certificate
        if self.challenge or not cert:
            return False
        if space != cert["space"]:
            self._lose_interface("PUBLIC_CONTRACT_CHANGED", step)
            return False
        if cert["epoch"] != self.interface_epoch or self.interface_state == "UNKNOWN":
            return False
        for witnesses in cert["action_witnesses"].values():
            for witness in witnesses.values():
                if "claim" in witness:
                    node = self.records[witness["claim"]]
                    if not self._available(node) or node["revision_id"] != witness["revision"]:
                        self._lose_interface("WITNESS_REVISION_CHANGED", step)
                        return False
        actions = [int(a) for _ in range(2) for a in self.rng.permutation(self.actions)]
        self.challenge = {"block": block_id, "start": step, "actions": actions, "rows": [],
                          "goal_digest": digest([list(goal_observation), list(goal), space])}
        return True

    def _lose_interface(self, reason, step):
        self.interface_state = "UNKNOWN"
        self.goal_lease = None
        self.interface_events.append({"event": "ATTESTATION_FAILED", "reason": reason, "step": step,
                                      "epoch": self.interface_epoch, "trace": copy.deepcopy(self.challenge)})
        self.challenge = None

    def begin_reidentification(self, *, step, public_space=None):
        """Retire the old authority. Subsequent probes estimate a new mapping from scratch."""
        if self.interface_state != "UNKNOWN" or self.certificate is None or self.challenge:
            return False
        retired = super().checkpoint()
        self.interface_history.append({"epoch": self.interface_epoch, "step": step,
                                       "certificate": copy.deepcopy(self.certificate),
                                       "retired_checkpoint": retired})
        history, events = self.interface_history, self.interface_events
        config = self.config.copy()
        if public_space is not None:
            config["observation_space"] = public_space
        fresh = UnifiedCausalConceptCore(self.width, self.actions, **config)
        self.__dict__.update(fresh.__dict__)
        self.interface_epoch += 1
        self.interface_history, self.interface_events = history, events
        self.interface_state = "REQUALIFICATION_REQUIRED"
        self.certificate = self.challenge = self.goal_lease = None
        self.interface_events.append({"event": "REIDENTIFICATION_STARTED", "epoch": self.interface_epoch, "step": step})
        return True

    def seal_reidentified_interface(self, *, step):
        if self.certificate is not None:
            return False
        self.interface_state = "UNKNOWN"  # candidate seal consumes current evidence only
        return self.seal_interface(step=step)

    def _consume_intervention(self, *args):
        before = self.trial
        super()._consume_intervention(*args)
        if self.trial is None:
            for claim in before["claims"]:
                latest = self.records[claim]["qualification_history"][-1]
                latest["interface_epoch"] = self.interface_epoch
                latest["steering_evidence_sha256"] = digest(before["locked_design"])

    def prepare(self, obs, *, step, goal=None, observation_space=None):
        if self.challenge is None:
            return super().prepare(obs, step=step, goal=goal, observation_space=observation_space)
        if goal is not None:
            raise RuntimeError("goal supplied during sandbox attestation")
        self._last_step, self._last_obs = step, list(obs)
        self._goal = self._decision = None
        return {"selected": {"kind": "INTERFACE_PROBE"}, "alternatives": []}

    def act(self, *, draw=0, effective_question=None):
        if self.challenge is not None:
            action = self.challenge["actions"][len(self.challenge["rows"])]
            self._last_action = action
            self._decision = {"action": action, "decision_mode": "INTERFACE_PROBE"}
            return self._decision
        result = super().act(draw=draw, effective_question=effective_question)
        if self._goal is not None:
            self.goal_lease = None
        return result

    def observe(self, next_obs):
        if self.challenge is None:
            return super().observe(next_obs)
        if not self._decision or self._decision["decision_mode"] != "INTERFACE_PROBE":
            raise RuntimeError("interface observation requires a dispatched sandbox action")
        obs = self._last_obs
        a = self._last_action
        witnesses = self.certificate["action_witnesses"][str(a)]
        differences = {}
        for field, item in witnesses.items():
            target = int(field)
            if "claim" in item:
                prediction = obs[target] + self.predict_record(self.records[item["claim"]], obs)
            else:
                prediction = item["alpha"] * obs[target] + item["beta"]
            differences[field] = float(next_obs[target] - prediction)
        row = {"action": a, "pre": obs, "post": list(next_obs), "errors": differences, "step": self._last_step}
        self.challenge["rows"].append(row)
        self.challenge_actions += 1
        self._decision = None
        if max(abs(x) for x in differences.values()) > 0.26:
            self._lose_interface("NUMERICAL_SIGNATURE_MISMATCH", self._last_step)
        elif len(self.challenge["rows"]) == len(self.challenge["actions"]):
            self.goal_lease = {"epoch": self.interface_epoch, "certificate": self.certificate["sha256"],
                               "goal_digest": self.challenge["goal_digest"], "expires_step": self._last_step + 1}
            self.interface_state = "ATTESTED"
            self.interface_events.append({"event": "ATTESTATION_PASSED", "step": self._last_step,
                                          "epoch": self.interface_epoch, "trace": self.challenge})
            self.challenge = None
        return {"updates": []}

    def plan_goal(self, obs, target, sign, minimum, *, observation_space=None, diagnostic=None):
        lease = self.goal_lease
        if (self.interface_state != "ATTESTED" or lease is None or self._last_step != lease["expires_step"]
                or lease["epoch"] != self.interface_epoch
                or lease["goal_digest"] != digest([list(obs), [target, sign, minimum], observation_space])):
            return {"action": None, "decision_mode": "ABSTAIN",
                    "reason": "INTERFACE_UNKNOWN_OR_REQUALIFICATION_REQUIRED"}
        result = super().plan_goal(obs, target, sign, minimum, observation_space=observation_space,
                                   diagnostic=diagnostic)
        if result["action"] is not None:
            record = self.records[result["claim"]]
            if record["interface_epoch"] != self.interface_epoch:
                raise ValueError("cross-epoch plan authority")
            result["interface_epoch"] = self.interface_epoch
            result["interface_certificate"] = lease["certificate"]
        return result

    def checkpoint(self):
        payload = super().checkpoint()
        state = {key: copy.deepcopy(getattr(self, key)) for key in
                 ("interface_epoch", "interface_state", "interface_history", "interface_events",
                  "certificate", "challenge", "challenge_actions")}
        payload["interface"] = {"state": state, "sha256": digest(state)}
        return payload

    @classmethod
    def restore(cls, checkpoint):
        payload = checkpoint["interface"]
        if digest(payload["state"]) != payload["sha256"]:
            raise ValueError("interface ledger digest mismatch")
        core = super().restore(checkpoint)
        core.__dict__.update(copy.deepcopy(payload["state"]))
        # Restoring never restores an existing execution lease.
        core.goal_lease = None
        if core.interface_state == "ATTESTED":
            core.interface_state = "REQUALIFICATION_REQUIRED"
        return core
