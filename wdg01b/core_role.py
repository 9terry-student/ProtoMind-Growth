"""Local sandbox JSONL worker. Only public sensor data enters this process."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import resource
from random import Random
import sys
from time import process_time_ns

sys.path.insert(0, "/wdg")
from protocol import Observation, PriorManifest
from inquiry_core import InquiryCore

POLICIES = {"CORE_SELF_QUESTION": "A", "ACTION_ONLY": "F", "QUESTION_REMOVED": "B",
            "QUESTION_REPLACED": "C", "RANDOM": "E", "EXTERNAL_QUESTION": "D"}


class Empirical:
    """Laplace-smoothed full one-step sensor/action model, with pooled fallback."""
    def __init__(self, width):
        self.width = width
        self.rows = []

    def predict(self, obs, action):
        local = [y for x, a, y in self.rows if a == action and x == obs]
        pooled = [y for _, a, y in self.rows if a == action]
        rows = local or pooled
        return [(1 + sum(y[j] for y in rows))/(2 + len(rows)) for j in range(self.width)]

    def action(self, obs):
        return min(range(2), key=lambda a: sum(x == obs and action == a for x, action, _ in self.rows))

    def snapshot(self):
        return {"revision": len(self.rows), "observed_transitions": self.rows}


class PinnedAdapter:
    def __init__(self, arm):
        self.arm = arm
        self.trace = {}

    def initialize(self, prior_manifest: PriorManifest, seed: int):
        self.rng = Random(seed)
        sha = hashlib.sha256(Path("/wdg/inquiry_core.py").read_bytes()).hexdigest()
        if sha != prior_manifest.source_sha256 or prior_manifest.actions != 2:
            raise ValueError("pinned core or action mismatch")
        self.core = InquiryCore(prior_manifest.sensors, prior_manifest.actions)
        self.strong = Empirical(prior_manifest.sensors) if self.arm == "STRONG_GENERAL_LEARNER" else None
        return {"state": self.export_knowledge_revision(), "source_sha256": sha,
                "mount_ns": os.readlink("/proc/self/ns/mnt"), "pid_ns": os.readlink("/proc/self/ns/pid"),
                "executable_sha256": hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest(),
                "private_visible": any(Path(p).exists() for p in ("/vault/bundle.json", "/mnt/c", "/home"))}

    def observe(self, observation: Observation):
        self.current = observation
        self.x = list(observation.values)

    def propose_question(self):
        return self.prepared["selected"] if self.prepared else None

    def propose_competing_hypotheses(self):
        question = self.propose_question()
        if question is None:
            return []
        return [{"kind": kind, "target": question["rule"]["target"], "forecast": forecast}
                for kind, forecast in zip(("pooled", "conditional"), question["predictions"])]

    def choose_intervention(self, action_budget: int, forced=None):
        if action_budget != 1:
            raise ValueError("single intervention required")
        step, x = self.current.step, self.x
        if self.strong:
            action = forced if forced is not None else self.strong.action(x)
            self.trace = {"action": action, "questions": [], "selected": None, "rivals": []}
            return self.trace
        self.prepared = deepcopy(self.core.prepare(x, step, generate=forced is None and self.arm in
                         {"CORE_SELF_QUESTION", "QUESTION_REMOVED", "QUESTION_REPLACED"}))
        question = self.propose_question()
        rivals = self.propose_competing_hypotheses()
        draw = self.rng.randrange(2)
        policy = POLICIES[self.arm]
        effective = None
        if forced is not None:
            policy, draw = "E", forced
        elif self.arm == "CORE_SELF_QUESTION":
            effective = question
        elif self.arm == "QUESTION_REPLACED" and question:
            effective = {"source": "SUBSTITUTED_CONTROL", "parent_id": question["id"],
                         "interventions": [1-question["rule"]["action"]],
                         "target": (question["rule"]["target"]+1) % self.core.width}
        elif self.arm == "EXTERNAL_QUESTION":
            effective = {"source": "EXTERNAL_RESEARCH_AGENT", "interventions": [(step//2) % 2]}
        decision = self.core.act(policy, draw, effective)
        self.trace = {"decision": decision, "action": decision["action"], "rivals": rivals,
                      "questions": decision["questions"], "selected": question}
        return self.trace

    def same_state_controls(self, before):
        source = self.trace["decision"]
        controls = {}
        for label, policy in (("removed", "B"), ("replaced", "C"), ("action_only", "F")):
            clone = InquiryCore.restore(deepcopy(before))
            controls[label] = clone.decide(source["input"], source["step"], policy, source["draw"])
        return {label: {"action": selected["action"], "state_sha256": selected["state_sha256"],
                        "effective": selected["effective"]} for label, selected in controls.items()}

    def predict_before_observation(self, context: dict):
        if set(context) != {"observation", "actions"} or not context["actions"] or any(
                type(a) is not int or a not in (0, 1) for a in context["actions"]):
            raise ValueError("invalid public prediction context")
        observation({"observation": context["observation"], "step": 0})
        obs = context["observation"]
        applied = []
        nonbaseline = False
        for action in context["actions"]:
            if self.strong:
                probs = self.strong.predict(obs, action)
            else:
                values = self.core.predict(obs)
                applied.extend(rule for rule in values["applied_rules"] if rule.startswith(f"{action}:"))
                probs = [max(0., min(1., p)) for p in values["routed"][action]]
                nonbaseline |= probs != [max(0., min(1., p)) for p in values["baseline"][action]]
            obs = [int(p >= .5) for p in probs]
        return {"forecast": probs, "applied_rules": sorted(set(applied)),
                "forecast_changed_by_rule": nonbaseline}

    def replay_forecasts(self, snapshots, contexts):
        model, general = self.core, self.strong
        try:
            answers = []
            for snapshot in snapshots:
                if general:
                    self.strong = Empirical(general.width)
                    self.strong.rows = snapshot["observed_transitions"]
                else:
                    self.core = InquiryCore.restore(snapshot)
                answers.append([self.predict_before_observation(c) for c in contexts])
            return answers
        finally:
            self.core, self.strong = model, general

    def update_from_evidence(self, observation: Observation):
        y = list(observation.values)
        if self.strong:
            self.strong.rows.append([self.x, self.trace["action"], y])
            return {"updates": [], "revision": len(self.strong.rows)}
        return self.core.observe(y)

    def export_knowledge_revision(self):
        return self.strong.snapshot() if self.strong else self.core.checkpoint()

    def export_provenance_trace(self):
        return self.trace


def observation(request):
    ans = request["observation"]
    if len(ans) not in (1, 2) or any(type(x) is not int or x not in (0, 1) for x in ans):
        raise ValueError("numeric public sensor envelope")
    return Observation(tuple(ans), request["step"])


def main():
    adapter = None
    fields = {"init": {"arm", "width", "sha", "seed"}, "predict": {"contexts"},
              "replay_forecasts": {"snapshots", "contexts"},
              "decide": {"observation", "step", "forced"}, "feedback": {"observation", "step"},
              "snapshot": set()}
    for line in sys.stdin:
        req = json.loads(line)
        op = req.pop("op")
        if req.keys() != fields[op]:
            raise ValueError("private or unknown fields")
        if op == "init":
            adapter = PinnedAdapter(req["arm"])
            answer = adapter.initialize(PriorManifest(req["sha"], req["width"], 2), req["seed"])
        elif op == "predict":
            answer = [adapter.predict_before_observation(context) for context in req["contexts"]]
        elif op == "replay_forecasts":
            answer = adapter.replay_forecasts(req["snapshots"], req["contexts"])
        elif op == "decide":
            before = deepcopy(adapter.export_knowledge_revision())
            adapter.observe(observation(req))
            decision = adapter.choose_intervention(1, req["forced"])
            answer = {"before": before, **decision}
            if adapter.arm == "CORE_SELF_QUESTION" and decision["selected"]:
                answer["same_state_controls"] = adapter.same_state_controls(before)
        elif op == "feedback":
            feedback = adapter.update_from_evidence(observation(req))
            answer = {"feedback": feedback, "state": adapter.export_knowledge_revision()}
        else:
            answer = adapter.export_knowledge_revision()
        print(json.dumps({"result": answer, "cpu_ns": process_time_ns(),
                          "maxrss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
                         allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
