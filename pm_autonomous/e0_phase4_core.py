"""A candidate retrieval path for the frozen E0 inquiry Core."""
import json
import sys
from time import process_time_ns

if __name__ == "__main__":
    sys.path.insert(0, "/code")
    from inquiry_core import InquiryCore, digest, fallback, prediction
else:
    from .e0_inquiry_core import InquiryCore, digest, fallback, prediction


class RetrievalCore(InquiryCore):
    """Keep Core-formed candidates in quarantine until independently verified."""

    def open_formation(self, checkpoint):
        fresh = InquiryCore.restore(checkpoint)
        self.__dict__.update(fresh.__dict__)
        self.quarantine = {}
        self.verified = {}
        return digest(self.checkpoint())

    def form(self, obs):
        # The frozen learner remains responsible for computing comparisons.
        before, candidates = self.pending
        inherited = self.knowledge.copy()
        revision = self.revision
        result = self.observe(obs)
        self.knowledge = inherited
        self.revision = revision
        compared = {row["key"]: row["effect"] for row in result["comparisons"]}
        self.quarantine = {digest(row["rule"]): row["rule"] for row in candidates}
        return {"action": before["action"], "observed": obs, "candidates": [
            {"rule": row["rule"], "formation_gain": compared[row["key"]]} for row in candidates
        ]}

    def verify(self, verdicts):
        if set(verdicts) != set(self.quarantine) or any(type(value) is not bool for value in verdicts.values()):
            raise ValueError("verdicts must address every Core-formed candidate exactly once")
        self.verified = {key: self.quarantine[key] for key, passed in verdicts.items() if passed}
        self.quarantine.clear()
        return sorted(self.verified)

    def route(self, obs, mode="natural"):
        """Natural mode requires only a new observation. Other modes are controls."""
        if mode not in ("natural", "forced", "blocked"):
            raise ValueError("unknown routing mode")
        table = self.predict(obs)
        baseline_action = fallback(table, obs, self.actions)
        rows = []
        for key, rule in self.verified.items():
            action, target = rule["action"], rule["target"]
            base = table["routed"][action][target]
            value = prediction(rule, obs)
            retrieved = mode == "forced" or (mode == "natural" and abs(value - base) >= 0.1)
            rows.append({"rule_id": key, "action": action, "target": target,
                         "baseline": base, "prediction": value, "retrieved": retrieved})
        # Illustrate each candidate against the identical baseline with one altered cell.
        for row in rows:
            action, target = row["action"], row["target"]
            routed = [values.copy() for values in table["routed"]]
            if row["retrieved"]:
                routed[action][target] = row["prediction"]
            row["selected"] = fallback({"routed": routed}, obs, self.actions)
            row["used"] = row["retrieved"] and row["selected"] == action and row["baseline"] != row["prediction"]
        # At most one rule can drive the actual action. A stable rule identifier breaks ties.
        selected = min((row for row in rows if row["used"]),
                       key=lambda row: (-abs(row["prediction"] - row["baseline"]), row["rule_id"]), default=None)
        return {"rules": rows, "baseline_action": baseline_action,
                "action": selected["selected"] if selected else baseline_action,
                "used_rule": selected["rule_id"] if selected else None}


def main():
    core = RetrievalCore(6, 5)
    allowed = {
        "open_formation": core.open_formation, "prepare": core.prepare, "act": core.act, "form": core.form,
        "predict": core.predict, "verify": core.verify, "route": core.route,
    }
    for line in sys.stdin:
        request = json.loads(line)
        command = request.pop("command")
        result = allowed[command](**request)
        print(json.dumps({"result": result, "cpu_ns": process_time_ns()}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
