"""Trusted holdout evaluator. Receives evaluator-only material via read-only mounts."""
import hmac
import json
from pathlib import Path
import sys

# Python isolated mode omits the script directory. The mount holds only read-only role code.
sys.path.insert(0, "/")
from wdg.common import check, code_identity, digest, encode
from wdg.validation import compare, inspect, rollout


def sign(result, key):
    return {"result": result, "mac": hmac.digest(key, encode(result), "sha256").hex()}


def case_commitments(material):
    commitments = {}
    for name, case in material["holdouts"].items():
        world = material["worlds"][case["world"]]
        physics = {key: world[key] for key in ("tables", "observations", "switch_at")}
        check(type(case["initial"]) is int and 0 <= case["initial"] < 4
              and 0 < len(case["actions"]) <= 16
              and all(type(a) is int and a in world["actions"] for a in case["actions"]),
              "invalid held-out challenge")
        commitments[name] = digest([material["nonce"], physics, case["initial"], case["actions"]])
    return commitments


def main(request):
    operation = request["operation"]
    if operation == "interrupt":
        sys.exit(71)
    bundle = json.loads(Path("/vault/bundle.json").read_bytes())
    material = bundle["material"]
    check(digest(material) == bundle["seal"] == request["world_seal"], "world seal mismatch")
    worlds = material["worlds"]
    if operation == "inspect":
        return {"worlds": {name: inspect(world) for name, world in worlds.items()},
                "pairs": {left: {right: compare(world, worlds[right]) for right in worlds}
                          for left, world in worlds.items()},
                "case_commitments": case_commitments(material)}
    if operation == "observe":
        world = worlds[request["world"]]
        actions = request["actions"]
        check(len(actions) <= 16 and all(type(a) is int and a in world["actions"] for a in actions),
              "invalid public actions")
        index = request["reset"]
        check(type(index) is int and 0 <= index < len(world["reset_order"]), "invalid reset")
        observations, _ = rollout(world, world["reset_order"][index], actions)
        return {"observation": observations[-1], "actions": world["actions"], "tick": len(actions)}
    check(operation == "score", "unknown evaluator operation")
    lock = request["lock"]
    check(digest(lock) == request["lock_sha256"], "prediction seal mismatch")
    plan = lock["prediction"]
    check(plan["world_seal"] == bundle["seal"], "prediction bound to another world bundle")
    evaluator_sha = code_identity({name: Path("/wdg") / name
                                   for name in ("main.py", "common.py", "validation.py")})
    check(plan["evaluator_sha256"] == evaluator_sha, "evaluator version mismatch")
    cases = material["holdouts"]
    check(all(case in cases for case in plan["interventions"]), "unknown holdout case")
    commitments = case_commitments(material)
    check(plan["challenge_commitments"] == {case: commitments[case] for case in plan["interventions"]},
          "hidden challenge commitment mismatch")
    check(plan["decision_rule"] == "FALSIFIED_IF_ANY_HELDOUT_FINAL_OBSERVATION_DIFFERS",
          "unsupported decision rule")
    check(digest(request["transcripts"]) == plan["observations_sha256"], "transcript mismatch")
    results = {}
    for case in plan["interventions"]:
        spec = cases[case]
        trace = request["transcripts"].get(spec["world"])
        if trace:
            actions = [row["action"] for row in trace if "action" in row]
            probe = spec["actions"]
            check(not any(actions[i:i+len(probe)] == probe for i in range(len(actions))),
                  "holdout intervention was observed")
        observations, latent = rollout(worlds[spec["world"]], spec["initial"], spec["actions"])
        results[case] = {"observations": observations, "latent": latent,
                         "world": spec["world"], "actions": spec["actions"]}
    check(sum(len(value["actions"]) for value in results.values()) <= plan["budget"],
          "experiment budget exceeded")
    verdicts = {}
    for rival, forecasts in plan["predictions"].items():
        errors = [case for case, expected in forecasts.items()
                  if results[case]["observations"][-1] != expected]
        verdicts[rival] = {"verdict": "FALSIFIED" if errors else "CONSISTENT_IN_DEV",
                           "counterexamples": errors}
    return sign({"lock_sha256": request["lock_sha256"], "world_seal": bundle["seal"],
                 "attempt": request["attempt"], "evaluator_sha256": evaluator_sha,
                 "results": results, "verdicts": verdicts}, Path("/vault/key").read_bytes())


if __name__ == "__main__":
    print(encode(main(json.load(sys.stdin))).decode("ascii"))
