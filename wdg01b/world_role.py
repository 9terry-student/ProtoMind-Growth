"""WDG-01a truth-table evaluator reused through an independent interactive role."""
import hashlib
import json
import os
from pathlib import Path
from random import Random
import resource
import sys
from time import process_time_ns

sys.path.insert(0, "/")
from wdg.common import check, digest
from wdg.validation import rollout


def main():
    bundle = json.loads(Path("/vault/bundle.json").read_bytes())
    material = bundle["material"]
    check(bundle["seal"] == digest(material), "evaluator bundle corrupt")
    world, kind, seed = (material[k] for k in ("world", "kind", "seed"))
    width = len(world["observations"][0])
    rng = Random(seed)
    pairs = [(state, action) for state in range(4) for action in (0, 1)]
    rng.shuffle(pairs)
    schedule = [state for state, _ in pairs]
    for _ in range(3):
        states = list(range(4))
        rng.shuffle(states)
        schedule.extend(states)
    contexts = [{"observation": world["observations"][state], "actions": actions}
                for state in range(4) for actions in ([1, 0], [0, 1], [1, 1], [1, 0, 1])]
    for line in sys.stdin:
        req = json.loads(line)
        op = req["op"]
        if op == "identify":
            answer = {"seal": bundle["seal"], "mount_ns": os.readlink("/proc/self/ns/mnt"),
                      "pid_ns": os.readlink("/proc/self/ns/pid")}
        elif op == "observe":
            check(set(req) == {"op", "index"} and 0 <= req["index"] < len(schedule), "bad reset")
            i = req["index"]
            answer = {"observation": world["observations"][schedule[i]],
                      "warm_action": pairs[i][1] if i < len(pairs) else None, "step": i}
        elif op == "feedback":
            check(set(req) == {"op", "index", "action"} and
                  type(req["action"]) is int and req["action"] in (0, 1) and
                  0 <= req["index"] < len(schedule), "bad observation request")
            i, action = req["index"], req["action"]
            state = schedule[i]
            if kind == "NULL":
                # One unseen iid draw per episode and step, matched across arms and actions.
                stream = Random(f"{seed}/train/{i}")
                nxt = [stream.randrange(2) for _ in range(width)]
            else:
                nxt = rollout(world, state, [action])[0][-1]
            answer = {"observation": nxt, "step": i}
        elif op == "contexts":
            answer = contexts
        else:
            check(op == "reveal" and set(req) == {"op", "sealed", "sha"}, "unsupported evaluator request")
            record = req["sealed"]
            check(digest(record) == req["sha"] and record["stage"] == "PREDICTIONS_FROZEN"
                  and record["world_seals"][material["id"]] == bundle["seal"], "preregistration binding")
            bound = record["predictions"][material["id"]]
            check(bound and all(len(s["final"]) == len(contexts) for s in bound.values()),
                  "missing sealed forecasts")
            outcomes = []
            for position, context in enumerate(contexts):
                state = position//4
                actions = context["actions"]
                if kind == "NULL":
                    # Analytic conditional mean is public only after reveal. Retain realized outcomes too.
                    stream = Random(f"{seed}/test/{position}")
                    point = [stream.randrange(2) for _ in range(width)]
                    expected = [0.5]*width
                else:
                    point = rollout(world, state, actions)[0][-1]
                    expected = point
                outcomes.append({"target": point, "conditional_mean": expected})
            answer = {"outcomes": outcomes, "suite": material["id"], "lock_sha256": req["sha"],
                      "kind": kind, "context_sha256": digest(contexts)}
        print(json.dumps({"result": answer, "cpu_ns": process_time_ns(),
                          "maxrss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}), flush=True)


if __name__ == "__main__":
    main()
