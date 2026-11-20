"""Instrument the fixed Phase 3 fixture using the existing E0 sandbox roles."""
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import sys
from threading import Event, Thread

from e0_sandbox import CORE, HERE, REPO, Sandbox, SandboxError, supervise_input

CORE_SOURCES = [(HERE / CORE, "inquiry_core.py")]
WORLD_SOURCES = [(HERE / "e0_phase3_world.py", "world.py"),
                 (REPO / "track_b_origin/environment.py", "origin_world.py")]
CHECKER = HERE / "e0_phase3_check.py"


def read(path):
    return json.loads(path.read_bytes())


def key(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def channel(worker, trace, order=None, label=None):
    def call(command, **body):
        result = worker.send(command, **body)
        if order is not None:
            order.append([label, len(trace)])
        trace.append([{"command": command, **body}, result])
        return result

    return call


def delivered(arm, draft, action_count):
    question = draft["selected"]
    if arm == "D":
        return {"source": "EXTERNAL_FIXED_CONTROL", "interventions": [0], "target": 0}
    if not question or arm not in {"A", "C", "A_FORM", "A_CONTENT"}:
        return None
    if arm == "C":
        alternatives = [row for row in draft["questions"]
                        if row["interventions"] != question["interventions"]]
        if alternatives:
            other = max(alternatives, key=lambda row: row["score"])
            return {**other, "source": "SUBSTITUTED_CONTROL", "parent_id": question["id"]}
        return {**question, "source": "SUBSTITUTED_CONTROL", "parent_id": question["id"],
                "interventions": [(question["interventions"][0] + 1) % action_count],
                "predictions": list(reversed(question["predictions"]))}
    if arm == "A_FORM":
        # Preserve the question, including both competing predictions.
        return {"wording": "Compare the two forecasts under the proposed intervention.",
                **dict(reversed(list(question.items())))}
    if arm == "A_CONTENT":
        # Reverse the direction of the competing forecast, keeping the pooled value.
        pooled, conditional = question["predictions"]
        return {**question, "predictions": [pooled, pooled + (pooled - conditional)]}
    return question


def measure(role, plan):
    core = role(CORE_SOURCES, ["/code/inquiry_core.py"], wall=30, cpu=12)
    world = role(WORLD_SOURCES, ["/code/world.py"], numpy=True, wall=30, cpu=12)
    raw = {"cold": [], "warmup": [], "episodes": [], "evaluation": []}
    cold = channel(core, raw["cold"])
    dimensions = {"width": plan["width"], "actions": plan["action_count"]}
    cold("init", **dimensions)
    cold("prepare", obs=[0] * plan["width"], step=0)
    count = plan["warmup_steps_per_block"]
    for block in range(plan["warmup_blocks"]):
        row = {"core": [], "world": [], "order": []}
        raw["warmup"].append(row)
        learn = channel(core, row["core"], row["order"], "core")
        env = channel(world, row["world"], row["order"], "world")
        if block == 0:
            learn("init", **dimensions)
        initial = env("reset", seed=plan["warmup_first_seed"] + block)
        for offset in range(count):
            step = block * count + offset
            draw = (3 * step + block) % plan["action_count"]
            learn("prepare", obs=initial["observation"], step=step, generate=False)
            decision = learn("act", policy="E", draw=draw, effective=None)
            initial = env("step", action=decision["action"])
            learn("observe", obs=initial["observation"])
        if block == plan["warmup_blocks"] - 1:
            raw["common"] = learn("checkpoint")

    for index, seed in enumerate(plan["paired_seeds"]):
        for arm in plan["arms"]:
            row = {"arm": arm, "core": [], "world": [], "order": []}
            raw["episodes"].append(row)
            learn = channel(core, row["core"], row["order"], "core")
            env = channel(world, row["world"], row["order"], "world")
            start = env("reset", seed=seed)
            learn("restore", checkpoint=raw["common"])
            diagnosis = learn("prepare", obs=start["observation"], step=plan["warmup_blocks"] * count + index)
            policy = arm if arm in "ABCDEF" else "A"
            question = delivered(arm, diagnosis, plan["action_count"])
            row["wire_keys"] = list(question or {})
            action = learn("act", policy=policy, draw=plan["policy_draws"][index],
                           effective=question)
            reply = env("step", action=action["action"])
            learn("observe", obs=reply["observation"])
            learn("checkpoint")

    # Evaluation truth and RNG state are collected on an evaluator-only channel.
    evaluator = role(WORLD_SOURCES, ["/code/world.py"], numpy=True, wall=20, cpu=8)
    for seed in plan["heldout_seeds"] + plan["reuse_seeds"]:
        for action in range(plan["action_count"]):
            trace = []
            raw["evaluation"].append(trace)
            env = channel(evaluator, trace)
            env("reset", seed=seed)
            env("step", action=action)

    # Use an invented field and no evaluation values when testing the Core boundary.
    invalid = role(CORE_SOURCES, ["/code/inquiry_core.py"])
    invalid.send("init", **dimensions)
    packet = {"command": "prepare", "obs": [0] * plan["width"], "step": 0, "evaluation_truth": "FORBIDDEN_FIELD"}
    try:
        invalid.send(**packet)
    except SandboxError:
        pass
    else:
        raise SandboxError("Core accepted an evaluator-only field")
    meter = invalid.finish(check=False)
    if meter["exit_code"] != 1 or not meter["scope"] or "evaluation_truth" not in meter["stderr"]:
        raise SandboxError("Core rejected the field without expected process evidence")
    raw["forbidden_field"] = {"request": packet, "exit_code": meter["exit_code"], "stderr": meter["stderr"]}
    return raw, meter


def reuse(role, plan, custody):
    raw = custody["measure"]["result"]
    qualified = custody["qualify"]["result"]
    core = role(CORE_SOURCES, ["/code/inquiry_core.py"], wall=28, cpu=10)
    common = raw["common"]
    pairs = []
    by_seed = {trace[0][0]["seed"]: trace[0][1]["observation"] for trace in raw["evaluation"]}
    for rule in qualified["verified_rules"]:
        claim = f"{rule['action']}:{rule['target']}"
        if claim in common["knowledge"]:
            raise SandboxError("reuse candidate must be novel at the access baseline")
        allow = {**common, "knowledge": {**common["knowledge"], claim: rule}}
        for seed in plan["reuse_seeds"]:
            trace = []
            pairs.append({"rule_sha256": key(rule), "seed": seed, "core": trace})
            learn = channel(core, trace)
            for state in (common, allow):
                learn("restore", checkpoint=state)
                learn("reuse_action", obs=by_seed[seed])
    return {"pairs": pairs}


def main():
    stage, stop, packet = sys.argv[1:4]
    packet = Path(packet)
    lock_dir = Path.home() / ".local/share/protomind-e0/locks"
    lock_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = (lock_dir / (key(str(packet.parent.resolve())) + ".lock")).open("ab")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise SandboxError("E0_WORKER_ACTIVE: previous sandbox still running") from exc
    cancelled = supervise_input(Path(stop))
    finished = Event()
    workers = []

    def role(*args, **kwargs):
        if cancelled():
            raise SandboxError("STOPPED:owner absent or operator stop")
        worker = Sandbox(*args, **kwargs)
        workers.append(worker)
        return worker

    def watch():
        while not finished.wait(.05):
            if cancelled():
                for worker in workers.copy():
                    if worker.process.returncode is None:
                        worker.terminate("STOP")
                return

    Thread(target=watch, daemon=True).start()
    try:
        custody = read(packet)
        plan = custody["protocol"]
        if stage in ("qualify", "replay"):
            independent = role([(CHECKER, "check.py")], ["/code/check.py"],
                               data=packet, numpy=True, wall=25, cpu=10, memory=256)
            result = independent.send(stage)
        elif stage in ("isolation", "cpu", "wall", "memory"):
            from e0_fixture_run import probe
            result = probe(role, stage, packet)
        elif stage == "measure":
            result, rejected = measure(role, plan)
        else:
            result = reuse(role, plan, custody)
        if cancelled():
            raise SandboxError("STOPPED:owner absent or operator stop")
        meters = [worker.finish() for worker in workers if worker.process.returncode is None]
        # Include controlled failures, whose meters were consumed by the probe code.
        if stage == "measure":
            meters.append(rejected)
        print(json.dumps({"result": result, "meters": meters}, allow_nan=False), flush=True)
    finally:
        finished.set()
        for worker in workers:
            if worker.process.returncode is None:
                worker.terminate("CLEANUP")
                worker.finish(check=False)
        lock.close()


if __name__ == "__main__":
    main()
