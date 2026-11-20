"""Collect raw candidate events using observation-only WSL sandbox workers."""
import fcntl
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from threading import Event, Lock, Thread

from e0_phase3_run import CORE_SOURCES, WORLD_SOURCES
from e0_sandbox import HERE, Sandbox, SandboxError, supervise_input

CORE4 = [*CORE_SOURCES, (HERE / "e0_phase4_core.py", "core4.py")]


def packet(arm, question, actions):
    if arm in ("REMOVED", "F") or question is None:
        return None
    if arm == "FORM":
        return {"wording": "Which forecast fits after the intervention?",
                **dict(reversed(list(question.items())))}
    if arm == "FORECAST":
        first, second = question["predictions"]
        return {**question, "predictions": [first, 2 * first - second]}
    if arm == "DIRECTION":
        return {**question, "interventions": [(question["interventions"][0] + 1) % actions]}
    return question


def sample(role, protocol, common, key):
    core = role("core", CORE4, ["/code/core4.py"], wall=40, cpu=12)
    baseline = role("baseline", CORE_SOURCES, ["/code/inquiry_core.py"], wall=40, cpu=10)
    world = role("world", WORLD_SOURCES, ["/code/world.py"], numpy=True, wall=40, cpu=12)
    evaluator = role("evaluator", WORLD_SOURCES, ["/code/world.py"], numpy=True, wall=40, cpu=12)
    baseline.send("restore", checkpoint=common)
    events = []

    def emit(kind, **fields):
        events.append({"event": kind, **fields})

    def advance(worker, action):
        return worker.send("step", action=action)["observation"]

    margin = protocol["minimum_prediction_gain"]
    for index, seed in enumerate(protocol["formation_seeds"]):
        for arm in protocol["mechanism_arms"]:
            origin = world.send("reset", seed=seed)
            obs = origin["observation"]
            location = {"world": seed, "arm": arm}
            state = core.send("open_formation", checkpoint=common)
            draft = core.send("prepare", obs=obs, step=120 + index)
            question = draft["selected"]
            emit("question", **location, state=state, origin=origin, selected=question)
            offered = packet(arm, question, common["actions"])
            policy = "F" if arm == "F" else "A"
            draw = protocol["draws"][index]
            reply = core.send("act", policy=policy, draw=draw, effective=offered)
            emit("policy", **location, offered=offered, wire_order=list(offered or {}), accepted=reply["effective"],
                 input_sha256=reply["policy_input_sha256"], policy=reply["policy"], draw=reply["draw"],
                 routed=reply["action"])
            outcome = advance(world, reply["action"])
            emit("action", **location, action=reply["action"])
            emit("outcome", **location, observation=outcome)
            if arm != "A":
                continue
            formed = core.send("form", obs=outcome)
            verdicts = {}
            for candidate in formed["candidates"]:
                rule = candidate["rule"]
                rule_id = key(rule)
                emit("formation", **location, rule_id=rule_id, **candidate)
                if rule_id in verdicts:
                    raise ValueError("duplicate candidate at the same formation boundary")
                action, target, sensor = rule["action"], rule["target"], rule["sensor"]
                values = []
                for hold in protocol["verification_seeds"]:
                    start = evaluator.send("reset", seed=hold)["observation"]
                    truth = advance(evaluator, action)[target]
                    base = baseline.send("predict", obs=start)["routed"][action][target]
                    branch = int(start[sensor] >= rule["cut"])
                    predicted = start[target] + rule["delta"][branch]
                    emit("verification_case", **location, rule_id=rule_id, seed=hold,
                         sensor_value=start[sensor], target_value=start[target], baseline=base, truth=truth)
                    values.append((branch, (truth - base)**2 - (truth - predicted)**2))
                verdicts[rule_id] = (candidate["formation_gain"] > margin and len({x[0] for x in values}) == 2
                                     and sum(x[1] for x in values) / len(values) > margin)
                emit("verification", **location, rule_id=rule_id, passed=verdicts[rule_id])
            stored = core.send("verify", verdicts=verdicts)
            emit("storage", **location, rule_ids=stored)
            for reuse_seed in protocol["reuse_seeds"]:
                reuse_obs = world.send("reset", seed=reuse_seed)["observation"]
                for mode in ("natural", "forced", "blocked"):
                    route = core.send("route", obs=reuse_obs, **({} if mode == "natural" else {"mode": mode}))
                    boundary = {"world": seed, "seed": reuse_seed, "mode": mode}
                    emit("retrieval", **boundary, observation=reuse_obs, **route)
                    check_obs = world.send("reset", seed=reuse_seed)["observation"]
                    if check_obs != reuse_obs:
                        raise ValueError("reuse observation changed")
                    after = advance(world, route["action"])
                    emit("reuse_action", **boundary, action=route["action"], rule_id=route["used_rule"])
                    emit("reuse_outcome", **boundary, observation=after)

    # Negative input is isolated in a fresh Core. No evaluation data enters it.
    probe = role("probe", CORE4, ["/code/core4.py"])
    try:
        probe.send("route", obs=[0]*6, evaluation_truth="FORBIDDEN_FIELD")
    except SandboxError:
        rejected = probe.finish(check=False)
        if rejected["exit_code"] != 1 or "evaluation_truth" not in rejected["stderr"] or not rejected["scope"]:
            raise
    else:
        raise ValueError("Core accepted an evaluator-only field")
    emit("forbidden_field", exit_code=rejected["exit_code"], stderr=rejected["stderr"])
    return events, {"role": "probe", **rejected}


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def main():
    stop, manifest = map(Path, sys.argv[1:3])
    expected = sys.argv[3]
    raw = manifest.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise SandboxError("worker manifest byte mismatch")
    bundle = manifest.parent
    files = {}
    for name, checksum in json.loads(raw).items():
        path = (bundle / name).resolve()
        if not path.is_relative_to(bundle.resolve()):
            raise SandboxError("worker bundle redirect")
        content = path.read_bytes()
        if sha256(content).hexdigest() != checksum:
            raise SandboxError("worker bundle byte mismatch")
        files[name] = content

    lock_dir = Path.home() / ".local/share/protomind-e0/locks"
    lock_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = (lock_dir / (fingerprint(str(bundle.resolve())) + ".lock")).open("ab")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise SandboxError("E0_WORKER_ACTIVE") from exc
    cancelled = supervise_input(stop)
    finished = Event()
    workers = []
    registration = Lock()

    def role(name, *args, **kwargs):
        with registration:
            if cancelled():
                raise SandboxError("STOPPED")
            worker = Sandbox(*args, **kwargs)
            workers.append((name, worker))
            return worker

    def watch():
        while not finished.wait(.05):
            if cancelled():
                with registration:
                    for _, worker in workers:
                        if worker.process.returncode is None:
                            worker.terminate("STOP")
                return

    Thread(target=watch, daemon=True).start()
    try:
        inputs = json.loads(files["INPUT.json"])
        protocol = json.loads(files["pm_autonomous/e0_phase4_protocol.json"])
        if protocol["scope"] != "FIXED_PUBLIC_SYNTHETIC_ONLY" or protocol["execution_authorized"] is not False:
            raise ValueError("synthetic-only boundary")
        # Host hashes and selects the frozen checkpoint before sending it here.
        events, rejected = sample(role, protocol, inputs["checkpoint"], fingerprint)
        meters = [{"role": name, **worker.finish()} for name, worker in workers if worker.process.returncode is None]
        if cancelled():
            raise SandboxError("STOPPED")
        print(json.dumps({"events": events, "meters": [*meters, rejected]}, allow_nan=False), flush=True)
    finally:
        finished.set()
        for _, worker in workers:
            if worker.process.returncode is None:
                worker.terminate("CLEANUP")
                worker.finish(check=False)
        lock.close()


if __name__ == "__main__":
    main()
