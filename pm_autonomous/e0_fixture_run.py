"""Run the fixed E0 engineering fixture against the pilot Core and Origin."""
import fcntl
import json
import os
from pathlib import Path
from random import Random
import sys
from threading import Event, Thread

from e0_inquiry_core import digest
from e0_sandbox import CORE, HERE, ORIGIN, REPO, REVIEW, Sandbox, SandboxError, supervise_input

ARMS = "ABCDEF"
BUDGETS = {"cpu": (9, 1, 96), "wall": (1.5, 5, 96), "memory": (9, 5, 48)}
CORE_SOURCES = [(HERE / CORE, "inquiry_core.py")]
ORIGIN_SOURCES = [(HERE / ORIGIN, "origin_fixture.py"),
                  (REPO / "track_b_origin/environment.py", "origin_world.py")]


def event_chain(episode, records):
    events = []
    for step, (kind, payload) in enumerate(records):
        body = {"episode_id": episode, "step": step, "event_type": kind,
                "parent_digest": digest(events[-1]) if events else None,
                "payload_digest": digest(payload), "payload": payload}
        events.append(body)
    return events


def measure(role):
    core = role(CORE_SOURCES, ["/code/inquiry_core.py"])
    world = role(ORIGIN_SOURCES, ["/code/origin_fixture.py"], numpy=True)
    evaluator = role(ORIGIN_SOURCES, ["/code/origin_fixture.py"], numpy=True)
    commands, ingress = [], {}

    def call(command, **body):
        result = core.send(command, **body)
        packet = {"command": command, **body}
        key = digest(packet)
        ingress[key] = packet
        commands.append({"input_sha256": key, "output_sha256": digest(result)})
        return result

    call("init", width=6, actions=5)
    abandoned = call("prepare", obs=[0] * 6, step=0)
    if abandoned["generation_status"] != "ABANDONED_NO_CANDIDATE":
        raise SandboxError("cold-start generation did not record abandonment")
    call("init", width=6, actions=5)
    trajectory = []
    for index in range(120):
        if index % 8 == 0:
            obs = world.send("reset", kind="E0", fixture_seed=100 + index)["observation"]
        decision = call("decide", obs=obs, step=index, policy="E", draw=(index * 3 + index // 8) % 5)
        after = world.send("step", action=decision["action"])
        call("observe", obs=after)
        trajectory.append([obs, decision["action"], after])
        obs = after
    common = call("checkpoint")
    # Freeze a public learning state; each arm sees a new trajectory from that state.
    episodes, qualifications = {}, []
    stream = Random(112)
    for index in range(8):
        draw = stream.randrange(5)
        initial = world.send("reset", kind="E0", fixture_seed=730 + index)
        world.send("clone", name="common")
        obs = initial["observation"]
        for arm in ARMS:
            env_before = world.send("restore", name="common")
            call("restore", checkpoint=common)
            start = 120 + index
            draft = call("prepare", obs=obs, step=start)
            selected = draft["selected"]
            delivered = selected if arm == "A" else None
            source = "PROTOMIND_CORE_GENERATED" if delivered else "NONE"
            if arm == "C" and selected:
                delivered = {**selected, "id": digest(["replace", selected["id"]]),
                             "source": "SUBSTITUTED_CONTROL",
                             "interventions": [(selected["interventions"][0] + 1) % 5]}
                source = "SUBSTITUTED_CONTROL"
            if arm == "D":
                delivered = {"source": "EXTERNAL_FIXED_CONTROL", "interventions": [0], "target": 0}
                source = delivered["source"]
            packet = {"policy": arm, "draw": draw, "effective": delivered}
            decision = call("act", **packet)
            reply = world.send("step", action=decision["action"])
            outcome = call("observe", obs=reply)
            records = [
                ("observation", {"public": obs, "actions": list(range(5)), "env": env_before,
                                 "core_state_sha256": digest(common), "action_budget": 1, "draw": draw}),
                ("internal_diagnosis", {key: draft[key] for key in ("state_sha256", "predictions", "candidates")}),
                ("question_generated", {key: draft[key] for key in ("generation_status", "questions", "selected")}),
                ("question_delivered", {"policy_input": packet, "source": source}),
                ("action", decision),
                ("environment_reply", {"public": reply, "core_update": outcome}),
            ]
            # Candidate provenance comes from the actual learner's comparison after Origin responds.
            matched = {row["key"]: row for row in outcome["comparisons"]}
            candidates = [row for row in draft["candidates"] if row["key"] in matched]
            # Use one prespecified candidate per arm: the compared candidate with highest pre-action score.
            candidate = max(candidates, key=lambda row: row["score"], default=None)
            episode = f"{index}-{arm}"
            if candidate:
                rule = candidate["rule"]
                records.append(("rule_candidate", {"candidate": candidate, "comparison": matched[candidate["key"]],
                                                    "rule_sha256": digest(rule)}))
                heldout, paired = [], []
                # A fixed disjoint set per stage. Probe returns the real Origin next sensor values.
                for fixture_id in range(900, 912):
                    row = evaluator.send("reset", kind="E0", fixture_seed=fixture_id)
                    public = row["observation"]
                    call("restore", checkpoint=common)
                    denied = call("reuse_action", obs=public)
                    allowed_state = {**common, "knowledge": {**common["knowledge"],
                                     f"{rule['action']}:{rule['target']}": rule}}
                    call("restore", checkpoint=allowed_state)
                    allowed = call("reuse_action", obs=public)
                    truth = evaluator.send("probe", action=rule["action"])
                    result = {"observation": public, "state": row["state_sha256"], "rng": row["rng_sha256"],
                              "truth": truth, "deny": denied, "allow": allowed}
                    result["deny_state_sha256"] = digest(common)
                    result["allow_state_sha256"] = digest(allowed_state)
                    (heldout if fixture_id < 906 else paired).append(result)
                qualifications.append({"episode": episode, "rule_candidate_digest": digest(candidate),
                                       "heldout": heldout, "reuse_pairs": paired})
            episodes[episode] = event_chain(episode, records)

    call("restore", checkpoint=common)
    repeat = [call("prepare", obs=episodes["0-A"][0]["payload"]["public"], step=200)]
    call("restore", checkpoint=common)
    repeat.append(call("prepare", obs=episodes["0-A"][0]["payload"]["public"], step=201))
    world.send("reset", kind="E1", fixture_seed=831)
    noise_before = world.send("clone", name="noise")
    noisy = world.send("step", action=4)
    noise = []
    for obs in (noisy, [x + (.2 if i % 2 else -.2) for i, x in enumerate(noisy)]):
        call("restore", checkpoint=common)
        draft = call("prepare", obs=obs, step=210)
        choice = call("act", policy="A", draw=0, effective=draft["selected"])
        noise.append({"public": obs, "env": noise_before, "draft": draft, "action": choice})
    return {"pre_state": common, "warmup_transitions": trajectory, "episodes": episodes,
            "checks": {"abandonment": abandoned, "repeat": repeat, "noise": noise},
            "qualification_inputs": qualifications, "core_channel": commands, "core_ingress": ingress}


PROBE = r"""
import fcntl
import json
import os, os, pathlib, socket, sys, time
mode = sys.argv[1]
assert sys.stdin.readline()
out = {"cpu_ns": time.process_time_ns(), "result": {
    "uid": os.getuid(), "namespace": {name: os.readlink('/proc/self/ns/' + name)
    for name in ('pid','mnt','net','user')},
    "truth_visible": pathlib.Path('/custody/input.json').is_file(),
    "host_mount_visible": pathlib.Path('/mnt/c').exists(),
    "home_visible": pathlib.Path('/home').exists(),
    "environment": sorted(os.environ),
    "network_unreachable": socket.socket().connect_ex(('192.0.2.1', 443)) in (101, 113),
}}
print(json.dumps(out), flush=True)
if mode == 'cpu':
    while True:
        pass
elif mode == 'wall':
    time.sleep(20)
elif mode == 'memory':
    blocks = []
    while True:
        blocks.append(bytearray(1024 * 1024))
"""


def probe(role, mode, packet=None):
    if mode == "isolation":
        core = role(CORE_SOURCES, ["-c", PROBE, "none"])
        review = role([], ["-c", PROBE, "none"], data=packet)
        left, right = core.send("probe"), review.send("probe")
        if (left["truth_visible"] or not right["truth_visible"] or
                any(v["host_mount_visible"] or v["home_visible"] or not v["network_unreachable"]
                    for v in (left, right)) or
                any(left["namespace"][name] == right["namespace"][name] for name in left["namespace"])):
            raise SandboxError("role namespaces do not isolate evaluator custody")
        return {"core": left, "evaluator": right}
    wall, cpu, ram = BUDGETS[mode]
    worker = role([], ["-c", PROBE, mode], wall=wall, cpu=cpu, memory=ram)
    worker.send("probe")
    metrics = worker.finish(check=False)
    if mode == "wall":
        if metrics["terminated_by"] != "WALL" or not metrics["exit_code"]:
            raise SandboxError("wall deadline did not force termination")
    elif metrics["exit_code"] not in (137, -9) or metrics["terminated_by"] is not None:
        raise SandboxError(f"kernel did not kill {mode} probe: {metrics}")
    scope = metrics["scope"]
    if mode == "cpu" and (not scope or scope["cpu_usec"] < 900_000 or scope["oom_kill"]):
        raise SandboxError(f"CPU accounting did not confirm the CPU limit: {metrics}")
    if mode == "memory" and (not scope or scope["oom_kill"] < 1 or scope["memory_max_bytes"] != ram * 2**20):
        raise SandboxError(f"cgroup did not confirm the memory kill: {metrics}")
    return metrics


def main():
    step, stop = sys.argv[1:3]
    packet = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    lock_dir = Path.home() / ".local/share/protomind-e0/locks"
    lock_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = (lock_dir / (digest(str(packet.parent.resolve())) + ".lock")).open("ab")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SandboxError("E0_WORKER_ACTIVE: prior Linux sandbox is still running")
    if os.name != "posix":
        raise SandboxError("Linux expected")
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
        if step == "measure":
            result = measure(role)
        elif step == "review":
            reviewer = role([(HERE / REVIEW, "review.py")], ["/code/review.py"], data=packet)
            result = reviewer.send("review")
        else:
            result = probe(role, step, packet)
        if cancelled():
            raise SandboxError("STOPPED:owner absent or operator stop")
        meters = [worker.finish() for worker in workers if worker.process.returncode is None]
        print(json.dumps({"result": result, "meters": meters}, allow_nan=False), flush=True)
    except BaseException:
        for worker in workers:
            if worker.process.returncode is None:
                worker.terminate("ERROR")
                print(worker.finish(check=False), file=sys.stderr)
        raise
    finally:
        finished.set()


if __name__ == "__main__":
    main()
