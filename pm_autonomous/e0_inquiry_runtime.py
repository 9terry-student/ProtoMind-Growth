"""Supervisor transport, budgets and immutable artifact boundary for the E0 pilot."""
from contextlib import contextmanager
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
from threading import Timer
from time import process_time_ns

from track_b_origin.environment import ACTIONS, OBS, World

from .e0_inquiry_core import digest, encode

ARMS = "ABCDEF"
CONTRACT = Path(__file__).with_name("docs") / "E0_SELF_INQUIRY_V1.json"
WORKER = Path(__file__).with_name("e0_inquiry_core.py")
WORLD_SOURCE = Path(__file__).parents[1] / "track_b_origin/environment.py"


def load(path):
    return json.loads(path.read_bytes())


def sha_file(path):
    from hashlib import sha256
    return sha256(path.read_bytes()).hexdigest()


def draw(seed, label, size):
    return int(digest(["E0_INQUIRY_PILOT_V1", seed, label]), 16) % size


def pilot_seeds(spec):
    return [10**12 + draw(spec["pilot_namespace"], str(i), 2**62)
            for i in range(spec["pilot_seed_count"])]


def checked_spec(research_root):
    spec = load(CONTRACT)
    if spec["registration"] != "ENGINEERING_PILOT_ONLY" or spec["official_cycle_authorized"]:
        raise ValueError("this runner supports the engineering pilot only")
    total_calls = 1 + sum(spec[name] + (spec[name] - 1) // spec["reset_every"] + 1
                         for name in ("warm_steps", "intervention_steps", "evaluation_steps"))
    if total_calls > spec["max_environment_calls_per_arm"]:
        raise ValueError("registered environment interaction ceiling")
    seeds = pilot_seeds(spec)
    authority = research_root / "authority"
    frozen = load(authority / "SEED_REGISTRY.json")["seeds"]
    latest = load(authority / "DEV_SEED_REGISTRY.json")
    used = set(frozen) | {s for batch in latest["batches"] for s in batch["seeds"]}
    repo = Path(__file__).parents[1]
    for path in (repo / "docs/v101_confirmation_seeds.json", repo / "docs/v101_dev_seeds.json"):
        if path.is_file():
            used.update(load(path)["seeds"])
    if len(set(seeds)) != len(seeds) or used.intersection(seeds):
        raise ValueError("pilot seed overlaps frozen or development registry")
    return spec, seeds


class Worker:
    def __init__(self, directory):
        script = Path(directory) / WORKER.name
        script.write_bytes(WORKER.read_bytes())
        # Isolated stdlib-only interpreter with a clean working directory.
        environment = {key: os.environ[key] for key in ("SYSTEMROOT",) if key in os.environ}
        self.process = subprocess.Popen(
            [sys.executable, "-I", "-S", "-u", str(script)], cwd=directory, env=environment,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
        )
        self.cpu_ns = 0

    def send(self, command, **kwargs):
        self.process.stdin.write(encode({"command": command, **kwargs}).decode() + "\n")
        self.process.stdin.flush()
        response = self.process.stdout.readline()
        if not response:
            raise RuntimeError("Core worker stopped before replying")
        output = json.loads(response)
        self.cpu_ns = output["cpu_ns"]
        return output["result"]


@contextmanager
def seed_worker(spec):
    parent_start = process_time_ns()
    with tempfile.TemporaryDirectory(prefix="pm-e0-numeric-") as directory:
        worker = Worker(directory)
        watchdog = Timer(spec["seed_wall_seconds"], worker.process.kill)
        watchdog.start()
        try:
            yield worker, parent_start
        finally:
            watchdog.cancel()
            if worker.process.poll() is None:
                worker.process.stdin.close()
                try:
                    worker.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    worker.process.kill()
                    worker.process.wait()
            if not worker.process.stdin.closed:
                worker.process.stdin.close()
            worker.process.stdout.close()


def budget(worker, start, spec):
    elapsed = (process_time_ns() - start + worker.cpu_ns) / 1e9
    if elapsed > spec["seed_cpu_seconds"]:
        raise RuntimeError(f"seed CPU budget exceeded: {elapsed:.6f}")
    return elapsed


def fixed_question():
    return {"source": "EXTERNAL_FIXED_CONTROL", "interventions": [0], "target": 0}


def world_for(seed):
    return World("E0", seed, variant=draw(seed, "variant", 3))


def checkpoint_hashes(checkpoint):
    return {"state_sha256": digest(checkpoint), "revision": checkpoint["revision"]}


class Journal:
    """Append and flush each decision before the simulator receives its action."""

    def __init__(self, stream):
        self.stream = stream
        self.head = "0" * 64

    def record(self, kind, payload):
        record = {"previous": self.head, "kind": kind, "payload": payload}
        self.head = digest(record)
        self.stream.write(encode({**record, "sha256": self.head}).decode() + "\n")
        self.stream.flush()


def write_once(path, result):
    with path.open("xb") as stream:
        stream.write(encode(result) + b"\n")


def run_role(root, role, research_root, run_seed):
    from .e0_inquiry_audit import audit_source
    audit_source()
    if root.resolve().is_relative_to(research_root.resolve()):
        raise ValueError("the pilot cannot write into the official research directory")
    spec, seeds = checked_spec(research_root)
    root.mkdir(parents=True, exist_ok=True)
    directory = root / role
    # Never delete an incomplete role directory or silently repeat an attempted seed.
    directory.mkdir()
    write_once(directory / "INTENT.json", {
        "role": role, "spec_sha256": sha_file(CONTRACT), "core_sha256": sha_file(WORKER),
        "world_sha256": sha_file(WORLD_SOURCE), "seeds": seeds, "official": False,
    })
    try:
        summaries = []
        for seed in seeds:
            with (directory / f"{seed}.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
                journal = Journal(stream)
                with seed_worker(spec) as (worker, start):
                    summary = run_seed(seed, worker, spec, journal, start)
                    summary["cpu_seconds"] = budget(worker, start, spec)
            summaries.append({**summary, "seed": seed, "trace_head": journal.head})
        write_once(directory / "RESULT.json", summaries)
    except BaseException as error:
        write_once(directory / "FAILURE.json", {"type": type(error).__name__, "message": str(error)})
        raise


def cli(role, run_seed):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("study_dir", type=Path)
    parser.add_argument("research_root", type=Path)
    args = parser.parse_args()
    run_role(args.study_dir, role, args.research_root, run_seed)
