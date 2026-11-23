"""Collect the one development attempt without executing the evaluator."""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
from queue import Empty, Queue
import shutil
import subprocess
import sys
import tempfile
from threading import Thread
import time

import psutil

from .record import Journal, canonical, digest
from .worlds import World, stream


HERE = Path(__file__).resolve().parent
KST = timezone(timedelta(hours=9))


def kst():
    return datetime.now(KST).isoformat()


def write_new(path, value):
    with path.open("xb") as handle:
        handle.write(canonical(value) + b"\n")
        handle.flush()
        os.fsync(handle.fileno())


class Worker:
    def __init__(self, process, limits):
        self.process = process
        self.limits = limits
        self.stats = psutil.Process(process.pid)
        self.deadline = time.perf_counter() + limits["worker_wall_seconds"]
        self.responses = Queue(1)
        self.peak_rss = 0
        self.cpu = 0.0
        self.gather = Thread(target=self.read, daemon=True)
        self.gather.start()

    def read(self):
        while True:
            line = self.process.stdout.readline(self.limits["max_response_bytes"] + 1)
            self.responses.put(line)
            if not line or line[-1:] != b"\n":
                return

    def ask(self, op, **payload):
        request = {"op": op, **payload}
        self.process.stdin.write(canonical(request) + b"\n")
        self.process.stdin.flush()
        try:
            line = self.responses.get(timeout=max(0, self.deadline - time.perf_counter()))
        except Empty as error:
            raise TimeoutError("staged worker exceeded its wall-time limit") from error
        if not line or len(line) > self.limits["max_response_bytes"] or line[-1:] != b"\n":
            raise ValueError("missing or oversized worker response")
        return json.loads(line)

    def measure(self):
        stats = self.stats.memory_info()
        self.peak_rss = max(self.peak_rss, getattr(stats, "peak_wset", stats.rss))
        cpu = self.stats.cpu_times()
        self.cpu = cpu.user + cpu.system
        if self.peak_rss > self.limits["worker_peak_rss_bytes"]:
            raise RuntimeError("worker working set above the development budget")
        if self.cpu > self.limits["worker_cpu_seconds"]:
            raise RuntimeError("worker CPU above the development budget")

    def finish(self):
        self.measure()
        receipt = self.ask("finish")
        self.process.stdin.close()
        if self.process.wait(timeout=2):
            raise RuntimeError("worker exited with failure")
        self.cpu = max(self.cpu, receipt["cpu_seconds"])
        if self.cpu > self.limits["worker_cpu_seconds"]:
            raise RuntimeError("worker CPU above the development budget")
        return {"worker_cpu_seconds": self.cpu, "worker_peak_rss_bytes": self.peak_rss,
                "worker_cpu_interval": "process startup to last OS sample; worker timer through finish"}


@contextmanager
def staged_worker(directory, stderr_path, limits):
    allowed = {key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR") if key in os.environ}
    allowed.update({key: "1" for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                          "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")})
    with stderr_path.open("xb") as stderr:
        process = subprocess.Popen(
            [sys.executable, "-I", "-B", "core.py"], cwd=directory, env=allowed,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
        )
        try:
            yield Worker(process, limits)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=2)
            process.stdin.close()
            process.stdout.close()


def warmup_action(order, step, steps):
    if step >= steps:
        return None
    return order[(step + step // 4) % 4]


def collect(world, arm, contract, staging, output):
    limits = contract["limits"]
    journal_path = output / f"{world.world_id}.{arm}.jsonl"
    stderr_path = journal_path.with_suffix(".stderr")
    journal = Journal(journal_path)
    inputs = world.training_inputs(contract["training_steps"])
    disturbances = stream(world.world_id, "disturbances-v1")
    order = world.warmup()
    history = world.reset_context()
    wall_start = time.perf_counter()
    checks = contract["future_checkpoints"]
    with staged_worker(staging, stderr_path, limits) as worker:
        initial = worker.ask("init", arm=arm)
        journal.append("initial", {"arm": arm, **initial})
        worker.ask("checkpoint", step=0)
        for step, cue in enumerate(inputs):
            context = [*cue, *history]
            forced = warmup_action(order, step, contract["warmup_steps"])
            decision = worker.ask("choose", context=context, step=step, forced_action=forced)
            action = decision["action"]
            if type(action) is not int or not 0 <= action < 4 or forced not in (None, action):
                raise ValueError("worker returned an invalid action")
            lock = journal.append("prediction_lock", {
                "step": step, "context": context, "forced_action": forced, **decision,
            })
            bit = world.outcome(context, action, disturbances.random())
            journal.append("observation", {"step": step, "lock": lock, "bit": bit})
            revision = worker.ask("observe", bit=bit)
            journal.append("revision", {"step": step, "lock": lock, **revision})
            history = (action, bit)
            if (step + 1) in checks:
                worker.ask("checkpoint", step=step + 1)
            if (step + 1) % 12 == 0:
                worker.measure()
        queries = world.future_inputs()
        forecasts = worker.ask("readout", contexts=queries)
        journal.append("heldout_lock", {"contexts": queries, "forecasts": forecasts})
        receipt = worker.finish()
    if stderr_path.stat().st_size == 0:
        stderr_path.unlink()
    receipt.update({"worker_wall_seconds": time.perf_counter() - wall_start,
                    "training_actions": len(inputs), "training_observations": len(inputs),
                    "heldout_queries": len(queries) * 4 * len(checks), "journal_tip": journal.previous})
    return receipt


def source_manifest():
    names = ("contract.json", "core.py", "worlds.py", "record.py", "run.py", "evaluate.py")
    return {name: sha256((HERE / name).read_bytes()).hexdigest() for name in names}


def main(output):
    contract = json.loads((HERE / "contract.json").read_text(encoding="utf-8"))
    if contract["stage"] != "DEVELOPMENT_ONLY":
        raise ValueError("this launcher has only a development entry point")
    output.mkdir()
    limits = contract["limits"]
    process = psutil.Process()
    cpu = process.cpu_affinity()[0]
    process.cpu_affinity([cpu])
    if os.name == "nt":
        process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    start = time.process_time()
    started_at = kst()
    wall_start = time.perf_counter()
    artifacts = {}
    worlds = [(family, ident) for family, ids in contract["development_ids"].items() for ident in ids]
    manifest = {"contract": contract, "sha256": source_manifest(), "started_kst": started_at,
                "source_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip(),
                "independent_units": worlds, "affinity": process.cpu_affinity(),
                "python": sys.version, "psutil": psutil.__version__, "numpy": version("numpy")}
    write_new(output / "manifest.json", manifest)
    try:
        with tempfile.TemporaryDirectory(prefix="wd-b-core-") as directory:
            stage = Path(directory)
            shutil.copyfile(HERE / "core.py", stage / "core.py")
            for family, ident in worlds:
                world = World.generate(family, ident)
                # Rotate execution order for resource accounting; preserve paired noise/cues.
                arms = contract["arms"]
                offset = worlds.index((family, ident)) % len(arms)
                for arm in arms[offset:] + arms[:offset]:
                    tag = f"{ident}.{arm}"
                    receipt = collect(world, arm, contract, stage, output)
                    artifacts[tag] = receipt
                    receipt["file_sha256"] = sha256((output / f"{tag}.jsonl").read_bytes()).hexdigest()
                    write_new(output / f"{tag}.receipt.json", receipt)
                    cpu_used = time.process_time() - start + sum(
                        v["worker_cpu_seconds"] for v in artifacts.values())
                    if cpu_used > limits["total_cpu_seconds"]:
                        raise RuntimeError("experiment CPU above development budget")
        write_new(output / "collection.json", {
            "status": "COLLECTED", "completed_kst": kst(), "manifest_sha256": digest(manifest),
            "runner_cpu_seconds": time.process_time() - start,
            "runner_peak_rss_bytes": getattr(process.memory_info(), "peak_wset", None),
            "wall_seconds": time.perf_counter() - wall_start,
            "journals": {tag: value["file_sha256"] for tag, value in artifacts.items()},
        })
    except BaseException as error:
        write_new(output / "failure.json", {"error_type": type(error).__name__, "error": str(error),
                                            "complete_arms": list(artifacts), "time_kst": kst()})
        raise


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m world_discovery_b.run NEW_ATTEMPT_DIRECTORY")
    main(Path(sys.argv[1]).resolve())
