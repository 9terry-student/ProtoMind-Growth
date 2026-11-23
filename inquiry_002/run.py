"""Collect development evidence without generating or scoring held-out outcomes."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import psutil

from world_discovery_b.record import Journal, digest
from world_discovery_b.run import kst, staged_worker, write_new
from world_discovery_b.worlds import stream
from .world import World


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONTRACT = HERE / "contract.json"


def source_paths():
    protected = ("world_discovery_b/core.py", "world_discovery_b/worlds.py",
                 "world_discovery_b/record.py", "world_discovery_b/run.py")
    return [*(f"inquiry_002/{name}" for name in
              ("contract.json", "core_worker.py", "world.py", "evidence.py", "run.py", "evaluate.py",
               "CONTRACT_KO.md", "test_contract.py")), *protected]


def source_bytes(path):
    # Preserve the committed UTF-8 LF form across Git's Windows checkout conversion.
    return path.read_bytes().replace(b"\r\n", b"\n")


def collect(world, arm, contract, stage, output):
    tag = f"{world.ident}.{arm}"
    journal_path = output / f"{tag}.jsonl"
    stderr_path = output / f"{tag}.stderr"
    ledger = Journal(journal_path)
    settings = stream(world.ident, "ri2-develop-setup")
    outcomes = stream(world.ident, "ri2-develop-probe")
    attempted_repeats = matches = setups = probes = 0
    prior = set()
    started = time.perf_counter()
    with staged_worker(stage, stderr_path, contract["limits"]) as worker:
        initial = worker.ask("init", arm=arm, gate=contract["gate"], blocks=contract["blocks"],
                             warmup=contract["warmup_blocks"], trials=contract["trials_per_block"],
                             checkpoints=contract["checkpoints"])
        ledger.append("init", {"world": world.ident, "arm": arm, **initial})
        for block in range(contract["blocks"]):
            plan = None
            for trial in range(contract["trials_per_block"]):
                repeat = plan["repeat"] if plan else None
                request = repeat["contexts"][trial % 2] if repeat else None
                if request is not None and tuple(request) not in prior:
                    raise ValueError("repeat setup must refer to an observed context")
                setup_lock = ledger.append("setup_intent", {
                    "block": block, "trial": trial, "request": request, "action_cost": 1,
                })
                context = world.setup(request, settings)
                setups += 1
                ledger.append("setup_observation", {"setup_lock": setup_lock, "context": context})
                prior.add(tuple(context))
                if trial == 0:
                    plan = worker.ask("begin", anchor=context)
                    if plan["block"] != block or plan["anchor"] != context:
                        raise ValueError("worker plan does not match the offered anchor")
                    theory = ledger.append("theory_lock", plan)
                probe = worker.ask("choose", context=context, trial=trial)
                if probe["context"] != context or type(probe["action"]) is not int or probe["action"] not in range(4):
                    raise ValueError("invalid worker probe")
                lock = ledger.append("prediction_lock", {"block": block, "trial": trial, "theory": theory,
                                                          "action_cost": 1, **probe})
                bit = world.observe(context, probe["action"], outcomes)
                probes += 1
                ledger.append("probe_observation", {"prediction_lock": lock, "bit": bit})
                worker.ask("observe", bit=bit)
                if request is not None:
                    attempted_repeats += 1
                    matches += int(request == context)
            update = worker.ask("end")
            ledger.append("revision", {"block": block, "theory": theory, **update})
            worker.measure()
        intended = world.readout_inputs()
        forecasts = worker.ask("readout", contexts=intended)
        ledger.append("heldout_lock", {"contexts": intended, "forecasts": forecasts})
        resource = worker.finish()
    if stderr_path.stat().st_size == 0:
        stderr_path.unlink()
    return {**resource, "worker_wall_seconds": time.perf_counter() - started,
            "setup_actions": setups, "setup_observations": setups, "probe_actions": probes,
            "probe_outcomes": probes, "repeat_setup_attempts": attempted_repeats,
            "matched_repeat_setups": matches, "terminal_hash": ledger.previous,
            "journal_sha256": sha256(journal_path.read_bytes()).hexdigest()}


def main(output):
    contract = json.loads(CONTRACT.read_bytes())
    if contract["stage"] != "DEVELOPMENT_ONLY":
        raise ValueError("launcher supports only this development contract")
    n = contract["gate"]["n_per_condition"]
    if contract["trials_per_block"] != 2 * n:
        raise ValueError("repeat slot budget mismatch")
    output.mkdir()
    manifest = {"start_kst": kst(), "contract": contract,
                "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "sha256": {name: sha256(source_bytes(ROOT / name)).hexdigest() for name in source_paths()},
                "source_hash_eol": "LF",
                "windows_psutil": psutil.__version__, "python": sys.version}
    if manifest["sha256"]["world_discovery_b/core.py"] != "203169c3c7b8260a269e3ecc18ee7e915b14523adab1451b49aba4f9ad41bed4":
        raise ValueError("inherited learner bytes differ from the design pin")
    process = psutil.Process()
    utilization = psutil.cpu_percent(interval=1, percpu=True)
    cpu = min(process.cpu_affinity(), key=lambda index: (utilization[index], index))
    process.cpu_affinity([cpu])
    if os.name == "nt":
        process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    manifest["affinity"] = process.cpu_affinity()
    manifest["cpu_utilization_before_start_percent"] = utilization
    write_new(output / "manifest.json", manifest)
    start = time.process_time()
    wall = time.perf_counter()
    receipts = {}
    try:
        with tempfile.TemporaryDirectory(prefix="ri2-core-") as directory:
            stage = Path(directory)
            for src, target in ((HERE / "core_worker.py", "core.py"), (HERE / "evidence.py", "evidence.py"),
                                (ROOT / "world_discovery_b/core.py", "prior.py")):
                (stage / target).write_bytes(source_bytes(src))
            arms = contract["arms"]
            units = [(family, ident) for family, ids in contract["families"].items() for ident in ids]
            for index, (family, ident) in enumerate(units):
                world = World.generate(family, ident)
                offset = index % len(arms)
                for arm in arms[offset:] + arms[:offset]:
                    tag = f"{ident}.{arm}"
                    receipts[tag] = collect(world, arm, contract, stage, output)
                    write_new(output / f"{tag}.resource.json", receipts[tag])
                    consumed = time.process_time() - start + sum(r["worker_cpu_seconds"] for r in receipts.values())
                    if consumed > contract["limits"]["total_cpu_seconds"]:
                        raise RuntimeError("development CPU cap exceeded")
        write_new(output / "collection.json", {
            "status": "COLLECTED", "completed_kst": kst(), "manifest_sha256": digest(manifest),
            "journal_sha256": {tag: row["journal_sha256"] for tag, row in receipts.items()},
            "parent_cpu_seconds": time.process_time() - start,
            "parent_peak_rss_bytes": getattr(process.memory_info(), "peak_wset", None),
            "wall_seconds": time.perf_counter() - wall,
        })
    except BaseException as error:
        write_new(output / "failure.json", {"error": str(error), "complete_arms": list(receipts), "kst": kst()})
        raise


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m inquiry_002.run NEW_ATTEMPT_DIRECTORY")
    main(Path(sys.argv[1]).resolve())
