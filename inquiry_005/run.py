"""Collect live traces for H-B-INQUIRY-005 (24 fresh di5-* worlds x 6 arms = 144 runs)."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import psutil

from inquiry_002.run import source_bytes
from world_discovery_b.record import Journal, digest
from world_discovery_b.run import kst, staged_worker, write_new
from world_discovery_b.worlds import stream
from .world import World

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONTRACT = HERE / "contract.json"
INHERITED = (
    "world_discovery_b/core.py",
    "world_discovery_b/worlds.py",
    "world_discovery_b/record.py",
    "world_discovery_b/run.py",
    "inquiry_002/evidence.py",
    "inquiry_002/run.py",
    "inquiry_003/gate.py",
)


def source_paths():
    return [
        *(
            f"inquiry_005/{name}"
            for name in (
                "contract.json",
                "CONTRACT_KO.md",
                "GOVERNANCE_READBACK_KO.md",
                "world.py",
                "core_worker.py",
                "run.py",
                "evaluate.py",
                "di4_diagnostic.py",
                "test_contract.py",
            )
        ),
        *INHERITED,
    ]


def collect(world, arm, contract, stage, output, stream_prefix="di5"):
    tag = f"{world.ident}.{arm}"
    file = output / f"{tag}.jsonl"
    stderr = output / f"{tag}.stderr"
    log = Journal(file)
    rng_setup = stream(world.ident, f"{stream_prefix}-live-setup")
    rng_probe = stream(world.ident, f"{stream_prefix}-live-outcome")
    total_slots = contract["checkpoints"][-1]
    max_actions = 4 * total_slots
    used_setup = used_probe = stopped_slots = recheck_probes = switches = misses = 0
    start = time.perf_counter()
    worker_contract = {
        key: contract[key]
        for key in (
            "alpha",
            "gate",
            "objective",
            "reachability",
            "stopping",
            "rare_protection",
            "epochs",
            "looks",
            "slots",
            "warmup",
            "checkpoints",
        )
    }
    with staged_worker(stage, stderr, contract["limits"]) as worker:
        init = worker.ask("init", arm=arm, contract=worker_contract)
        log.append("init", {"world": world.ident, "arm": arm, "initial_storage": init})
        for index in range(total_slots):
            intent = worker.ask("intent")
            if intent["index"] != index:
                raise ValueError("invalid intent index")
            if intent["stopped"]:
                if (
                    intent["decision_mode"] != "STOP_INQUIRY"
                    or intent["commands"] is not None
                    or intent["probe"] is not None
                ):
                    raise ValueError("invalid stop intent")
                design_lock = log.append("design_lock", {**intent, "setup_cost": 0, "probe_cost": 0, "action_cost": 0})
                log.append("stop_observation", {"design_lock": design_lock, "status": "STOPPED_NO_ACTION"})
                delta = worker.ask("observe_stop")
                log.append("update", {"design_lock": design_lock, **delta})
                stopped_slots += 1
            else:
                if (
                    len(intent["commands"]) != 2
                    or any(type(x) is not int or x not in range(3) for x in intent["commands"])
                    or type(intent["probe"]) is not int
                    or intent["probe"] not in range(4)
                ):
                    raise ValueError("invalid core commands")
                design_lock = log.append("design_lock", {**intent, "setup_cost": 3, "probe_cost": 1, "action_cost": 4})
                result = world.setup(intent["commands"], index, rng_setup)
                log.append("setup_observation", {"design_lock": design_lock, **result})
                packed = [[x["command"], x["before"], x["after"]] for x in result["events"]]
                context = result["realized"]
                probe = worker.ask("prepare_probe", events=packed, context=context)
                if probe["context"] != context or probe["action"] != intent["probe"]:
                    raise ValueError("probe differs from directive")
                prediction_lock = log.append("prediction_lock", {"design_lock": design_lock, **probe})
                outcome = world.outcome(context, probe["action"], rng_probe)
                log.append("probe_observation", {"prediction_lock": prediction_lock, "bit": outcome})
                delta = worker.ask("observe", outcome=outcome)
                log.append("update", {"prediction_lock": prediction_lock, **delta})
                used_setup += 3
                used_probe += 1
                recheck_probes += int(intent.get("is_recheck", False))
                switches += int(intent["reallocated"])
                misses += int(intent["target"] is not None and intent["target"] != context)
            if (index + 1) % contract["slots"] == 0:
                worker.measure()
        grid = world.score_grid()
        in_domain = [[*x[:2], 0, 0] for x in grid]
        forecasts = worker.ask("readout", contexts=grid + in_domain)
        log.append("heldout_lock", {"shifted": grid, "in_domain": in_domain, "forecasts": forecasts})
        receipt = worker.finish()
    if stderr.stat().st_size == 0:
        stderr.unlink()
    used_total = used_setup + used_probe
    return {
        **receipt,
        "max_actions": max_actions,
        "used_setup_actions": used_setup,
        "used_probe_actions": used_probe,
        "used_total_actions": used_total,
        "unused_actions": max_actions - used_total,
        "stopped_slots": stopped_slots,
        "recheck_probes": recheck_probes,
        "recheck_actions": recheck_probes * 4,
        "reallocated_slots": switches,
        "failed_target_setups": misses,
        "worker_wall_seconds": time.perf_counter() - start,
        "journal_sha256": sha256(file.read_bytes()).hexdigest(),
        "terminal_hash": log.previous,
    }


def stage_files(destination):
    for name, origin in (
        ("core.py", HERE / "core_worker.py"),
        ("gate.py", ROOT / "inquiry_003/gate.py"),
        ("prior.py", ROOT / "world_discovery_b/core.py"),
        ("prior_evidence.py", ROOT / "inquiry_002/evidence.py"),
    ):
        (destination / name).write_bytes(source_bytes(origin))


def main(output):
    contract = json.loads(CONTRACT.read_bytes())
    terminal = contract["warmup"] + contract["epochs"] * contract["slots"]
    if contract["stage"] != "DEVELOPMENT_ONLY" or terminal != contract["checkpoints"][-1]:
        raise ValueError("this launcher accepts only the development contract")
    if (
        contract["looks"] != sorted(set(contract["looks"]))
        or contract["looks"][-1] != contract["slots"]
        or any(x % 2 for x in contract["looks"])
    ):
        raise ValueError("repeat looks must be ordered and pair balanced")
    output.mkdir()
    pins = {name: sha256(source_bytes(ROOT / name)).hexdigest() for name in source_paths()}
    if pins["world_discovery_b/core.py"] != "203169c3c7b8260a269e3ecc18ee7e915b14523adab1451b49aba4f9ad41bed4":
        raise ValueError("prior learner drifted")
    process = psutil.Process()
    utilization = psutil.cpu_percent(interval=1, percpu=True)
    affinity = min(process.cpu_affinity(), key=lambda i: (utilization[i], i))
    process.cpu_affinity([affinity])
    if os.name == "nt":
        process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    manifest = {
        "start_kst": kst(),
        "contract": contract,
        "sha256_lf": pins,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "cpu": affinity,
        "cpu_utilization_before_start_percent": utilization,
        "python": sys.version,
        "psutil": psutil.__version__,
        "error_per_look": contract["alpha"] / (contract["epochs"] * len(contract["looks"])),
    }
    write_new(output / "manifest.json", manifest)
    cpu = time.process_time()
    wall = time.perf_counter()
    receipts = {}
    try:
        with tempfile.TemporaryDirectory(prefix="di5-worker-") as stage:
            stage = Path(stage)
            stage_files(stage)
            roster = [(family, ident) for family, ids in contract["worlds"].items() for ident in ids]
            for i, (family, ident) in enumerate(roster):
                world = World.generate(family, ident)
                arms = contract["arms"]
                k = i % len(arms)
                for arm in arms[k:] + arms[:k]:
                    tag = f"{ident}.{arm}"
                    receipts[tag] = collect(world, arm, contract, stage, output, stream_prefix="di5")
                    write_new(output / f"{tag}.resource.json", receipts[tag])
                    if (
                        time.process_time() - cpu
                        + sum(r["worker_cpu_seconds"] for r in receipts.values())
                        > contract["limits"]["total_cpu_seconds"]
                    ):
                        raise RuntimeError("collection CPU cap exceeded")
        write_new(
            output / "collection.json",
            {
                "status": "COLLECTED",
                "manifest_sha": digest(manifest),
                "journal_sha": {tag: receipt["journal_sha256"] for tag, receipt in receipts.items()},
                "cpu_seconds": time.process_time() - cpu,
                "wall_seconds": time.perf_counter() - wall,
                "peak_working_set_bytes": getattr(process.memory_info(), "peak_wset", None),
                "completion_kst": kst(),
            },
        )
    except BaseException as error:
        write_new(
            output / "failure.json",
            {"error": type(error).__name__, "message": str(error), "completed": list(receipts), "kst": kst()},
        )
        raise


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m inquiry_005.run NEW_DEVELOPMENT_DIRECTORY")
    main(Path(sys.argv[1]).resolve())
