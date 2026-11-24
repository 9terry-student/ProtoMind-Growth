"""Runner for H-B-INQUIRY-008: Experiment A (Identical-Experience Replay) +
Experiment B (Online Inquiry x Representation, 28 di8-* worlds x 7 arms = 196 runs).
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import psutil

from inquiry_002.run import source_bytes
from world_discovery_b.record import Journal
from world_discovery_b.run import kst, staged_worker, write_new
from world_discovery_b.worlds import stream
from .expressibility import run_expressibility_diagnostic
from .replay import run_replay_experiment
from .world import RepresentationWorld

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
    "inquiry_007/learner.py",
)


def source_paths():
    return [
        *(
            f"inquiry_008/{name}"
            for name in (
                "contract.json",
                "CONTRACT_KO.md",
                "GOVERNANCE_READBACK_KO.md",
                "world.py",
                "expressibility.py",
                "representation.py",
                "core_worker.py",
                "replay.py",
                "run.py",
                "evaluate.py",
                "test_contract.py",
            )
        ),
        *INHERITED,
    ]


def build_world_list(contract, prefix="di8"):
    fam_codes = {
        "low_order_fixed": "lo",
        "high_order_interaction": "ho",
        "conditional_regime_deep": "cd",
        "compositional_reuse": "cr",
        "regime_revision": "rr",
        "unstructured_random": "ur",
        "iid_null": "in",
    }
    worlds = []
    n_per = int(contract["worlds_per_family"])
    ws = contract["world_spec"]
    for fam in contract["families"]:
        fc = fam_codes[fam]
        for idx in range(1, n_per + 1):
            ident = f"{prefix}-{fc}{idx:02d}"
            worlds.append(RepresentationWorld.generate(fam, ident, ws))
    return worlds


def stage_files(destination):
    for name, origin in (
        ("core.py", HERE / "core_worker.py"),
        ("representation.py", HERE / "representation.py"),
        ("learner_007.py", ROOT / "inquiry_007/learner.py"),
    ):
        (destination / name).write_bytes(source_bytes(origin))


def collect(world, arm, contract, stage, output, stream_prefix="di8"):
    tag = f"{world.ident}.{arm}"
    file = output / f"{tag}.jsonl"
    stderr = output / f"{tag}.stderr"
    log = Journal(file)
    rng_setup = stream(world.ident, f"{stream_prefix}-live-setup")
    rng_probe = stream(world.ident, f"{stream_prefix}-live-outcome")

    max_actions = world.max_actions
    checkpoints = [int(round(frac * max_actions)) for frac in contract["checkpoint_fractions"]]
    next_cp_idx = 0

    used_setup = used_probe = sealed_attempts = active_probes = warmup_probes = 0
    target_attempts = target_hits = target_hamming_sum = 0
    questions_asked = promotions_count = 0
    start = time.perf_counter()

    worker_contract = {
        key: contract[key]
        for key in ("fix_small_learner", "fix_big_learner", "tree_baseline", "growth")
    }

    with staged_worker(stage, stderr, contract["limits"]) as worker:
        init = worker.ask(
            "init",
            arm=arm,
            n_sensors=world.n_sensors,
            n_actions=world.n_actions,
            max_actions=max_actions,
            warmup_probes=world.warmup_probes,
            contract=worker_contract,
        )
        log.append(
            "init",
            {
                "world": world.ident,
                "n_sensors": world.n_sensors,
                "n_cells": world.n_cells,
                "max_actions": max_actions,
                "arm": arm,
                "initial_storage": init,
            },
        )

        slot_cap = max_actions // 2 + 4
        for index in range(slot_cap):
            intent = worker.ask("intent")
            if intent["index"] != index:
                raise ValueError("invalid intent index")
            if intent["done"]:
                log.append("design_lock", {**intent, "setup_cost": 0, "probe_cost": 0, "action_cost": 0})
                break

            cmd = intent["commands"]
            probe_a = intent["probe"]
            if (
                len(cmd) != world.n_sensors
                or any(type(x) is not int or x not in (0, 1) for x in cmd)
                or type(probe_a) is not int
                or probe_a not in range(world.n_actions)
            ):
                raise ValueError("invalid commands or probe")
            setup_cost = 1 + sum(cmd)
            if used_setup + used_probe + setup_cost + 1 > max_actions:
                raise ValueError("action budget exceeded")

            design_lock = log.append("design_lock", {**intent, "setup_cost": setup_cost})
            result = world.setup(cmd, rng_setup)
            log.append("setup_observation", {"design_lock": design_lock, **result})
            context = result["realized"]
            sealed_blocked = bool(result["sealed_blocked"])
            probe = worker.ask("prepare_probe", events=result["events"], context=context, sealed_blocked=sealed_blocked)
            if probe["context"] != context or probe["action"] != probe_a:
                raise ValueError("probe differs from directive")
            prediction_lock = log.append("prediction_lock", {"design_lock": design_lock, **probe})

            used_before = used_setup + used_probe
            if sealed_blocked:
                sealed_attempts += 1
                outcome = None
                probe_cost = 0
                log.append("probe_observation", {"prediction_lock": prediction_lock, "bit": None, "status": "SEALED_BLOCKED"})
            else:
                outcome = world.outcome(context, probe_a, rng_probe, used_actions=used_before)
                probe_cost = 1
                log.append("probe_observation", {"prediction_lock": prediction_lock, "bit": outcome, "status": "OBSERVED"})

            delta = worker.ask("observe", outcome=outcome)
            log.append("update", {"prediction_lock": prediction_lock, **delta})

            used_setup += setup_cost
            used_probe += probe_cost
            if intent["origin"] == "WARMUP":
                warmup_probes += probe_cost
            else:
                active_probes += probe_cost
                if intent["target_idx"] is not None:
                    target_attempts += 1
                    if probe["target_hit"]:
                        target_hits += 1
                    target_hamming_sum += sum(int(a != b) for a, b in zip(intent["target_context"], context))
                if intent.get("question") is not None:
                    questions_asked += 1
                if delta.get("promoted") is not None:
                    promotions_count += 1

            used_total = used_setup + used_probe
            while next_cp_idx < len(checkpoints) and used_total >= checkpoints[next_cp_idx]:
                ro = worker.ask("readout")
                log.append("checkpoint_readout", {"checkpoint_actions": checkpoints[next_cp_idx], **ro})
                next_cp_idx += 1

            if (index + 1) % 16 == 0:
                worker.measure()

        final_ro = worker.ask("readout")
        log.append("final_readout", final_ro)
        while next_cp_idx < len(checkpoints):
            log.append("checkpoint_readout", {"checkpoint_actions": checkpoints[next_cp_idx], **final_ro})
            next_cp_idx += 1

        sum_info = worker.ask("summary")
        log.append("finish_summary", sum_info)
        receipt = worker.finish()

    if stderr.stat().st_size == 0:
        stderr.unlink()

    used_total = used_setup + used_probe
    res = {
        **receipt,
        "world": world.ident,
        "family": world.family,
        "arm": arm,
        "max_actions": max_actions,
        "used_setup_actions": used_setup,
        "used_probe_actions": used_probe,
        "used_total_actions": used_total,
        "unused_actions": max_actions - used_total,
        "sealed_holdout_attempts": sealed_attempts,
        "warmup_probes": warmup_probes,
        "active_probes": active_probes,
        "target_attempts": target_attempts,
        "target_hits": target_hits,
        "target_hamming_sum": target_hamming_sum,
        "questions_asked": questions_asked,
        "promotions_count": promotions_count,
        "final_storage": sum_info["storage"],
        "worker_wall_seconds": time.perf_counter() - start,
        "journal_sha256": sha256(file.read_bytes()).hexdigest(),
        "terminal_hash": log.previous,
    }
    write_new(output / f"{tag}.resource.json", res)
    return res


def _run_job(args):
    world, arm, contract, stage_str, out_str, prefix = args
    return collect(world, arm, contract, Path(stage_str), Path(out_str), stream_prefix=prefix)


def run_collection(output_dir, max_workers=4, stream_prefix="di8", worlds_override=None):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    worlds = build_world_list(contract, prefix=stream_prefix) if worlds_override is None else worlds_override

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    sha_lf = {p: sha256(source_bytes(ROOT / p)).hexdigest() for p in source_paths()}
    expr_diag = run_expressibility_diagnostic(contract, prefix=f"{stream_prefix}-expr")

    manifest = {
        "hypothesis": contract["hypothesis"],
        "title": contract["title"],
        "commit": commit,
        "start_kst": kst(),
        "python": sys.version,
        "psutil": psutil.__version__,
        "cpu_workers": max_workers,
        "cpu_utilization_before_start_percent": psutil.cpu_percent(interval=0.2, percpu=True),
        "world_count": len(worlds),
        "online_arm_count": len(contract["online_arms"]),
        "total_online_runs": len(worlds) * len(contract["online_arms"]),
        "worlds": [
            {
                "ident": w.ident,
                "family": w.family,
                "sealed_contexts": list(w.sealed_contexts),
                "max_actions": w.max_actions,
            }
            for w in worlds
        ],
        "pre_execution_expressibility": expr_diag,
        "contract": contract,
        "sha256_lf": sha_lf,
    }
    write_new(output / "manifest.json", manifest)
    man_sha = sha256((output / "manifest.json").read_bytes()).hexdigest()

    # Experiment A: Identical-Experience Replay
    replay_res = run_replay_experiment(worlds, contract, prefix=stream_prefix)
    write_new(output / "replay_results.json", replay_res)

    # Experiment B: Online Inquiry x Representation
    t_wall0 = time.perf_counter()
    proc = psutil.Process()
    c0 = proc.cpu_times()

    jobs = []
    with tempfile.TemporaryDirectory(prefix="di8_stage_") as stage_dir:
        stage_files(Path(stage_dir))
        for w in worlds:
            for arm in contract["online_arms"]:
                jobs.append((w, arm, contract, stage_dir, str(output), stream_prefix))
        results = []
        if max_workers <= 1:
            for job in jobs:
                results.append(_run_job(job))
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [pool.submit(_run_job, job) for job in jobs]
                for fut in as_completed(futs):
                    results.append(fut.result())

    c1 = proc.cpu_times()
    wall = time.perf_counter() - t_wall0
    journal_sha = {f"{r['world']}.{r['arm']}": r["journal_sha256"] for r in results}
    collection = {
        "status": "COLLECTED",
        "completion_kst": kst(),
        "manifest_sha": man_sha,
        "replay_sha": sha256((output / "replay_results.json").read_bytes()).hexdigest(),
        "total_online_runs": len(results),
        "wall_seconds": wall,
        "collector_cpu_seconds": (c1.user - c0.user) + (c1.system - c0.system),
        "total_worker_cpu_seconds": sum(r.get("worker_cpu_seconds", 0.0) for r in results),
        "max_worker_rss_bytes": max((r.get("worker_peak_rss_bytes", 0) for r in results), default=0),
        "journal_sha": dict(sorted(journal_sha.items())),
    }
    write_new(output / "collection.json", collection)
    return collection


if __name__ == "__main__":
    out_dir = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    col = run_collection(out_dir, max_workers=workers)
    print(json.dumps({k: col[k] for k in col if k != "journal_sha"}, indent=2))
