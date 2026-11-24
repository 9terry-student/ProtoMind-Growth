"""Isolated subprocess runner for H-B-INQUIRY-007 (60 fresh di7-* worlds x 6 arms = 360 runs)."""
from concurrent.futures import ThreadPoolExecutor, as_completed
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
from .world import CombinatorialWorld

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
            f"inquiry_007/{name}"
            for name in (
                "contract.json",
                "CONTRACT_KO.md",
                "GOVERNANCE_READBACK_KO.md",
                "world.py",
                "learner.py",
                "core_worker.py",
                "run.py",
                "evaluate.py",
                "aux_long_horizon.py",
                "test_contract.py",
            )
        ),
        *INHERITED,
    ]


def build_world_list(contract, prefix="di7"):
    worlds = []
    n_per = int(contract["worlds_per_cell"])
    fam_codes = {
        "sparse_causal": "sc",
        "competing_aliased": "ca",
        "conditional_regime": "cr",
        "compositional_multi": "cm",
        "unstructured_random": "ur",
        "iid_null": "in",
    }
    for regime_name, rcfg in contract["regimes"].items():
        r_tag = regime_name.lower()
        for family in contract["families"]:
            fcode = fam_codes[family]
            for idx in range(1, n_per + 1):
                ident = f"{prefix}-{r_tag}-{fcode}{idx:02d}"
                worlds.append(CombinatorialWorld.generate(regime_name, rcfg, family, ident))
    return worlds


def stage_files(destination):
    for name, origin in (
        ("core.py", HERE / "core_worker.py"),
        ("learner.py", HERE / "learner.py"),
        ("gate.py", ROOT / "inquiry_003/gate.py"),
        ("prior_evidence.py", ROOT / "inquiry_002/evidence.py"),
    ):
        (destination / name).write_bytes(source_bytes(origin))


def collect(world, arm, contract, stage, output, stream_prefix="di7"):
    tag = f"{world.ident}.{arm}"
    file = output / f"{tag}.jsonl"
    stderr = output / f"{tag}.stderr"
    log = Journal(file)
    rng_setup = stream(world.ident, f"{stream_prefix}-live-setup")
    rng_probe = stream(world.ident, f"{stream_prefix}-live-outcome")

    max_actions = world.max_actions
    checkpoints = [int(round(frac * max_actions)) for frac in contract["checkpoint_fractions"]]
    next_cp_idx = 0
    checkpoint_readouts = {}

    used_setup = used_probe = active_probes = warmup_probes = 0
    target_attempts = target_hits = target_hamming_sum = 0
    questions_asked = followup_questions = contradictions = 0
    stopped_early = False
    stop_reason = None
    start = time.perf_counter()

    worker_contract = {
        key: contract[key]
        for key in (
            "alpha",
            "looks",
            "max_scopes_per_world",
            "learner",
            "question",
            "stopping",
            "gate",
        )
    }
    # Pass epoch_slots inside stopping config
    worker_contract["stopping"] = {
        **worker_contract["stopping"],
        "epoch_slots": int(contract["regimes"][world.regime]["epoch_slots"]),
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
                "regime": world.regime,
                "n_sensors": world.n_sensors,
                "n_cells": world.n_cells,
                "max_actions": max_actions,
                "arm": arm,
                "initial_storage": init,
            },
        )
        # Hard cap on slots (cannot exceed max_actions // 2 + 2)
        slot_cap = max_actions // 2 + 2
        for index in range(slot_cap):
            intent = worker.ask("intent")
            if intent["index"] != index:
                raise ValueError("invalid intent index")
            if intent["stopped"]:
                design_lock = log.append("design_lock", {**intent, "setup_cost": 0, "probe_cost": 0, "action_cost": 0})
                log.append("stop_observation", {"design_lock": design_lock, "status": intent["decision_mode"]})
                delta = worker.ask("observe_stop")
                log.append("update", {"design_lock": design_lock, **delta})
                stopped_early = (intent["decision_mode"] == "STOP_INQUIRY")
                stop_reason = intent["decision_mode"]
                break

            cmd = intent["commands"]
            probe_a = intent["probe"]
            if (
                len(cmd) != world.n_sensors
                or any(type(x) is not int or x not in (0, 1) for x in cmd)
                or type(probe_a) is not int
                or probe_a not in range(world.n_actions)
            ):
                raise ValueError("invalid core commands or probe")
            setup_cost = 1 + sum(cmd)
            action_cost = setup_cost + 1
            if used_setup + used_probe + action_cost > max_actions:
                raise ValueError(f"action budget exceeded: {used_setup + used_probe + action_cost} > {max_actions}")

            design_lock = log.append(
                "design_lock",
                {**intent, "setup_cost": setup_cost, "probe_cost": 1, "action_cost": action_cost},
            )
            result = world.setup(cmd, rng_setup)
            log.append("setup_observation", {"design_lock": design_lock, **result})
            context = result["realized"]
            probe = worker.ask("prepare_probe", events=result["events"], context=context)
            if probe["context"] != context or probe["action"] != probe_a:
                raise ValueError("probe differs from directive")
            prediction_lock = log.append("prediction_lock", {"design_lock": design_lock, **probe})
            outcome = world.outcome(context, probe_a, rng_probe)
            log.append("probe_observation", {"prediction_lock": prediction_lock, "bit": outcome})
            delta = worker.ask("observe", outcome=outcome)
            log.append("update", {"prediction_lock": prediction_lock, **delta})

            used_setup += setup_cost
            used_probe += 1
            if intent["decision_mode"] == "WARMUP":
                warmup_probes += 1
            else:
                active_probes += 1
                if intent["target_idx"] is not None:
                    target_attempts += 1
                    if probe["target_hit"]:
                        target_hits += 1
                    t_ctx = intent["target_context"]
                    target_hamming_sum += sum(int(a != b) for a, b in zip(t_ctx, context))
                if intent.get("question") is not None:
                    questions_asked += 1
                    if intent["question"].get("parent_question_id") is not None:
                        followup_questions += 1
                if delta.get("contradicted"):
                    contradictions += 1

            used_total = used_setup + used_probe
            while next_cp_idx < len(checkpoints) and used_total >= checkpoints[next_cp_idx]:
                ro = worker.ask("readout")
                cp_key = str(checkpoints[next_cp_idx])
                checkpoint_readouts[cp_key] = ro
                log.append("checkpoint_readout", {"checkpoint_actions": checkpoints[next_cp_idx], **ro})
                next_cp_idx += 1

            if (index + 1) % 16 == 0:
                worker.measure()

        # Final readout & fill any unreached checkpoints (when stopped early) with frozen final state
        final_ro = worker.ask("readout")
        log.append("final_readout", final_ro)
        while next_cp_idx < len(checkpoints):
            cp_key = str(checkpoints[next_cp_idx])
            checkpoint_readouts[cp_key] = final_ro
            log.append(
                "checkpoint_readout",
                {"checkpoint_actions": checkpoints[next_cp_idx], "carried_from_stop": True, **final_ro},
            )
            next_cp_idx += 1

        finish_info = worker.ask("summary")
        log.append("finish_summary", finish_info)
        receipt = worker.finish()

    if stderr.stat().st_size == 0:
        stderr.unlink()

    used_total = used_setup + used_probe
    res = {
        **receipt,
        "world": world.ident,
        "regime": world.regime,
        "family": world.family,
        "arm": arm,
        "n_sensors": world.n_sensors,
        "n_cells": world.n_cells,
        "max_actions": max_actions,
        "used_setup_actions": used_setup,
        "used_probe_actions": used_probe,
        "used_total_actions": used_total,
        "unused_actions": max_actions - used_total,
        "warmup_probes": warmup_probes,
        "active_probes": active_probes,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason or "BUDGET_EXHAUSTED",
        "target_attempts": target_attempts,
        "target_hits": target_hits,
        "target_hamming_sum": target_hamming_sum,
        "questions_asked": questions_asked,
        "followup_questions": followup_questions,
        "contradictions": contradictions,
        "final_storage": finish_info["storage"],
        "worker_cpu_self_seconds": finish_info.get("worker_cpu_self_seconds"),
        "worker_wall_seconds": time.perf_counter() - start,
        "journal_sha256": sha256(file.read_bytes()).hexdigest(),
        "terminal_hash": log.previous,
    }
    write_new(output / f"{tag}.resource.json", res)
    return res


def _run_job(args):
    world_dict, arm, contract, stage_str, output_str, stream_prefix = args
    world = CombinatorialWorld(
        ident=world_dict["ident"],
        regime=world_dict["regime"],
        family=world_dict["family"],
        n_sensors=world_dict["n_sensors"],
        n_actions=world_dict["n_actions"],
        max_actions=world_dict["max_actions"],
        warmup_probes=world_dict["warmup_probes"],
        axes=tuple(world_dict["axes"]),
        fail_rates=tuple(world_dict["fail_rates"]),
        sensor_perm=tuple(world_dict["sensor_perm"]),
        roles=tuple(world_dict["roles"]),
        polarities=tuple(world_dict["polarities"]),
        unstructured_probs=tuple(tuple(r) for r in world_dict["unstructured_probs"]),
    )
    return collect(world, arm, contract, Path(stage_str), Path(output_str), stream_prefix=stream_prefix)


def run_collection(output_dir, max_workers=4, stream_prefix="di7", only_regimes=None):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    worlds = build_world_list(contract, prefix=stream_prefix)
    if only_regimes:
        worlds = [w for w in worlds if w.regime in set(only_regimes)]

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    sha_lf = {p: sha256(source_bytes(ROOT / p)).hexdigest() for p in source_paths()}
    manifest = {
        "hypothesis": contract["hypothesis"],
        "title": contract["title"],
        "commit": commit,
        "start_kst": kst(),
        "python": sys.version,
        "psutil": psutil.__version__,
        "cpu_workers": max_workers,
        "cpu_utilization_before_start_percent": psutil.cpu_percent(interval=0.2, percpu=True),
        "error_per_look": contract["alpha"] / (contract["max_scopes_per_world"] * len(contract["looks"])),
        "world_count": len(worlds),
        "arm_count": len(contract["arms"]),
        "total_runs": len(worlds) * len(contract["arms"]),
        "worlds": [
            {
                "ident": w.ident,
                "regime": w.regime,
                "family": w.family,
                "n_sensors": w.n_sensors,
                "n_cells": w.n_cells,
                "max_actions": w.max_actions,
            }
            for w in worlds
        ],
        "contract": contract,
        "sha256_lf": sha_lf,
    }
    write_new(output / "manifest.json", manifest)
    man_sha = sha256((output / "manifest.json").read_bytes()).hexdigest()

    t_wall0 = time.perf_counter()
    proc = psutil.Process()
    c0 = proc.cpu_times()

    jobs = []
    with tempfile.TemporaryDirectory(prefix="di7_stage_") as stage_dir:
        stage_files(Path(stage_dir))
        for w in worlds:
            wdict = {
                "ident": w.ident,
                "regime": w.regime,
                "family": w.family,
                "n_sensors": w.n_sensors,
                "n_actions": w.n_actions,
                "max_actions": w.max_actions,
                "warmup_probes": w.warmup_probes,
                "axes": list(w.axes),
                "fail_rates": list(w.fail_rates),
                "sensor_perm": list(w.sensor_perm),
                "roles": list(w.roles),
                "polarities": list(w.polarities),
                "unstructured_probs": [list(r) for r in w.unstructured_probs],
            }
            for arm in contract["arms"]:
                jobs.append((wdict, arm, contract, stage_dir, str(output), stream_prefix))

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
        "total_runs": len(results),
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
