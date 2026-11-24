"""Collect 4-phase continual longitudinal replay (9 policies) and online inquiry (3 policies) for H-B-INQUIRY-017."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import psutil

from inquiry_010.run import BROKER_DB, BROKER_REPO, source_bytes
from world_discovery_b.record import Journal
from world_discovery_b.run import kst, staged_worker, write_new
from world_discovery_b.worlds import stream
from .world import World17


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PINS = (
    "inquiry_017/run.py",
    "inquiry_017/policy.py",
    "inquiry_017/store.py",
    "inquiry_017/world.py",
    "inquiry_017/evaluate.py",
    "inquiry_017/contract.json",
    "inquiry_017/CONTRACT_KO.md",
    "inquiry_017/PRIOR_AUDIT_015_016_KO.md",
    "inquiry_017/test_contract.py",
    "inquiry_016/policy.py",
    "inquiry_015/policy.py",
    "inquiry_015/world.py",
    "inquiry_014/policy.py",
    "inquiry_010/core.py",
    "inquiry_010/world.py",
    "inquiry_010/run.py",
    "world_discovery_b/worlds.py",
    "world_discovery_b/record.py",
    "world_discovery_b/run.py",
)


def sample_source_data(world, ident, phase, c):
    n_tr = c["source_train"] if phase == 1 else c["source_train"] // 2
    n_va = c["source_verify"] if phase == 1 else (c["source_verify"] * 2) // 3
    out = {}
    probes = 0
    for src_a in (0, 1):
        splits = []
        for is_val, n in ((False, n_tr), (True, n_va)):
            order = list(world.live)
            stream(ident, f"di17-src/{phase}/{src_a}/{is_val}/ctx").shuffle(order)
            xs = (order * ((n + len(order) - 1) // len(order)))[:n]
            rng = stream(ident, f"di17-src/{phase}/{src_a}/{is_val}/y")
            ys = [int(rng.random() < world.probability(x, src_a, phase)) for x in xs]
            splits.append(list(zip(xs, ys)))
            probes += n
        out[str(src_a)] = splits
    return out, probes


def collect_world(output, stage, ident, family, c):
    world = World17.generate(ident, family, c["nsealed"])
    path = output / (ident + ".jsonl")
    stderr = output / (ident + ".stderr")
    journal = Journal(path)
    sealed_list = list(world.sealed)

    with staged_worker(stage, stderr, c["limits"]) as core:
        keys = (
            "replay_policies",
            "online_policies",
            "adapt_batches",
            "adapt_batch_size",
            "replay_buffer_cap",
            "source_gates",
            "logistic_l2",
            "raw_logistic_l2",
        )
        journal.append("init", {"id": ident, "family": family, **core.ask("init", live=world.live, config={k: c[k] for k in keys})})

        src_probes_total = 0
        replay_probes_total = 0
        online_probes = dict.fromkeys(c["online_policies"], 0)
        bs = c["adapt_batch_size"]
        nb = c["adapt_batches"]

        for phase in range(1, c["n_phases"] + 1):
            src_data, sp = sample_source_data(world, ident, phase, c)
            src_probes_total += sp
            p_ev = core.ask("start_phase", phase=phase, source_data=src_data)
            journal.append("phase_start", {"phase": phase, "source_probes": sp, "events": p_ev["events"]})

            # Zero-shot pre-observation sealed forecast locked BEFORE any phase-p target probe!
            zs = core.ask("zero_shot_lock", phase=phase, contexts=sealed_list)
            journal.append("zero_shot_lock", {"phase": phase, "predictions": zs})

            for action in (2, 3):
                lottery = list(world.live)
                stream(ident, f"di17-lottery/{phase}/{action}").shuffle(lottery)
                # Experiment A: Identical-experience longitudinal replay across all 9 policies
                seen_r = set()
                for b in range(nb):
                    xs = lottery[b * bs : (b + 1) * bs]
                    if len(xs) != bs or not set(xs) <= set(world.live) or (seen_r & set(xs)):
                        raise ValueError("invalid replay batch")
                    seen_r.update(xs)
                    pred = core.ask("replay_lock", action=action, contexts=xs, sealed_contexts=sealed_list)
                    lock = journal.append("replay_lock", {"phase": phase, "action": action, "batch": b, "contexts": xs, "pred": pred})
                    bits = [int(stream(ident, f"di17-adapt/{phase}/{action}/{x}").random() < world.probability(x, action, phase)) for x in xs]
                    journal.append("replay_observed", {"lock": lock, "bits": bits})
                    upd = core.ask("replay_observe", action=action, contexts=xs, bits=bits)
                    journal.append("replay_update", {"lock": lock, "update": upd})
                    replay_probes_total += len(bits)

                # Experiment B: Online exploration policies with fixed CONTINUAL_FULL KnowledgeStore
                for pol in c["online_policies"]:
                    seen_o = set()
                    for b in range(nb):
                        sel = core.ask("online_select", policy=pol, action=action, lottery=lottery, batch_index=b, sealed_contexts=sealed_list)
                        xs = sel["contexts"]
                        if len(xs) != bs or len(set(xs)) != bs or not set(xs) <= set(world.live) or (seen_o & set(xs)):
                            raise ValueError("invalid online batch")
                        seen_o.update(xs)
                        lock = journal.append("online_lock", {"phase": phase, "policy": pol, "action": action, "batch": b, **sel})
                        bits = [int(stream(ident, f"di17-adapt/{phase}/{action}/{x}").random() < world.probability(x, action, phase)) for x in xs]
                        journal.append("online_observed", {"lock": lock, "bits": bits})
                        upd = core.ask("online_observe", policy=pol, action=action, contexts=xs, bits=bits)
                        journal.append("online_update", {"lock": lock, "update": upd})
                        online_probes[pol] += len(bits)

            end_ro = core.ask("end_phase", phase=phase, sealed_contexts=sealed_list)
            journal.append("phase_end", {"phase": phase, "readout": end_ro})

        final = core.ask("final_summary", sealed_contexts=sealed_list)
        journal.append("terminal_lock", {"contexts": sealed_list, **final})
        resource = core.finish()

    if not stderr.stat().st_size:
        stderr.unlink()
    total = src_probes_total + replay_probes_total + sum(online_probes.values())
    row = {
        **resource,
        "source_probes": src_probes_total,
        "replay_probes": replay_probes_total,
        "online_probes": online_probes,
        "probes": total,
        "settings": total,
        "tip": journal.previous,
        "sha256": sha256(path.read_bytes()).hexdigest(),
    }
    write_new(output / f"{ident}.resource.json", row)
    return row


def run(output):
    c = json.loads((HERE / "contract.json").read_bytes())
    if c["stage"] != "DEVELOPMENT_ONLY" or c["confirmation"] != "HOLD" or not BROKER_DB.is_file():
        raise ValueError("development and broker boundaries are required")
    if output.exists():
        raise FileExistsError(output)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    for name in PINS:
        committed = subprocess.check_output(["git", "show", f"{head}:{name}"], cwd=ROOT)
        if committed != source_bytes(ROOT / name):
            raise ValueError(f"pin differs from {head}: {name}")
    sys.path.insert(0, str(BROKER_REPO))
    from pm_autonomous.adapters.windows import WindowsAdapter
    from pm_autonomous.broker import ResourceBroker

    adapter = WindowsAdapter()
    broker = ResourceBroker(BROKER_DB, adapter)
    lease, roster = None, {}
    start = time.process_time()
    try:
        lease = broker.acquire(
            resource="cpu",
            observation=adapter.observe_cpu().to_dict(),
            estimate=c["limits"]["total_cpu_seconds"],
            agent_id="antigravity-track-b-inquiry-017",
            ttl=600,
        )
        output.mkdir()
        proc = psutil.Process()
        utilization = psutil.cpu_percent(interval=0.3, percpu=True)
        affinity = min(proc.cpu_affinity(), key=lambda cpu: (utilization[cpu], cpu))
        proc.cpu_affinity([affinity])
        proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        write_new(
            output / "manifest.json",
            {
                "contract": c,
                "code_commit": head,
                "lease": lease,
                "processor": affinity,
                "pinned_lf": {n: sha256(source_bytes(ROOT / n)).hexdigest() for n in PINS},
                "start_kst": kst(),
            },
        )
        with tempfile.TemporaryDirectory(prefix="di17-worker-") as temp:
            stage = Path(temp)
            for name, path in (
                ("core.py", HERE / "policy.py"),
                ("store.py", HERE / "store.py"),
                ("prior016.py", ROOT / "inquiry_016/policy.py"),
                ("prior015.py", ROOT / "inquiry_015/policy.py"),
                ("prior014.py", ROOT / "inquiry_014/policy.py"),
                ("prior.py", ROOT / "inquiry_010/core.py"),
            ):
                (stage / name).write_bytes(source_bytes(path))
            for family, worlds in c["families"].items():
                for ident in worlds:
                    roster[ident] = collect_world(output, stage, ident, family, c)
                    if time.process_time() - start + sum(r["worker_cpu_seconds"] for r in roster.values()) > c["limits"]["total_cpu_seconds"]:
                        raise RuntimeError("study CPU cap")
        write_new(
            output / "collection.json",
            {
                "status": "COLLECTED",
                "done_kst": kst(),
                "roster": roster,
                "manifest_sha256": sha256((output / "manifest.json").read_bytes()).hexdigest(),
            },
        )
    except BaseException as exc:
        if (output / "manifest.json").is_file():
            write_new(output / "failure.json", {"error": str(exc), "completed": list(roster)})
        raise
    finally:
        if lease:
            cpu = time.process_time() - start + sum(r["worker_cpu_seconds"] for r in roster.values())
            broker.release(lease, actual=cpu)
            if (output / "manifest.json").is_file():
                write_new(output / "CPU_RELEASE.json", {"lease": lease, "status": "RELEASED", "cpu": cpu})
        broker.close()


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
