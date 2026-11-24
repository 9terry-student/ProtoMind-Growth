"""Collect paired replay (10 policies) and online active inquiry (4 policies) for H-B-INQUIRY-015."""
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
from .world import World15


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PINS = (
    "inquiry_015/run.py",
    "inquiry_015/policy.py",
    "inquiry_015/world.py",
    "inquiry_015/evaluate.py",
    "inquiry_015/contract.json",
    "inquiry_015/CONTRACT_KO.md",
    "inquiry_015/PRIOR_AUDIT_014_KO.md",
    "inquiry_015/test_contract.py",
    "inquiry_014/policy.py",
    "inquiry_010/core.py",
    "inquiry_010/world.py",
    "inquiry_010/run.py",
    "world_discovery_b/worlds.py",
    "world_discovery_b/record.py",
    "world_discovery_b/run.py",
)


def train_common(core, journal, world, ident, c):
    count = 0
    for phase in (0, 1):
        for action in range(4 if phase == 0 else 2):
            journal.append("phase", core.ask("begin", phase=phase, action=action))
            for validation in (False, True):
                name = ("source" if action < 2 else "target") + ("_verify" if validation else "_train")
                n = c[name]
                fit = journal.append("candidate_fit_lock", core.ask("freeze")) if validation else None
                prefix = f"di15-fit/{phase}/{action}/{validation}"
                order = list(world.live)
                stream(ident, prefix + "/settings").shuffle(order)
                settings = (order * ((n + len(order) - 1) // len(order)))[:n]
                outcomes = stream(ident, prefix + "/outcomes")
                for i in range(0, n, 8):
                    locations = settings[i : i + 8]
                    request = core.ask("batch", count=len(locations), given=locations, validation=validation)
                    if request["contexts"] != locations:
                        raise ValueError("common training setting changed")
                    lock = journal.append("prediction_lock", {"phase": phase, "action": action, "fit": fit, **request})
                    bits = [int(outcomes.random() < world.probability(x, action, phase)) for x in locations]
                    journal.append("observed", {"lock": lock, "bits": bits})
                    core.ask("observe", outcomes=bits)
                    count += len(bits)
            journal.append("fit_decision", core.ask("close"))
        if phase == 0:
            journal.append("archive", core.ask("save"))
    return count


def collect_world(output, stage, ident, family, c):
    world = World15.generate(ident, family, c["nsealed"])
    path = output / (ident + ".jsonl")
    stderr = output / (ident + ".stderr")
    journal = Journal(path)
    with staged_worker(stage, stderr, c["limits"]) as core:
        keys = (
            "source_gates",
            "replay_policies",
            "online_policies",
            "adapt_batches",
            "adapt_batch_size",
            "online_jsd_quota",
            "online_cov_quota",
            "gate013_screen",
            "gate013_verify",
            "gate013_screen_margin",
            "gate013_verify_margin",
            "gate013_competitor_margin",
            "priors_014",
            "logistic_l2",
            "raw_logistic_l2",
        )
        journal.append("init", {"id": ident, "family": family, **core.ask("init", live=world.live, config={k: c[k] for k in keys})})
        fit_count = train_common(core, journal, world, ident, c)
        journal.append("adapt_start", core.ask("start_adapt"))

        replay_probes = 0
        online_probes = dict.fromkeys(c["online_policies"], 0)
        bs = c["adapt_batch_size"]
        nb = c["adapt_batches"]

        for action in (2, 3):
            lottery = list(world.live)
            stream(ident, f"di15-lottery/{action}").shuffle(lottery)
            # Experiment A: Identical-experience REPLAY across all 10 replay policies
            seen_r = set()
            for b in range(nb):
                xs = lottery[b * bs : (b + 1) * bs]
                if len(xs) != bs or not set(xs) <= set(world.live) or (seen_r & set(xs)):
                    raise ValueError("invalid replay batch")
                seen_r.update(xs)
                pred = core.ask("replay_lock", action=action, contexts=xs)
                lock = journal.append("replay_lock", {"action": action, "batch": b, "contexts": xs, "pred": pred})
                bits = [int(stream(ident, f"di15-adapt/{action}/{x}").random() < world.probability(x, action, 1)) for x in xs]
                journal.append("replay_observed", {"lock": lock, "bits": bits})
                upd = core.ask("replay_observe", action=action, contexts=xs, bits=bits)
                journal.append("replay_update", {"lock": lock, "update": upd})
                replay_probes += len(bits)

            # Experiment B: 4 matched online exploration policies with fixed COMPLEXITY_ADAPTIVE learner
            for pol in c["online_policies"]:
                seen_o = set()
                for b in range(nb):
                    sel = core.ask("online_select", policy=pol, action=action, lottery=lottery, batch_index=b)
                    xs = sel["contexts"]
                    if len(xs) != bs or len(set(xs)) != bs or not set(xs) <= set(world.live) or (seen_o & set(xs)):
                        raise ValueError("invalid online batch")
                    seen_o.update(xs)
                    lock = journal.append("online_lock", {"policy": pol, "action": action, "batch": b, "lottery": lottery, **sel})
                    bits = [int(stream(ident, f"di15-adapt/{action}/{x}").random() < world.probability(x, action, 1)) for x in xs]
                    journal.append("online_observed", {"lock": lock, "bits": bits})
                    upd = core.ask("online_observe", policy=pol, action=action, contexts=xs, bits=bits)
                    journal.append("online_update", {"lock": lock, "update": upd})
                    online_probes[pol] += len(bits)

        journal.append("terminal_lock", {"contexts": list(world.sealed), "readout": core.ask("final", contexts=list(world.sealed))})
        resource = core.finish()
    if not stderr.stat().st_size:
        stderr.unlink()
    total = fit_count + replay_probes + sum(online_probes.values())
    row = {
        **resource,
        "fit_probes": fit_count,
        "replay_probes": replay_probes,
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
            agent_id="antigravity-track-b-inquiry-015",
            ttl=300,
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
        with tempfile.TemporaryDirectory(prefix="di15-worker-") as temp:
            stage = Path(temp)
            for name, path in (
                ("core.py", HERE / "policy.py"),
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
