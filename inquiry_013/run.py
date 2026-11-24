"""Collect fresh evidence on sampling and evidence weighting for concept revision."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import psutil

from inquiry_010.run import BROKER_DB, BROKER_REPO, source_bytes
from inquiry_010.world import World
from inquiry_011.run import probability
from inquiry_012.run import PINS as PREVIOUS_PINS, train
from world_discovery_b.record import Journal
from world_discovery_b.run import kst, staged_worker, write_new
from world_discovery_b.worlds import stream


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PINS = PREVIOUS_PINS + tuple("inquiry_013/" + name for name in (
    "run.py", "policy.py", "evaluate.py", "contract.json", "CONTRACT_KO.md", "test_contract.py",
))


def target_probability(world, family, action, x):
    return 0.5 if family == "iid_shift" else probability(world, family, 1, action, x)


def collect_world(output, stage, ident, family, c):
    world = World.generate(ident, "revision", c["nsealed"])
    path = output / (ident + ".jsonl")
    stderr = output / (ident + ".stderr")
    journal = Journal(path)
    with staged_worker(stage, stderr, c["limits"]) as core:
        keys = ("source_gates", "screen", "verify", "strata_quotas", "screen_margin",
                "verify_margin", "competitor_margin")
        journal.append("init", {"id": ident, "family": family,
                                **core.ask("init", live=world.live, config={k: c[k] for k in keys})})
        prior_family = "target_retains" if family == "iid_shift" else family
        fit_count = train(core, journal, world, ident, prior_family, c)
        guard_counts = dict.fromkeys(c["samplers"], 0)
        for action in (2, 3):
            candidate = journal.append("rival_lock", core.ask("candidate_lock", action=action))
            order, lottery = list(world.live), list(world.live)
            stream(ident, f"di13-ties/{action}").shuffle(order)
            stream(ident, f"di13-lottery/{action}").shuffle(lottery)
            for sampler in c["samplers"]:
                plan = core.ask("select", action=action, sampler=sampler, order=order, lottery=lottery)
                draw = journal.append("design_lock", {"action": action, "sampler": sampler, "rival_lock": candidate,
                                                     "order": order, "lottery": lottery, **plan})
                locations = plan["conditions"]
                if any(len(set(locations[r])) != c[r] for r in ("screen", "verify")) or \
                   len(set(locations["screen"]) | set(locations["verify"])) != c["screen"] + c["verify"]:
                    raise ValueError("guard exceeds its per-stage budget")
                for role, xs in locations.items():
                    if not set(xs) <= set(world.live):
                        raise ValueError("inaccessible intervention")
                    lock = journal.append("guard_lock", {"plan": draw, "role": role, "conditions": xs})
                    bits = [int(stream(ident, f"di13-guard/{action}/{role}/{x}").random() <
                                target_probability(world, family, action, x)) for x in xs]
                    journal.append("guard_observed", {"lock": lock, "bits": bits})
                    computed = core.ask("inspect", action=action, sampler=sampler, block=role, outcomes=bits)
                    journal.append("evidence", {"lock": lock, **computed})
                    guard_counts[sampler] += len(bits)
                journal.append("guard_decision", {"plan": draw, "routes": core.ask("mark", action=action, sampler=sampler)})
        journal.append("terminal_lock", {"contexts": list(world.sealed),
                                         "readout": core.ask("final", conditions=list(world.sealed))})
        resource = core.finish()
    if not stderr.stat().st_size:
        stderr.unlink()
    total = fit_count + sum(guard_counts.values())
    row = {**resource, "fit_probes": fit_count, "guard_probes": guard_counts,
           "probes": total, "settings": total, "tip": journal.previous,
           "sha256": sha256(path.read_bytes()).hexdigest()}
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
        lease = broker.acquire(resource="cpu", observation=adapter.observe_cpu().to_dict(),
                               estimate=c["limits"]["total_cpu_seconds"], agent_id="antigravity-track-b-inquiry-013", ttl=300)
        output.mkdir()
        proc = psutil.Process()
        utilization = psutil.cpu_percent(interval=0.3, percpu=True)
        affinity = min(proc.cpu_affinity(), key=lambda cpu: (utilization[cpu], cpu))
        proc.cpu_affinity([affinity])
        proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        write_new(output / "manifest.json", {"contract": c, "code_commit": head, "lease": lease, "processor": affinity,
                  "pinned_lf": {n: sha256(source_bytes(ROOT / n)).hexdigest() for n in PINS}, "start_kst": kst()})
        with tempfile.TemporaryDirectory(prefix="di13-worker-") as temp:
            stage = Path(temp)
            for name, path in (("core.py", HERE / "policy.py"), ("prior012.py", ROOT / "inquiry_012/policy.py"),
                               ("prior_policy.py", ROOT / "inquiry_011/policy.py"),
                               ("prior.py", ROOT / "inquiry_010/core.py")):
                (stage / name).write_bytes(source_bytes(path))
            for family, worlds in c["families"].items():
                for ident in worlds:
                    roster[ident] = collect_world(output, stage, ident, family, c)
                    if time.process_time() - start + sum(r["worker_cpu_seconds"] for r in roster.values()) > c["limits"]["total_cpu_seconds"]:
                        raise RuntimeError("study CPU cap")
        write_new(output / "collection.json", {"status": "COLLECTED", "done_kst": kst(), "roster": roster,
                  "manifest_sha256": sha256((output / "manifest.json").read_bytes()).hexdigest()})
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
