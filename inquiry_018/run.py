"""Collect 16 independent 3-world chains (W1, W2 -> W3) + W4 autonomous recall for H-B-INQUIRY-018."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import psutil

from inquiry_010.run import BROKER_DB, BROKER_REPO, source_bytes
from inquiry_010.world import bit
from world_discovery_b.record import Journal
from world_discovery_b.run import kst, staged_worker, write_new
from world_discovery_b.worlds import stream
from .world import WorldChain18


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PINS = (
    "inquiry_018/run.py",
    "inquiry_018/policy.py",
    "inquiry_018/compress.py",
    "inquiry_018/invariant.py",
    "inquiry_018/world.py",
    "inquiry_018/evaluate.py",
    "inquiry_018/contract.json",
    "inquiry_018/CONTRACT_KO.md",
    "inquiry_018/PRIOR_AUDIT_017_KO.md",
    "inquiry_018/test_contract.py",
    "inquiry_016/policy.py",
    "inquiry_015/policy.py",
    "inquiry_014/policy.py",
    "inquiry_010/core.py",
    "inquiry_010/world.py",
    "inquiry_010/run.py",
    "world_discovery_b/worlds.py",
    "world_discovery_b/record.py",
    "world_discovery_b/run.py",
)


def sample_world_sources(chain, wi, ident, c):
    w = chain.worlds[wi - 1]
    out = {}
    probes = 0
    for src_a in (0, 1):
        splits = []
        for is_val, n in ((False, c["source_train"]), (True, c["source_verify"])):
            order = list(w.live)
            stream(ident, f"di18-src/{wi}/{src_a}/{is_val}/ctx").shuffle(order)
            xs = (order * ((n + len(order) - 1) // len(order)))[:n]
            rng = stream(ident, f"di18-src/{wi}/{src_a}/{is_val}/y")
            ys = [int(rng.random() < chain.source_prob(wi, x, src_a)) for x in xs]
            splits.append(list(zip(xs, ys)))
            probes += n
        out[str(src_a)] = splits
    return out, probes


def w3_probe_order(chain, ident):
    w3 = chain.worlds[2]
    order = list(w3.live)
    stream(ident, "di18-w3-order").shuffle(order)
    if chain.family == "spurious_unification_trap":
        # First 8 probes come from b5==0 (agreeing with K*), then b5==1 discriminating interventions!
        b5 = w3.axes[5]
        agree = [x for x in order if bit(x, b5) == 0]
        disc = [x for x in order if bit(x, b5) == 1]
        return agree[:8] + disc[:16] + agree[8:] + disc[16:]
    return order


def collect_chain(output, stage, ident, family, c):
    chain = WorldChain18.generate(ident, family, c["nsealed"])
    path = output / (ident + ".jsonl")
    stderr = output / (ident + ".stderr")
    journal = Journal(path)

    with staged_worker(stage, stderr, c["limits"]) as core:
        keys = (
            "policies",
            "source_gates",
            "invariant_js_threshold",
            "invariant_min_effect",
            "invariant_verify_min_log_gain",
            "logistic_l2",
        )
        journal.append("init", {"id": ident, "family": family, "recall_mode": chain.recall_mode,
                                **core.ask("init", config={k: c[k] for k in keys})})

        total_probes = 0
        # ---- Discovery Worlds W1 & W2 ----
        for wi in (1, 2):
            w = chain.worlds[wi - 1]
            src_data, sp = sample_world_sources(chain, wi, ident, c)
            total_probes += sp
            journal.append("world_sources", core.ask("learn_world_sources", world_idx=wi, source_data=src_data))

            order = list(w.live)
            stream(ident, f"di18-disc/{wi}/ctx").shuffle(order)
            n_t = c["discover_target_probes"]
            xs = (order * ((n_t + len(order) - 1) // len(order)))[:n_t]
            rng = stream(ident, f"di18-disc/{wi}/y")
            obs = [[x, int(rng.random() < chain.target_prob(wi, x))] for x in xs]
            total_probes += len(obs)
            journal.append("discovery_target", {
                "world_idx": wi,
                "n_obs": len(obs),
                **core.ask("learn_discovery_target", world_idx=wi, obs=obs),
            })

        # ---- Autonomous Shared-Invariant Discovery from W1 & W2 ----
        inv_res = core.ask("discover_invariants")
        journal.append("invariants_discovered", inv_res)

        # ---- Transfer World W3: Level 1 (Zero-Obs before W3 sources or targets) ----
        w3 = chain.worlds[2]
        w3_sealed = list(w3.sealed)
        journal.append("level1_zero_obs", {"predictions": core.ask("zero_obs_lock", sealed_contexts=w3_sealed)})

        # ---- W3 Source Learning & Level 2 (Post-Source Zero-Target) ----
        src3, sp3 = sample_world_sources(chain, 3, ident, c)
        total_probes += sp3
        journal.append("world_sources", core.ask("learn_world_sources", world_idx=3, source_data=src3))
        journal.append("level2_post_source", core.ask("init_w3_transfer", sealed_contexts=w3_sealed))

        # ---- W3 Target Batches: Level 3 (4, 8, 16) -> Level 4 (32) ----
        order3 = w3_probe_order(chain, ident)
        offset = 0
        for b_idx, bsize in enumerate(c["transfer_batches"]):
            xs = order3[offset : offset + bsize]
            offset += bsize
            if len(xs) != bsize or not set(xs) <= set(w3.live):
                raise ValueError("invalid w3 batch")
            pred = core.ask("w3_lock_batch", contexts=xs, sealed_contexts=w3_sealed)
            lock = journal.append("w3_lock", {"batch": b_idx, "cum_obs_before": offset - bsize, "contexts": xs, "pred": pred})
            bits = [int(stream(ident, f"di18-w3/{x}").random() < chain.target_prob(3, x)) for x in xs]
            journal.append("w3_observed", {"lock": lock, "bits": bits})
            core.ask("w3_observe_batch", contexts=xs, bits=bits)
            total_probes += len(bits)

        # ---- W4 Autonomous Recall Stream (NO world-ID hint!) ----
        w1 = chain.worlds[0]
        r_order = list(w1.live)
        stream(ident, "di18-w4-recall/ctx").shuffle(r_order)
        r_xs = r_order[: c["recall_probes"]]
        r_rng = stream(ident, "di18-w4-recall/y")
        recall_batches = []
        for i in range(0, len(r_xs), 8):
            chunk = r_xs[i : i + 8]
            cbits = [int(r_rng.random() < chain.recall_w4_prob(x)) for x in chunk]
            recall_batches.append([chunk, cbits])
            total_probes += len(chunk)

        final = core.ask(
            "finalize_w3_and_recall",
            w3_sealed=w3_sealed,
            recall_batches=recall_batches,
            w1_sealed=list(w1.sealed),
        )
        journal.append("terminal_lock", {"w3_sealed": w3_sealed, "w1_sealed": list(w1.sealed), **final})
        resource = core.finish()

    if not stderr.stat().st_size:
        stderr.unlink()
    row = {
        **resource,
        "probes": total_probes,
        "settings": total_probes,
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
            agent_id="antigravity-track-b-inquiry-018",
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
        with tempfile.TemporaryDirectory(prefix="di18-worker-") as temp:
            stage = Path(temp)
            for name, path in (
                ("core.py", HERE / "policy.py"),
                ("compress.py", HERE / "compress.py"),
                ("invariant.py", HERE / "invariant.py"),
                ("prior016.py", ROOT / "inquiry_016/policy.py"),
                ("prior015.py", ROOT / "inquiry_015/policy.py"),
                ("prior014.py", ROOT / "inquiry_014/policy.py"),
                ("prior.py", ROOT / "inquiry_010/core.py"),
            ):
                (stage / name).write_bytes(source_bytes(path))
            for family, chains in c["families"].items():
                for ident in chains:
                    roster[ident] = collect_chain(output, stage, ident, family, c)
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
