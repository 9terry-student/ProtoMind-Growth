"""Collect 21 static chains (7 families x 3) + 3 stateful delayed-effect temporal chains for H-B-INQUIRY-021."""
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
from .world import StatefulDelayedTemporalChain21, StaticChain21


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PINS = (
    "inquiry_021/run.py",
    "inquiry_021/policy.py",
    "inquiry_021/dsl.py",
    "inquiry_021/synth.py",
    "inquiry_021/world.py",
    "inquiry_021/evaluate.py",
    "inquiry_021/contract.json",
    "inquiry_021/CONTRACT_KO.md",
    "inquiry_021/PRIOR_AUDIT_020_KO.md",
    "inquiry_021/test_contract.py",
    "inquiry_020/inference.py",
    "inquiry_019/invariant.py",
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


def _sample_obs(chain, wi, n_probes, ident, tag):
    w = chain.worlds[wi - 1]
    order = list(w.live)
    stream(ident, f"di21-ctx/{wi}/{tag}").shuffle(order)
    xs = (order * ((n_probes + len(order) - 1) // len(order)))[:n_probes]
    rng = stream(ident, f"di21-y/{wi}/{tag}")
    return [[int(x), int(rng.random() < chain.target_prob(wi, x))] for x in xs]


def collect_static_chain(output, stage, ident, family, c):
    chain = StaticChain21.generate(ident, family, c["nsealed"])
    path = output / (ident + ".jsonl")
    stderr = output / (ident + ".stderr")
    journal = Journal(path)

    total_obs_per_policy = 0
    with staged_worker(stage, stderr, c["limits"]) as core:
        cfg_keys = (
            "policies",
            "synth_budget_base",
            "synth_budget_large",
            "op_promotion_min_reuse_worlds",
            "op_promotion_min_log_gain",
            "op_min_non_equiv_hamming",
        )
        journal.append("init", {
            "id": ident,
            "kind": "static",
            "family": family,
            **core.ask("init", config={k: c[k] for k in cfg_keys}, ident=ident),
        })

        # ---- W1 & W2 Discovery ----
        for wi, n_p in ((1, c["w1_probes"]), (2, c["w2_probes"])):
            obs = _sample_obs(chain, wi, n_p, ident, "disc")
            total_obs_per_policy += len(obs)
            s_xs = list(chain.worlds[0].sealed) if (wi == 1 and family == "partial_and_revision") else None
            journal.append("discovery_world", core.ask("learn_discovery_world", world_idx=wi, obs=obs, sealed_xs=s_xs))

        # ---- W3 Transfer & Synthesis Batches [8, 12, 20] = 40 probes (Identical Experience Across All 9 Policies) ----
        w3 = chain.worlds[2]
        n_w3 = sum(c["w3_batches"])
        w3_all = _sample_obs(chain, 3, n_w3, ident, "w3")
        total_obs_per_policy += len(w3_all)
        cursor = 0
        for bi, bsize in enumerate(c["w3_batches"]):
            batch = w3_all[cursor:cursor + bsize]
            cursor += bsize
            is_final = (bi == len(c["w3_batches"]) - 1)
            journal.append("w3_batch", {"batch": bi, "obs": batch})
            journal.append("w3_lock", {
                "batch": bi,
                "n_obs": cursor,
                **core.ask("observe_and_lock_w3", batch_obs=batch, sealed_xs=list(w3.sealed), is_final=is_final),
            })

        # ---- Exp C: Local Counterexample Revision + W1 Snapshot Retention + W4 Sub-Op Reuse ----
        if family == "partial_and_revision":
            w4_obs = _sample_obs(chain, 4, c["w4_probes"], ident, "w4")
            total_obs_per_policy += len(w4_obs)
            journal.append("exp_c_revision", core.ask(
                "run_exp_c_revision_and_w4",
                w1_sealed_xs=list(chain.worlds[0].sealed),
                w3_sealed_xs=list(w3.sealed),
                w4_obs=w4_obs,
                w4_sealed_xs=list(chain.worlds[3].sealed),
            ))

        fin = core.ask("finalize_summary")
        journal.append("finish", {"obs_per_policy": total_obs_per_policy, **fin})
        resource = core.finish()

    row = {
        **resource,
        "kind": "static",
        "obs_per_policy": total_obs_per_policy,
        "tip": journal.previous,
        "sha256": sha256(path.read_bytes()).hexdigest(),
    }
    write_new(output / f"{ident}.resource.json", row)
    return row


def collect_temporal_chain(output, stage, ident, family, c):
    chain = StatefulDelayedTemporalChain21.generate(ident)
    path = output / (ident + ".jsonl")
    stderr = output / (ident + ".stderr")
    journal = Journal(path)

    total_steps = 0
    with staged_worker(stage, stderr, c["limits"]) as core:
        cfg_keys = (
            "policies",
            "synth_budget_base",
            "synth_budget_large",
            "op_promotion_min_reuse_worlds",
            "op_promotion_min_log_gain",
            "op_min_non_equiv_hamming",
        )
        journal.append("init", {
            "id": ident,
            "kind": "temporal",
            "family": family,
            "variant": chain.variant,
            **core.ask("init", config={k: c[k] for k in cfg_keys}, ident=ident),
        })

        for wi in (1, 2, 3):
            tr = chain.simulate_rollout(wi, c["temporal_train_steps"], "train")
            train_pairs = [[obs6, y] for obs6, y, _ in tr]
            total_steps += len(train_pairs)
            eval_obs = []
            if wi == 3:
                ev_tr = chain.simulate_rollout(3, c["temporal_eval_steps"], "eval")
                eval_obs = [obs6 for obs6, _, _ in ev_tr]
            res = core.ask("run_temporal_world", world_idx=wi, train_trace=train_pairs, eval_obs_list=eval_obs)
            journal.append("temporal_world", res)

        fin = core.ask("finalize_summary")
        journal.append("finish", {"train_steps": total_steps, **fin})
        resource = core.finish()

    row = {
        **resource,
        "kind": "temporal",
        "train_steps": total_steps,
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
            agent_id="antigravity-track-b-inquiry-021",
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
        with tempfile.TemporaryDirectory(prefix="di21-worker-") as temp:
            stage = Path(temp)
            for name, path in (
                ("core.py", HERE / "policy.py"),
                ("dsl.py", HERE / "dsl.py"),
                ("synth.py", HERE / "synth.py"),
                ("inference020.py", ROOT / "inquiry_020/inference.py"),
                ("invariant019.py", ROOT / "inquiry_019/invariant.py"),
                ("prior016.py", ROOT / "inquiry_016/policy.py"),
                ("prior015.py", ROOT / "inquiry_015/policy.py"),
                ("prior014.py", ROOT / "inquiry_014/policy.py"),
                ("prior.py", ROOT / "inquiry_010/core.py"),
            ):
                (stage / name).write_bytes(source_bytes(path))
            for family, chains in c["static_families"].items():
                for ident in chains:
                    roster[ident] = collect_static_chain(output, stage, ident, family, c)
            for family, chains in c["temporal_families"].items():
                for ident in chains:
                    roster[ident] = collect_temporal_chain(output, stage, ident, family, c)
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
