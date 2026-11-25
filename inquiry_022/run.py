"""Collect 27 static/sequential chains (8 diverse families including Exp C non-isomorphic revision)
+ 3 separated 021 temporal regression chains for H-B-INQUIRY-022.
"""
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
from .world import StaticChain22, TemporalRegressionChain22


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PINS = (
    "inquiry_022/run.py",
    "inquiry_022/policy.py",
    "inquiry_022/dsl.py",
    "inquiry_022/synth.py",
    "inquiry_022/revision.py",
    "inquiry_022/world.py",
    "inquiry_022/evaluate.py",
    "inquiry_022/contract.json",
    "inquiry_022/CONTRACT_KO.md",
    "inquiry_022/PRIOR_AUDIT_021_KO.md",
    "inquiry_022/test_contract.py",
    "inquiry_021/world.py",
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


def _sample_obs(chain, wi, n_probes, ident, tag, pre_ce_phase=False):
    w = chain.worlds[wi - 1]
    order = list(w.live)
    stream(ident, f"di22-ctx/{wi}/{tag}").shuffle(order)
    xs = (order * ((n_probes + len(order) - 1) // len(order)))[:n_probes]
    rng = stream(ident, f"di22-y/{wi}/{tag}")
    return [[int(x), int(rng.random() < chain.target_prob(wi, x, pre_ce_phase=pre_ce_phase))] for x in xs]


def collect_static_chain(output, stage, ident, family, c):
    chain = StaticChain22.generate(ident, family, c["nsealed"])
    path = output / (ident + ".jsonl")
    stderr = output / (ident + ".stderr")
    journal = Journal(path)

    total_obs = 0
    with staged_worker(stage, stderr, c["limits"]) as core:
        cfg_keys = (
            "policies",
            "synth_budget_base",
            "synth_budget_strong",
            "op_verification",
            "op_min_non_equiv_hamming",
            "program_min_sealed_diff",
        )
        journal.append("init", {
            "id": ident,
            "kind": "static",
            "family": family,
            "exp_c_regime": list(chain.exp_c_regime),
            **core.ask("init", config={k: c[k] for k in cfg_keys}, ident=ident),
        })

        for wi, n_p in ((1, c["w1_probes"]), (2, c["w2_probes"])):
            obs = _sample_obs(chain, wi, n_p, ident, "disc")
            total_obs += len(obs)
            s_xs = list(chain.worlds[0].sealed) if (wi == 1 and family == "exp_c_noniso_revision") else None
            journal.append("discovery_world", core.ask("learn_discovery_world", world_idx=wi, obs=obs, sealed_xs=s_xs))

        w3 = chain.worlds[2]
        if family == "exp_c_noniso_revision":
            # Batch 0 = pre-counterexample phase; Batches 1 & 2 = sequential non-isomorphic counterexample batches!
            b0 = _sample_obs(chain, 3, c["w3_batches"][0], ident, "w3-b0-pre", pre_ce_phase=True)
            b1 = _sample_obs(chain, 3, c["w3_batches"][1], ident, "w3-b1-ce", pre_ce_phase=False)
            b2 = _sample_obs(chain, 3, c["w3_batches"][2], ident, "w3-b2-ce", pre_ce_phase=False)
            batches = [b0, b1, b2]
        else:
            n_w3 = sum(c["w3_batches"])
            w3_all = _sample_obs(chain, 3, n_w3, ident, "w3")
            batches = []
            cur = 0
            for bs in c["w3_batches"]:
                batches.append(w3_all[cur:cur + bs])
                cur += bs

        cursor = 0
        for bi, batch in enumerate(batches):
            cursor += len(batch)
            total_obs += len(batch)
            is_final = (bi == len(batches) - 1)
            journal.append("w3_batch", {"batch": bi, "obs": batch})
            journal.append("w3_lock", {
                "batch": bi,
                "n_obs": cursor,
                **core.ask("observe_and_lock_w3", batch_obs=batch, sealed_xs=list(w3.sealed), batch_idx=bi, is_final=is_final),
            })

        if family == "exp_c_noniso_revision":
            w1_recall = _sample_obs(chain, 1, c["w1_recall_probes"], ident, "w1-recall")
            w4_obs = _sample_obs(chain, 4, c["w4_probes"], ident, "w4")
            total_obs += len(w1_recall) + len(w4_obs)
            journal.append("exp_c_revision", core.ask(
                "run_exp_c_revision_and_w4",
                w1_sealed_xs=list(chain.worlds[0].sealed),
                w1_recall_obs=w1_recall,
                w3_sealed_xs=list(w3.sealed),
                w4_obs=w4_obs,
                w4_sealed_xs=list(chain.worlds[3].sealed),
            ))

        fin = core.ask("finalize_summary")
        journal.append("finish", {"obs_per_policy": total_obs, **fin})
        resource = core.finish()

    row = {
        **resource,
        "kind": "static",
        "obs_per_policy": total_obs,
        "tip": journal.previous,
        "sha256": sha256(path.read_bytes()).hexdigest(),
    }
    write_new(output / f"{ident}.resource.json", row)
    return row


def collect_temporal_chain(output, stage, ident, family, c):
    chain = TemporalRegressionChain22.generate(ident)
    path = output / (ident + ".jsonl")
    stderr = output / (ident + ".stderr")
    journal = Journal(path)

    total_steps = 0
    with staged_worker(stage, stderr, c["limits"]) as core:
        cfg_keys = (
            "policies",
            "synth_budget_base",
            "synth_budget_strong",
            "op_verification",
            "op_min_non_equiv_hamming",
            "program_min_sealed_diff",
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
            journal.append("temporal_world", core.ask("run_temporal_world", world_idx=wi, train_trace=train_pairs, eval_obs_list=eval_obs))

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
            agent_id="antigravity-track-b-inquiry-022",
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
        with tempfile.TemporaryDirectory(prefix="di22-worker-") as temp:
            stage = Path(temp)
            for name, path in (
                ("core.py", HERE / "policy.py"),
                ("dsl.py", HERE / "dsl.py"),
                ("synth.py", HERE / "synth.py"),
                ("revision.py", HERE / "revision.py"),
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
                    if time.process_time() - start + sum(r["worker_cpu_seconds"] for r in roster.values()) > c["limits"]["total_cpu_seconds"]:
                        raise RuntimeError("study CPU cap")
            for family, chains in c["temporal_families"].items():
                for ident in chains:
                    roster[ident] = collect_temporal_chain(output, stage, ident, family, c)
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
