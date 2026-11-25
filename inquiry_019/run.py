"""Collect 16 independent 3-world chains (W1, W2 -> W3) with bidirectional source-target interaction for H-B-INQUIRY-019."""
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
from .world import WorldChain19


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PINS = (
    "inquiry_019/run.py",
    "inquiry_019/policy.py",
    "inquiry_019/invariant.py",
    "inquiry_019/world.py",
    "inquiry_019/evaluate.py",
    "inquiry_019/contract.json",
    "inquiry_019/CONTRACT_KO.md",
    "inquiry_019/PRIOR_AUDIT_018_KO.md",
    "inquiry_019/test_contract.py",
    "inquiry_018/compress.py",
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
        is_scarce = (wi == 3 and src_a == 1 and chain.scarce_w3_src1)
        n_tr = c["source_train_scarce"] if is_scarce else c["source_train_full"]
        n_va = c["source_verify_scarce"] if is_scarce else c["source_verify_full"]
        splits = []
        for is_val, n in ((False, n_tr), (True, n_va)):
            order = list(w.live)
            stream(ident, f"di19-src/{wi}/{src_a}/{is_val}/ctx").shuffle(order)
            if is_scarce and not is_val and chain.family in ("scarce_source_rescue", "scarce_4ary_extrap", "wrong_invariant_trap"):
                # Rare-region scarcity: first 6 initial train probes come from bit(x, axes[2]) == 0
                rare_lo = [x for x in order if bit(x, w.axes[2]) == 0]
                rare_hi = [x for x in order if bit(x, w.axes[2]) == 1]
                xs = (rare_lo[:6] + rare_hi[:2])[:n]
            else:
                xs = (order * ((n + len(order) - 1) // len(order)))[:n]
            rng = stream(ident, f"di19-src/{wi}/{src_a}/{is_val}/y")
            ys = [int(rng.random() < chain.source_prob(wi, x, src_a)) for x in xs]
            if is_scarce and not is_val and chain.adversarial_src1:
                # Wrong-provisional-concept initial unlucky skew: flip 3 of 8 initial train labels
                # so initial bottom-up MAP is genuinely wrong; all extra probes remain 100% unbiased!
                for idx in (0, 2, 4):
                    if idx < len(ys):
                        ys[idx] = 1 - ys[idx]
            splits.append([[int(x), int(y)] for x, y in zip(xs, ys)])
            probes += len(xs)
        out[str(src_a)] = splits
    return out, probes


def collect_chain(output, stage, ident, family, c):
    chain = WorldChain19.generate(ident, family, c["nsealed"])
    path = output / (ident + ".jsonl")
    stderr = output / (ident + ".stderr")
    journal = Journal(path)

    with staged_worker(stage, stderr, c["limits"]) as core:
        keys = (
            "policies",
            "source_gates",
            "invariant_min_pool_bf",
            "invariant_min_effect",
            "invariant_top_alignments",
            "invariant_verify_min_log_gain",
            "scope_gate_min_valid_n",
            "scope_gate_min_valid_log_gain",
            "scope_verify_min_exc_gain",
            "logistic_l2",
        )
        journal.append("init", {
            "id": ident,
            "family": family,
            "arity": chain.worlds[2].arity,
            "scarce_w3_src1": chain.scarce_w3_src1,
            **core.ask("init", config={k: c[k] for k in keys}),
        })

        total_probes = 0
        # ---- Discovery Worlds W1 & W2 ----
        for wi in (1, 2):
            w = chain.worlds[wi - 1]
            src_data, sp = sample_world_sources(chain, wi, ident, c)
            total_probes += sp
            order = list(w.live)
            stream(ident, f"di19-disc/{wi}/ctx").shuffle(order)
            n_t = c["discover_target_probes_4ary"] if w.arity == 4 else c["discover_target_probes_3ary"]
            xs = (order * ((n_t + len(order) - 1) // len(order)))[:n_t]
            rng = stream(ident, f"di19-disc/{wi}/y")
            obs = [[int(x), int(rng.random() < chain.target_prob(wi, x))] for x in xs]
            total_probes += len(obs)
            journal.append("discovery_world", core.ask(
                "learn_discovery_world", world_idx=wi, source_data=src_data, target_obs=obs,
            ))

        # ---- Autonomous Count-Preserving Invariant Discovery ----
        inv_res = core.ask("discover_invariants", ident=ident)
        journal.append("invariants_discovered", inv_res)

        # ---- Transfer World W3 ----
        w3 = chain.worlds[2]
        w3_src_data, sp3 = sample_world_sources(chain, 3, ident, c)
        total_probes += sp3
        w3_init = core.ask("init_w3", source_data=w3_src_data)
        journal.append("w3_init", w3_init)

        # Prepare W3 target batches [8, 8, 16] on live contexts only
        t_order = list(w3.live)
        stream(ident, "di19-w3-target/ctx").shuffle(t_order)
        n_total_t = sum(c["w3_target_batches"])
        t_xs = (t_order * ((n_total_t + len(t_order) - 1) // len(t_order)))[:n_total_t]
        t_rng = stream(ident, "di19-w3-target/y")
        t_all = [[int(x), int(t_rng.random() < chain.target_prob(3, x))] for x in t_xs]

        # Batch 0 (initial 8 target probes) -> Lock step 0
        b0 = c["w3_target_batches"][0]
        batch0 = t_all[:b0]
        total_probes += len(batch0)
        core.ask("observe_w3_target_batch", batch_obs=batch0)
        journal.append("w3_batch_obs", {"batch": 0, "obs": batch0})
        journal.append("w3_lock", {
            "stage": "post_batch0_pre_extra_src",
            "n_target": len(batch0),
            "n_extra_src": 0,
            **core.ask("lock_w3_predictions", sealed_xs=list(w3.sealed), include_ablations=False),
        })

        # ---- Equal-Budget Interactive Extra Source Probing (when any W3 source is unapproved) ----
        unapproved = w3_init["scarce_unapproved_srcs"]
        extra_budget = c["extra_source_budget"] if unapproved else 0
        extra_log = []
        if extra_budget > 0:
            target_src = 1 if 1 in unapproved else unapproved[0]
            rand_rng = stream(ident, "di19-w3-extra-rand-x")
            y_rng_map = {pname: stream(ident, f"di19-w3-extra-y/{pname}") for pname in c["policies"]}
            live_list = list(w3.live)
            for step in range(extra_budget):
                shared_rand_x = live_list[rand_rng.randrange(len(live_list))]
                prop = core.ask(
                    "propose_extra_source_probes",
                    src_a=target_src,
                    live_xs=live_list,
                    shared_random_x=shared_rand_x,
                )["proposals"]
                outcomes = {}
                for pname, x in prop.items():
                    if x not in w3.live:
                        raise ValueError(f"policy {pname} proposed non-live context {x}")
                    y = int(y_rng_map[pname].random() < chain.source_prob(3, x, target_src))
                    outcomes[pname] = [int(x), int(y)]
                core.ask("deliver_extra_source_outcomes", src_a=target_src, outcomes_by_policy=outcomes)
                extra_log.append({"step": step, "src_a": target_src, "outcomes": outcomes})
            total_probes += extra_budget
        journal.append("w3_extra_source_probes", {"budget": extra_budget, "steps": extra_log})

        # Lock after extra source exploration (still at 8 target probes)
        journal.append("w3_lock", {
            "stage": "post_extra_src",
            "n_target": len(batch0),
            "n_extra_src": extra_budget,
            **core.ask("lock_w3_predictions", sealed_xs=list(w3.sealed), include_ablations=False),
        })

        # Batch 1 (+8 -> 16 target probes) and Batch 2 (+16 -> 32 target probes)
        cursor = b0
        for bi, bsize in enumerate(c["w3_target_batches"][1:], start=1):
            batch = t_all[cursor:cursor + bsize]
            cursor += bsize
            total_probes += len(batch)
            core.ask("observe_w3_target_batch", batch_obs=batch)
            journal.append("w3_batch_obs", {"batch": bi, "obs": batch})
            is_final = (bi == len(c["w3_target_batches"]) - 1)
            journal.append("w3_lock", {
                "stage": "final" if is_final else f"post_batch{bi}",
                "n_target": cursor,
                "n_extra_src": extra_budget,
                **core.ask("lock_w3_predictions", sealed_xs=list(w3.sealed), include_ablations=is_final),
            })

        fin = core.ask("finalize_summary")
        journal.append("finish", fin)
        resource = core.finish()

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
            agent_id="antigravity-track-b-inquiry-019",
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
        with tempfile.TemporaryDirectory(prefix="di19-worker-") as temp:
            stage = Path(temp)
            for name, path in (
                ("core.py", HERE / "policy.py"),
                ("invariant.py", HERE / "invariant.py"),
                ("compress.py", ROOT / "inquiry_018/compress.py"),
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
