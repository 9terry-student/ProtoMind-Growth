"""Collect 33 independent 3-world chains across Exp A (identical replay), Exp B (CRN active), and Exp C (3-round iterative) for H-B-INQUIRY-020."""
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
from .world import WorldChain20


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PINS = (
    "inquiry_020/run.py",
    "inquiry_020/policy.py",
    "inquiry_020/inference.py",
    "inquiry_020/world.py",
    "inquiry_020/evaluate.py",
    "inquiry_020/contract.json",
    "inquiry_020/CONTRACT_KO.md",
    "inquiry_020/PRIOR_AUDIT_019_KO.md",
    "inquiry_020/test_contract.py",
    "inquiry_019/invariant.py",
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
            stream(ident, f"di20-src/{wi}/{src_a}/{is_val}/ctx").shuffle(order)
            if is_scarce and not is_val and chain.family in (
                "scarce_shared", "wrong_upper_invariant", "mutually_reinforcing_trap",
            ):
                rare_lo = [x for x in order if bit(x, w.axes[2]) == 0]
                rare_hi = [x for x in order if bit(x, w.axes[2]) == 1]
                xs = (rare_lo[:6] + rare_hi[:2])[:n]
            else:
                xs = (order * ((n + len(order) - 1) // len(order)))[:n]
            rng = stream(ident, f"di20-src/{wi}/{src_a}/{is_val}/y")
            ys = [int(rng.random() < chain.source_prob(wi, x, src_a)) for x in xs]
            if is_scarce and not is_val and chain.adversarial_src1:
                for idx in (0, 2, 4):
                    if idx < len(ys):
                        ys[idx] = 1 - ys[idx]
            splits.append([[int(x), int(y)] for x, y in zip(xs, ys)])
            probes += len(xs)
        out[str(src_a)] = splits
    return out, probes


def draw_fresh_verify_batch(chain, src_a, n_ver, ident, tag):
    """Draw a brand-new untouched verification batch from live contexts only."""
    w3 = chain.worlds[2]
    order = list(w3.live)
    stream(ident, f"di20-fresh-ver/{tag}/ctx").shuffle(order)
    xs = (order * ((n_ver + len(order) - 1) // len(order)))[:n_ver]
    rng = stream(ident, f"di20-fresh-ver/{tag}/y")
    return [[int(x), int(rng.random() < chain.source_prob(3, x, src_a))] for x in xs]


def collect_chain(output, stage, ident, family, c):
    chain = WorldChain20.generate(ident, family, c["nsealed"])
    path = output / (ident + ".jsonl")
    stderr = output / (ident + ".stderr")
    journal = Journal(path)

    # Separate accounting of per-policy budget vs physical collector interactions
    cost = {
        "discovery_probes": 0,
        "exp_a_source_probes_per_policy": 0,
        "exp_a_target_probes_per_policy": 0,
        "exp_b_source_probes_per_policy": 0,
        "exp_b_target_probes_per_policy": 0,
        "exp_b_physical_source_interactions": 0,
        "exp_c_probes_per_policy": 0,
        "exp_c_physical_interactions": 0,
    }

    with staged_worker(stage, stderr, c["limits"]) as core:
        cfg_keys = (
            "exp_a_policies",
            "exp_b_policies",
            "exp_c_policies",
            "source_gates",
            "discovery_min_marg_log_bf",
            "discovery_min_effect",
            "shrinkage_grid",
            "invariant_verify_min_log_gain",
            "scope_gate_min_valid_n",
            "scope_gate_min_valid_log_gain",
            "scope_verify_min_exc_gain",
            "max_bindings_cap",
            "logistic_l2",
        )
        journal.append("init", {
            "id": ident,
            "family": family,
            "w1_arity": chain.worlds[0].arity,
            "w2_arity": chain.worlds[1].arity,
            "w3_arity": chain.worlds[2].arity,
            "scarce_w3_src1": chain.scarce_w3_src1,
            **core.ask("init", config={k: c[k] for k in cfg_keys}),
        })

        # ---- Discovery Worlds W1 & W2 ----
        for wi in (1, 2):
            w = chain.worlds[wi - 1]
            src_data, sp = sample_world_sources(chain, wi, ident, c)
            cost["discovery_probes"] += sp
            order = list(w.live)
            stream(ident, f"di20-disc/{wi}/ctx").shuffle(order)
            n_t = c["discover_target_probes_4ary"] if w.arity == 4 else c["discover_target_probes_3ary"]
            xs = (order * ((n_t + len(order) - 1) // len(order)))[:n_t]
            rng = stream(ident, f"di20-disc/{wi}/y")
            obs = [[int(x), int(rng.random() < chain.target_prob(wi, x))] for x in xs]
            cost["discovery_probes"] += len(obs)
            journal.append("discovery_world", core.ask(
                "learn_discovery_world", world_idx=wi, source_data=src_data, target_obs=obs,
            ))

        inv_res = core.ask("discover_invariants")
        journal.append("invariants_discovered", inv_res)

        # ---- Shared W3 Initial Sources & Target Batches ----
        w3 = chain.worlds[2]
        w3_src_data, sp3 = sample_world_sources(chain, 3, ident, c)
        t_order = list(w3.live)
        stream(ident, "di20-w3-target/ctx").shuffle(t_order)
        if family == "mutually_reinforcing_trap":
            # First 8 target probes come from b5==0 (agreeing with false concept + false invariant!), then b5==1!
            b5 = w3.axes[5]
            agree = [x for x in t_order if bit(x, b5) == 0]
            refute = [x for x in t_order if bit(x, b5) == 1]
            t_order = agree[:8] + refute[:16] + agree[8:] + refute[16:]
        n_total_t = sum(c["w3_target_batches"])
        t_xs = (t_order * ((n_total_t + len(t_order) - 1) // len(t_order)))[:n_total_t]
        t_rng = stream(ident, "di20-w3-target/y")
        t_all = [[int(x), int(t_rng.random() < chain.target_prob(3, x))] for x in t_xs]

        # ---- EXPERIMENT A: Exact Identical Experience Replay (ALL 33 chains) ----
        # For Exp A, all 8 inference policies see the exact same W3 sources + W3 target batches [8, 8, 16]
        cost["exp_a_source_probes_per_policy"] = sp3
        cost["exp_a_target_probes_per_policy"] = len(t_all)
        journal.append("exp_a_init", core.ask("exp_a_init", source_data=w3_src_data))
        cursor = 0
        for bi, bsize in enumerate(c["w3_target_batches"]):
            batch = t_all[cursor:cursor + bsize]
            cursor += bsize
            is_final = (bi == len(c["w3_target_batches"]) - 1)
            journal.append("exp_a_batch", {"batch": bi, "obs": batch})
            journal.append("exp_a_lock", {
                "batch": bi,
                "n_target": cursor,
                **core.ask("exp_a_observe_and_lock", batch_obs=batch, sealed_xs=list(w3.sealed), include_ablations=is_final),
            })

        # ---- Build CRN tables for Exp B & Exp C ----
        src_crn, tgt_crn = chain.build_crn_tables(max_reps=48)
        live_list = list(w3.live)
        live_set = set(live_list)

        # ---- EXPERIMENT B: Cell-Epistemic Active Exploration (CRN + Untouched Fresh Verify) ----
        b0 = c["w3_target_batches"][0]
        exp_b_init = core.ask("exp_b_init", source_data=w3_src_data, init_target_obs=t_all[:b0])
        unapproved = exp_b_init["unapproved"]
        run_exp_b = bool(unapproved)
        if run_exp_b:
            target_src = 1 if 1 in unapproved else unapproved[0]
            rand_rng = stream(ident, "di20-expb-rand-x")
            rep_counts = {pname: {} for pname in c["exp_b_policies"]}
            n_extra_tr = c["exp_b_extra_train_budget"]
            for step in range(n_extra_tr):
                shared_rand_x = live_list[rand_rng.randrange(len(live_list))]
                props = core.ask(
                    "exp_b_propose_step", src_a=target_src, live_xs=live_list, shared_rand_x=shared_rand_x,
                )["proposals"]
                outcomes = {}
                for pname, x in props.items():
                    if x not in live_set:
                        raise ValueError(f"exp_b non-live probe {x}")
                    rep = rep_counts[pname].get(x, 0)
                    rep_counts[pname][x] = rep + 1
                    y = src_crn[target_src][x][rep]
                    outcomes[pname] = [int(x), int(y)]
                    cost["exp_b_physical_source_interactions"] += 1
                core.ask("exp_b_deliver_train", src_a=target_src, outcomes=outcomes)
            fresh_ver = draw_fresh_verify_batch(chain, target_src, c["exp_b_fresh_verify_budget"], ident, "expb")
            cost["exp_b_source_probes_per_policy"] = sp3 + n_extra_tr + len(fresh_ver)
            cost["exp_b_target_probes_per_policy"] = len(t_all)
            exp_b_fin = core.ask(
                "exp_b_verify_and_finalize",
                src_a=target_src,
                fresh_verify_obs=fresh_ver,
                remaining_target_obs=t_all[b0:],
                sealed_xs=list(w3.sealed),
            )
            journal.append("exp_b_result", {"ran": True, "target_src": target_src, "n_fresh_verify": len(fresh_ver), **exp_b_fin})
        else:
            journal.append("exp_b_result", {"ran": False})

        # ---- EXPERIMENT C: 3-Round Iterative Autonomous Modality Bidirectional Loop (CRN) ----
        # Run Exp C on ALL scarce/ambiguous/trap/null chains + partial_multi_exception
        run_exp_c = chain.scarce_w3_src1 or family in ("partial_multi_exception", "same_struct_diff_params")
        if run_exp_c:
            core.ask("exp_c_init", source_data=w3_src_data, init_target_obs=t_all[:b0])
            rand_rng_c = stream(ident, "di20-expc-rand-x")
            src_rep_c = {pname: {} for pname in c["exp_c_policies"]}
            tgt_rep_c = {pname: {} for pname in c["exp_c_policies"]}
            n_rounds = c["exp_c_rounds"]
            n_per_r = c["exp_c_round_probes"]
            for r_idx in range(n_rounds):
                choices = core.ask("exp_c_choose_round_modality", round_idx=r_idx, live_xs=live_list)["choices"]
                for step in range(n_per_r):
                    shared_rand_x = live_list[rand_rng_c.randrange(len(live_list))]
                    for pname, mode in choices.items():
                        x = core.ask(
                            "exp_c_propose_probe", pname=pname, mode=mode, live_xs=live_list, shared_rand_x=shared_rand_x,
                        )["x"]
                        if x not in live_set:
                            raise ValueError(f"exp_c non-live probe {x}")
                        if mode == "PROBE_SOURCE":
                            rep = src_rep_c[pname].get(x, 0)
                            src_rep_c[pname][x] = rep + 1
                            y = src_crn[1][x][rep]
                        else:
                            rep = tgt_rep_c[pname].get(x, 0)
                            tgt_rep_c[pname][x] = rep + 1
                            y = tgt_crn[x][rep]
                        core.ask("exp_c_deliver_probe", pname=pname, mode=mode, x=x, y=y)
                        cost["exp_c_physical_interactions"] += 1
                # After any round where a policy probed source, provide a fresh untouched verify batch ONCE!
                for pname, mode in choices.items():
                    if mode == "PROBE_SOURCE":
                        fv = draw_fresh_verify_batch(chain, 1, c["exp_c_fresh_verify_budget"], ident, f"expc-r{r_idx}-{pname}")
                        core.ask("exp_c_verify_src1", pname=pname, fresh_verify_obs=fv)
            cost["exp_c_probes_per_policy"] = sp3 + b0 + n_rounds * n_per_r
            exp_c_fin = core.ask("exp_c_finalize", sealed_xs=list(w3.sealed))
            journal.append("exp_c_result", {"ran": True, **exp_c_fin})
        else:
            journal.append("exp_c_result", {"ran": False})

        fin = core.ask("finalize_summary")
        journal.append("finish", {"cost_accounting": cost, **fin})
        resource = core.finish()

    row = {
        **resource,
        "cost_accounting": cost,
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
            agent_id="antigravity-track-b-inquiry-020",
            ttl=900,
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
        with tempfile.TemporaryDirectory(prefix="di20-worker-") as temp:
            stage = Path(temp)
            for name, path in (
                ("core.py", HERE / "policy.py"),
                ("inference.py", HERE / "inference.py"),
                ("invariant019.py", ROOT / "inquiry_019/invariant.py"),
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
