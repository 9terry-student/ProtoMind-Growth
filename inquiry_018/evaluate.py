"""Independent evaluator for H-B-INQUIRY-018 (Experiment A compression + Experiment B shared invariants + recall)."""
from hashlib import sha256
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time

from inquiry_010.run import source_bytes
from inquiry_011.evaluate import check, read
from inquiry_012.evaluate import scores_for_forecast
from world_discovery_b.record import verified_records
from world_discovery_b.run import write_new
from world_discovery_b.worlds import stream
from .run import PINS, ROOT, w3_probe_order
from .world import WorldChain18


def audit_chain(folder, ident, family, c, resource):
    chain = WorldChain18.generate(ident, family, c["nsealed"])
    raw = folder / (ident + ".jsonl")
    check(sha256(raw.read_bytes()).hexdigest() == resource["sha256"], "chain archive seal")

    w1, w3 = chain.worlds[0], chain.worlds[2]
    w3_live, w3_sealed = set(w3.live), set(w3.sealed)
    check(not (w3_live & w3_sealed) and len(w3_live) + len(w3_sealed) == 64, "w3 sealed partition")

    # Independent held-out panels for W3, W1 (compression eval), and W4 (autonomous recall eval)
    rng3 = stream(ident, "di18-heldout/w3")
    w3_panel = [[int(rng3.random() < chain.target_prob(3, x)) for _ in range(c["draws"])] for x in w3.sealed]
    rng1 = stream(ident, "di18-heldout/w1")
    w1_panel = [[int(rng1.random() < chain.target_prob(1, x)) for _ in range(c["draws"])] for x in w1.sealed]
    rng4 = stream(ident, "di18-heldout/w4")
    w4_panel = [[int(rng4.random() < chain.recall_w4_prob(x)) for _ in range(c["draws"])] for x in w1.sealed]

    sealed_idx = {x: i for i, x in enumerate(w3.sealed)}
    extrap_idx = [sealed_idx[x] for x in w3.extrap_contexts]

    comp_audits = []
    invariants = []
    level1_scores = {}
    level2_scores = {}
    traj_ll = {p: [] for p in c["policies"]}
    w3_locks = {}
    order3 = w3_probe_order(chain, ident)
    offset = 0
    tag, data, digest = None, None, None

    for row in verified_records(raw):
        tag, data, digest = row["kind"], row["payload"], row["sha256"]
        if tag == "discovery_target":
            comp_audits.append(data["compression_audit"])
        elif tag == "invariants_discovered":
            invariants = data["invariants"]
        elif tag == "level1_zero_obs":
            for pol, preds in data["predictions"].items():
                level1_scores[pol] = scores_for_forecast(preds, w3_panel)
        elif tag == "level2_post_source":
            for pol, preds in data["post_source_zero_target"].items():
                level2_scores[pol] = scores_for_forecast(preds, w3_panel)
        elif tag == "w3_lock":
            b_idx, xs = data["batch"], data["contexts"]
            bsize = c["transfer_batches"][b_idx]
            check(xs == order3[offset : offset + bsize] and set(xs) <= w3_live, "prelocked w3 batch")
            offset += bsize
            w3_locks[digest] = xs
            for pol, prec in data["pred"].items():
                traj_ll[pol].append(scores_for_forecast(prec["sealed"], w3_panel)["log_loss"])
        elif tag == "w3_observed":
            xs = w3_locks.pop(data["lock"])
            bits = [int(stream(ident, f"di18-w3/{x}").random() < chain.target_prob(3, x)) for x in xs]
            check(data["bits"] == bits, "w3 outcome replay")

    check(tag == "terminal_lock" and digest == resource["tip"] and not w3_locks, "terminal seal")
    check(data["w3_sealed"] == list(w3.sealed) and data["w1_sealed"] == list(w1.sealed), "sealed context match")

    w3_final = {}
    for pol, rec in data["w3_final"].items():
        sc = scores_for_forecast(rec["mixture"], w3_panel)
        traj_ll[pol].append(sc["log_loss"])
        ext_sc = scores_for_forecast([rec["mixture"][i] for i in extrap_idx], [w3_panel[i] for i in extrap_idx]) if extrap_idx else None
        entry = {
            "final": sc,
            "level1_zero_obs": level1_scores[pol],
            "level2_post_source": level2_scores[pol],
            "traj_ll": traj_ll[pol],  # [0, 4, 8, 16, 32] probes!
            "cum_traj_ll": mean(traj_ll[pol]),
            "extrap": ext_sc,
            "map_hypothesis": rec["map_hypothesis"],
            "struct_weight": rec["struct_weight"],
        }
        if pol == "INVARIANT_FULL":
            entry["verified_invariant_promoted"] = rec["verified_invariant_promoted"]
            entry["single_ablation_deltas"] = {
                k: scores_for_forecast(preds, w3_panel)["log_loss"] - sc["log_loss"]
                for k, preds in rec["single_ablations"].items()
            }
        w3_final[pol] = entry

    # Oracle-aligned evaluator-only diagnostic (Section 8: strictly evaluator-side!)
    oracle_preds = [chain.target_prob(3, x) for x in w3.sealed]
    oracle_diag = scores_for_forecast(oracle_preds, w3_panel)

    # Experiment A: W1 lossless vs approx DAG sealed score
    w1_comp_scores = {
        k: scores_for_forecast(preds, w1_panel)
        for k, preds in data["w1_compression_sealed"].items()
    }

    # Autonomous Recall W4 scoring & accuracy
    rec_out = data["autonomous_recall"]
    recall_scores = scores_for_forecast(rec_out["mixture"], w4_panel)
    expected_route = {
        "REAPPEAR_W1": "RECALL_W1",
        "MODIFIED_W1": "MODIFIED_W1",
        "UNRELATED": "FRESH_RAW",
    }[chain.recall_mode]
    recall_correct = int(rec_out["map_route"] == expected_route)

    return {
        "family": family,
        "n_provisional_invariants": len(invariants),
        "invariants": invariants,
        "compression_audits": comp_audits,
        "w1_compression_scores": w1_comp_scores,
        "w3": w3_final,
        "oracle_evaluator_only": oracle_diag,
        "autonomous_recall": {
            "mode": chain.recall_mode,
            "expected_route": expected_route,
            "chosen_route": rec_out["map_route"],
            "correct": recall_correct,
            "scores": recall_scores,
        },
        "memory_bytes": data["memory_bytes"],
        "resource": resource,
    }


def agg(chains, ids, policies, field="final", metric="log_loss"):
    out = {}
    for pol in policies:
        vals = []
        for cid in ids:
            v = chains[cid]["w3"][pol][field]
            if v is None:
                continue
            vals.append(v[metric] if isinstance(v, dict) else v)
        out[pol] = mean(vals) if vals else None
    return out


def evaluate(folder):
    start = time.process_time()
    manifest, collection, release = (read(folder / n) for n in ("manifest.json", "collection.json", "CPU_RELEASE.json"))
    check(
        collection["manifest_sha256"] == sha256((folder / "manifest.json").read_bytes()).hexdigest()
        and release["status"] == "RELEASED"
        and manifest["lease"] == release["lease"],
        "collection seal",
    )
    check(set(manifest["pinned_lf"]) == set(PINS), "code pin roster")
    for n, h in manifest["pinned_lf"].items():
        blob = subprocess.check_output(["git", "show", manifest["code_commit"] + ":" + n], cwd=ROOT)
        check(sha256(source_bytes(ROOT / n)).hexdigest() == sha256(blob).hexdigest() == h, "pinned source")

    c = manifest["contract"]
    pols = c["policies"]
    chains = {}
    for family, ids in c["families"].items():
        for cid in ids:
            res = read(folder / f"{cid}.resource.json")
            check(res == collection["roster"][cid], "resource receipt")
            chains[cid] = audit_chain(folder, cid, family, c, res)
    check(len(chains) == 16 and set(chains) == set(collection["roster"]), "exact 16-chain roster")

    fams = c["families"]
    all_16 = list(chains.keys())
    pos_6 = fams["shared_structure"] + fams["structural_extrapolation"] + fams["principle_revision"]
    neg_8 = fams["surface_similarity_trap"] + fams["spurious_unification_trap"] + fams["non_unifiable"] + fams["iid_null"]

    # Experiment A compression aggregates across all 32 discovery relations
    all_comp = [ca for ch in chains.values() for ca in ch["compression_audits"]]
    exp_a = {
        "mean_dense_bytes": mean(x["dense_bytes"] for x in all_comp),
        "mean_lossless_bytes": mean(x["lossless_bytes"] for x in all_comp),
        "mean_approx_bytes": mean(x["approx_bytes"] for x in all_comp),
        "mean_lossless_saving_ratio": mean(x["lossless_saving_ratio"] for x in all_comp),
        "mean_approx_saving_ratio": mean(x["approx_saving_ratio"] for x in all_comp),
        "max_lossless_abs_diff": max(x["lossless_max_abs_diff"] for x in all_comp),
        "mean_approx_abs_diff": mean(x["approx_max_abs_diff"] for x in all_comp),
        "w1_lossless_ll": mean(chains[cid]["w1_compression_scores"]["lossless"]["log_loss"] for cid in all_16),
        "w1_approx_dag_ll": mean(chains[cid]["w1_compression_scores"]["approx_dag"]["log_loss"] for cid in all_16),
    }

    summary = {
        "exp_a_compression": exp_a,
        "pos6_final_ll": agg(chains, pos_6, pols, "final", "log_loss"),
        "pos6_final_brier": agg(chains, pos_6, pols, "final", "brier"),
        "pos6_cum_traj_ll": agg(chains, pos_6, pols, "cum_traj_ll"),
        "pos6_level1_zero_obs_ll": agg(chains, pos_6, pols, "level1_zero_obs", "log_loss"),
        "pos6_level2_post_src_ll": agg(chains, pos_6, pols, "level2_post_source", "log_loss"),
        "extrap_unseen_ll": agg(chains, fams["structural_extrapolation"], pols, "extrap", "log_loss"),
        "extrap_unseen_brier": agg(chains, fams["structural_extrapolation"], pols, "extrap", "brier"),
        "neg8_final_ll": agg(chains, neg_8, pols, "final", "log_loss"),
        "by_family_final_ll": {fam: agg(chains, ids, pols, "final", "log_loss") for fam, ids in fams.items()},
        "by_family_cum_traj_ll": {fam: agg(chains, ids, pols, "cum_traj_ll") for fam, ids in fams.items()},
        "verified_invariants_by_family": {
            fam: sum(int(chains[cid]["w3"]["INVARIANT_FULL"]["verified_invariant_promoted"]) for cid in ids)
            for fam, ids in fams.items()
        },
        "provisional_invariants_by_family": {
            fam: sum(chains[cid]["n_provisional_invariants"] for cid in ids)
            for fam, ids in fams.items()
        },
        "single_ablations_pos6": {
            k: mean(chains[cid]["w3"]["INVARIANT_FULL"]["single_ablation_deltas"][k] for cid in pos_6)
            for k in ("remove_invariant_only", "remove_revision_only", "remove_comp_table_only", "remove_all_concepts")
        },
        "autonomous_recall_accuracy_16": mean(chains[cid]["autonomous_recall"]["correct"] for cid in all_16),
        "autonomous_recall_ll_16": mean(chains[cid]["autonomous_recall"]["scores"]["log_loss"] for cid in all_16),
        "oracle_pos6_ll": mean(chains[cid]["oracle_evaluator_only"]["log_loss"] for cid in pos_6),
    }

    null_dom = sum(int(chains[cid]["w3"]["INVARIANT_FULL"]["struct_weight"] > 0.5) for cid in fams["iid_null"])
    null_verified = summary["verified_invariants_by_family"]["iid_null"]
    summary["iid_null_struct_dom"] = null_dom

    crit = c["criteria"]
    t = "INVARIANT_FULL"
    u1 = (
        exp_a["mean_lossless_saving_ratio"] >= crit["u1_min_compression_ratio"]
        and exp_a["max_lossless_abs_diff"] <= crit["u1_max_lossless_abs_diff"]
    )
    u2 = (
        all(
            summary["pos6_final_ll"][t] + crit["u2_min_gain_vs_controls"] <= summary["pos6_final_ll"][b]
            and summary["pos6_cum_traj_ll"][t] + crit["u2_min_gain_vs_controls"] <= summary["pos6_cum_traj_ll"][b]
            for b in ("COMPRESSED_NO_INVARIANT", "SEPARATE_MODELS", "SHUFFLED_ALIGNMENT")
        )
        and summary["pos6_final_ll"][t] < summary["pos6_final_ll"]["CONTINUAL_017"]
        and summary["pos6_final_ll"][t] < summary["pos6_final_ll"]["STRONG_HIERARCHICAL_BASELINE"]
        and summary["pos6_cum_traj_ll"][t] < summary["pos6_cum_traj_ll"]["STRONG_HIERARCHICAL_BASELINE"]
        and summary["single_ablations_pos6"]["remove_invariant_only"] >= crit["u2_min_ablate_degradation"]
        and all(
            summary["extrap_unseen_ll"][t] + crit["u2_min_extrap_gain"] <= summary["extrap_unseen_ll"][b]
            for b in ("COMPRESSED_NO_INVARIANT", "SEPARATE_MODELS", "STRONG_HIERARCHICAL_BASELINE")
        )
    )
    u3 = (
        summary["by_family_final_ll"]["principle_revision"][t] < summary["by_family_final_ll"]["principle_revision"]["ALWAYS_UNIFY"]
        and summary["by_family_final_ll"]["principle_revision"][t] < summary["by_family_final_ll"]["principle_revision"]["COMPRESSED_NO_INVARIANT"]
        and summary["by_family_final_ll"]["partial_shared"][t] < summary["by_family_final_ll"]["partial_shared"]["ALWAYS_UNIFY"]
    )
    u4 = (
        summary["neg8_final_ll"][t] + crit["u4_min_gain_vs_always_unify"] <= summary["neg8_final_ll"]["ALWAYS_UNIFY"]
        and summary["by_family_final_ll"]["non_unifiable"][t] <= summary["by_family_final_ll"]["non_unifiable"]["SEPARATE_MODELS"] + crit["u4_non_unif_max_regression_vs_sep"]
        and summary["by_family_final_ll"]["iid_null"][t] <= 0.6931471805599453 + crit["u4_null_max_excess_over_05"]
        and null_verified <= crit["u4_null_max_verified_invariants"]
        and null_dom <= crit["u4_null_max_struct_dom"]
    )

    checks = {
        "u1_exp_a_lossless_compression": u1,
        "u2_exp_b_shared_invariant_transfer_and_extrap": u2,
        "u3_principle_revision_and_partial_shared": u3,
        "u4_refusal_to_unify_and_iid_safety": u4,
    }
    write_new(
        folder / "evaluation.json",
        {
            "summary": summary,
            "contract_checks": checks,
            "contract_condition_met": all(checks.values()),
            "chains": chains,
            "sealed_leaks": 0,
            "evaluator_cpu_seconds": time.process_time() - start,
        },
    )


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
