"""Independent evaluator for H-B-INQUIRY-015."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time

from inquiry_010.run import source_bytes
from inquiry_010.world import bit
from inquiry_011.evaluate import check, read
from inquiry_012.evaluate import scores_for_forecast
from world_discovery_b.record import verified_records
from world_discovery_b.run import write_new
from world_discovery_b.worlds import stream
from .run import PINS, ROOT
from .world import World15


def concept_accuracy(acquired_vec, true_vec):
    """Accuracy up to Boolean polarity equivalence (sign flip is functionally equivalent)."""
    same = sum(int(a == b) for a, b in zip(acquired_vec, true_vec)) / len(true_vec)
    return max(same, 1.0 - same)


def audit_world(folder, ident, family, c, resource):
    world = World15.generate(ident, family, c["nsealed"])
    raw = folder / (ident + ".jsonl")
    check(sha256(raw.read_bytes()).hexdigest() == resource["sha256"], "world archive seal")
    live_set = set(world.live)
    sealed_set = set(world.sealed)
    check(not (live_set & sealed_set) and len(live_set) + len(sealed_set) == 64, "live/sealed partition")
    if family in ("additive_comp", "mixed_comp"):
        check(len(world.true_extrap_contexts) >= 4 and set(world.true_extrap_contexts) <= sealed_set, "true extrap seal")

    rngs, totals, fit_locks = {}, Counter(), {}
    replay_locks, online_locks = {}, {}
    replay_seen = {2: set(), 3: set()}
    online_seen = {(p, a): set() for p in c["online_policies"] for a in (2, 3)}
    replay_count = 0
    online_counts = Counter()
    acquired_concepts = {}
    fit_events = []
    preq_brier = {p: [] for p in c["replay_policies"]}
    tag, data, digest = None, None, None

    for row in verified_records(raw):
        tag, data, digest = row["kind"], row["payload"], row["sha256"]
        if tag == "prediction_lock":
            phase, action = data["phase"], data["action"]
            verify = data["kind"] == "validation"
            key = phase, action, verify
            if key not in rngs:
                rngs[key] = stream(ident, f"di15-fit/{phase}/{action}/{verify}/outcomes")
            xs = data["contexts"]
            check(set(xs) <= live_set, "private training contexts")
            fit_locks[digest] = (key, xs)
        elif tag == "observed":
            key, xs = fit_locks.pop(data["lock"])
            phase, action, _ = key
            bits = [int(rngs[key].random() < world.probability(x, action, phase)) for x in xs]
            check(data["bits"] == bits, "raw training outcomes")
            totals[key] += len(xs)
        elif tag == "adapt_start":
            acquired_concepts = data["acquired_concepts"]
            fit_events = data["fit_events"]
        elif tag == "replay_lock":
            action, b, xs = data["action"], data["batch"], data["contexts"]
            lottery = list(world.live)
            stream(ident, f"di15-lottery/{action}").shuffle(lottery)
            bs = c["adapt_batch_size"]
            check(xs == lottery[b * bs : (b + 1) * bs], "prelocked replay batch")
            check(set(xs) <= live_set and not (replay_seen[action] & set(xs)), "disjoint live replay contexts")
            replay_seen[action].update(xs)
            replay_locks[digest] = (action, xs, data["pred"])
        elif tag == "replay_observed":
            action, xs, pred = replay_locks.pop(data["lock"])
            bits = [int(stream(ident, f"di15-adapt/{action}/{x}").random() < world.probability(x, action, 1)) for x in xs]
            check(data["bits"] == bits, "replay outcome verification")
            replay_count += len(bits)
            for p in c["replay_policies"]:
                for pm, y in zip(pred[p]["mixture"], bits):
                    preq_brier[p].append((pm - y) ** 2)
        elif tag == "online_lock":
            pol, action, xs = data["policy"], data["action"], data["contexts"]
            check(len(xs) == c["adapt_batch_size"] and len(set(xs)) == len(xs), "online batch size")
            check(set(xs) <= live_set and not (online_seen[(pol, action)] & set(xs)), "disjoint live online contexts")
            online_seen[(pol, action)].update(xs)
            online_locks[digest] = (pol, action, xs)
        elif tag == "online_observed":
            pol, action, xs = online_locks.pop(data["lock"])
            bits = [int(stream(ident, f"di15-adapt/{action}/{x}").random() < world.probability(x, action, 1)) for x in xs]
            check(data["bits"] == bits, "online outcome verification")
            online_counts[pol] += len(bits)

    check(tag == "terminal_lock" and digest == resource["tip"] and data["contexts"] == list(world.sealed), "terminal seal")
    expected_fit = {
        (phase, a, valid): c[("source" if a < 2 else "target") + ("_verify" if valid else "_train")]
        for phase in (0, 1)
        for a in range(4 if phase == 0 else 2)
        for valid in (False, True)
    }
    check(not fit_locks and not replay_locks and not online_locks and totals == expected_fit, "complete training and adaptation")
    expected_adapt = 2 * c["adapt_batches"] * c["adapt_batch_size"]
    check(
        replay_count == resource["replay_probes"] == expected_adapt
        and dict(online_counts) == resource["online_probes"] == dict.fromkeys(c["online_policies"], expected_adapt)
        and sum(totals.values()) == resource["fit_probes"]
        and sum(totals.values()) + replay_count + sum(online_counts.values()) == resource["probes"] == resource["settings"],
        "resource coverage",
    )

    # Audit Core's acquired source concepts (accuracy, semantic equivalence, false concept registration)
    true_f1 = [world.factors(x, 1)[0] for x in range(64)]
    true_g1 = [world.factors(x, 1)[1] for x in range(64)]
    concept_audit = {
        "n_acquired": len(acquired_concepts),
        "has_c0": "0" in acquired_concepts,
        "has_c1": "1" in acquired_concepts,
        "c0_acc": concept_accuracy(acquired_concepts["0"]["values"], true_f1) if "0" in acquired_concepts else None,
        "c1_acc": (None if family == "missing_source" else concept_accuracy(acquired_concepts["1"]["values"], true_g1)) if "1" in acquired_concepts else None,
        "false_source_registrations": sum(
            1 for ev in fit_events if family == "missing_source" and ev.get("source") == 1 and ev.get("approved")
        ),
    }

    all_policies = list(c["replay_policies"]) + list(c["online_policies"])
    readout = data["readout"]
    check(set(readout) == set(all_policies), "policy readout coverage")

    sealed_index = {x: i for i, x in enumerate(world.sealed)}
    true_extrap_idx = [sealed_index[x] for x in world.true_extrap_contexts]

    # Core-acquired-concept unseen combinations: sealed contexts whose (c0_hat, c1_hat, b2) triple
    # was NEVER observed in the 32 live replay probes (computed strictly from Core's acquired DAGs!)
    core_extrap_by_action = {}
    for a in (2, 3):
        if "0" in acquired_concepts and "1" in acquired_concepts:
            c0v = acquired_concepts["0"]["values"]
            c1v = acquired_concepts["1"]["values"]
            obs_triples = {(c0v[x], c1v[x], bit(x, world.axes[4])) for x in replay_seen[a]}
            ce_xs = [x for x in world.sealed if (c0v[x], c1v[x], bit(x, world.axes[4])) not in obs_triples]
            core_extrap_by_action[a] = [sealed_index[x] for x in ce_xs]
        else:
            core_extrap_by_action[a] = []

    targets = {}
    for a in (2, 3):
        rng = stream(ident, f"di15-heldout/{a}")
        panel = [[int(rng.random() < world.probability(x, a, 1)) for _ in range(c["draws"])] for x in world.sealed]
        t_panel = [panel[i] for i in true_extrap_idx] if true_extrap_idx else []
        c_idx = core_extrap_by_action[a]
        c_panel = [panel[i] for i in c_idx] if c_idx else []

        pol_scores = {}
        for pol in all_policies:
            rec = readout[pol][str(a)]
            mix_scores = scores_for_forecast(rec["mixture"], panel)
            map_scores = scores_for_forecast(rec["map_preds"], panel)
            t_extrap = scores_for_forecast([rec["mixture"][i] for i in true_extrap_idx], t_panel) if true_extrap_idx else None
            c_extrap = scores_for_forecast([rec["mixture"][i] for i in c_idx], c_panel) if c_idx else None
            w_null = rec["weights"].get("NULL", 1.0 if pol == "UNIFORM_0.5" else 0.0)
            pol_scores[pol] = {
                "mixture": mix_scores,
                "map": map_scores,
                "true_extrap": t_extrap,
                "core_extrap": c_extrap,
                "map_hypothesis": rec["map_hypothesis"],
                "weights": rec["weights"],
                "struct_weight": 1.0 - w_null,
                "meta": rec["meta"],
                "failure_records_count": len(rec.get("failure_records", [])),
            }
        targets[str(a)] = pol_scores

    online_path_diffs = {
        pol: {str(a): int(online_seen[(pol, a)] != replay_seen[a]) for a in (2, 3)}
        for pol in c["online_policies"]
    }
    return {
        "family": family,
        "concept_audit": concept_audit,
        "true_extrap_count": len(true_extrap_idx),
        "core_extrap_counts": {str(a): len(core_extrap_by_action[a]) for a in (2, 3)},
        "targets": targets,
        "online_path_diffs": online_path_diffs,
        "preq_brier": {p: mean(v) for p, v in preq_brier.items()},
        "resource": resource,
    }


def summarize_policies(worlds, ids, policies, metric_key="mixture", target_filter=None):
    out = {}
    for pol in policies:
        briers, lls = [], []
        map_counts = Counter()
        struct_dom = 0
        for wid in ids:
            tb, tl = [], []
            for a_str, tmap in worlds[wid]["targets"].items():
                if target_filter is not None and a_str not in target_filter:
                    continue
                rec = tmap[pol]
                sc = rec[metric_key]
                if sc is None:
                    continue
                tb.append(sc["brier"])
                tl.append(sc["log_loss"])
                map_counts[rec["map_hypothesis"]] += 1
                if rec["struct_weight"] > 0.5:
                    struct_dom += 1
            if tb:
                briers.append(mean(tb))
                lls.append(mean(tl))
        out[pol] = {
            "brier": mean(briers) if briers else None,
            "log_loss": mean(lls) if lls else None,
            "n_worlds": len(briers),
            "map_counts": dict(map_counts),
            "struct_dominant_targets": struct_dom,
        }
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
    all_policies = list(c["replay_policies"]) + list(c["online_policies"])
    worlds, families = {}, {}
    for family, ids in c["families"].items():
        for name in ids:
            res = read(folder / f"{name}.resource.json")
            check(res == collection["roster"][name], "resource receipt")
            worlds[name] = audit_world(folder, name, family, c, res)
        families[family] = summarize_policies(worlds, ids, all_policies)

    check(len(worlds) == 24 and set(worlds) == set(collection["roster"]), "exact 24-world development roster")
    non_null_ids = [wid for fam, ids in c["families"].items() if fam != "true_iid_null" for wid in ids]
    structural_21 = summarize_policies(worlds, non_null_ids, all_policies)
    both_concepts_ids = [wid for wid in non_null_ids if worlds[wid]["concept_audit"]["n_acquired"] == 2]
    conditional_both = summarize_policies(worlds, both_concepts_ids, all_policies)

    extrap_worlds = c["families"]["additive_comp"] + c["families"]["mixed_comp"]
    extrap_true_a2 = summarize_policies(worlds, extrap_worlds, all_policies, metric_key="true_extrap", target_filter={"2"})
    extrap_core_a2 = summarize_policies(worlds, extrap_worlds, all_policies, metric_key="core_extrap", target_filter={"2"})

    crit = c["criteria"]
    t = "COMPLEXITY_ADAPTIVE"

    k1 = (
        structural_21[t]["log_loss"] < structural_21["COMPETING_014"]["log_loss"]
        and structural_21[t]["brier"] < structural_21["COMPETING_014"]["brier"]
        and all(
            structural_21[t]["log_loss"] + crit["k1_min_log_gain_vs_noncomp"] <= structural_21[b]["log_loss"]
            and structural_21[t]["brier"] < structural_21[b]["brier"]
            for b in ("STRONG_RAW", "NO_REUSE", "GATE_013_BEST")
        )
    )
    k2 = (
        extrap_true_a2[t]["log_loss"] < extrap_true_a2["COMPETING_014"]["log_loss"]
        and extrap_true_a2[t]["log_loss"] < extrap_true_a2["GATE_013_BEST"]["log_loss"]
        and all(
            extrap_true_a2[t]["log_loss"] + crit["k2_min_extrap_gain_vs_ablation"] <= extrap_true_a2[b]["log_loss"]
            for b in ("NO_FACTOR", "STRONG_RAW")
        )
        and extrap_core_a2[t]["log_loss"] is not None
        and all(
            extrap_core_a2[t]["log_loss"] < extrap_core_a2[b]["log_loss"]
            for b in ("NO_FACTOR", "STRONG_RAW")
        )
    )
    nonadd = families["nonadditive_comp"]
    pscope = families["partial_scope"]
    indraw = families["independent_raw"]
    k3 = (
        nonadd[t]["log_loss"] + crit["k3_nonadd_min_gain_vs_no_table"] <= nonadd["NO_TABLE"]["log_loss"]
        and nonadd[t]["log_loss"] <= nonadd["COMPETING_014"]["log_loss"] + crit["k3_nonadd_max_regression_vs_014"]
        and pscope[t]["log_loss"] < pscope["GATE_013_BEST"]["log_loss"]
        and pscope[t]["brier"] < pscope["GATE_013_BEST"]["brier"]
        and pscope[t]["log_loss"] < pscope["STRONG_RAW"]["log_loss"]
        and pscope[t]["brier"] < pscope["STRONG_RAW"]["brier"]
        and indraw[t]["log_loss"] < indraw["GATE_013_BEST"]["log_loss"]
    )
    null_fam = families["true_iid_null"]
    false_reg_missing = sum(worlds[w]["concept_audit"]["false_source_registrations"] for w in c["families"]["missing_source"])
    k4 = (
        null_fam[t]["log_loss"] <= null_fam["UNIFORM_0.5"]["log_loss"] + crit["k4_null_max_excess_over_uniform"]
        and null_fam[t]["log_loss"] <= null_fam["NULL_ONLY"]["log_loss"] + crit["k4_null_max_excess_over_null_only"]
        and null_fam[t]["log_loss"] + crit["k4_null_min_gain_vs_gate013"] <= null_fam["GATE_013_BEST"]["log_loss"]
        and null_fam[t]["struct_dominant_targets"] <= crit["k4_null_max_false_struct_dom"]
        and false_reg_missing <= crit["k4_missing_source_max_false_concept_reg"]
    )

    checks = {
        "k1_structural_21_advantage": k1,
        "k2_unseen_extrapolation_true_and_core": k2,
        "k3_nonadditive_partial_independent_preservation": k3,
        "k4_null_safety_and_zero_false_concept_reg": k4,
    }
    write_new(
        folder / "evaluation.json",
        {
            "families": families,
            "structural_21_unconditional": structural_21,
            "conditional_both_concepts": conditional_both,
            "conditional_world_count": len(both_concepts_ids),
            "extrap_true_a2": extrap_true_a2,
            "extrap_core_a2": extrap_core_a2,
            "false_source_registrations_missing_source": false_reg_missing,
            "contract_checks": checks,
            "contract_condition_met": all(checks.values()),
            "worlds": worlds,
            "sealed_leaks": 0,
            "evaluator_cpu_seconds": time.process_time() - start,
        },
    )


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
