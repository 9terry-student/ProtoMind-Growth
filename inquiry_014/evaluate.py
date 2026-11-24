"""Independent evaluator for H-B-INQUIRY-014."""
from collections import Counter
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
from .run import PINS, ROOT
from .world import World14


def audit_world(folder, ident, family, c, resource):
    world = World14.generate(ident, family, c["nsealed"])
    raw = folder / (ident + ".jsonl")
    check(sha256(raw.read_bytes()).hexdigest() == resource["sha256"], "world archive seal")
    live_set = set(world.live)
    sealed_set = set(world.sealed)
    check(not (live_set & sealed_set) and len(live_set) + len(sealed_set) == 64, "live/sealed partition")
    if family == "compositional_extrapolation":
        check(len(world.extrap_contexts) >= 4 and set(world.extrap_contexts) <= sealed_set, "extrapolation seal")

    rngs, totals, fit_locks = {}, Counter(), {}
    replay_locks, online_locks = {}, {}
    replay_seen = {2: set(), 3: set()}
    online_seen = {(p, a): set() for p in c["online_policies"] for a in (2, 3)}
    replay_count = 0
    online_counts = Counter()
    preq_brier = {p: [] for p in c["replay_policies"]}
    tag, data, digest = None, None, None

    for row in verified_records(raw):
        tag, data, digest = row["kind"], row["payload"], row["sha256"]
        if tag == "prediction_lock":
            phase, action = data["phase"], data["action"]
            verify = data["kind"] == "validation"
            key = phase, action, verify
            if key not in rngs:
                rngs[key] = stream(ident, f"di14-fit/{phase}/{action}/{verify}/outcomes")
            xs = data["contexts"]
            check(set(xs) <= live_set, "private training contexts")
            fit_locks[digest] = (key, xs)
        elif tag == "observed":
            key, xs = fit_locks.pop(data["lock"])
            phase, action, _ = key
            bits = [int(rngs[key].random() < world.probability(x, action, phase)) for x in xs]
            check(data["bits"] == bits, "raw training outcomes")
            totals[key] += len(xs)
        elif tag == "replay_lock":
            action, b, xs = data["action"], data["batch"], data["contexts"]
            lottery = list(world.live)
            stream(ident, f"di14-lottery/{action}").shuffle(lottery)
            bs = c["adapt_batch_size"]
            check(xs == lottery[b * bs : (b + 1) * bs], "prelocked replay batch")
            check(set(xs) <= live_set and not (replay_seen[action] & set(xs)), "disjoint live replay contexts")
            replay_seen[action].update(xs)
            replay_locks[digest] = (action, xs, data["pred"])
        elif tag == "replay_observed":
            action, xs, pred = replay_locks.pop(data["lock"])
            bits = [int(stream(ident, f"di14-adapt/{action}/{x}").random() < world.probability(x, action, 1)) for x in xs]
            check(data["bits"] == bits, "replay outcome verification")
            replay_count += len(bits)
            for p in c["replay_policies"]:
                mix = pred[p]["mixture"]
                for pm, y in zip(mix, bits):
                    preq_brier[p].append((pm - y) ** 2)
        elif tag == "online_lock":
            pol, action, xs = data["policy"], data["action"], data["contexts"]
            check(len(xs) == c["adapt_batch_size"] and len(set(xs)) == len(xs), "online batch size")
            check(set(xs) <= live_set and not (online_seen[(pol, action)] & set(xs)), "disjoint live online contexts")
            online_seen[(pol, action)].update(xs)
            online_locks[digest] = (pol, action, xs)
        elif tag == "online_observed":
            pol, action, xs = online_locks.pop(data["lock"])
            bits = [int(stream(ident, f"di14-adapt/{action}/{x}").random() < world.probability(x, action, 1)) for x in xs]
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

    all_policies = list(c["replay_policies"]) + list(c["online_policies"])
    readout = data["readout"]
    check(set(readout) == set(all_policies), "policy readout coverage")

    sealed_index = {x: i for i, x in enumerate(world.sealed)}
    extrap_idx = [sealed_index[x] for x in world.extrap_contexts]

    targets = {}
    for a in (2, 3):
        rng = stream(ident, f"di14-heldout/{a}")
        panel = [[int(rng.random() < world.probability(x, a, 1)) for _ in range(c["draws"])] for x in world.sealed]
        extrap_panel = [panel[i] for i in extrap_idx] if extrap_idx else []
        pol_scores = {}
        for pol in all_policies:
            rec = readout[pol][str(a)]
            mix_scores = scores_for_forecast(rec["mixture"], panel)
            map_scores = scores_for_forecast(rec["map_preds"], panel)
            extrap_scores = None
            if extrap_idx:
                extrap_preds = [rec["mixture"][i] for i in extrap_idx]
                extrap_scores = scores_for_forecast(extrap_preds, extrap_panel)
            w_null = rec["weights"].get("NULL", 0.0)
            pol_scores[pol] = {
                "mixture": mix_scores,
                "map": map_scores,
                "extrap": extrap_scores,
                "map_hypothesis": rec["map_hypothesis"],
                "weights": rec["weights"],
                "struct_weight": 1.0 - w_null,
                "meta": rec["meta"],
            }
        targets[str(a)] = pol_scores

    # Path difference between ONLINE and REPLAY
    online_path_diffs = {
        pol: {str(a): int(online_seen[(pol, a)] != replay_seen[a]) for a in (2, 3)}
        for pol in c["online_policies"]
    }
    return {
        "family": family,
        "extrap_count": len(world.extrap_contexts),
        "exc_bit": world.axes[5] if family == "scope_exception" else None,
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
        false_struct_dom = 0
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
                    false_struct_dom += 1
            if tb:
                briers.append(mean(tb))
                lls.append(mean(tl))
        out[pol] = {
            "brier": mean(briers),
            "log_loss": mean(lls),
            "map_counts": dict(map_counts),
            "struct_dominant_targets": false_struct_dom,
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

    check(len(worlds) == 16 and set(worlds) == set(collection["roster"]), "exact development roster")
    structural_ids = (
        c["families"]["scope_exception"]
        + c["families"]["compositional_extrapolation"]
        + c["families"]["shift_transfer"]
    )
    structural = summarize_policies(worlds, structural_ids, all_policies)
    extrap_a2 = summarize_policies(
        worlds,
        c["families"]["compositional_extrapolation"],
        all_policies,
        metric_key="extrap",
        target_filter={"2"},
    )
    crit = c["criteria"]

    # Predeclared 4 contract checks on Experiment A (REPLAY)
    c1_structural = all(
        structural["COMPETING_FULL"]["log_loss"] + crit["structural_min_log_gain_vs_baselines"] <= structural[b]["log_loss"]
        and structural["COMPETING_FULL"]["brier"] < structural[b]["brier"]
        for b in ("GATE_013_BEST", "RAW_LOGISTIC", "SHUFFLED_CONCEPT")
    )
    sc_fam = families["scope_exception"]
    c2_scope = (
        sc_fam["COMPETING_FULL"]["log_loss"] + crit["scope_min_log_gain_vs_no_scope"] <= sc_fam["NO_SCOPE"]["log_loss"]
        and sc_fam["COMPETING_FULL"]["log_loss"] < sc_fam["GATE_013_BEST"]["log_loss"]
        and sc_fam["COMPETING_FULL"]["brier"] < sc_fam["GATE_013_BEST"]["brier"]
    )
    c3_extrap = all(
        extrap_a2["COMPETING_FULL"]["log_loss"] + crit["extrap_min_log_gain_vs_controls"] <= extrap_a2[b]["log_loss"]
        and extrap_a2["COMPETING_FULL"]["brier"] < extrap_a2[b]["brier"]
        for b in ("NO_FACTOR", "RAW_LOGISTIC")
    )
    null_fam = families["true_iid_null"]
    c4_null = (
        all(
            null_fam["COMPETING_FULL"]["log_loss"] + crit["null_min_log_gain_vs_013_and_no_null"] <= null_fam[b]["log_loss"]
            for b in ("GATE_013_BEST", "NO_NULL")
        )
        and null_fam["COMPETING_FULL"]["log_loss"] <= null_fam["NULL_ONLY"]["log_loss"] + crit["null_max_excess_over_null_only"]
        and null_fam["COMPETING_FULL"]["struct_dominant_targets"] <= crit["null_max_false_structural_dominance"]
    )

    checks_summary = {
        "c1_structural_vs_baselines": c1_structural,
        "c2_scope_rescue": c2_scope,
        "c3_unseen_compositional_extrapolation": c3_extrap,
        "c4_true_iid_null_safety": c4_null,
    }
    write_new(
        folder / "evaluation.json",
        {
            "families": families,
            "structural": structural,
            "extrap_a2_unseen_cells": extrap_a2,
            "contract_checks": checks_summary,
            "contract_condition_met": all(checks_summary.values()),
            "worlds": worlds,
            "sealed_leaks": 0,
            "evaluator_cpu_seconds": time.process_time() - start,
        },
    )


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
