"""Independent evaluator for H-B-INQUIRY-016."""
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
from .world import World16


def audit_world(folder, ident, family, c, resource):
    world = World16.generate(ident, family, c["nsealed"])
    raw = folder / (ident + ".jsonl")
    check(sha256(raw.read_bytes()).hexdigest() == resource["sha256"], "world archive seal")
    live_set, sealed_set = set(world.live), set(world.sealed)
    check(not (live_set & sealed_set) and len(live_set) + len(sealed_set) == 64, "live/sealed partition")

    rngs, totals, fit_locks, replay_locks = {}, Counter(), {}, {}
    replay_seen = {2: set(), 3: set()}
    replay_count = 0
    tag, data, digest = None, None, None

    for row in verified_records(raw):
        tag, data, digest = row["kind"], row["payload"], row["sha256"]
        if tag == "prediction_lock":
            phase, action = data["phase"], data["action"]
            verify = data["kind"] == "validation"
            key = phase, action, verify
            if key not in rngs:
                rngs[key] = stream(ident, f"di16-fit/{phase}/{action}/{verify}/outcomes")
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
            stream(ident, f"di16-lottery/{action}").shuffle(lottery)
            bs = c["adapt_batch_size"]
            check(xs == lottery[b * bs : (b + 1) * bs], "prelocked replay batch")
            check(set(xs) <= live_set and not (replay_seen[action] & set(xs)), "disjoint live replay contexts")
            replay_seen[action].update(xs)
            replay_locks[digest] = (action, xs)
        elif tag == "replay_observed":
            action, xs = replay_locks.pop(data["lock"])
            bits = [int(stream(ident, f"di16-adapt/{action}/{x}").random() < world.probability(x, action, 1)) for x in xs]
            check(data["bits"] == bits, "replay outcome verification")
            replay_count += len(bits)

    check(tag == "terminal_lock" and digest == resource["tip"] and data["contexts"] == list(world.sealed), "terminal seal")
    expected_fit = {
        (phase, a, valid): c[("source" if a < 2 else "target") + ("_verify" if valid else "_train")]
        for phase in (0, 1)
        for a in range(4 if phase == 0 else 2)
        for valid in (False, True)
    }
    check(not fit_locks and not replay_locks and totals == expected_fit, "complete training and adaptation")
    expected_adapt = 2 * c["adapt_batches"] * c["adapt_batch_size"]
    check(
        replay_count == resource["replay_probes"] == expected_adapt
        and sum(totals.values()) == resource["fit_probes"]
        and sum(totals.values()) + replay_count == resource["probes"] == resource["settings"],
        "resource coverage",
    )

    readout = data["readout"]
    check(set(readout) == set(c["replay_policies"]), "policy readout coverage")
    sealed_index = {x: i for i, x in enumerate(world.sealed)}
    extrap_idx = [sealed_index[x] for x in world.true_extrap_contexts]

    targets = {}
    for a in (2, 3):
        rng = stream(ident, f"di16-heldout/{a}")
        panel = [[int(rng.random() < world.probability(x, a, 1)) for _ in range(c["draws"])] for x in world.sealed]
        e_panel = [panel[i] for i in extrap_idx] if extrap_idx else []
        pol_scores = {}
        for pol in c["replay_policies"]:
            rec = readout[pol][str(a)]
            mix_sc = scores_for_forecast(rec["mixture"], panel)
            ext_sc = scores_for_forecast([rec["mixture"][i] for i in extrap_idx], e_panel) if extrap_idx else None
            w_null = rec["weights"].get("NULL", 1.0 if pol == "UNIFORM_0.5" else 0.0)
            w_2bit = rec["weights"].get("RESIDUAL_SCOPE_2BIT_CONJ", 0.0)
            pol_scores[pol] = {
                "mixture": mix_sc,
                "true_extrap": ext_sc,
                "map_hypothesis": rec["map_hypothesis"],
                "weights": rec["weights"],
                "struct_weight": 1.0 - w_null,
                "conj_weight": w_2bit,
                "meta": rec["meta"],
            }
        targets[str(a)] = pol_scores

    return {
        "family": family,
        "true_exc_bits": (world.axes[4], world.axes[5]),
        "conj_vals": world.conj_vals,
        "targets": targets,
        "resource": resource,
    }


def summarize(worlds, ids, policies, metric_key="mixture", target_filter=None):
    out = {}
    for pol in policies:
        briers, lls = [], []
        map_counts = Counter()
        struct_dom = 0
        conj_dom = 0
        for wid in ids:
            tb, tl = [], []
            for a_str, tm in worlds[wid]["targets"].items():
                if target_filter and a_str not in target_filter:
                    continue
                rec = tm[pol]
                sc = rec[metric_key]
                if sc is None:
                    continue
                tb.append(sc["brier"])
                tl.append(sc["log_loss"])
                map_counts[rec["map_hypothesis"]] += 1
                if rec["struct_weight"] > 0.5:
                    struct_dom += 1
                if rec["conj_weight"] > 0.5:
                    conj_dom += 1
            if tb:
                briers.append(mean(tb))
                lls.append(mean(tl))
        out[pol] = {
            "brier": mean(briers) if briers else None,
            "log_loss": mean(lls) if lls else None,
            "map_counts": dict(map_counts),
            "struct_dominant_targets": struct_dom,
            "conj_dominant_targets": conj_dom,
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
    pols = c["replay_policies"]
    worlds, families = {}, {}
    for family, ids in c["families"].items():
        for name in ids:
            res = read(folder / f"{name}.resource.json")
            check(res == collection["roster"][name], "resource receipt")
            worlds[name] = audit_world(folder, name, family, c, res)
        families[family] = summarize(worlds, ids, pols)

    check(len(worlds) == 18 and set(worlds) == set(collection["roster"]), "exact 18-world roster")
    scope_ids = c["families"]["conjunctive_exception"] + c["families"]["new_concept_exception"] + c["families"]["failed_subrelation_rescue"]
    clean_ids = c["families"]["clean_global_comp"] + c["families"]["clean_shift_transfer"]
    scope_9 = summarize(worlds, scope_ids, pols)
    clean_6 = summarize(worlds, clean_ids, pols)
    extrap_g_a2 = summarize(worlds, c["families"]["clean_global_comp"], pols, metric_key="true_extrap", target_filter={"2"})

    crit = c["criteria"]
    t = "MULTI_SCOPE_FULL"
    m1 = (
        scope_9[t]["log_loss"] + crit["m1_min_log_gain_vs_015"] <= scope_9["ADAPTIVE_015"]["log_loss"]
        and scope_9[t]["brier"] < scope_9["ADAPTIVE_015"]["brier"]
        and scope_9[t]["log_loss"] + crit["m1_min_log_gain_vs_strong_raw"] <= scope_9["STRONG_RAW"]["log_loss"]
        and scope_9[t]["brier"] < scope_9["STRONG_RAW"]["brier"]
    )
    m2 = (
        families["conjunctive_exception"][t]["log_loss"] + crit["m2_conj_min_gain_vs_no_2bit"] <= families["conjunctive_exception"]["NO_2BIT_CONJ"]["log_loss"]
        and families["new_concept_exception"][t]["log_loss"] + crit["m2_new_min_gain_vs_no_new_base"] <= families["new_concept_exception"]["NO_NEW_BASE_SCOPE"]["log_loss"]
        and families["failed_subrelation_rescue"][t]["log_loss"] + crit["m2_rescue_min_gain_vs_discard"] <= families["failed_subrelation_rescue"]["DISCARD_FAILED"]["log_loss"]
        and families["failed_subrelation_rescue"][t]["log_loss"] < families["failed_subrelation_rescue"]["ADAPTIVE_015"]["log_loss"]
    )
    m3 = (
        clean_6[t]["log_loss"] <= clean_6["ADAPTIVE_015"]["log_loss"] + crit["m3_clean_max_regression_vs_015"]
        and extrap_g_a2[t]["log_loss"] <= extrap_g_a2["ADAPTIVE_015"]["log_loss"] + crit["m3_extrap_max_regression_vs_015"]
    )
    nf = families["true_iid_null"]
    m4 = (
        nf[t]["log_loss"] <= nf["UNIFORM_0.5"]["log_loss"] + crit["m4_null_max_excess_over_uniform"]
        and nf[t]["log_loss"] <= nf["NULL_ONLY"]["log_loss"] + crit["m4_null_max_excess_over_null_only"]
        and nf[t]["struct_dominant_targets"] <= crit["m4_null_max_false_struct_dom"]
        and nf[t]["conj_dominant_targets"] <= crit["m4_null_max_2bit_dom"]
    )

    checks = {
        "m1_multi_scope_9w_advantage": m1,
        "m2_three_causal_ablations": m2,
        "m3_clean_global_and_extrap_preservation": m3,
        "m4_null_safety_zero_2bit_dom": m4,
    }
    write_new(
        folder / "evaluation.json",
        {
            "families": families,
            "scope_9": scope_9,
            "clean_6": clean_6,
            "extrap_clean_a2": extrap_g_a2,
            "contract_checks": checks,
            "contract_condition_met": all(checks.values()),
            "worlds": worlds,
            "sealed_leaks": 0,
            "evaluator_cpu_seconds": time.process_time() - start,
        },
    )


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
