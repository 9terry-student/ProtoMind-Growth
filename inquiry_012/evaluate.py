"""Independently reconstruct the interventions and compute sealed scores."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time

from inquiry_010.run import source_bytes
from inquiry_010.world import World
from inquiry_011.evaluate import check, log_loss, read
from inquiry_011.run import probability
from world_discovery_b.record import verified_records
from world_discovery_b.run import write_new
from world_discovery_b.worlds import stream

from .run import PINS, ROOT


def scores_for_forecast(forecast, ys):
    return {"brier": mean((p-y)**2 for p, bits in zip(forecast, ys) for y in bits),
            "log_loss": mean(log_loss(p, y) for p, bits in zip(forecast, ys) for y in bits)}


def verify_world(folder, ident, family, c, resource):
    world = World.generate(ident, "revision", c["nsealed"])
    path = folder / f"{ident}.jsonl"
    check(sha256(path.read_bytes()).hexdigest() == resource["sha256"], "raw file seal")
    rngs, training_order = {}, {}
    positions = Counter()
    fit_count = 0
    predictions, locks, plans, obs = {}, {}, {}, {}
    chosen, evidence, guards = {}, {}, Counter()
    for row in verified_records(path):
        data, tag, digest = row["payload"], row["kind"], row["sha256"]
        if tag == "prediction_lock":
            phase, action = data["phase"], data["action"]
            val = data["kind"] == "validation"
            key = phase, action, val
            prefix = f"di12-fit/{phase}/{action}/{val}"
            if key not in rngs:
                rngs[key] = stream(ident, prefix + "/outcomes")
                base = list(world.live)
                stream(ident, prefix + "/settings").shuffle(base)
                name = ("source" if action < 2 else "target") + ("_verify" if val else "_train")
                n = c[name]
                training_order[key] = (base * ((n + len(base) - 1) // len(base)))[:n]
            conditions = data["contexts"]
            check(conditions == training_order[key][positions[key]:positions[key]+len(conditions)], "training settings")
            positions[key] += len(conditions)
            predictions[digest] = (key, conditions)
        elif tag == "observed":
            key, conditions = predictions.pop(data["lock"])
            phase, action, _ = key
            expected = [int(rngs[key].random() < probability(world, family, phase, action, x)) for x in conditions]
            check(data["bits"] == expected, "training observations")
            fit_count += len(conditions)
        elif tag == "rival_lock":
            action = data["action"]
            check(action in (2, 3) and action not in locks, "candidate roster")
            grids = data["grids"]
            check("RAW" in grids and set(grids) <= {"RAW", "ARCHIVE", "REMAP"}, "candidate labels")
            check(all(len(p) == 64 and all(0 < q < 1 for q in p) for p in grids.values()), "candidate forecast domains")
            locks[action] = digest, grids
        elif tag == "design_lock":
            action, sampler = data["action"], data["sampler"]
            ref, grids = locks[action]
            check(ref == data["rival_lock"], "pre-observation learner predictions")
            ordered = list(world.live)
            stream(ident, f"di12-order/{action}").shuffle(ordered)
            check(ordered == data["order"], "tie-break order")
            alt = set(grids) - {"RAW"}
            priorities = {}
            for x in ordered:
                if sampler == "RIVAL_GAP" and alt == {"ARCHIVE", "REMAP"}:
                    priorities[x] = abs(grids["ARCHIVE"][x] - grids["REMAP"][x])
                elif sampler == "RANDOM":
                    priorities[x] = 0.0
                else:
                    priorities[x] = max((abs(grids[r][x] - grids["RAW"][x]) for r in alt), default=0.0)
            expected = sorted(ordered, key=lambda x: -priorities[x])
            cut = c["screen"]
            check(data["priority"] == {str(x): q for x, q in priorities.items()}, "numeric rationale")
            check(data["conditions"] == {"screen": expected[:cut], "verify": expected[cut:cut + c["verify"]]}, "design verification")
            plans[digest] = data
        elif tag == "guard_lock":
            plan = plans[data["plan"]]
            role = data["role"]
            check(data["conditions"] == plan["conditions"][role], "intervention lock")
            check(set(world.sealed).isdisjoint(data["conditions"]), "held-out conditions")
            obs[digest] = (plan["action"], plan["sampler"], role, data["conditions"])
        elif tag == "guard_observed":
            action, sampler, block, xs = obs.pop(data["lock"])
            bits = [int(stream(ident, f"di12-guard/{action}/{block}/{x}").random() <
                        probability(world, family, 1, action, x)) for x in xs]
            check(bits == data["bits"], "guard result replay")
            key = action, sampler, block
            check(key not in evidence, "duplicate action evidence")
            grids = locks[action][1]
            gains = {r: mean(log_loss(grids["RAW"][x], y) - log_loss(p[x], y) for x, y in zip(xs, bits))
                     for r, p in grids.items() if r != "RAW"}
            evidence[key] = digest, gains, data["lock"]
            guards[sampler] += len(xs)
        elif tag == "guard_decision":
            matches = [key for key, (_, _, event) in evidence.items() if event == data["lock"]]
            check(len(matches) == 1, "decision must follow observation")
            key = matches[0]
            action, sampler, block = key
            gains = evidence[key][1]
            check(set(gains) == set(data["gain_over_raw"]) and
                  all(math.isclose(g, data["gain_over_raw"][r], abs_tol=1e-12) for r, g in gains.items()), "log evidence")
            if block == "screen":
                picked = max(gains, key=gains.get) if gains and max(gains.values()) >= c["screen_margin"] else "RAW"
                check(data["screen_choice"] == picked, "screen decision")
                chosen[action, sampler] = picked
            else:
                picked = chosen[action, sampler]
                raw_route = picked if picked != "RAW" and gains[picked] >= c["verify_margin"] else "RAW"
                pair_route = raw_route
                if raw_route != "RAW" and any(gains[picked] - g < c["competitor_margin"] for r, g in gains.items() if r != picked):
                    pair_route = "RAW"
                expected = {"RAW_ONLY": raw_route, "PAIRWISE": pair_route}
                check(data["screen_choice"] == picked and data["choices"] == expected, "verification decision")
                chosen[action, sampler] = expected
    check(tag == "terminal_lock" and digest == resource["tip"] and data["contexts"] == list(world.sealed), "terminal seal")
    check(not predictions and not obs and set(positions) == {(p, a, v) for p in (0, 1)
          for a in range(4 if p == 0 else 2) for v in (False, True)} and
          all(positions[k] == len(training_order[k]) for k in positions), "common training completeness")
    check(guards == resource["guard_probes"] and all(guards[s] == 2*(c["screen"]+c["verify"]) for s in c["samplers"])
          and fit_count == resource["fit_probes"] and fit_count + sum(guards.values()) == resource["probes"] == resource["settings"], "budget")
    targets = {}
    for action in (2, 3):
        g = locks[action][1]
        terminal = data["readout"][str(action)]
        forecasts = {name: [p[x] for x in world.sealed] for name, p in g.items()}
        check(terminal["candidates"] == forecasts and terminal["selected"] == {s: chosen[action, s] for s in c["samplers"]},
              "sealed routes and forecasts")
        rng = stream(ident, f"di12-heldout/{action}")
        ys = [[int(rng.random() < probability(world, family, 1, action, x)) for _ in range(c["draws"])] for x in world.sealed]
        routes = {r: scores_for_forecast(p, ys) for r, p in forecasts.items()}
        plan_by_policy = {p["sampler"]: p["conditions"] for p in plans.values() if p["action"] == action}
        separation = {s: mean(abs(g["ARCHIVE"][x] - g["REMAP"][x]) for xs in order.values() for x in xs)
                      for s, order in plan_by_policy.items()} if "ARCHIVE" in g and "REMAP" in g else {}
        targets[action] = {"choices": terminal["selected"], "scores": routes, "average_sampled_rival_gap": separation,
                           "same_condition_set_as_random": {s: {x for xs in order.values() for x in xs} ==
                             {x for xs in plan_by_policy["RANDOM"].values() for x in xs} for s, order in plan_by_policy.items()}}
    return {"targets": targets, "resource": resource}


def summarize(worlds, ids, c):
    variants = [("RAW", "FIXED"), ("ARCHIVE", "FIXED"), ("REMAP", "FIXED")]
    variants += [(s, g) for s in c["samplers"] for g in c["gates"]]
    results = {}
    for policy, gate in variants:
        world_means = defaultdict(list)
        count = Counter()
        for ident in ids:
            picked_scores = []
            for target in worlds[ident]["targets"].values():
                routes = target["scores"]
                route = target["choices"][policy][gate] if gate != "FIXED" else policy if policy in routes else "RAW"
                picked = routes[route]
                baseline = routes["RAW"]
                best = min(score["log_loss"] for score in routes.values())
                count[route] += 1
                count["harmful_approval"] += route != "RAW" and picked["log_loss"] > baseline["log_loss"] + c["competitor_margin"]
                count["any_log_harm"] += route != "RAW" and picked["log_loss"] > baseline["log_loss"]
                count["useful_abstention"] += route == "RAW" and best < baseline["log_loss"] - c["competitor_margin"]
                count["missed_better_rival"] += route != "RAW" and best < picked["log_loss"] - c["competitor_margin"]
                picked_scores.append(picked)
            for key in ("brier", "log_loss"):
                world_means[key].append(mean(t[key] for t in picked_scores))
        results[f"{policy}/{gate}"] = {"means": {k: mean(v) for k, v in world_means.items()}, "events": dict(count)}
    return results


def evaluate(folder):
    start = time.process_time()
    manifest = read(folder / "manifest.json")
    col, release = read(folder / "collection.json"), read(folder / "CPU_RELEASE.json")
    c = manifest["contract"]
    check(col["manifest_sha256"] == sha256((folder / "manifest.json").read_bytes()).hexdigest() and
          release["status"] == "RELEASED" and manifest["lease"] == release["lease"], "collection custody")
    check(set(manifest["pinned_lf"]) == set(PINS), "pin roster")
    for name, digest in manifest["pinned_lf"].items():
        blob = subprocess.check_output(["git", "show", manifest["code_commit"] + ":" + name], cwd=ROOT)
        check(sha256(source_bytes(ROOT / name)).hexdigest() == sha256(blob).hexdigest() == digest, "pinned checkout")
    worlds, families = {}, {}
    for family, ids in c["families"].items():
        for ident in ids:
            src = read(folder / f"{ident}.resource.json")
            check(src == col["roster"][ident], "resource receipt")
            worlds[ident] = verify_world(folder, ident, family, c, src)
        families[family] = summarize(worlds, ids, c)
    ids = c["families"]["target_follows"] + c["families"]["target_retains"]
    structural = summarize(worlds, ids, c)
    primary = structural["RIVAL_GAP/PAIRWISE"]
    controls = [structural[p + "/PAIRWISE"] for p in ("RANDOM", "RAW_GAP")]
    independent = families["independent"]
    support = (all(primary["means"][key] < ref["means"][key] for ref in controls for key in primary["means"]) and
               all(primary["events"]["any_log_harm"] <= ref["events"]["any_log_harm"] for ref in controls) and
               independent["RIVAL_GAP/PAIRWISE"]["events"].get("RAW", 0) >= independent["RANDOM/PAIRWISE"]["events"].get("RAW", 0))
    check(set(col["roster"]) == set(worlds) and len(worlds) == 12, "exact new world roster")
    write_new(folder / "evaluation.json", {"worlds": worlds, "families": families, "structural": structural,
              "sealed_leaks": 0, "contract_condition_met": support, "evaluator_cpu_seconds": time.process_time()-start})


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
