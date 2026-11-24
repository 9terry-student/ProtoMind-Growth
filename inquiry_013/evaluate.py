"""Verify the separately locked 013 predictions, interventions, and evidence."""
from collections import Counter
from hashlib import sha256
from itertools import chain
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
from inquiry_012.evaluate import scores_for_forecast
from world_discovery_b.record import verified_records
from world_discovery_b.run import write_new
from world_discovery_b.worlds import stream
from .run import PINS, ROOT, target_probability


def audit_conditions(world, ident, spec, grids, c):
    a, sampler = spec["action"], spec["sampler"]
    order, sample = list(world.live), list(world.live)
    stream(ident, f"di13-ties/{a}").shuffle(order)
    stream(ident, f"di13-lottery/{a}").shuffle(sample)
    check(order == spec["order"] and sample == spec["lottery"], "prelocked sampling streams")
    alt = [r for r in grids if r != "RAW"]
    diffs = {}
    for x in order:
        alternatives = [grids[r][x] for r in alt]
        diffs[x] = abs(alternatives[0]-alternatives[1]) if len(alternatives) == 2 else (
            abs(alternatives[0]-grids["RAW"][x]) if alternatives else 0.0)
    check({str(x): q for x, q in diffs.items()} == spec["priority"], "numeric intervention basis")
    ranked = sorted(order, key=lambda x: -diffs[x])
    if sampler == "STRATIFIED":
        high = set(ranked[:len(ranked)//2])
        groups = [[x for x in sample if (x in high) == flag] for flag in (True, False)]
        sets = {"screen": [], "verify": []}
        for i, group in enumerate(groups):
            n = c["strata_quotas"]["screen"][i]
            sets["screen"].extend(group[:n])
            sets["verify"].extend(group[n:n+c["strata_quotas"]["verify"][i]])
        check(spec["high"] == sorted(high) and spec["high_fraction"] == len(high)/len(order), "coverage proportions")
    else:
        order = ranked if sampler == "TOP_GAP" else sample
        sets = {"screen": order[:c["screen"]], "verify": order[c["screen"]:c["screen"]+c["verify"]]}
        check(not spec["high"] and spec["high_fraction"] is None, "unweighted control")
    check(spec["conditions"] == sets and len(set(chain.from_iterable(sets.values()))) == c["screen"]+c["verify"],
          "disjoint prospective interventions")


def audit(folder, ident, family, c, resource):
    world = World.generate(ident, "revision", c["nsealed"])
    raw = folder / (ident + ".jsonl")
    check(sha256(raw.read_bytes()).hexdigest() == resource["sha256"], "world archive seal")
    prior = "target_retains" if family == "iid_shift" else family
    rngs, totals, fit_locks = {}, Counter(), {}
    probes = Counter()
    grids, rivals, plans, open_locks, outcomes, verified, decisions = {}, {}, {}, {}, {}, {}, {}
    for row in verified_records(raw):
        tag, data, digest = row["kind"], row["payload"], row["sha256"]
        if tag == "prediction_lock":
            phase, action = data["phase"], data["action"]
            verify = data["kind"] == "validation"
            key = phase, action, verify
            if key not in rngs:
                rngs[key] = stream(ident, f"di12-fit/{phase}/{action}/{verify}/outcomes")
            xs = data["contexts"]
            check(set(xs) <= set(world.live), "private training contexts")
            fit_locks[digest] = (key, xs)
        elif tag == "observed":
            key, xs = fit_locks.pop(data["lock"])
            phase, action, _ = key
            check(data["bits"] == [int(rngs[key].random() < probability(world, prior, phase, action, x)) for x in xs],
                  "raw training outcomes")
            totals[key] += len(xs)
        elif tag == "rival_lock":
            action = data["action"]
            check(action in (2, 3) and action not in grids, "candidate roster")
            grids[action] = data["grids"]
            rivals[action] = digest
        elif tag == "design_lock":
            action = data["action"]
            check(data["rival_lock"] == rivals[action], "design cites a prior lock")
            audit_conditions(world, ident, data, grids[action], c)
            plans[digest] = data
        elif tag == "guard_lock":
            spec = plans[data["plan"]]
            role, xs = data["role"], data["conditions"]
            check(xs == spec["conditions"][role] and set(xs) <= set(world.live), "reachable guard conditions")
            open_locks[digest] = (data["plan"], role, xs)
        elif tag == "guard_observed":
            plan, role, xs = open_locks.pop(data["lock"])
            a, sampler = plans[plan]["action"], plans[plan]["sampler"]
            bits = [int(stream(ident, f"di13-guard/{a}/{role}/{x}").random() < target_probability(world, family, a, x)) for x in xs]
            check(data["bits"] == bits and (plan, role) not in verified, "live outcome replay")
            probes[sampler] += len(bits)
            outcomes[data["lock"]] = plan, role, xs, bits
        elif tag == "evidence":
            plan, role, xs, bits = outcomes.pop(data["lock"])
            spec = plans[plan]
            g = grids[spec["action"]]
            fraction = spec["high_fraction"]
            gain = {"UNWEIGHTED": {}, **({"WEIGHTED": {}} if fraction is not None else {})}
            for route, p in g.items():
                if route == "RAW":
                    continue
                scores = [log_loss(g["RAW"][x], y)-log_loss(p[x], y) for x,y in zip(xs,bits)]
                gain["UNWEIGHTED"][route] = mean(scores)
                if fraction is not None:
                    high = [score for x,score in zip(xs,scores) if x in spec["high"]]
                    low = [score for x,score in zip(xs,scores) if x not in spec["high"]]
                    gain["WEIGHTED"][route] = fraction*mean(high)+(1-fraction)*mean(low)
            check(set(gain) == set(data["gains"]) and all(set(g) == set(data["gains"][mode]) and
                 all(math.isclose(val, data["gains"][mode][r], abs_tol=1e-12) for r,val in g.items())
                 for mode,g in gain.items()), "separate numerical evidence calculation")
            verified[plan,role] = gain
        elif tag == "guard_decision":
            plan = data["plan"]
            spec = plans[plan]
            result = {}
            for evidence, confirmed in verified[plan,"verify"].items():
                screened = verified[plan,"screen"][evidence]
                provisional = max(screened, key=screened.get) if screened and max(screened.values()) >= c["screen_margin"] else "RAW"
                passing = [r for r,v in confirmed.items() if v >= c["verify_margin"] and
                           all(v-v_other >= c["competitor_margin"] for name,v_other in confirmed.items() if name != r)]
                selection = passing[0] if passing else "RAW"
                result[evidence] = {"screen_choice": provisional, "SCREEN": selection if provisional == selection else "RAW",
                                    "ALL": selection}
            check(data["routes"] == result, "independent decisions")
            decisions[spec["action"],spec["sampler"]] = result
    check(tag == "terminal_lock" and digest == resource["tip"] and data["contexts"] == list(world.sealed), "terminal seal")
    expected_fit = {(phase,a,valid):c[("source" if a < 2 else "target")+("_verify" if valid else "_train")]
                    for phase in (0,1) for a in range(4 if phase == 0 else 2) for valid in (False,True)}
    check(not fit_locks and not open_locks and not outcomes and totals == expected_fit, "complete training")
    check(len(plans) == 2*len(c["samplers"]) and len(decisions) == len(plans) and len(verified) == 2*len(plans), "decision coverage")
    check(probes == resource["guard_probes"] == dict.fromkeys(c["samplers"], 2*(c["screen"]+c["verify"])) and
          sum(totals.values()) == resource["fit_probes"] and
          sum(probes.values())+sum(totals.values()) == resource["probes"] == resource["settings"], "resource coverage")
    targets = {}
    for a in (2,3):
        view = data["readout"][str(a)]
        check(view["choices"] == {s:decisions[a,s] for s in c["samplers"]}, "sealed route")
        check(view["predictions"] == {r:[p[x] for x in world.sealed] for r,p in grids[a].items()}, "sealed point predictions")
        rng = stream(ident, f"di13-heldout/{a}")
        panel = [[int(rng.random() < target_probability(world,family,a,x)) for _ in range(c["draws"])] for x in world.sealed]
        targets[a] = {"scores":{r:scores_for_forecast(p,panel) for r,p in view["predictions"].items()},
                      "choices":view["choices"],
                      "structure_candidates":len(view["predictions"])-1}
    return {"targets":targets, "resource":resource}


def summarize(worlds, ids, c):
    outcomes = {}
    for sampler in c["samplers"]:
        for weighting in (("UNWEIGHTED","WEIGHTED") if sampler == "STRATIFIED" else ("UNWEIGHTED",)):
            for gating in ("SCREEN","ALL"):
                counts = Counter()
                metrics = {"brier":[], "log_loss":[]}
                for ident in ids:
                    scores = []
                    for t in worlds[ident]["targets"].values():
                        route = t["choices"][sampler][weighting][gating]
                        reference = t["scores"]["RAW"]
                        selected = t["scores"][route]
                        best = min(s["log_loss"] for s in t["scores"].values())
                        counts["approval"] += route != "RAW"
                        counts[route] += 1
                        counts["harm"] += route != "RAW" and selected["log_loss"] > reference["log_loss"]
                        counts["useful_abstention"] += route == "RAW" and best < reference["log_loss"]-c["competitor_margin"]
                        counts["missed_rival"] += route != "RAW" and best < selected["log_loss"]-c["competitor_margin"]
                        counts["eligible_abstention"] += route == "RAW" and t["structure_candidates"] > 0
                        scores.append(selected)
                    for key in metrics:
                        metrics[key].append(mean(p[key] for p in scores))
                outcomes[f"{sampler}/{weighting}/{gating}"] = {**{k:mean(v) for k,v in metrics.items()}, "events":dict(counts)}
    return outcomes


def evaluate(folder):
    start = time.process_time()
    manifest, collection, release = (read(folder/n) for n in ("manifest.json","collection.json","CPU_RELEASE.json"))
    check(collection["manifest_sha256"] == sha256((folder/"manifest.json").read_bytes()).hexdigest() and
          release["status"] == "RELEASED" and manifest["lease"] == release["lease"], "collection seal")
    check(set(manifest["pinned_lf"]) == set(PINS), "code pin roster")
    for n,h in manifest["pinned_lf"].items():
        blob = subprocess.check_output(["git","show",manifest["code_commit"]+":"+n], cwd=ROOT)
        check(sha256(source_bytes(ROOT/n)).hexdigest() == sha256(blob).hexdigest() == h, "pinned source")
    c = manifest["contract"]
    worlds, families = {}, {}
    for family, ids in c["families"].items():
        for name in ids:
            res = read(folder/f"{name}.resource.json")
            check(res == collection["roster"][name], "resource receipt")
            worlds[name] = audit(folder,name,family,c,res)
        families[family] = summarize(worlds,ids,c)
    check(len(worlds) == 12 and set(worlds) == set(collection["roster"]), "exact development roster")
    structural = summarize(worlds,c["families"]["target_follows"]+c["families"]["target_retains"],c)
    treatment = "STRATIFIED/WEIGHTED/SCREEN"
    comparators = ("STRATIFIED/UNWEIGHTED/SCREEN", "RANDOM/UNWEIGHTED/SCREEN")
    chosen = structural[treatment]
    null = families["iid_shift"]
    support = all(chosen["log_loss"]+c["primary_min_log_gain"] <= structural[k]["log_loss"] and
                  chosen["brier"] <= structural[k]["brier"] and chosen["events"]["harm"] <= structural[k]["events"]["harm"] and
                  null[treatment]["events"]["approval"] <= null[k]["events"]["approval"] for k in comparators)
    write_new(folder/"evaluation.json",{"families":families,"structural":structural,"worlds":worlds,
              "contract_condition_met":support,"sealed_leaks":0,"evaluator_cpu_seconds":time.process_time()-start})


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
