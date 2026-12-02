"""Paired LC2-only devtune recheck of the measured-displacement reference action."""

from mixdog_phase1_single_tool_003.experiments.run_lc2 import REPO, RESULTS, _publish, run_metadata

import hashlib
import json
from time import process_time

from mixdog_phase1_single_tool_003.eval.lc2_eval import evaluate_world, rate_ci
from mixdog_phase1_single_tool_003.eval.lc2_worlds import ABELIAN, WORLD_KEYS

ROOTS = tuple(range(2300212, 2300220))
WORLDS = tuple(k for k in WORLD_KEYS if k in ABELIAN | {"SOW1_s001", "SOW2_s001", "SOW3_s001", "SOW8i_s001"})
INPUT = RESULTS / "lc2_devtune_v2_fix_2300212-2300219.json"
OUTPUT = RESULTS / "lc2_devtune_v2_reference_action_2300212-2300219.json"


def _outcomes(world):
    arm = world["arms"]["LC2"]
    diag = arm["diagnostics"]
    profile = diag["profile"] or {}
    action = diag.get("reference_action", profile.get("reference_action"))
    trans = diag["translation"] or {}
    anchor_converged = trans.get("anchor_converged")
    verdict = trans.get("accepted")
    base = None if action is None else world["action_perm"][action]
    return {
        "observed_reference_action": action, "canonical_reference_action": base,
        "reference_is_identity": None if base is None else base == 0,
        "anchor_converged": anchor_converged, "profile_interval_emitted": diag["slope_claims"] is not None,
        "translation_resolved": verdict is not None,
        "translation_not_rejected": verdict,
        "translation_rejected": None if verdict is None else not verdict,
        "translation_excess": trans.get("mean"), "translation_lower_bound": trans.get("lo"),
        "fit_cpu_seconds": arm["fit"]["cpu_seconds"]-diag.get("component_cpu_seconds", {}).get("refit", 0.0),
    }


def _summarize(rows):
    names = ("reference_is_identity", "anchor_converged", "profile_interval_emitted",
             "translation_resolved", "translation_not_rejected", "translation_rejected")
    return {cohort: {name: rate_ci([r[cohort][name] for r in rows]) for name in names}
            for cohort in ("previous", "new")}


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    past = json.loads(INPUT.read_text(encoding="utf-8"))
    if [r["root"] for r in past["roots"]] != list(ROOTS):
        raise ValueError("The comparison artifact does not contain the declared roots in order")
    run = run_metadata("devtune", ROOTS, probe="f19_reference_action_recheck.py")
    run.update(arms=["LC2"], worlds=list(WORLDS))
    start = process_time()
    rows = {k: [] for k in WORLDS}
    for before in past["roots"]:
        root = before["root"]
        for key in WORLDS:
            current = evaluate_world(root, key, ("LC2",))
            prior = before["worlds"][key]
            if current["seeds"] != prior["seeds"] or current["action_perm"] != prior["action_perm"]:
                raise ArithmeticError(f"World streams do not match: {root}/{key}")
            rows[key].append({"root": root, "previous": _outcomes(prior), "new": _outcomes(current)})
        print(f"{root}: {process_time()-start:.2f} cumulative CPU s", flush=True)
    combined = [r for k in WORLDS if k in ABELIAN for r in rows[k]]
    _publish(OUTPUT, {"run": run, "baseline": INPUT.relative_to(REPO).as_posix(),
                      "baseline_sha256": hashlib.sha256(INPUT.read_bytes()).hexdigest(),
                      "type_2a_aggregate": _summarize(combined),
                      "worlds": {k: {"summary": _summarize(v), "roots": v} for k, v in rows.items()},
                      "cpu_seconds": process_time()-start})


if __name__ == "__main__":
    main()
