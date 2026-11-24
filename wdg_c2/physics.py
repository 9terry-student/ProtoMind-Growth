"""Private-only Track B physical search; imports no learner."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np

from .qualification import Goal, Trial, adjudicate, qualify


ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "wdg_multicore/vendor/track_b_v1010_eval"
sys.path.insert(0, str(VENDOR))


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def make_probe(root, plan):
    from tools.v1010_world import CrossAxisDynamicsSpec, CrossAxisDynamicsWorld
    from track_b_v101.ghost_benchmark import _rollout_all_sequences

    spec = CrossAxisDynamicsSpec(root, "E2")
    relation = spec.relations["old"]
    axis = int(relation["d"])

    def probe(i, active):
        seed = root + plan["reset_offset"] + i * plan["reset_stride"]
        world = CrossAxisDynamicsWorld("old", seed, spec)
        off_world = CrossAxisDynamicsWorld("old", seed, spec, disable=("old",))
        null_world = CrossAxisDynamicsWorld("old", seed, spec, null_world=True)
        start = world.reset()
        horizon, tol = plan["horizon"], plan["success_tolerance"]
        commands, full = _rollout_all_sequences(world, start, horizon)
        _, removed = _rollout_all_sequences(off_world, start, horizon)
        _, null = _rollout_all_sequences(null_world, start, horizon)
        if not np.array_equal(removed, null):
            raise ValueError("single physical relation exclusion no longer matches old-context null")
        on, off = full[:, axis], removed[:, axis]
        if not np.isfinite(on).all() or not np.isfinite(off).all():
            raise ValueError("nonfinite world outcomes")
        separation = np.abs(on[:, None] - off[None, :]).min(axis=1)
        matches = {}
        metrics = {"reset": seed, "best_relation_separation": float(separation.max()),
                   "counterfactual_outcomes_sha256": sha([full.tolist(), removed.tolist()])}

        def task(k, target, good, **extra):
            matches[k] = {"reset": seed, "start": start.tolist(), "axis": axis, "goal": float(target),
                          "horizon": horizon, "tolerance": tol, "witness": commands[good].tolist(), **extra}

        strongest = int(separation.argmax())
        if Goal.RELATION_REQUIRED in active and separation[strongest] >= plan["relation_gap"]:
            task(Goal.RELATION_REQUIRED, on[strongest], strongest,
                 required_slot=int(relation["slot"]), without_best=float(separation[strongest]))
        if Goal.BASE_SUFFICIENT in active:
            near = np.flatnonzero(separation <= tol / 2)
            if near.size:
                j = int(near[len(near) // 3])
                task(Goal.BASE_SUFFICIENT, on[j], j, without_best=float(separation[j]))
        if Goal.NULL in active:
            j = len(off) // 4
            task(Goal.NULL, off[j], j, world="relation_free")
        if Goal.WRONG_RELATION in active:
            union = CrossAxisDynamicsWorld("ABC", seed, spec)
            _, outcomes = _rollout_all_sequences(union, start, horizon)
            wrong = outcomes[:, axis]
            wrong_plan = np.argmin(np.abs(wrong[:, None] - on[None, :]), axis=0)
            error = np.abs(on[wrong_plan] - on)
            metrics["wrong_relation_max_error"] = float(error.max())
            valid = np.flatnonzero((error >= plan["wrong_gap"]) & (np.abs(wrong[wrong_plan] - on) <= tol))
            if len(valid):
                j = int(valid[0])
                task(Goal.WRONG_RELATION, on[j], j, wrong_plan=commands[wrong_plan[j]].tolist(),
                     actual_wrong_error=float(error[j]))
        if Goal.FALSE_CONTEXT in active:
            wrong_plan = np.argmin(np.abs(on[:, None] - off[None, :]), axis=0)
            error = np.abs(off[wrong_plan] - off)
            metrics["false_context_max_error"] = float(error.max())
            valid = np.flatnonzero((error >= plan["wrong_gap"]) & (np.abs(on[wrong_plan] - off) <= tol))
            if len(valid):
                j = int(valid[0])
                task(Goal.FALSE_CONTEXT, off[j], j, world="relation_free",
                     wrong_plan=commands[wrong_plan[j]].tolist(), actual_wrong_error=float(error[j]))
        return Trial(matches, metrics)

    return probe


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--plan", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    plan = json.loads(args.plan.read_bytes())
    roots = plan["roots"]
    if not roots or len(roots) != plan["max_candidates"] or len(set(roots)) != len(roots):
        raise ValueError("invalid fixed roots")
    if (plan["relation_gap"], plan["success_tolerance"]) != (0.24, 0.12):
        raise ValueError("frozen physics thresholds")
    cpu0, wall0 = process_time(), perf_counter()
    records = []
    for root in roots:
        try:
            probe = make_probe(root, plan)
            records.append(qualify(root, plan["reset_budgets"], probe))
        except Exception as exc:
            records.append({"root": root, "status": "EVALUATOR_ERROR",
                            "error": {"type": type(exc).__name__, "message": str(exc)},
                            "goals": {}, "trace": []})
    all_outcomes = [r["trace"][0]["physics"]["counterfactual_outcomes_sha256"] for r in records
                    if r["status"] == "COMPLETED"]
    summary = adjudicate(records, plan["minimum_relation_roots"])
    if len(all_outcomes) != len(set(all_outcomes)):
        summary.update(status="HOLD", hold_reason="DUPLICATE_PHYSICAL_SIGNATURE")
    result = {"schema": plan["schema"], "plan_sha256": hashlib.sha256(args.plan.read_bytes()).hexdigest(),
              "learner_executions": 0, "numerical_version": np.__version__, "summary": summary,
              "roots": records, "science_sha256": sha(records),
              "cpu_seconds": process_time()-cpu0, "wall_seconds": perf_counter()-wall0}
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, allow_nan=False, sort_keys=True, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
