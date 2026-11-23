"""Read-only evaluator replay of each archived M1b legacy goal."""
import argparse
from collections import Counter, deque
import gzip
from hashlib import sha256
import itertools
import json
from pathlib import Path

from p18_m0_unified.worlds_m0 import MixedRelationalWorld, eval_hidden_law_m0
from p18_m1b.core import DEFAULT_OBSERVATION_SPACE
from p18_m1b.legacy_sequence import SequenceQualifiedLegacyCore


def evaluator_world(seed, regime):
    stress = regime in ("STRESS", "GEN_DYNAMICS_SHIFT")
    kind = "SHIFT_AND_TO_XOR" if stress else regime
    settings = {"decay_alpha": 0.72, "obs_noise_std": 0.025, "init_bias_mode": "BIASED_HIGH"} if stress else {}
    return MixedRelationalWorld(seed, kind, **settings)


def oracle_shortest(world, goal):
    work = deque([(goal["init_state"], ())])
    while work:
        state, prefix = work.popleft()
        if len(prefix) == goal["horizon"]:
            continue
        for action in range(world.ACTIONS):
            nxt = world.deterministic_next_state(state, action)
            target = goal["target_sensor"]
            signed = goal["desired_sign"] * (nxt[target] - world.decay_alpha * state[target])
            path = prefix + (action,)
            if signed >= goal["min_delta"]:
                return list(path)
            if len(path) < goal["horizon"]:
                work.append((nxt, path))
    return None


def explain(row):
    world = evaluator_world(row["seed"], row["regime"])
    world.trigger_phase2()
    arm = row["arms"]["M1B_MATCHED_LEGACY"]
    core = SequenceQualifiedLegacyCore(world.WIDTH, world.ACTIONS, episodic=False, legacy_matched=True)
    core.records, core.trial_log = arm["graph"], arm["trial_log"]
    for observed, frozen in zip(arm["goals"], row["arms"]["M01_FROZEN"]["goals"], strict=True):
        goal, name = observed["goal"], observed["law"]
        assert goal == frozen["goal"]
        spec = world.active_lawA if name == "A" else world.active_lawB
        diagnostic = arm["diagnostics"][name]
        claim = diagnostic["claim"]
        node = core.records.get(claim)
        obs = goal["init_state"]
        sign = goal["desired_sign"]
        floor = goal["min_delta"]
        path = oracle_shortest(world, goal)
        forecast = None
        if node and core._available(node):
            forecast = core.predict_record(node, obs)
        matched_support_path = None
        known_paths = None
        candidates = None
        if node and forecast is not None:
            # Counterfactual reachability according to the saved locked steering model.
            matching = [t for t in core.trial_log if t["locked_revisions"].get(claim) == node["revision_id"]]
            if matching:
                design = matching[-1]["locked_design"]
                actions = sorted({d[0] for x in design["steering"].values() for d in x.values()})
                candidates = {"actions": actions, "locked_dynamics": design["dynamics"],
                              "steering": design["steering"], "inclusive_max_depth": min(3, goal["horizon"] - 1)}
                known_paths = []
                for length in range(1, candidates["inclusive_max_depth"] + 1):
                    for sequence in itertools.product(actions, repeat=length):
                        projected = list(obs)
                        for command in sequence:
                            projected = [a * x + b for x, (a,b,_) in zip(projected, design["dynamics"][command])]
                        prediction = sign * core.predict_record(node, projected)
                        scoped = core._within_scope(node, projected, sign, floor)
                        known_paths.append({"prefix": sequence, "end": projected, "forecast_signed": prediction,
                                            "within_archived_scope": scoped})
                        if prediction >= floor and scoped and matched_support_path is None:
                            matched_support_path = list(sequence)
        causes = []
        if not observed["success"]:
            if not node or forecast is None:
                causes.append("NO_VALID_MODEL")
            if node and not diagnostic["fit_matches_evaluator"]:
                causes.append("MODEL_MISMATCH")
            if not diagnostic["matched_experiment_reached"]:
                causes.append("NO_INTERVENTION_DESIGN")
            elif not diagnostic["approved"]:
                causes.append("INSUFFICIENT_INTERVENTION_EVIDENCE")
            if diagnostic["approved"] and node and (forecast is None or not core._within_scope(node, obs, sign, floor)):
                causes.append("STATE_OUTSIDE_SUPPORT")
            if diagnostic["approved"] and path and len(path) > 1 and not observed["success"]:
                causes.append("SEQUENCE_NOT_QUALIFIED")
            if path is None:
                causes.append("REACHABILITY_FAILURE")
            if any("INTERFACE" in s["decision"].get("reason", "") for s in observed["trace"]):
                causes.append("INTERFACE_UNVERIFIED")
            if observed["executions"]:
                causes.append("PLAN_EXECUTION_FAILURE")
            if observed["executions"] == 0 or any(s["decision"]["action"] is None for s in observed["trace"]):
                causes.append("ABSTAIN")
        core.goal_horizon_remaining = goal["horizon"]
        restated = core.plan_goal(obs,goal["target_sensor"],sign,floor,observation_space=DEFAULT_OBSERVATION_SPACE)
        group = ("SUCCESS" if observed["success"] else "NO_REACHABLE_TRUE_EFFECT" if path is None else
                 "TRUE_EFFECT_WITH_ARCHIVED_AUTHORIZED_INITIAL_ACTION" if restated["action"] is not None else
                 "TRUE_EFFECT_TERMINAL_SUPPORTED_PREFIX_UNQUALIFIED" if matched_support_path is not None else
                 "TRUE_EFFECT_LIMITED_EVIDENCE")
        yield {"seed": row["seed"], "regime": row["regime"], "goal": goal, "group": group, "overlapping_causes": causes,
               "true_law": vars(spec), "true_initial_innovation": eval_hidden_law_m0(spec, obs),
               "archived_locked_model": None if node is None else node["model"], "archived_prediction": forecast,
               "learned_bidirectional": diagnostic["steering_map"], "learned_paths": candidates,
               "path_forecasts": known_paths, "oracle_shortest_path": path, "projected_archived_terminal_support": matched_support_path,
               "qualification": diagnostic["qualification_attempts"], "archived_trace": observed,
               "frozen_m01_choice_and_result": frozen, "archived_final_graph_policy_decision": restated}


def run(folder):
    ledger = json.loads((folder / "ledger.json").read_bytes())
    out = []
    for i, (name, expected) in enumerate(ledger.items()):
        path = folder / name
        raw = path.read_bytes()
        assert sha256(raw).hexdigest() == expected
        if i:  # the first case is the explicitly named same-seed failure replay
            out.extend(explain(json.loads(gzip.decompress(raw))))
    assert len(out) == 144 and sum(r["archived_trace"]["success"] for r in out) == 20
    assert sum(r["frozen_m01_choice_and_result"]["success"] for r in out) == 124
    return {"type": "EVALUATOR_ONLY_READ_ONLY", "input_ledger": ledger, "goals": out,
            "groups": dict(Counter(r["group"] for r in out)),
            "causes_overlap": dict(Counter(c for r in out for c in r["overlapping_causes"]))}


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("input", type=Path)
    arg.add_argument("out", type=Path)
    args = arg.parse_args()
    result = run(args.input)
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "forensics.json.gz").write_bytes(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))
    print(result["groups"], result["causes_overlap"])
