"""Prospective matched-arm WDG-01b development run in an isolated local lane."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import secrets
import subprocess
import time

from wdg01a.boundary import envelope, public_payload
from wdg01a.common import check, digest, encode
from wdg01a.sandbox import run_role
from .session import isolated

HERE = Path(__file__).resolve().parent
A = HERE.parent / "wdg01a"
SELF = "CORE_SELF_QUESTION"


def read(path):
    return json.loads(path.read_bytes())


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save(path, record):
    with path.open("xb") as handle:
        handle.write(encode(record)+b"\n")
        handle.flush()
        import os
        os.fsync(handle.fileno())


def inputs():
    return [*sorted(HERE.glob("*.py")), HERE/"design.json", HERE/"vendor/inquiry_core.py",
            A/"common.py", A/"boundary.py", A/"validation.py", A/"generator.py",
            A/"generator_worker.py", A/"sandbox.py"]


def identities():
    return {p.relative_to(HERE.parent).as_posix(): file_hash(p) for p in inputs()}


def role_sources(role, bundle=None):
    if role == "core":
        return {HERE/"core_role.py": "/wdg/main.py", HERE/"protocol.py": "/wdg/protocol.py",
                HERE/"vendor/inquiry_core.py": "/wdg/inquiry_core.py"}
    return {HERE/"world_role.py": "/wdg/main.py", A/"common.py": "/wdg/common.py",
            A/"validation.py": "/wdg/validation.py", bundle: "/vault/bundle.json"}


def reject_hidden_input():
    with isolated(role_sources("core")) as core:
        try:
            core.call({"op": "init", "secret_world": [1, 0]})
        except RuntimeError as exc:
            check("private or unknown fields" in str(exc), "unexpected failure for forbidden field")
            return "REJECTED_BEFORE_STATE_INITIALIZATION"
    raise ValueError("hidden data accepted")


def attest(decision, delivered, step):
    pre = decision["before"]
    raw = decision["decision"]
    check(raw["input"] == delivered and raw["step"] == step and raw["revision"] == pre["revision"]
          and raw["state_sha256"] == digest(pre), "question state does not match actual learner")
    for question in raw["questions"]:
        candidate = {k: question[k] for k in ("rule","key","local_side","predictions","evidence","score")}
        check(question["id"] == digest([raw["state_sha256"], step, candidate]) and
              question["observation"] == delivered and question["revision"] == pre["revision"] and
              question["predictions"][0] != question["predictions"][1] and question["score"] > 0
              and all(0 <= index < len(pre["samples"]) for index in
                      question["evidence"]["support_indices"]), "invented or malformed question")
    selected = decision["selected"]
    check(selected == max(raw["questions"], key=lambda q:q["score"], default=None), "selection score")
    if selected and raw["policy"] == "A":
        check(raw["effective"] == selected and raw["action"] == selected["rule"]["action"], "question not applied")
        check(all(value["state_sha256"] == raw["state_sha256"]
                  for value in decision["same_state_controls"].values()), "counterfactual state mismatch")


def episode(world, evaluator, arm, design):
    width = len(world["world"]["observations"][0])
    with isolated(role_sources("core")) as core:
        identity = core.call({"op": "init", "arm": arm, "width": width,
                              "sha": file_hash(HERE/"vendor/inquiry_core.py"), "seed": design["learner_seed"]})
        info = identity["result"]
        check(not info["private_visible"] and not info["state"].get("knowledge") and
              not info["state"].get("samples") and info["state"]["revision"] == 0, "cold start failure")
        identity = info
        metric, recorded, checkpoints = None, [], [info["state"]]
        cpu_start = 0
        total = design["warm"] + design["adaptive"]
        for step in range(total):
            request = evaluator.call({"op": "observe", "index": step})
            offered = request["result"]
            observed = public_payload(envelope({"observation": offered["observation"],
                                               "actions": [0, 1], "tick": step % 17}))["observation"]
            decision_rpc = {"op": "decide", "step": step, "observation": observed, "forced": offered["warm_action"]}
            reply = core.call(decision_rpc)
            decision = reply["result"]
            check(encode(decision["before"]) == encode(checkpoints[-1]), "snapshot or history substitution")
            action = decision["action"]
            check(type(action) is int and action in (0, 1), "invalid learner action")
            if offered["warm_action"] is not None:
                check(action == offered["warm_action"], "warm action changed")
            if arm != "STRONG_GENERAL_LEARNER":
                attest(decision, observed, step)
            next_obs = evaluator.call({"op":"feedback", "index":step, "action":action})["result"]["observation"]
            observed_next = public_payload(envelope({"observation": next_obs,
                              "actions": [0, 1], "tick": step % 17}))["observation"]
            feedback_rpc = {"op": "feedback", "step":step, "observation":observed_next}
            metric = core.call(feedback_rpc)
            update = metric["result"]
            if arm != "STRONG_GENERAL_LEARNER":
                check(digest(update["state"]) == update["feedback"]["post_state_sha256"], "invalid post-state")
            recorded.append({"before_observation": decision_rpc, "decision": decision,
                             "after_observation": feedback_rpc, "update": update["feedback"]})
            checkpoints.append(update["state"])
            if step+1 == design["warm"]:
                cpu_start = metric["cpu_ns"]
        contexts = evaluator.call({"op":"contexts"})["result"]
        response = core.call({"op":"replay_forecasts", "snapshots": checkpoints[design["warm"]:],
                              "contexts": contexts})
        check(metric is not None and response["result"][-1] == core.call(
            {"op":"predict","contexts":contexts})["result"], "restored live state reproduces different forecasts")
        forecasts = response["result"]
        return ({"identity": identity, "trace": recorded, "final_state": checkpoints[-1],
                 "contexts": contexts, "cpu_ns": response["cpu_ns"], "adaptive_cpu_ns": metric["cpu_ns"]-cpu_start,
                 "maxrss_kib": response["maxrss_kib"]},
                {"pre_post": forecasts, "final": forecasts[-1],
                 "contexts_sha256": digest(contexts), "trace_sha256": digest(recorded)})


def summarize(design, raw, lock, revealed):
    summary = {}
    for name, block in raw.items():
        summary[name] = {}
        r = revealed[name]["outcomes"]
        def score(predictions, key):
            errors = [(point - target)**2 for forecast, case in zip(predictions, r)
                      for point, target in zip(forecast["forecast"], case[key])]
            return sum(errors)/len(errors)
        for arm, evidence in block.items():
            prediction = lock["predictions"][name][arm]
            final = prediction["final"]
            observations = evidence["trace"][design["warm"]:]
            selected = [i for i, row in enumerate(observations) if row["decision"]["selected"]]
            used = [i for i in selected if observations[i]["update"].get("executed_question_id")]
            losses = [score(x, "conditional_mean") for x in prediction["pre_post"]]
            joint = sum([int(p>=.5) for p in x["forecast"]] == y["target"] for x,y in zip(final,r))
            state_counters = {"removed": 0, "replaced": 0, "action_only": 0}
            for row in observations:
                for control, x in row["decision"].get("same_state_controls",{}).items():
                    state_counters[control] += int(row["decision"]["action"] != x["action"])
            summary[name][arm] = {"loss": score(final,"conditional_mean"),
                                  "realized_loss":score(final,"target"), "exact_accuracy": joint/len(r),
                                  "question_steps": len(selected), "used_questions":len(used),
                                  "abstention_count": len(observations)-len(used) if arm==SELF else None,
                                  "actual_question_holdout_loss_gain": [losses[i]-losses[i+1] for i in used],
                                  "question_steps_with_no_heldout_gain": sum(losses[i] <= losses[i+1] for i in used),
                                  "same_state_action_changes":state_counters,
                                  "rule_revisions": evidence["final_state"]["revision"] if arm!="STRONG_GENERAL_LEARNER" else None,
                                  "reuse_changed_forecast":sum(row["forecast_changed_by_rule"] for row in final),
                                  "null_false_rules":len(evidence["final_state"].get("knowledge",{})) if name=="noise_null" else None,
                                  "cpu_ns":evidence["cpu_ns"], "adaptive_cpu_ns":evidence["adaptive_cpu_ns"],
                                  "maxrss_kib":evidence["maxrss_kib"]}
    informative = [w[0] for w in design["worlds"] if w[1] in ("LEARNABLE","RIVAL")]
    # The two rival worlds share a mechanism contrast and count together with equal total weight to each full world.
    cohorts = [["split"],["chain"],["rival_toggle","rival_trap"]]
    def aggregate(arm):
        return sum(sum(summary[n][arm]["loss"] for n in group)/len(group)
                   for group in cohorts)/len(cohorts)
    gains = {arm:aggregate(arm)-aggregate(SELF) for arm in design["arms"] if arm != SELF}
    rival = {}
    for arm in design["arms"]:
        a, b = (revealed[n]["outcomes"] for n in ("rival_toggle","rival_trap"))
        x, y = (lock["predictions"][n][arm]["final"] for n in ("rival_toggle","rival_trap"))
        cases = [(i,j) for i,s in enumerate(raw["rival_toggle"][arm]["contexts"])
                 for j,t in enumerate(raw["rival_trap"][arm]["contexts"])
                 if i == j and s == t and a[i]["target"] != b[j]["target"]]
        check(bool(cases), "non-discriminating rival suite")
        rival[arm] = {"cases":len(cases), "joint_accuracy":sum(
            [int(v>=.5) for v in x[i]["forecast"]] == a[i]["target"] and
            [int(v>=.5) for v in y[j]["forecast"]] == b[j]["target"] for i,j in cases)/len(cases)}
    criteria = design["criteria"]
    gates = {f"loss_vs_{arm}":gains[arm] >= criteria[key] for arm,key in (
        ("ACTION_ONLY","min_mean_loss_gain_vs_action_only"),
        ("QUESTION_REMOVED","min_mean_loss_gain_vs_removed"),
        ("RANDOM","min_mean_loss_gain_vs_random"),("EXTERNAL_QUESTION","min_mean_loss_gain_vs_external"))}
    gates["rival_discrimination"] = rival[SELF]["joint_accuracy"]-rival["ACTION_ONLY"]["joint_accuracy"] >= (
        criteria["min_rival_accuracy_gain_vs_action_only"])
    gates["same_state_action_effect"] = sum(summary[n][SELF]["same_state_action_changes"]["removed"]
                                           for n in informative) >= criteria["min_same_state_action_changes"]
    gates["null_guard"] = (summary["noise_null"][SELF]["null_false_rules"]-
                           summary["noise_null"]["ACTION_ONLY"]["null_false_rules"]
                           <= criteria["max_extra_null_false_rules"])
    origin_count = sum(summary[x][SELF]["used_questions"] for x in summary)
    return {"decision":"MEETS_DEV_CRITERIA_ONLY" if all(gates.values()) else
                       ("FALSIFIED_IN_DEVELOPMENT" if origin_count else "SCIENTIFIC_HOLD"),
            "gates":gates,"mean_gain_over_self_by_arm":gains,"runtime_question_events":origin_count,
            "fixed_fixture_results":summary,"paired_rival_discrimination":rival,
            "qualification":"EXECUTED_PINNED_GRAMMAR_ONLY","confirmation_runs":0}


def run(destination, design, precommit):
    started = time.monotonic()
    private = destination/"private"
    private.mkdir(mode=0o700)
    leak = reject_hidden_input()
    tables = run_role({A/"generator_worker.py":"/wdg/main.py", A/"generator.py":"/wdg/generator.py"},
                      {"generate":True})
    raw, preds, bundles, custodial, evaluator_resources = {}, {}, {}, {}, []
    for name, kind, seed in design["worlds"]:
        material = {"id":name,"world":tables["split" if kind=="NULL" else name],"kind":kind,"seed":seed}
        bundle = {"material":material,"seal":digest(material)}
        bundle_path = private/f"{name}.json"
        save(bundle_path, bundle)
        bundles[name] = bundle_path
        custodial[name] = bundle["seal"]
        raw[name], preds[name] = {}, {}
        with isolated(role_sources("evaluator",bundle_path)) as evaluator:
            identifier=evaluator.call({"op":"identify"})["result"]
            check(identifier["seal"] == bundle["seal"], "evaluator identity")
            for arm in design["arms"]:
                observation, forecasts = episode(material,evaluator,arm,design)
                check(observation["identity"]["mount_ns"] != identifier["mount_ns"] and
                      observation["identity"]["pid_ns"] != identifier["pid_ns"], "roles share isolation")
                raw[name][arm], preds[name][arm] = observation,forecasts
                save(private/f"training-{name}-{arm}.json", observation)
            stat=evaluator.call({"op":"identify"})
            evaluator_resources.append({"cpu_ns":stat["cpu_ns"],"maxrss_kib":stat["maxrss_kib"]})
    lock={"stage":"PREDICTIONS_FROZEN","preregistration_sha256":digest(precommit),
          "world_seals":custodial,"predictions":preds,"frozen_at":stamp()}
    seal=digest(lock)
    save(destination/"sealed_predictions.json",{"lock":lock,"sha256":seal})
    revealed={}
    for name,bundle in bundles.items():
        with isolated(role_sources("evaluator",bundle)) as evaluator:
            output=evaluator.call({"op":"reveal","sealed":lock,"sha":seal})
            result=output["result"]
            check(result["lock_sha256"]==seal and all(p["contexts_sha256"]==result["context_sha256"]
                  for p in preds[name].values()),"unbound result")
            revealed[name]=result
            evaluator_resources.append({"cpu_ns":output["cpu_ns"],"maxrss_kib":output["maxrss_kib"]})
    save(destination/"revealed.json",{"at":stamp(),"worlds":revealed})
    duration=time.monotonic()-started
    roles=[e for cohort in raw.values() for e in cohort.values()]+evaluator_resources
    resources={"wall_seconds":duration,"learner_cpu_seconds":sum(e["cpu_ns"] for e in roles[:-len(evaluator_resources)])/1e9,
               "evaluator_cpu_seconds":sum(e["cpu_ns"] for e in evaluator_resources)/1e9,
               "peak_role_rss_kib":max(e["maxrss_kib"] for e in roles),"kaggle_jobs":0,"codex_role_calls":0}
    check(duration <= design["limits"]["whole_run_wall_seconds"] and all(
          e["cpu_ns"] <= design["limits"]["per_role_cpu_seconds"]*1e9 and
          e["maxrss_kib"]<=design["limits"]["per_role_rss_kib"] for e in roles),"resource cap")
    return {"research":summarize(design,raw,lock,revealed),"resources":resources,"ingress_negative":leak,
            "prediction_lock_sha256":seal,"stage":"WDG01B_DEVELOPMENT_TESTED"}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--freeze",action="store_true")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.freeze:
        print(json.dumps({"code_sha256":identities(),"designed_at":stamp(),
                          "design_sha256":file_hash(HERE/"design.json")},indent=2))
        return
    check(args.output is not None,"fresh run output required")
    commit = subprocess.check_output(["git","show","HEAD:wdg01b/preregistered.json"])
    prereg=json.loads(commit)
    check(prereg["code_sha256"]==identities(), "running code does not match Git-frozen registration")
    args.output.mkdir(parents=True,exist_ok=False)
    save(args.output/"registration_readback.json",prereg)
    try:
        report=run(args.output, read(HERE/"design.json"), prereg)
    except BaseException as exc:
        save(args.output/"FAILED.json",{"type":type(exc).__name__,"reason":str(exc),
                                        "stage":"SCIENTIFIC_HOLD","at":stamp()})
        raise
    save(args.output/"summary.json",report)
    print(json.dumps({"ruling":report["research"]["decision"],"resources":report["resources"]}))


if __name__=="__main__":
    main()
