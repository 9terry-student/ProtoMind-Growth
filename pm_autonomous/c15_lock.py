"""Version 3 synthetic candidate and reconstructible decision contract."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter

from . import c15_v2 as old
from .c15_fixture import WORLD_IDS, make_world, stream
from .c15_spec import SPEC, SPEC_PATH, SPEC_SHA256
from .core import canonical, digest, load_json, once_write_json, sha_file


ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH_V3 = Path(__file__).with_name("c15_lock_spec.json")
DRAFT = load_json(SPEC_PATH_V3)
DRAFT_SHA256 = "3def8ef56b2ab882c12d4d9f97ddb215f0902cad6223fab10b2b58f83f1544af"
WORKER = Path(__file__).with_name("c15_lock_worker.py")
ARMS = old.T2_ARMS
NODES = ("A", "B", "C")
STATUSES = DRAFT["status_precedence"]
PRIMARY = {"full_r4": ("11",), "reuse_at_I1": ("01", "11"),
           "M_at_S1": ("01", "11"), "S_at_M1": ("10", "11"),
           **{key: ("11",) for key in SPEC["track2"]["thresholds"] if key.startswith(("full_", "C_"))}}
THREAD_KEYS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
LIMITS = DRAFT["budget"]


class ContractFailure(RuntimeError):
    def __init__(self, status, reason):
        self.status = status
        super().__init__(reason)


def select_state(states):
    return min(states, key=STATUSES.index, default="VALID_PASS")


def fault(code, affected=None):
    status = {
        "true_support": "INDETERMINATE_ELIGIBILITY", "zero_query_variance": "INDETERMINATE_ELIGIBILITY",
        "zero_track2_variance": "INDETERMINATE_ELIGIBILITY",
        "representation_collapse": "VALID_REJECT", "archive_shortage": "INDETERMINATE_ELIGIBILITY",
        "event_not_detected": "INDETERMINATE_ELIGIBILITY", "missing_external": "INDETERMINATE_MEASUREMENT",
        "meter_failure": "INDETERMINATE_MEASUREMENT", "missing_internal": "INTEGRITY_FAILURE",
        "archive_mismatch": "INTEGRITY_FAILURE", "oracle_leak": "INTEGRITY_FAILURE",
        "reload_mismatch": "INTEGRITY_FAILURE", "cpu_timeout": "BUDGET_FAILURE",
        "wall_timeout": "BUDGET_FAILURE", "unreceipted_restart": "UNKNOWN_OUTCOME",
    }[code]
    return {"code": code, "status": status, "affected": affected}


def budget_state(cpu, wall):
    hits = [fault(code) for code, actual, limit in (
        ("cpu_timeout", cpu, LIMITS["cpu_seconds"]), ("wall_timeout", wall, LIMITS["wall_seconds"])
    ) if actual > limit]
    return hits


def decide(units, issues=()):
    """Keep immutable observations and identify each dependent estimand."""
    if len(units) != len(WORLD_IDS) or [u["id"] for u in units] != list(WORLD_IDS):
        raise ValueError("invalid synthetic world roster")
    rules = SPEC["track1"]["thresholds"] | SPEC["track2"]["thresholds"]
    results = {}
    for name in PRIMARY:
        values = [u["primary"].get(name) for u in units]
        world_status = {}
        for unit, value in zip(units, values, strict=True):
            applicable = [i["status"] for i in [*unit["issues"], *issues]
                          if i["affected"] is None or name in i["affected"]]
            if value is None and not applicable:
                applicable.append("INDETERMINATE_MEASUREMENT")
            world_status[unit["id"]] = select_state(applicable)
        state = select_state(world_status.values())
        mean = math.fsum(values)/len(values) if state == "VALID_PASS" else None
        if mean is not None and mean < rules[name]:
            state = "VALID_REJECT"
        results[name] = {"status": state, "mean": mean, "threshold": rules[name],
                         "required_arms": PRIMARY[name], "world_status": world_status, "raw_world_values": values}
    secondary = {}
    effect_order = (("10", "00"), ("11", "01"), ("01", "00"), ("11", "10"), ("00", "01", "10", "11"))
    for name in ("r4", "full_minus_fixed", "post_A", "post_B", "post_C", "post_A_B_mean",
                 "B_revalidation", "C_preservation"):
        pairs = (("11", "fixed"),) if name == "full_minus_fixed" else effect_order
        results_for_name = []
        for arms in pairs:
            world_status, values = {}, {}
            alias = {("r4", ("11", "01")): "reuse_at_I1",
                     ("post_A_B_mean", ("11", "01")): "M_at_S1",
                     ("B_revalidation", ("11", "10")): "S_at_M1"}.get((name, arms))
            for unit in units:
                r4 = name in ("r4", "full_minus_fixed")
                scores = unit.get("effect_scores", {}).get("r4" if r4 else name, {})
                applicable = [i["status"] for i in [*unit["issues"], *issues]
                              if i["affected"] is None
                              or (r4 and i["code"] in ("true_support", "zero_query_variance"))
                              or (i["affected"] is not None and (name in i["affected"] or alias in i["affected"]))]
                reps = unit.get("failed_representation", [])
                if r4 and any(arm in reps for arm in arms):
                    applicable.append("VALID_REJECT")
                if not r4:
                    if any(i["code"] == "event_not_detected" for i in unit["issues"]):
                        applicable.append("INDETERMINATE_ELIGIBILITY")
                    if any(a[0] == "1" for a in arms) and any(
                            i["code"] == "archive_shortage" for i in unit["issues"]):
                        applicable.append("INDETERMINATE_ELIGIBILITY")
                selected = [scores.get(a) for a in arms]
                if None in selected and not applicable:
                    applicable.append("INDETERMINATE_MEASUREMENT")
                world_status[unit["id"]] = select_state(applicable)
                values[unit["id"]] = (None if None in selected else
                                      selected[0]-selected[1] if len(arms) == 2 else
                                      selected[3]-selected[1]-selected[2]+selected[0])
            state = select_state(world_status.values())
            results_for_name.append({"arms": arms, "status": state, "world_status": world_status, "worlds": values,
                                     "mean": math.fsum(values.values())/len(values) if state == "VALID_PASS" else None})
        secondary[name] = results_for_name
    return {"estimands": results, "secondary_effects": secondary,
            "status": select_state(result["status"] for result in results.values())}


def bindings():
    import numpy

    parent = ROOT / "research_snapshots/antigravity/hypotheses/preregistrations/H-P18-C15-DIAGNOSTIC-V2.json"
    files = [Path(__file__), WORKER, old.WORKER, Path(old.__file__), Path(__file__).with_name("core.py"),
             Path(__file__).with_name("c15_fixture.py"), Path(__file__).with_name("c15_spec.py"),
             Path(__file__).with_name("isolation.py"), ROOT / "docs/CYCLE15_V2_EXECUTION_KO.md",
             SPEC_PATH, SPEC_PATH_V3, ROOT / "docs/CYCLE15_V2_LOCK_CANDIDATE_KO.md", parent]
    files.extend(p for p in Path(__file__).parent.glob("c15_lock_*.py") if p != WORKER)
    files.extend(Path(__file__).parent / p for p in
                 ("__init__.py", "adapters/__init__.py", "adapters/base.py", "adapters/linux.py", "adapters/windows.py"))
    # Git's historical JSON may use CRLF in a Windows checkout. Hash the registered byte form.
    parent_hash = hashlib.sha256(parent.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    runtime = {"python": platform.python_version(), "numpy": numpy.__version__, "threads": 1}
    if (parent_hash != DRAFT["parent_sha256"] or sha_file(SPEC_PATH) != SPEC_SHA256
            or sha_file(SPEC_PATH_V3) != DRAFT_SHA256
            or DRAFT["legacy_spec_sha256"] != SPEC_SHA256 or runtime != DRAFT["runtime"]
            or DRAFT["scope"] != "SYNTHETIC_ONLY" or DRAFT["lock_status"] != "LOCK_PENDING"):
        raise ContractFailure("INTEGRITY_FAILURE", "source or runtime bind failed")
    return {"source_sha256": {p.relative_to(ROOT).as_posix(): sha_file(p) for p in files},
            "parent_registered_sha256": parent_hash, "runtime": runtime,
            "processor": platform.processor(), "system": platform.platform(),
            "tolerances": DRAFT["tolerances"], "worlds": list(WORLD_IDS)}


def execute(script, mode, packet, directory, meter):
    if script != WORKER or mode == "baseline":
        directory = meter.get("sandbox", directory)
    remaining = meter["deadline"] - time.perf_counter()
    if remaining <= 0:
        raise ContractFailure("BUDGET_FAILURE", "wall watchdog expired before worker launch")
    try:
        read_cpu = old.child_cpu_reader()
    except OSError as exc:
        raise ContractFailure("INDETERMINATE_MEASUREMENT", "worker CPU meter unavailable") from exc
    with subprocess.Popen(
        [sys.executable, "-I", "-S", "-B", str(script), mode],
        cwd=directory, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env={k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR", *THREAD_KEYS) if k in os.environ},
        encoding="utf-8",
    ) as worker:
        timeout = False
        try:
            stdout, stderr = worker.communicate(canonical(packet), timeout=remaining)
        except subprocess.TimeoutExpired:
            timeout = True
            worker.kill()
            stdout, stderr = worker.communicate()
        try:
            cpu = read_cpu(worker)
        except OSError as exc:
            if timeout:
                raise ContractFailure("BUDGET_FAILURE", "worker wall watchdog; CPU unavailable") from exc
            raise ContractFailure("INDETERMINATE_MEASUREMENT", "worker CPU meter failed") from exc
        meter["child_cpu"] += cpu
        meter["worker_counts"][mode] += 1
        if "worker_times" in meter:
            meter["worker_times"].append({"mode": mode, "cpu_seconds": cpu, "exit_code": worker.returncode})
    if timeout:
        raise ContractFailure("BUDGET_FAILURE", "worker wall watchdog killed process")
    if worker.returncode:
        raise ContractFailure("INTEGRITY_FAILURE", f"{mode} worker failed: {stderr[-2000:]}")
    if ("cpu_started" in meter and
            time.process_time() - meter["cpu_started"] + meter["child_cpu"] + meter["prior_cpu"] > LIMITS["cpu_seconds"]):
        raise ContractFailure("BUDGET_FAILURE", "CPU budget exceeded at worker boundary")
    return json.loads(stdout) if script == WORKER else json.loads(stdout)["data"]


def extra_queries(world, truth):
    d = DRAFT["ood"]
    rng = stream(world, d["rng_domain"])
    a, b, c = truth["coefficients"][4]
    ood, cells = [], []
    for i in range(120):
        axis, sign = i % 6, (-1 if i // 6 % 2 else 1)
        x = [rng.uniform(-1, 1) for _ in range(6)]
        x[axis] = sign * rng.uniform(*SPEC["track1"]["ood_magnitude"])
        z = math.fsum(v*w for v, w in zip(x, truth["axis"], strict=True))
        ood.append([x, a + b*z + c*z*z])
        cells.append(f"{axis}:{sign:+}")
    if len(Counter(cells)) != 12 or set(Counter(cells).values()) != {d["rows_per_cell"]}:
        raise ContractFailure("INTEGRITY_FAILURE", "unbalanced OOD")

    d = DRAFT["normal_regime"]
    rng = stream(world, d["rng_domain"])
    coefs = stream(world, "two/coefficients")
    a, _, b, _, gu, bd, cx, cu = [coefs.uniform(*SPEC["track2"][k]) for k in
                                  ("A_old", "A_new", "B_old", "B_new", "A_action",
                                   "B_direct", "C_state", "C_action")]
    normal = []
    for i in range(d["rows"]):
        x = [rng.uniform(-1, 1) for _ in range(4)]
        x[0] = rng.uniform(-d["abs_x0_max"], d["abs_x0_max"])
        av = a*x[0] + gu*x[3]
        normal.append([f"normal-query/{i:03}", x, [av, b*av+bd*x[1], cx*x[2]+cu*x[3]]])
    return ood, cells, normal


def detector(two, pre, recorded_archive=None):
    groups = dict(zip(("pre", "graph_validation", "archive_candidates", "old", "current"),
                      SPEC["track2"]["log_order"], strict=True))
    sequence = {}
    expected_rows = {"pre": "pre_rows", "graph_validation": "graph_validation_rows",
                     "archive_candidates": "archive_candidate_rows", "old": "recent_old_rows",
                     "current": "current_rows"}
    for key, prefix in groups.items():
        if len(two[key]) != SPEC["track2"][expected_rows[key]]:
            raise ContractFailure("INTEGRITY_FAILURE", "required detector observation rows missing or extra")
        for index, (row_id, x, observed) in enumerate(two[key]):
            if row_id != f"{prefix}/{index:03}" or row_id in sequence:
                raise ContractFailure("INTEGRITY_FAILURE", "source time sequence or identity mismatch")
            weights = pre["weights"][0]
            error = abs(weights[0] + weights[1]*x[0] + weights[2]*x[3] - observed[0])
            sequence[row_id] = {"sequence": len(sequence), "stage": prefix, "abs_A_error": error}
    threshold = SPEC["track2"]["event_threshold"]
    current_id = two["current"][0][0]
    archive = [r for r in two["archive_candidates"] if sequence[r[0]]["abs_A_error"] > threshold]
    if recorded_archive is not None and recorded_archive != [r[0] for r in archive]:
        raise ContractFailure("INTEGRITY_FAILURE", "archive receipt disagrees with complete original detector log")
    two["events"] = [current_id] if sequence[current_id]["abs_A_error"] > threshold else []
    two["archive"] = archive
    return {"reference_sha256": digest(pre), "archive_cutoff": sequence[current_id]["sequence"],
            "records": sequence, "archive_ids": [r[0] for r in archive], "events": two["events"]}


def save_state(directory, world, track, arm, phase, state):
    path = directory / f"{track}-{arm}-{phase}.json"
    once_write_json(path, {"schema": "pm_c15_checkpoint_candidate_3", "world": world,
                           "arm": arm, "phase": phase, "state": state})
    return sha_file(path)


def reload_state(directory, world, track, arm, phase, expected, packet, meter, mode=None):
    name = f"{track}-{arm}-{phase}.json"
    with tempfile.TemporaryDirectory(prefix="reload-", dir=directory.parent) as folder:
        dest = Path(folder)
        try:
            shutil.copyfile(directory / name, dest / name)
        except FileNotFoundError as exc:
            raise ContractFailure("INTEGRITY_FAILURE", "internal checkpoint missing") from exc
        return execute(WORKER, mode or track, {
            "expected_sha256": expected, "world": world, "arm": arm, "phase": phase, **packet
        }, dest, meter)


def verify_reload(expected, actual, abs_tol, rel_tol):
    if (expected.keys() != actual.keys()
            or any(len(expected[k]) != len(actual[k])
                   or any(not math.isclose(a, b, abs_tol=abs_tol, rel_tol=rel_tol)
                          for a, b in zip(expected[k], actual[k], strict=True)) for k in expected)):
        raise ContractFailure("INTEGRITY_FAILURE", "checkpoint reload disagrees with reference prediction")


def r4_eligibility(condition, labels):
    outcomes = []
    names = ["full_r4", "reuse_at_I1"]
    if condition is None or condition > SPEC["track1"]["max_condition"]:
        outcomes.append(fault("true_support", names))
    if len(set(labels)) == 1:
        outcomes.append(fault("zero_query_variance", names))
    return outcomes


def representation_failed(true_condition, learned_condition):
    limit = SPEC["track1"]["max_condition"]
    return true_condition is not None and true_condition <= limit and (
        learned_condition is None or learned_condition > limit)


def track1(world, raw, truth, directory, meter, hashes, issues):
    from .c15_worker import predict_one

    cfg = SPEC["track1"]
    query, cells, normal = extra_queries(world, truth)
    raw["query"] = query
    shuffle = list(range(120))
    stream(world, "one/intervention/candidate-v3").shuffle(shuffle)
    test = {"query1": old.features(query), "validation1": [old.features(r) for r in raw["validation"]],
            "shuffle": shuffle}
    support = raw["support"]
    condition = old.support_condition([math.fsum(x*w for x, w in zip(row, truth["axis"], strict=True))
                                       for row, _ in support])
    primary = ["full_r4", "reuse_at_I1"]
    labels = [y for _, y in query]
    issues.extend(r4_eligibility(condition, labels))
    results = {}
    for arm in old.T1_ARMS:
        frozen = execute(old.WORKER, "train-one", {"public": {k: raw[k] for k in ("phase1", "phase2")},
                         "arm": arm, "cfg": {"penalty": old.PENALTY, "steps": cfg["phase2_steps"],
                         "step_size": cfg["phase2_step_size"], "head_initial": cfg["head_initial"]}},
                         directory.parent, meter)
        name = f"one-{arm}-frozen.json"
        hashes[name] = save_state(directory, world, "one", arm, "frozen", frozen)
        adapted = reload_state(directory, world, "one", arm, "frozen", hashes[name],
                               {"support": support, "penalty": old.PENALTY}, meter, mode="adapt")
        if canonical({k: adapted[k] for k in frozen}) != canonical(frozen):
            raise ContractFailure("INTEGRITY_FAILURE", "R4 adapter changed frozen representation or heads")
        name = f"one-{arm}-adapted.json"
        hashes[name] = save_state(directory, world, "one", arm, "adapted", adapted)
        predicted = reload_state(directory, world, "one", arm, "adapted", hashes[name], test, meter)
        local = predict_one(adapted, test["query1"], test["validation1"], shuffle)
        for data in (local, predicted):
            data["validation"] = sum(data["validation"], [])
        verify_reload(local, predicted, DRAFT["tolerances"]["prediction_atol"],
                      DRAFT["tolerances"]["prediction_rtol"])
        hc = old.support_condition([math.fsum(x*w for x, w in zip(row, frozen["w"][0], strict=True))
                                    for row, _ in support])
        collapsed = representation_failed(condition, hc)
        if collapsed and arm in ("01", "11"):
            issues.append(fault("representation_collapse", primary if arm == "11" else ["reuse_at_I1"]))
        errors = {cell: math.fsum((y-p)**2 for y, p, k in zip(labels, predicted["r4"], cells, strict=True)
                                  if k == cell) for cell in sorted(set(cells))}
        validation = [predicted["validation"][i:i+40] for i in range(0, 120, 40)]
        compression = old.losses_and_size(adapted, raw["validation"], validation,
                                          0 if arm == "fixed" else 1 if arm[1] == "1" else 3)
        results[arm] = {"r4": old.r2(labels, predicted["r4"]), "representation_failed": collapsed,
                        "learned_condition": hc, "cell_sse": errors,
                        "remove": old.r2(labels, predicted["remove"]), "shuffle": old.r2(labels, predicted["shuffle"]),
                        "validation": [old.r2([y for _, y in rows], p) for rows, p in
                                       zip(raw["validation"], validation, strict=True)],
                        "compression": compression, "predictions": {**predicted, "validation": validation}}
    for result in results.values():
        result["compression"]["vs_00_equal_error"] = (
            abs(result["compression"]["rmse"] - results["00"]["compression"]["rmse"]) <= cfg["compression_rmse_tolerance"])
    return {"arms": results, "truth_condition": condition, "ood": query, "cells": cells}, normal


def track2(world, raw, normal, directory, meter, hashes, issues):
    from .c15_worker import predict_two

    cfg = SPEC["track2"]
    pre = execute(old.WORKER, "reference", {
        "public": {k: raw[k] for k in ("pre", "graph_validation")},
        "cfg": {"penalty": old.PENALTY, "edge_penalty": cfg["graph_edge_penalty"]},
    }, directory.parent, meter)
    detected = detector(raw, pre)
    active = bool(raw["events"])
    shortage = len(raw["archive"]) < cfg["replay_rows"]
    track_metrics = [key for key in PRIMARY if key not in ("full_r4", "reuse_at_I1")]
    if not active:
        issues.append(fault("event_not_detected", track_metrics))
    if active and shortage:
        issues.append(fault("archive_shortage", track_metrics))
    post_rows, c_rows = raw["query"], raw["c_query"]
    for index, node in enumerate(NODES):
        source = c_rows if node == "C" else post_rows
        if len({r[2][index] for r in source}) == 1:
            affected = [f"full_post_{node}", f"full_change_{node}", f"post_{node}"]
            if node in ("A", "B"):
                affected += ["M_at_S1", "post_A_B_mean"]
            issues.append(fault("zero_track2_variance", affected))
    test = {"query2": old.features(post_rows + normal), "query_c": old.features(c_rows + normal)}
    gates = [True]*3
    result = {}
    for arm in ARMS:
        trace, before, after = {}, {**pre, "gates": gates}, None
        if arm in ARMS[:4] and active and shortage and arm[0] == "1":
            result[arm] = {"trace": {"status": "INDETERMINATE_ELIGIBILITY", "reason": "archive_shortage"}}
            continue
        if arm in ARMS[:4]:
            selector = (old.selector_packet(raw, arm, graph_child=1 if pre["parent"] == 0 else None)
                        if arm[1] == "1" else old.selector_packet(raw, arm))
            selected = execute(old.WORKER, "select-two", selector, directory.parent, meter)
            if selected != (selector["ordered_candidates"][:selector["target_limit"]] if active else []):
                raise ContractFailure("INTEGRITY_FAILURE", "selector result does not implement its allowed packet")
            packet = old.track2_packet(raw, pre, arm, selected)
            trained = execute(old.WORKER, "train-two", packet, directory.parent, meter)
            after = {**trained["post"], "gates": gates}
            trace = trained["trace"]
            expected_replay = raw["archive"][-cfg["replay_rows"]:] if active and arm[0] == "1" else []
            n_recent = cfg["recent_old_rows"] - len(expected_replay)
            fits = raw["old"][-n_recent:] + expected_replay + raw["current"] if active else []
            expected = (selected, selected, 32 if active else 0, 3,
                        [row[0] for row in fits], [row[0] for row in expected_replay])
            if (trace["selected"], trace["validated"], trace["fit_rows_per_target"], trace["fit_feature_columns"],
                    trace["fit_ids"], trace["replay"]) != expected or len(selected) != (2 if active else 0):
                raise ContractFailure("INTEGRITY_FAILURE", "factorial arm budget or fit rows mismatch")
            trace.update({"selector_packet": selector, "fit_packet_fields": sorted(packet["public"]),
                          "validation_ids": [r[0] for r in raw["validation"]] if active else []})
        elif arm == "retirement":
            timeline = raw["old"] + raw["current"]
            fits = []
            for end in range(DRAFT["retirement"]["window_rows"], len(timeline)+1,
                             DRAFT["retirement"]["segment_rows"]):
                window = timeline[end-24:end]
                fit = execute(WORKER, "baseline", {"arm": arm, "recent": window[:16], "current": window[16:],
                              "parent": pre["parent"], "penalty": old.PENALTY, "margin": cfg["validation_margin"]},
                              directory.parent, meter)
                fits.append(fit)
            pre_fit, post_fit = fits
            before, after = ({**r["state"], "gates": r["gates"]} for r in fits)
            trace = {**post_fit["trace"], "prior_boundary": pre_fit["trace"], "segment_ends": [24, 32],
                     "scheduled_ridge_calls": sum(r["trace"]["fit_calls"] for r in fits)}
        elif active:
            # Each V2 pre row contains all three rule observations, establishing co-occurrence.
            cooccurring = [i for i in range(3) if all(len(r[2]) > i for r in raw["pre"])]
            fit = execute(WORKER, "baseline", {"arm": arm, "current": raw["current"],
                          "validation": raw["validation"], "cooccurring": cooccurring,
                          "penalty": old.PENALTY, "margin": cfg["validation_margin"],
                          "edge_penalty": cfg["graph_edge_penalty"]}, directory.parent, meter)
            after, trace = {**fit["state"], "gates": fit["gates"]}, fit["trace"]
            trace["cooccurrence_source_ids"] = [r[0] for r in raw["pre"]]
            trace.update({"invalidation_event": raw["events"][0], "fit_boundary": raw["current"][-1][0],
                          "gate_source_ids": [r[0] for r in raw["validation"]]})
        else:
            after = before
        trace["reference_sha256"] = detected["reference_sha256"]
        trace["archive_cutoff"] = detected["archive_cutoff"]
        trace["pre_parent"] = before["parent"]
        trace["post_parent"] = after["parent"]
        trace["events"] = raw["events"]
        trace["c_retained"] = before["weights"][2] == after["weights"][2] and before["gates"][2] == after["gates"][2]
        result[arm] = {"trace": trace, "prediction": {}, "normal": {}, "post_regime": {"strata": {}}}
        for phase, state in (("pre", before), ("post", after)):
            name = f"two-{arm}-{phase}.json"
            hashes[name] = save_state(directory, world, "two", arm, phase, state)
            trace[f"{phase}_sha256"] = hashes[name]
            pred = reload_state(directory, world, "two", arm, phase, hashes[name], test, meter)
            verify_reload(predict_two(state, test["query2"], test["query_c"]), pred,
                          DRAFT["tolerances"]["prediction_atol"], DRAFT["tolerances"]["prediction_rtol"])
            obs = post_rows + normal
            w, parent = state["weights"][1], state["parent"]
            pred["B_direct"] = [w[0] + w[1]*x[1] + (w[2]*y[parent] if parent != -1 else 0) for _, x, y in obs]
            result[arm]["prediction"][phase] = pred
            for regime, rows, cs, is_normal in (("normal", normal, normal, True),
                                                  ("post_regime", post_rows, c_rows, False)):
                y = {k: [v[i] for _, _, v in rows] for i, k in enumerate(NODES[:2])}
                y["C"], y["B_direct"] = [v[2] for _, _, v in cs], y["B"]
                scored = {k: old.r2(target, pred[k][-len(target):] if is_normal else pred[k][:len(target)])
                          for k, target in y.items()}
                result[arm][regime][phase] = scored
                if not is_normal:
                    size = cfg["query_rows"] // cfg["query_strata"]
                    result[arm][regime]["strata"][phase] = {
                        n: [old.r2(y[n][start:start+size], pred[n][start:start+size])
                            for start in range(0, len(rows), size)] for n in ("A", "B")}
        for regime in ("normal", "post_regime"):
            values = result[arm][regime]
            values["change"] = {k: values["post"][k] - values["pre"][k]
                                if None not in (values["post"][k], values["pre"][k]) else None
                                for k in values["pre"]}
        result[arm]["normal"]["degradation"] = {
            k: -v if v is not None else None for k, v in result[arm]["normal"]["change"].items()}
        changed = [NODES[i] for i in range(3) if before["weights"][i] != after["weights"][i]
                   or before["gates"][i] != after["gates"][i] or (i == 1 and before["parent"] != after["parent"])]
        trace["changed_in_shared_normal_scope"] = changed
        trace["unnecessary_C_change"] = "C" in changed
        trace["stale_A"] = int("A" not in changed)
    contrasts = {}
    if "post_regime" in result["11"]:
        for arm in ("retirement", "purge"):
            contrasts[arm] = {}
            for regime in ("normal", "post_regime"):
                contrasts[arm][regime] = {}
                for measure in ("post", "change"):
                    a, b = (result[policy][regime][measure] for policy in ("11", arm))
                    contrasts[arm][regime][measure] = {
                        node: a[node]-b[node] if None not in (a[node], b[node]) else None for node in a}
    return {"arms": result, "normal_queries": normal, "post_queries": post_rows,
            "post_C_queries": c_rows, "detector": detected, "full_minus_baselines": contrasts}


def measure_unit(world, directory, meter):
    raw, truth = make_world(world)
    input_sha256 = digest((raw, truth))
    directory.mkdir()
    hashes, issues = {}, []
    one, normal = track1(world, raw["one"], truth, directory, meter, hashes, issues)
    two = track2(world, raw["two"], normal, directory, meter, hashes, issues)
    r4 = {arm: v["r4"] for arm, v in one["arms"].items()}
    effect = {"r4": r4, **{key: {} for key in (
        "post_A", "post_B", "post_C", "post_A_B_mean", "B_revalidation", "C_preservation")}}
    scores = {"full_r4": r4["11"], "reuse_at_I1": r4["11"]-r4["01"]
              if None not in (r4["11"], r4["01"]) else None}
    for arm, outcome in two["arms"].items():
        if arm not in ARMS[:4] or "post_regime" not in outcome:
            continue
        post = outcome["post_regime"]["post"]
        for node in NODES:
            effect[f"post_{node}"][arm] = post[node]
        effect["post_A_B_mean"][arm] = (post["A"] + post["B"])/2 if None not in (post["A"], post["B"]) else None
        effect["B_revalidation"][arm] = int(1 in outcome["trace"]["validated"])
        effect["C_preservation"][arm] = int(outcome["trace"]["c_retained"])
    for key, stat, a, b in (("M_at_S1", "post_A_B_mean", "11", "01"), ("S_at_M1", "B_revalidation", "11", "10")):
        vals = effect[stat]
        scores[key] = vals[a] - vals[b] if None not in (vals.get(a), vals.get(b)) else None
    full = two["arms"]["11"]
    if "post_regime" in full:
        scores["C_preservation"] = effect["C_preservation"]["11"]
        for moment in ("post", "change"):
            scores.update({f"full_{moment}_{k}": full["post_regime"][moment][k] for k in NODES})
    return {"id": world, "primary": scores, "issues": issues, "checkpoints": hashes,
            "source_world_sha256": input_sha256,
            "failed_representation": [arm for arm, v in one["arms"].items() if v["representation_failed"]],
            "effect_scores": effect, "one": one, "two": two}


def audit_manifest(path, receipt):
    ids = receipt["worlds"]
    count = {"SYNTHETIC_PAUSED": LIMITS["pause_after_world"], "SYNTHETIC_COMPLETE": len(WORLD_IDS)}.get(receipt["status"])
    if count is None or ids != list(WORLD_IDS[:count]):
        raise ContractFailure("INTEGRITY_FAILURE", "invalid completed world order")
    expected = {"INTENT.json"}
    for world in ids:
        unit_path = path / world / "UNIT.json"
        expected.add(f"{world}/UNIT.json")
        if not unit_path.is_file() or sha_file(unit_path) != receipt["files"].get(f"{world}/UNIT.json"):
            raise ContractFailure("INTEGRITY_FAILURE", "missing or changed world unit")
        unit = load_json(unit_path)
        if unit["id"] != world or unit["source_world_sha256"] != digest(make_world(world)):
            raise ContractFailure("INTEGRITY_FAILURE", "source world binding mismatch")
        if set(unit["two"]["arms"]) != set(ARMS):
            raise ContractFailure("INTEGRITY_FAILURE", "missing or unknown Track 2 arm")
        omitted = {a for a, arm in unit["two"]["arms"].items() if "post_regime" not in arm}
        allowed = {"10", "11"} if any(i["code"] == "archive_shortage" for i in unit["issues"]) else set()
        if omitted != allowed:
            raise ContractFailure("INTEGRITY_FAILURE", "unexpected checkpoint omission")
        needed = {f"one-{arm}-{phase}.json" for arm in old.T1_ARMS for phase in ("frozen", "adapted")}
        needed |= {f"two-{arm}-{phase}.json" for arm, data in unit["two"]["arms"].items()
                   if "post_regime" in data for phase in ("pre", "post")}
        if set(unit["checkpoints"]) != needed:
            raise ContractFailure("INTEGRITY_FAILURE", "world checkpoint list incomplete")
        for name, checksum in unit["checkpoints"].items():
            rel = f"{world}/{name}"
            expected.add(rel)
            if receipt["files"].get(rel) != checksum:
                raise ContractFailure("INTEGRITY_FAILURE", "unit/checkpoint digest unbound")
    if receipt["status"] == "SYNTHETIC_COMPLETE":
        expected.add("DECISION.json")
    if set(receipt["files"]) != expected:
        raise ContractFailure("INTEGRITY_FAILURE", "receipt fixed file list mismatch")
    for filename in expected:
        entry = path / filename
        if not entry.is_file() or not entry.resolve().is_relative_to(path.resolve()) or sha_file(entry) != receipt["files"][filename]:
            raise ContractFailure("INTEGRITY_FAILURE", f"missing or changed required artifact: {filename}")


def candidate_inner(path, action, contract, previous, meter):
    deadline = time.perf_counter() + max(0, LIMITS["wall_seconds"] - previous.get("wall_seconds", 0))
    if contract != bindings():
        raise ContractFailure("INTEGRITY_FAILURE", "supervisor binding changed before launch")
    meter["deadline"] = deadline
    units, files = [], {"INTENT.json": sha_file(path / "INTENT.json")}
    if action == "resume":
        prior = load_json(path / "PAUSED.json")
        audit_manifest(path, prior)
        if len(prior["worlds"]) != LIMITS["pause_after_world"]:
            raise ContractFailure("INTEGRITY_FAILURE", "invalid pause world boundary")
        units = [load_json(path / world / "UNIT.json") for world in prior["worlds"]]
        files = prior["files"].copy()
    stop = LIMITS["pause_after_world"] if action == "pause" else len(WORLD_IDS)
    with tempfile.TemporaryDirectory(prefix="pm-c15-candidate-worker-") as empty:
        meter["sandbox"] = Path(empty)
        for world in WORLD_IDS[len(units):stop]:
            unit = measure_unit(world, path / world, meter)
            units.append(unit)
            unit_path = path / world / "UNIT.json"
            once_write_json(unit_path, unit)
            files[f"{world}/UNIT.json"] = sha_file(unit_path)
            files.update({f"{world}/{name}": checksum for name, checksum in unit["checkpoints"].items()})
    status, name = "SYNTHETIC_PAUSED", "PAUSED.json"
    if action != "pause":
        once_write_json(path / "DECISION.json", decide(units))
        files["DECISION.json"] = sha_file(path / "DECISION.json")
        status, name = "SYNTHETIC_COMPLETE", "COMPLETE.json"
    if contract != bindings():
        raise ContractFailure("INTEGRITY_FAILURE", "source binding changed during candidate run")
    receipt = {"status": status, "worlds": [u["id"] for u in units], "files": files,
               "bindings": digest(contract), "worker_cpu_seconds": meter["child_cpu"],
               "worker_invocations": meter["worker_counts"], "worker_times": meter["worker_times"],
               "official_execution_authorized": False}
    audit_manifest(path, receipt)
    once_write_json(path / name, receipt)
    return receipt


def safe_output(path):
    temp = Path(tempfile.gettempdir()).resolve()
    path = Path(path).resolve()
    if path.parent != temp or not path.name.startswith("pm-c15-lock-synthetic-"):
        raise ValueError("candidate output must be a direct, named child of the system temporary directory")
    return path


def check_worker_evidence(path, receipt, receipt_name, meter, worlds):
    expected = Counter()
    for world in worlds:
        unit = load_json(path / world / "UNIT.json")
        issues = {i["code"] for i in unit["issues"]}
        missing = 2 if "archive_shortage" in issues else 0
        expected.update({"train-one": 5, "one": 5, "adapt": 5, "reference": 1, "select-two": 4-missing,
                         "train-two": 4-missing, "two": 12-2*missing,
                         "baseline": 2 + ("event_not_detected" not in issues)})
    observed = Counter(w["mode"] for w in receipt["worker_times"])
    if (observed != expected or observed != receipt["worker_invocations"]
            or any(type(w["cpu_seconds"]) not in (int, float) or not math.isfinite(w["cpu_seconds"])
                   or w["cpu_seconds"] < 0 or w["exit_code"] != 0 for w in receipt["worker_times"])
            or not math.isclose(receipt["worker_cpu_seconds"], math.fsum(w["cpu_seconds"] for w in receipt["worker_times"]),
                                abs_tol=1e-9, rel_tol=1e-10)
            or meter["segment_direct_worker_cpu"] != receipt["worker_cpu_seconds"]
            or meter["receipt_name"] != receipt_name or meter["stdout_sha256"] != meter["receipt_sha256"]):
        raise ContractFailure("INTEGRITY_FAILURE", "worker counts, CPU evidence, or supervisor binding disagree")


def check_meter(meter, prior=None):
    seconds = [meter.get(k) for k in ("segment_supervisor_cpu", "segment_os_child_cpu",
                                     "segment_direct_worker_cpu", "cpu_seconds", "wall_seconds")]
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in seconds):
        raise ContractFailure("INTEGRITY_FAILURE", "invalid or nonfinite meter values")
    sup, inner, workers, cumulative, wall = seconds
    method = meter.get("cpu_method")
    if method == "GetProcessTimes inner + direct worker times":
        segment = sup + inner + workers
    elif method == "RUSAGE_CHILDREN subtree" and inner + 1e-6 >= workers:
        segment = sup + inner
    else:
        raise ContractFailure("INTEGRITY_FAILURE", "unknown CPU method or child meter disagreement")
    if (not math.isclose(cumulative, segment + (prior["cpu_seconds"] if prior else 0), abs_tol=1e-8)
            or (prior and (wall < prior["wall_seconds"] or method != prior["cpu_method"]))
            or meter["exit_code"] != 0 or meter["issues"]):
        raise ContractFailure("INTEGRITY_FAILURE", "cumulative CPU/wall receipt disagreement")
    if budget_state(cumulative, wall):
        raise ContractFailure("BUDGET_FAILURE", "audited terminal meter exceeds budget")


def supervise(path, action, trusted_pause_sha256=None):
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    path = safe_output(path)
    for key in THREAD_KEYS:
        os.environ[key] = "1"
    prior, pause_anchor = {}, None
    if action == "resume":
        if (path / "RESUME.json").exists() or (path / "COMPLETE.json").exists():
            raise ContractFailure("UNKNOWN_OUTCOME", "already claimed or completed; retain all receipts")
        if not (path / "METER-PAUSE.json").is_file():
            raise ContractFailure("UNKNOWN_OUTCOME", "no sealed pause receipt; preserve partial evidence")
        try:
            prior = load_json(path / "METER-PAUSE.json")
            if (prior["status"] != "SYNTHETIC_PAUSED" or not (path / "PAUSED.json").is_file()
                    or prior["receipt_sha256"] != sha_file(path / "PAUSED.json")):
                raise ContractFailure("INTEGRITY_FAILURE", "pause receipt trust binding failed")
            pause_anchor = sha_file(path / "METER-PAUSE.json")
            if trusted_pause_sha256 != pause_anchor:
                raise ContractFailure("INTEGRITY_FAILURE", "resume requires an independently retained pause meter digest")
            check_meter(prior)
            paused = load_json(path / "PAUSED.json")
            audit_manifest(path, paused)
            check_worker_evidence(path, paused, "PAUSED.json", prior, paused["worlds"])
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            raise ContractFailure("INTEGRITY_FAILURE", "malformed pause evidence; original files retained") from exc
    elif path.exists():
        raise ContractFailure("UNKNOWN_OUTCOME", "existing synthetic path; inspect receipts before taking action")
    contract = bindings()
    if action == "resume":
        if load_json(path / "INTENT.json") != contract:
            raise ContractFailure("INTEGRITY_FAILURE", "resume runtime, source, or spec changed")
        once_write_json(path / "RESUME.json", {"meter_pause_sha256": pause_anchor,
                                             "pause_sha256": prior["receipt_sha256"],
                                             "intent_sha256": sha_file(path / "INTENT.json")})
    else:
        path.mkdir()
        once_write_json(path / "INTENT.json", contract)

    fault_state, reason, os_cpu = None, None, None
    process_exit, output, errors, receipt = None, "", "", None
    try:
        read_cpu = old.child_cpu_reader()
        remaining = LIMITS["wall_seconds"] - prior.get("wall_seconds", 0) - (time.perf_counter()-start_wall)
        if remaining <= 0:
            raise ContractFailure("BUDGET_FAILURE", "no elapsed budget for candidate segment")
        with subprocess.Popen([sys.executable, "-B", "-m", "pm_autonomous.c15_lock", str(path), action, "--inner"],
                              cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              encoding="utf-8", env=os.environ.copy()) as child:
            try:
                output, errors = child.communicate(canonical({"bindings": contract, "previous": prior}),
                                                  timeout=remaining)
            except subprocess.TimeoutExpired:
                child.kill()
                output, errors = child.communicate()
                fault_state, reason = "BUDGET_FAILURE", "external elapsed watchdog expired"
            process_exit = child.returncode
            try:
                os_cpu = read_cpu(child)
            except OSError as exc:
                fault_state = select_state([s for s in (fault_state, "INDETERMINATE_MEASUREMENT") if s])
                reason = f"{reason or ''} OS process CPU unavailable: {exc}".strip()
    except OSError as exc:
        fault_state, reason = "INDETERMINATE_MEASUREMENT", f"supervisor launch or meter failure: {exc}"
    except ContractFailure as exc:
        fault_state, reason = exc.status, str(exc)

    receipt_name = "PAUSED.json" if action == "pause" else "COMPLETE.json"
    receipt_sha, worker_cpu = None, None
    if process_exit == 0:
        try:
            receipt = load_json(path / receipt_name)
            if receipt["bindings"] != digest(contract):
                raise ContractFailure("INTEGRITY_FAILURE", "receipt does not bind the supervisor contract")
            audit_manifest(path, receipt)
            if (not math.isclose(receipt["worker_cpu_seconds"], math.fsum(w["cpu_seconds"] for w in receipt["worker_times"]),
                                 abs_tol=1e-9, rel_tol=1e-10)
                    or Counter(w["mode"] for w in receipt["worker_times"]) != receipt["worker_invocations"]
                    or any(w["cpu_seconds"] < 0 or w["exit_code"] != 0 for w in receipt["worker_times"])):
                raise ContractFailure("INTEGRITY_FAILURE", "worker CPU receipt disagreement")
            receipt_sha, worker_cpu = sha_file(path / receipt_name), receipt["worker_cpu_seconds"]
        except (OSError, ValueError, KeyError, ContractFailure) as exc:
            fault_state, reason = "INTEGRITY_FAILURE", f"terminal audit: {exc}"
    elif process_exit and not fault_state:
        if (path / "INNER-FAILURE.json").is_file():
            receipt_name = "INNER-FAILURE.json"
            failure = load_json(path / receipt_name)
            fault_state, reason = failure["status"], failure["reason"]
            worker_cpu, receipt_sha = failure.get("worker_cpu_seconds"), sha_file(path / receipt_name)
        else:
            fault_state, reason = "UNKNOWN_OUTCOME", "candidate stopped without an inner receipt"

    # POSIX RUSAGE_CHILDREN includes the inner process's reaped workers. Windows
    # GetProcessTimes reports the inner process alone and needs per-worker receipts.
    parent_cpu = time.process_time() - start_cpu
    wall = time.perf_counter() - start_wall + prior.get("wall_seconds", 0)
    measured = None if os_cpu is None or (os.name == "nt" and worker_cpu is None) else (
        parent_cpu + os_cpu + (worker_cpu if os.name == "nt" else 0))
    cumulative = None if measured is None else prior.get("cpu_seconds", 0) + measured
    watchdog_issues = budget_state(cumulative or 0, wall)
    if watchdog_issues:
        fault_state = select_state([i["status"] for i in watchdog_issues] + ([fault_state] if fault_state else []))
    report = {"status": fault_state or receipt["status"], "reason": reason,
              "issues": watchdog_issues, "wall_seconds": wall, "cpu_seconds": cumulative,
              "segment_supervisor_cpu": parent_cpu, "segment_os_child_cpu": os_cpu,
              "segment_direct_worker_cpu": worker_cpu,
              "cpu_method": "GetProcessTimes inner + direct worker times" if os.name == "nt" else "RUSAGE_CHILDREN subtree",
              "receipt_sha256": receipt_sha, "receipt_name": receipt_name,
              "previous_meter_sha256": pause_anchor, "exit_code": process_exit, "inner_stderr": errors[-2500:],
              "stdout_sha256": hashlib.sha256(output.encode()).hexdigest(),
              "official_execution_authorized": False}
    once_write_json(path / ("METER-PAUSE.json" if action == "pause" else "METER-FINAL.json"), report)
    return report


def audit_result(path, trusted_terminal_sha256=None):
    """Resolve the runtime envelope and reconstruct the scientific verdict from world units."""
    try:
        return _audit_result(path, trusted_terminal_sha256)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        raise ContractFailure("INTEGRITY_FAILURE", f"invalid or missing audit evidence: {exc}") from exc


def _audit_result(path, trusted_terminal_sha256):
    if not (path / "METER-FINAL.json").is_file():
        eligibility = "missing_external" if (path / "COMPLETE.json").is_file() else "unreceipted_restart"
        return {"status": fault(eligibility)["status"], "issue": eligibility}
    outer = path / "METER-FINAL.json"
    if trusted_terminal_sha256 is not None and sha_file(outer) != trusted_terminal_sha256:
        raise ContractFailure("INTEGRITY_FAILURE", "external meter trust anchor mismatch")
    report = load_json(outer)
    if report["status"] != "SYNTHETIC_COMPLETE":
        if (report["status"] not in STATUSES
                or report["receipt_name"] not in ("PAUSED.json", "COMPLETE.json", "INNER-FAILURE.json")):
            raise ContractFailure("INTEGRITY_FAILURE", "invalid outer failure receipt")
        if report["receipt_sha256"] is not None:
            observed = path / report["receipt_name"]
            if not observed.is_file() or sha_file(observed) != report["receipt_sha256"]:
                raise ContractFailure("INTEGRITY_FAILURE", "failure evidence missing or changed")
        return {"status": report["status"], "meter": report}
    receipt_path = path / "COMPLETE.json"
    if not receipt_path.is_file() or sha_file(receipt_path) != report["receipt_sha256"]:
        raise ContractFailure("INTEGRITY_FAILURE", "internal terminal receipt missing or changed")
    receipt = load_json(receipt_path)
    pause_anchor = report["previous_meter_sha256"]
    prior = None
    if pause_anchor is not None:
        pause_path, resume_path = path / "METER-PAUSE.json", path / "RESUME.json"
        if not pause_path.is_file():
            return {"status": "INDETERMINATE_MEASUREMENT", "issue": "missing_external_pause_meter"}
        if sha_file(pause_path) != pause_anchor or not resume_path.is_file():
            raise ContractFailure("INTEGRITY_FAILURE", "missing or changed resume chain")
        prior, resumed = load_json(pause_path), load_json(resume_path)
        pause_path = path / "PAUSED.json"
        if not pause_path.is_file() or prior["receipt_sha256"] != sha_file(pause_path):
            raise ContractFailure("INTEGRITY_FAILURE", "pause receipt is not bound to external meter")
        pause = load_json(pause_path)
        audit_manifest(path, pause)
        if (prior["status"] != "SYNTHETIC_PAUSED" or pause["bindings"] != receipt["bindings"]
                or any(receipt["files"].get(n) != h for n, h in pause["files"].items())
                or resumed != {"meter_pause_sha256": pause_anchor, "pause_sha256": prior["receipt_sha256"],
                               "intent_sha256": receipt["files"]["INTENT.json"]}):
            raise ContractFailure("INTEGRITY_FAILURE", "resume does not preserve the paused evidence")
        check_meter(prior)
        check_worker_evidence(path, pause, "PAUSED.json", prior, pause["worlds"])
    elif (path / "RESUME.json").exists() or (path / "PAUSED.json").exists():
        raise ContractFailure("INTEGRITY_FAILURE", "resume linkage missing")
    audit_manifest(path, receipt)
    if receipt["bindings"] != digest(load_json(path / "INTENT.json")):
        raise ContractFailure("INTEGRITY_FAILURE", "terminal intent binding mismatch")
    check_meter(report, prior)
    check_worker_evidence(path, receipt, "COMPLETE.json", report, receipt["worlds"][len(pause["worlds"]) if prior else 0:])
    units = [load_json(path / w / "UNIT.json") for w in WORLD_IDS]
    decision = decide(units)
    if canonical(decision) != canonical(load_json(path / "DECISION.json")):
        raise ContractFailure("INTEGRITY_FAILURE", "decision cannot be reconstructed from immutable units")
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("action", choices=("fresh", "pause", "resume"))
    parser.add_argument("--pause-anchor", help="Previously observed SHA-256 of the external pause meter receipt")
    parser.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    path = safe_output(args.path)
    if args.inner:
        request = json.load(sys.stdin)
        meter = {"child_cpu": 0, "worker_counts": Counter(), "worker_times": [],
                 "cpu_started": time.process_time(), "prior_cpu": request["previous"].get("cpu_seconds", 0)}
        try:
            if load_json(path / "INTENT.json") != request["bindings"] or any(os.environ.get(k) != "1" for k in THREAD_KEYS):
                raise ContractFailure("INTEGRITY_FAILURE", "inner launch intent or thread settings mismatch")
            result = candidate_inner(path, args.action, request["bindings"], request["previous"], meter)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            failure = {"status": exc.status if isinstance(exc, ContractFailure) else "INTEGRITY_FAILURE",
                       "reason": str(exc), "action": args.action, "worker_cpu_seconds": meter["child_cpu"],
                       "worker_times": meter["worker_times"]}
            once_write_json(path / "INNER-FAILURE.json", failure)
            return 2
    else:
        try:
            result = supervise(path, args.action, args.pause_anchor)
        except ContractFailure as exc:
            print(canonical({"status": exc.status, "reason": str(exc)}))
            return 2
    print(canonical(result))
    return 0 if result["status"] in ("SYNTHETIC_PAUSED", "SYNTHETIC_COMPLETE") else 2


if __name__ == "__main__":
    raise SystemExit(main())
