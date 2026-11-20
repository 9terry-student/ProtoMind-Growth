"""Digest-pinned packet verification and supervised staged execution."""
from hashlib import sha256
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from analysis import utility
from evaluator import change, d_invariants, deployment_bytes, predictions, routing, score, validate_query
from inference import predict
from launch import MANIFEST, verify_source
from release_gate import require_fresh_admission
from wire import ARMS, REFERENCE, canonical, checkpoint_bytes, decode, require_keys, rows

ROOT = Path(__file__).resolve().parent
STAGE = ("worker.py", "wire.py", "reference/core.py", "reference/pm_autonomous/c15_worker.py",
         "reference/pm_autonomous/c15_lock_worker.py", "reference/pm_autonomous/c15_spec.json")
VERSION = (3, 13, 2)
CAPABILITY = object()


def hash_bytes(raw):
    return sha256(raw).hexdigest()


def runtime_receipt():
    root = Path(sys.base_prefix).resolve()
    files = [Path(sys.executable).resolve()]
    files += sorted(p for p in root.glob("*.dll"))
    files += sorted(p for p in (root / "DLLs").glob("*") if p.suffix in (".pyd", ".dll"))
    files += sorted(root.glob("python*.zip"))
    files += sorted(p for p in (root / "Lib").rglob("*") if p.suffix in (".py", ".pyc")
                    and "site-packages" not in p.parts)
    checksums = {p.relative_to(root).as_posix(): hash_bytes(p.read_bytes()) for p in files}
    return {"implementation": sys.implementation.name, "version": list(sys.version_info[:3]),
            "compiler_build": sys.version, "machine": platform.machine(), "os": sys.platform,
            "stdlib_and_runtime_files": len(checksums), "runtime_sha256": hash_bytes(canonical(checksums)),
            "third_party_dependencies": []}


def verify_runtime(config):
    require_keys(config, ("scope", "files", "runtime"))
    if (config["scope"] != "EXECUTABLE_LOCK_PENDING" or sys.implementation.name != "cpython"
            or sys.version_info[:3] != VERSION or config["runtime"] != runtime_receipt()):
        raise ValueError("unexpected packet release state or runtime")


def verify(root, expected):
    config = verify_source(root, expected)
    verify_runtime(config)
    return config


def validation_signatures(trace):
    return [{key: value for key, value in entry.items() if key not in ("operands", "loss")}
            for entry in trace.get("validation", [])]


def compare(arms):
    faults = {}
    compose, placebo, scope, joint, full = (arms[name] for name in ("compose", "compute_placebo", "scope", "joint", "full"))
    ct, pt, st, jt = (v["trace"] for v in (compose, placebo, scope, joint))
    left_calls, right_calls = ct.get("validation", []), pt.get("validation", [])
    required = {"stage", "node", "side", "kernel", "arity", "ids", "row_visits", "scalar_losses", "operands", "loss"}
    valid_trace = all(type(batch) is list and all(type(row) is dict and set(row) == required for row in batch)
                      for batch in (left_calls, right_calls))
    same_work = valid_trace and validation_signatures(ct) == validation_signatures(pt)
    fit_fields = ("fits", "fit_ids", "gate_ids", "replay_ids", "selected", "parent")
    same_fits = all(ct.get(key) == pt.get(key) for key in fit_fields)
    same_scope = all(st.get(key) == jt.get(key) for key in
                     (*fit_fields, "split_ids", "scope_candidate", "fallback", "split_trials"))
    if not (same_work and same_fits):
        faults["compose/compute_placebo"] = [
            "COMPOSE_VALIDATION_PARITY" if valid_trace else "COMPOSE_VALIDATION_TRACE_SCHEMA"]
    if not same_scope:
        faults["joint/scope"] = ["SCOPE_SEARCH_PARITY"]
    if full["status"] == placebo["status"] == "VALID" and checkpoint_bytes(full["post"]) != checkpoint_bytes(placebo["post"]):
        faults["compute_placebo/full"] = ["PLACEBO_CHANGED_DIRECT_DEPLOYMENT"]
    return faults, {"compose_validation_work_equal": same_work, "compose_proposal_equal": same_fits,
                    "scope_joint_search_equal": same_scope,
                    "compose_changed_operand_positions": [
                        i for i, (left, right) in enumerate(zip(left_calls, right_calls))
                        if left["operands"] != right["operands"]] if valid_trace else None}


def child_cpu_seconds(process):
    import ctypes
    from ctypes import wintypes

    get_times = ctypes.WinDLL("kernel32", use_last_error=True).GetProcessTimes
    get_times.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    get_times.restype = wintypes.BOOL
    times = [wintypes.FILETIME() for _ in range(4)]
    if not get_times(int(process._handle), *(ctypes.byref(value) for value in times)):
        raise OSError(ctypes.get_last_error(), "GetProcessTimes failed")
    return sum((part.dwHighDateTime << 32) + part.dwLowDateTime for part in times[2:]) / 1e7


def stage_worker(root, manifest, packet):
    raw = canonical(packet)
    with TemporaryDirectory(prefix="pm-c15-lock-") as temp:
        stage = Path(temp)
        for name in STAGE:
            destination = stage / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, destination)
            if hash_bytes(destination.read_bytes()) != manifest["files"][name]:
                raise ValueError("stage SHA-256 mismatch")
        env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR") if k in os.environ}
        started = time.perf_counter()
        args = [sys.executable, "-I", "-S", "-B", str(stage / "worker.py")]
        with subprocess.Popen(args, cwd=stage, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE) as child:
            try:
                stdout, stderr = child.communicate(raw, timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                child.communicate()
                raise
            if child.returncode:
                raise subprocess.CalledProcessError(child.returncode, args, stdout, stderr)
            whole_cpu = child_cpu_seconds(child)
        response = decode(stdout)
    return response, {"public_payload_bytes": len(raw), "public_payload_sha256": hash_bytes(raw),
                      "worker_output_sha256": hash_bytes(stdout), "whole_worker_cpu_seconds": whole_cpu,
                      "worker_cpu_before_serialization_seconds": response["cpu_seconds"],
                      "worker_wall_seconds": time.perf_counter() - started}


def invalid_world(names, reason, receipt=None):
    failure = {arm: {"status": "INVALID", "cause": reason} for arm in ARMS}
    return {"schedules": dict.fromkeys(names, failure), "receipt": receipt or {}, "pair_faults": {}}


def evaluate(root, manifest, packet, private, *, label, capability=None):
    if label == "fresh-evaluation":
        require_fresh_admission()
    elif capability is not CAPABILITY or label not in ("published-development", "hand-fixture"):
        raise PermissionError("invalid runner scope")
    names = set(private) if isinstance(private, dict) else {"primary"}
    try:
        require_keys(packet, ("observations", "fixed_upper"))
        observation_rows = rows(packet["observations"])
        obs_ids = [r[0] for roster in observation_rows.values() for r in roster]
        if type(private) is not dict or names not in ({"primary"}, {"primary", "complement"}):
            raise ValueError("unexpected schedule roster")
        query_ids = {name: [r["id"] for r in schedule] for name, schedule in private.items()}
        if len(set(obs_ids)) != len(obs_ids) or any(set(obs_ids) & set(ids) for ids in query_ids.values()):
            raise ValueError("public/private ID collision")
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        return invalid_world(names, f"PACKET_SCHEMA:{type(exc).__name__}")
    # Bind rosters before the child is sent any input.
    receipt = {"public_roster_sha256": hash_bytes(canonical(obs_ids)),
               "query_roster_sha256": {k: hash_bytes(canonical(v)) for k, v in query_ids.items()}}
    try:
        response, execution = stage_worker(root, manifest, packet)
        receipt.update(execution)
        require_keys(response, ("pre", "prefit_cpu_seconds", "cpu_seconds", "event", "arms"))
        arms = response["arms"]
        require_keys(arms, ARMS)
        frozen = arms["frozen"]["post"]
        if checkpoint_bytes(response["pre"]) != checkpoint_bytes(frozen):
            raise ValueError("Frozen checkpoint differs from common pre")
        for arm, record in arms.items():
            try:
                if type(record) is not dict or type(record.get("trace")) is not dict:
                    raise TypeError("malformed arm trace")
                if record["status"] not in ("VALID", "INVALID", "INELIGIBLE"):
                    raise ValueError("malformed arm status")
                if record["status"] == "VALID":
                    for phase in ("pre", "post"):
                        checkpoint_bytes(record[phase])
            except (ValueError, TypeError, KeyError, OverflowError):
                arms[arm] = {"status": "INVALID", "cause": "ARM_CHECKPOINT", "trace": {}}
        faults, parity = compare(arms)
    except (ValueError, TypeError, KeyError, OSError, subprocess.SubprocessError) as exc:
        return invalid_world(names, f"SHARED_WORKER:{type(exc).__name__}", receipt)

    d_checks = {}
    if "complement" in private:
        for arm, record in arms.items():
            if record["status"] == "VALID":
                try:
                    d_checks[arm] = d_invariants(private["primary"], private["complement"],
                                                  record["post"], record["post"], predict)
                except (TypeError, ValueError, OverflowError):
                    d_checks[arm] = False
    reports = {}
    for name, schedule in private.items():
        try:
            validate_query(schedule)
        except (ValueError, TypeError, KeyError, OverflowError):
            reports[name] = invalid_world((name,), "PRIVATE_SCHEDULE_SCHEMA")["schedules"][name]
            continue
        outputs = {}
        for arm, record in arms.items():
            output = record.copy()
            outputs[arm] = output
            if output["status"] != "VALID":
                continue
            try:
                if d_checks.get(arm) is False:
                    raise ValueError("D_INVARIANT")
                pre, post = record["pre"], record["post"]
                if arm not in REFERENCE and checkpoint_bytes(pre) != checkpoint_bytes(frozen):
                    raise ValueError("CANDIDATE_PRE_DIFFERS_FROM_FROZEN")
                for model in (pre, post):
                    checkpoint_bytes(model)
                    if deployment_bytes(model, schedule, predict) != deployment_bytes(model, schedule, predictions):
                        raise ValueError("INDEPENDENT_INFERENCE_MISMATCH")
                output["checkpoint_sha256"] = {phase: hash_bytes(checkpoint_bytes(record[phase])) for phase in ("pre", "post")}
                output["metrics"] = {"pre": score(pre, schedule), "post": score(post, schedule)}
                output["change"] = change(pre, post, frozen, schedule)
                output["routing"] = routing(post, schedule)
                if not output["change"]["C_preserved"] and arm not in REFERENCE:
                    output.update(status="INVALID", cause="C_INVARIANCE")
            except (ArithmeticError, ValueError, TypeError, KeyError) as exc:
                output.update(status="INVALID", cause=str(exc))
        for arm, output in outputs.items():
            output["utility"] = False
            if output["status"] != "VALID" or arm in REFERENCE:
                continue
            if outputs["frozen"]["status"] != "VALID":
                output.update(utility=None, utility_cause="FROZEN_SCORING_DEPENDENCY")
            else:
                output["utility"] = utility(output["metrics"]["post"], outputs["frozen"]["metrics"]["post"],
                                            output["change"])
        reports[name] = outputs
    return {"schedules": reports, "receipt": receipt, "pair_faults": faults, "parity": parity,
            "common_prefit_cpu_seconds": response["prefit_cpu_seconds"], "event": response["event"],
            "D_prediction_and_truth_invariants": d_checks}
