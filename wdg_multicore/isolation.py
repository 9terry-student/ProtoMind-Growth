"""Independent Evaluation Registry, Pre-Prediction Sealing, Isolation & Resource Tracking.

Reuses wdg01a's cryptographic hash-chained SQLite journal architecture, HMAC-SHA256
receipt authentication, duplicate-execution blocking, and strict ingress auditing.
Leaves wdg01a/ and wdg01b/ untouched.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hmac
import importlib.util
import json
import os
from pathlib import Path
import secrets
import sqlite3
import sys
import time
from typing import Any

import psutil

from wdg01a.common import check, digest, encode
from .contract import (
    InformationLeakageError,
    ProvenanceViolationError,
    audit_core_ingress,
    canonical_digest,
)

ZERO_HASH = "0" * 64

# Modules that must NEVER be loaded or importable inside a Learner role process.
EVALUATOR_ONLY_MODULES = frozenset({
    "p18_open_concept_h004.world",
    "p18_open_concept_h004.evaluator",
    "track_b_v101.worlds",
    "track_b_v101.generalized_driver_world",
    "track_b_v101.ghost_benchmark",
    "track_b_v101.experiment",
    "tools.v1010_world",
    "wdg01a.generator",
    "wdg01a.evaluator_worker",
    "wdg01b.world_role",
})


class _EvaluatorImportBlocker:
    """Fail-closed sys.meta_path finder blocking all evaluator-only modules in learner roles."""

    def find_spec(self, fullname: str, path: Any = None, target: Any = None):
        if fullname in EVALUATOR_ONLY_MODULES:
            raise InformationLeakageError(
                f"Blocked forbidden evaluator-only import inside learner role: {fullname!r}"
            )
        return None


def install_learner_import_guard() -> None:
    """Install fail-closed import blocker at index 0 of sys.meta_path."""
    if not any(isinstance(f, _EvaluatorImportBlocker) for f in sys.meta_path):
        sys.meta_path.insert(0, _EvaluatorImportBlocker())


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def audit_learner_process_isolation() -> dict[str, Any]:
    """Verify no evaluator-only module is loaded or importable in the current process."""
    loaded_violations: list[str] = []
    for mod_name in list(sys.modules):
        if mod_name in EVALUATOR_ONLY_MODULES:
            loaded_violations.append(mod_name)

    importable_violations: list[str] = []
    blocked_by_guard: list[str] = []
    for mod_name in sorted(EVALUATOR_ONLY_MODULES):
        try:
            spec = importlib.util.find_spec(mod_name)
            if spec is not None:
                importable_violations.append(f"{mod_name} ({spec.origin})")
        except InformationLeakageError:
            blocked_by_guard.append(mod_name)
        except (ModuleNotFoundError, ValueError):
            pass

    return {
        "pid": os.getpid(),
        "sys_path": list(sys.path),
        "loaded_evaluator_modules": sorted(loaded_violations),
        "importable_evaluator_modules": sorted(importable_violations),
        "guard_blocked_modules": sorted(blocked_by_guard),
        "isolated": (not loaded_violations) and (not importable_violations),
    }


def assert_learner_process_isolated() -> dict[str, Any]:
    report = audit_learner_process_isolation()
    if not report["isolated"]:
        raise InformationLeakageError(
            f"Learner process isolation violated: loaded={report['loaded_evaluator_modules']}, "
            f"importable={report['importable_evaluator_modules']}"
        )
    return report


class ResourceTracker:
    """Separates Core compute CPU from adapter instrumentation overhead."""

    def __init__(self) -> None:
        self._proc = psutil.Process()
        self.wall_start = time.perf_counter()
        self.core_cpu_seconds = 0.0
        self.instrumentation_cpu_seconds = 0.0
        self.peak_rss_bytes = int(self._proc.memory_info().rss)
        self.stage_cpu_seconds: dict[str, float] = {}
        self.counts: dict[str, int] = {
            "observations": 0,
            "actions": 0,
            "queries": 0,
            "predictions": 0,
            "updates": 0,
        }

    def sample_rss(self) -> int:
        rss = int(self._proc.memory_info().rss)
        if rss > self.peak_rss_bytes:
            self.peak_rss_bytes = rss
        return rss

    @contextmanager
    def measure_core(self, stage: str):
        t0 = time.process_time()
        try:
            yield
        finally:
            dt = time.process_time() - t0
            self.core_cpu_seconds += dt
            self.stage_cpu_seconds[stage] = self.stage_cpu_seconds.get(stage, 0.0) + dt
            self.sample_rss()

    @contextmanager
    def measure_instrumentation(self, stage: str = "instrumentation"):
        t0 = time.process_time()
        try:
            yield
        finally:
            dt = time.process_time() - t0
            self.instrumentation_cpu_seconds += dt
            self.stage_cpu_seconds[stage] = self.stage_cpu_seconds.get(stage, 0.0) + dt
            self.sample_rss()

    def receipt(self) -> dict[str, Any]:
        self.sample_rss()
        return {
            "pid": os.getpid(),
            "core_cpu_seconds": round(self.core_cpu_seconds, 9),
            "instrumentation_overhead_cpu_seconds": round(self.instrumentation_cpu_seconds, 9),
            "total_measured_cpu_seconds": round(
                self.core_cpu_seconds + self.instrumentation_cpu_seconds, 9
            ),
            "wall_seconds": round(time.perf_counter() - self.wall_start, 9),
            "peak_rss_bytes": self.peak_rss_bytes,
            "peak_rss_mib": round(self.peak_rss_bytes / (1024.0 * 1024.0), 4),
            "stage_cpu_seconds": {k: round(v, 9) for k, v in sorted(self.stage_cpu_seconds.items())},
            "counts": dict(self.counts),
        }


def sign_evaluator_receipt(result: dict[str, Any], key: bytes) -> dict[str, Any]:
    """HMAC-SHA256 receipt signing identical to wdg01a.evaluator_worker.sign."""
    return {
        "result": result,
        "mac": hmac.digest(key, encode(result), "sha256").hex(),
    }


def verify_evaluator_receipt(receipt: dict[str, Any], key: bytes) -> dict[str, Any]:
    """Fail-closed HMAC-SHA256 verification."""
    check(isinstance(receipt, dict) and "result" in receipt and "mac" in receipt, "malformed receipt")
    result = receipt["result"]
    claimed = receipt["mac"]
    expect = hmac.digest(key, encode(result), "sha256").hex()
    check(isinstance(claimed, str) and hmac.compare_digest(expect, claimed), "receipt authentication failed")
    return result


class SealedEvaluationRegistry:
    """Append-only hash-chained SQLite prediction seal & receipt custodian.

    Mirrors wdg01a.registry.Registry guarantees (no_updates/no_deletes SQLite triggers,
    hash chain verification, HMAC receipt validation, duplicate-execution blocking,
    world/evaluator/history SHA binding) for Level 1 Native multi-core evaluations.
    """

    def __init__(self, db_path: Path, receipt_key: bytes) -> None:
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.receipt_key = bytes(receipt_key)
        with self._tx() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS journal (
                    seq INTEGER PRIMARY KEY,
                    previous TEXT NOT NULL,
                    sha TEXT UNIQUE NOT NULL,
                    body BLOB NOT NULL
                );
                CREATE TRIGGER IF NOT EXISTS no_updates BEFORE UPDATE ON journal
                    BEGIN SELECT RAISE(ABORT, 'sealed journal'); END;
                CREATE TRIGGER IF NOT EXISTS no_deletes BEFORE DELETE ON journal
                    BEGIN SELECT RAISE(ABORT, 'sealed journal'); END;
            """)

    @contextmanager
    def _tx(self):
        db = sqlite3.connect(self.path, isolation_level=None)
        try:
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        finally:
            db.close()

    def _verified(self, db: sqlite3.Connection) -> list[dict[str, Any]]:
        check(db.execute("PRAGMA quick_check").fetchone() == ("ok",), "corrupt sealed registry")
        history: list[dict[str, Any]] = []
        previous = ZERO_HASH
        for seq, parent, sha, body in db.execute("SELECT seq, previous, sha, body FROM journal ORDER BY seq"):
            event = json.loads(body)
            check(
                seq == len(history) + 1
                and parent == previous
                and encode(event) == body
                and digest([seq, parent, event]) == sha,
                "sealed journal chain mismatch",
            )
            history.append({"seq": seq, "sha": sha, **event})
            previous = sha
        return history

    def history(self) -> list[dict[str, Any]]:
        with self._tx() as db:
            return self._verified(db)

    def _append(self, db: sqlite3.Connection, history: list[dict[str, Any]], kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        seq = len(history) + 1
        previous = history[-1]["sha"] if history else ZERO_HASH
        body = {"kind": kind, "time": utc_now_iso(), "payload": payload}
        sha = digest([seq, previous, body])
        db.execute("INSERT INTO journal VALUES (?, ?, ?, ?)", (seq, previous, sha, encode(body)))
        return {"seq": seq, "sha": sha, **body}

    def lock_prediction(self, prediction_bundle: dict[str, Any]) -> dict[str, Any]:
        """Seal Core pre-observation predictions BEFORE evaluation reveals outcomes."""
        required = {
            "core_track",
            "core_source_sha256",
            "world_seal",
            "evaluator_sha256",
            "observed_history_sha256",
            "knowledge_revision",
            "knowledge_state_sha256",
            "predictions",
            "evaluation_level",
            "origin_summary",
        }
        missing = required - set(prediction_bundle)
        check(not missing, f"incomplete prediction lock bundle: {sorted(missing)}")
        audit_core_ingress(prediction_bundle["predictions"], path="prediction_lock.predictions")

        with self._tx() as db:
            history = self._verified(db)
            fixed_at = utc_now_iso()
            lock_obj = {"fixed_at": fixed_at, "prediction": prediction_bundle}
            lock_sha = digest(lock_obj)
            # Prevent duplicate sealing of identical lock object
            existing = [
                row for row in history if row["kind"] == "LOCK" and row["payload"]["lock_sha256"] == lock_sha
            ]
            check(not existing, "duplicate prediction lock")
            sealed = {"lock": lock_obj, "lock_sha256": lock_sha, "fixed_at": fixed_at}
            self._append(db, history, "LOCK", sealed)
            return sealed

    def begin_evaluation(self, lock_sha256: str) -> dict[str, Any]:
        """Register single-use evaluation attempt bound to a sealed prediction."""
        with self._tx() as db:
            history = self._verified(db)
            locks = [
                row["payload"]
                for row in history
                if row["kind"] == "LOCK" and row["payload"]["lock_sha256"] == lock_sha256
            ]
            check(len(locks) == 1, "unknown prediction lock")
            lifecycle = [
                row
                for row in history
                if row["kind"] != "LOCK" and row["payload"].get("lock_sha256") == lock_sha256
            ]
            check(
                not lifecycle or lifecycle[-1]["kind"] in {"ABANDONED", "FAILED"},
                "duplicate or already completed evaluation attempt",
            )
            attempt = secrets.token_hex(16)
            self._append(db, history, "STARTED", {"lock_sha256": lock_sha256, "attempt": attempt})
            plan = locks[0]["lock"]["prediction"]
            return {
                "lock_sha256": lock_sha256,
                "attempt": attempt,
                "world_seal": plan["world_seal"],
                "evaluator_sha256": plan["evaluator_sha256"],
                "fixed_at": locks[0]["fixed_at"],
                "lock": locks[0]["lock"],
            }

    def accept_receipt(self, request: dict[str, Any], receipt: dict[str, Any]) -> dict[str, Any]:
        """Verify HMAC, lock/world/evaluator/attempt bindings, and timestamp ordering."""
        result = verify_evaluator_receipt(receipt, self.receipt_key)
        with self._tx() as db:
            history = self._verified(db)
            lock_sha = request["lock_sha256"]
            locks = [
                row["payload"]
                for row in history
                if row["kind"] == "LOCK" and row["payload"]["lock_sha256"] == lock_sha
            ]
            check(len(locks) == 1, "unregistered prediction lock")
            lifecycle = [
                row
                for row in history
                if row["kind"] != "LOCK" and row["payload"].get("lock_sha256") == lock_sha
            ]
            check(
                lifecycle
                and lifecycle[-1]["kind"] == "STARTED"
                and lifecycle[-1]["payload"] == {"lock_sha256": lock_sha, "attempt": request["attempt"]},
                "attempt is stale, duplicate, or closed",
            )
            plan = locks[0]["lock"]["prediction"]
            for field_name, expected in (
                ("lock_sha256", lock_sha),
                ("attempt", request["attempt"]),
                ("world_seal", plan["world_seal"]),
                ("evaluator_sha256", plan["evaluator_sha256"]),
            ):
                check(result.get(field_name) == expected, f"receipt {field_name} mismatch")
            eval_at = result.get("evaluated_at")
            check(
                isinstance(eval_at, str) and eval_at >= locks[0]["fixed_at"],
                "evaluation timestamp precedes prediction lock timestamp",
            )
            self._append(
                db,
                history,
                "RESULT",
                {
                    "lock_sha256": lock_sha,
                    "attempt": request["attempt"],
                    "result_sha256": canonical_digest(result),
                    "receipt": receipt,
                },
            )
            return result
