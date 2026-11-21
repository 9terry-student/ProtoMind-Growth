"""Tamper-evident operational audit chain, artifact verification, and external checkpoint reconciliation.

Includes:
- Exclusive OS file locking + reload-before-append on audit_chain.jsonl (eliminates
  concurrent request_stop() vs run_wake() clobber races)
- Full cross-verification between audit_chain STEP_SUBMITTED records, history.json
  RESPONSE records, and role-records/*/observation.json + raw artifacts
- Fail-closed external checkpoint reconciliation (detects checkpoint deletion, local
  truncation/rollback/divergence, history_file_sha256 mismatch, and runtime pin drift)
- Standalone CLI (`python -m planner_ops.custody`) intended for the separate
  ProtoMindEvidence principal to write external checkpoints without granting write
  permission to ProtoMindPlanner.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from .runtime_pins import (
    assert_no_reparse_ancestors,
    assert_regular_single_link,
    atomic_write_bytes,
    atomic_write_json,
    canonical_json,
    sha256_bytes,
    sha256_json,
    verify_planner_runtime_pins,
)
from .usage_gate import UsageLedger


@contextmanager
def _exclusive_file_lock(lock_path: Path, *, timeout: float = 10.0):
    """Blocking (bounded timeout) exclusive OS lock for serializing audit_chain appends."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    assert_no_reparse_ancestors(lock_path.parent)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    acquired = False
    deadline = time.monotonic() + timeout
    try:
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"LOCK_TIMEOUT: could not acquire {lock_path}")
                time.sleep(0.02)
        yield
    finally:
        if acquired:
            if os.name == "nt":
                import msvcrt
                os.lseek(fd, 0, os.SEEK_SET)
                try:
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
            else:
                import fcntl
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
        os.close(fd)


class AuditChain:
    """Hash-chained JSONL operational audit log with locked reload-before-append."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock_path = path.with_suffix(".lock")
        self.entries: list[dict] = []
        self.reload()

    @property
    def head(self) -> str | None:
        return self.entries[-1]["sha256"] if self.entries else None

    def reload(self) -> None:
        if not (self.path.exists() or self.path.is_symlink()):
            self.entries = []
            return
        raw = assert_regular_single_link(self.path, max_bytes=16_000_000)
        lines = [ln for ln in raw.splitlines() if ln.strip()]
        prev: str | None = None
        verified: list[dict] = []
        for idx, line in enumerate(lines, start=1):
            item = json.loads(line.decode("utf-8"))
            if not isinstance(item, dict) or set(item.keys()) != {"index", "previous", "body", "sha256"}:
                raise RuntimeError(f"TAMPER_DETECTED: malformed audit_chain entry at line {idx}")
            envelope = {"index": idx, "previous": prev, "body": item["body"]}
            expected = sha256_json(envelope)
            if item["index"] != idx or item["previous"] != prev or item["sha256"] != expected:
                raise RuntimeError(f"TAMPER_DETECTED: audit_chain hash mismatch at line {idx}")
            verified.append(item)
            prev = expected
        self.entries = verified

    def append(self, event_type: str, payload: dict) -> dict:
        with _exclusive_file_lock(self.lock_path):
            self.reload()
            body = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "event_type": event_type,
                "payload": payload,
            }
            envelope = {"index": len(self.entries) + 1, "previous": self.head, "body": body}
            entry = {**envelope, "sha256": sha256_json(envelope)}
            self.entries.append(entry)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            serialized = "".join(canonical_json(e) + "\n" for e in self.entries).encode("utf-8")
            atomic_write_bytes(self.path, serialized)
            return entry


def load_verified_planner_history(state_dir: Path) -> list[dict]:
    """Read and verify Planner's /state/history.json hash chain."""
    history_path = state_dir / "history.json"
    if not (history_path.exists() or history_path.is_symlink()):
        return []
    raw = assert_regular_single_link(history_path, max_bytes=7_000_000)
    events = json.loads(raw.decode("utf-8"))
    if not isinstance(events, list):
        raise RuntimeError("TAMPER_DETECTED: history.json is not a JSON list")
    prev: str | None = None
    for idx, ev in enumerate(events, start=1):
        if not isinstance(ev, dict) or set(ev.keys()) != {"index", "previous", "body", "sha256"}:
            raise RuntimeError(f"TAMPER_DETECTED: malformed history.json event at {idx}")
        envelope = {"index": idx, "previous": prev, "body": ev["body"]}
        expected = sha256_json(envelope)
        if ev["index"] != idx or ev["previous"] != prev or ev["sha256"] != expected:
            raise RuntimeError(f"TAMPER_DETECTED: history.json hash mismatch at {idx}")
        prev = expected
    return events


def verify_role_records(
    records_dir: Path,
    *,
    audit_chain: AuditChain | None = None,
    history_events: list[dict] | None = None,
) -> dict:
    """Verify integrity of every role record and cross-check against audit_chain & history.json.

    Prevents silent bypass via deleting observation.json, deleting a submitted
    task directory, or rewriting events.jsonl + recomputing observation.json.
    """
    checked: dict[str, dict] = {}
    if records_dir.exists():
        assert_no_reparse_ancestors(records_dir)
        for task_dir in sorted(p for p in records_dir.iterdir() if p.is_dir()):
            if task_dir.name == "_provider_quota_attempts":
                continue
            obs_path = task_dir / "observation.json"
            if not (obs_path.exists() or obs_path.is_symlink()):
                continue
            obs = json.loads(assert_regular_single_link(obs_path, max_bytes=128_000).decode("utf-8"))
            required_hashes = {
                "prompt_sha256": task_dir / "prompt.json",
                "events_sha256": task_dir / "events.jsonl",
                "job_sha256": task_dir / "job.json",
                "answer_sha256": task_dir / "answer.json",
            }
            for key, file_path in required_hashes.items():
                if key not in obs:
                    raise RuntimeError(f"TAMPER_DETECTED: observation.json missing {key} in {task_dir.name}")
                raw = assert_regular_single_link(file_path, max_bytes=2_000_000)
                actual = sha256_bytes(raw)
                if actual != obs[key]:
                    raise RuntimeError(
                        f"TAMPER_DETECTED: {file_path.name} hash mismatch in {task_dir.name} "
                        f"(expected {obs[key]}, got {actual})"
                    )
            checked[task_dir.name] = obs

    # Cross-check every STEP_SUBMITTED in audit_chain.jsonl against sealed role records!
    cross_checked = 0
    if audit_chain is not None:
        for entry in audit_chain.entries:
            body = entry["body"]
            if body.get("event_type") != "STEP_SUBMITTED":
                continue
            payload = body["payload"]
            task_id = payload.get("task_id")
            expected_events_sha = payload.get("events_sha256")
            if task_id not in checked:
                raise RuntimeError(
                    f"TAMPER_DETECTED: submitted task {task_id} missing sealed role record or observation.json"
                )
            if expected_events_sha and checked[task_id]["events_sha256"] != expected_events_sha:
                raise RuntimeError(
                    f"TAMPER_DETECTED: role record events_sha256 for {task_id} diverges from audit_chain"
                )
            expected_answer_sha = payload.get("answer_sha256")
            if expected_answer_sha and checked[task_id]["answer_sha256"] != expected_answer_sha:
                raise RuntimeError(
                    f"TAMPER_DETECTED: role record answer_sha256 for {task_id} diverges from audit_chain"
                )
            cross_checked += 1

    # Also ensure every submitted RESPONSE in history.json that has a role-record dir has sealed observation.json
    if history_events is not None and audit_chain is not None and len(audit_chain.entries) > 0:
        submitted_in_chain = {
            e["body"]["payload"].get("task_id")
            for e in audit_chain.entries
            if e["body"].get("event_type") == "STEP_SUBMITTED"
        }
        for ev in history_events:
            b = ev["body"]
            if b.get("stage") == "RESPONSE":
                tid = b["task"]["id"]
                if tid in submitted_in_chain and tid not in checked:
                    raise RuntimeError(f"TAMPER_DETECTED: history RESPONSE {tid} missing sealed role record")

    return {"checked_records": len(checked), "audit_cross_checked": cross_checked}


def reconcile_external_checkpoint(
    *,
    state_dir: Path,
    audit_chain: AuditChain,
    usage_ledger: UsageLedger,
    external_checkpoint_path: Path | None,
    runtime_pins: dict | None = None,
) -> dict:
    """Detect checkpoint deletion, local deletion/rollback/rewrite, or runtime pin drift."""
    events = load_verified_planner_history(state_dir)
    if external_checkpoint_path is None:
        return {
            "checkpoint_present": False,
            "local_history_events": len(events),
            "local_history_head": events[-1]["sha256"] if events else None,
            "local_audit_events": len(audit_chain.entries),
            "local_audit_head": audit_chain.head,
            "local_usage_entries": len(usage_ledger.entries),
            "local_usage_head": usage_ledger.head,
        }

    if not (external_checkpoint_path.exists() or external_checkpoint_path.is_symlink()):
        # Fail closed if local state already exists while configured checkpoint vanished!
        if len(events) > 0 or len(audit_chain.entries) > 0 or len(usage_ledger.entries) > 0:
            raise RuntimeError(
                f"CUSTODY_MISMATCH: external checkpoint {external_checkpoint_path} is missing "
                f"while local state is non-empty (history={len(events)}, audit={len(audit_chain.entries)}, usage={len(usage_ledger.entries)})"
            )
        return {
            "checkpoint_present": False,
            "checkpoint_path": str(external_checkpoint_path.resolve()),
            "local_history_events": 0,
            "local_history_head": None,
            "local_audit_events": 0,
            "local_audit_head": None,
            "local_usage_entries": 0,
            "local_usage_head": None,
        }

    cp_raw = assert_regular_single_link(external_checkpoint_path, max_bytes=256_000)
    cp = json.loads(cp_raw.decode("utf-8"))
    if cp.get("checkpoint_sha256") != sha256_json({k: v for k, v in cp.items() if k != "checkpoint_sha256"}):
        raise RuntimeError("CUSTODY_MISMATCH: external checkpoint self-hash invalid")

    # 1. Runtime pins continuity check
    if runtime_pins is not None and isinstance(cp.get("runtime_pins"), dict):
        for key in ("planner_py_sha256", "run_sh_sha256"):
            if cp["runtime_pins"].get(key) != runtime_pins.get(key):
                raise RuntimeError(f"CUSTODY_MISMATCH: external checkpoint runtime pin {key} mismatch")

    # 2. History monotonic lineage & file digest check
    cp_hist_len = int(cp["history_events"])
    cp_hist_head = cp["history_head"]
    if len(events) < cp_hist_len:
        raise RuntimeError(
            f"CUSTODY_MISMATCH: local history truncated/deleted ({len(events)} < checkpoint {cp_hist_len})"
        )
    if cp_hist_len > 0 and events[cp_hist_len - 1]["sha256"] != cp_hist_head:
        raise RuntimeError(
            f"CUSTODY_MISMATCH: local history diverged at index {cp_hist_len} from external checkpoint"
        )
    if len(events) == cp_hist_len and cp.get("history_file_sha256") is not None:
        hist_path = state_dir / "history.json"
        actual_file_sha = sha256_bytes(assert_regular_single_link(hist_path, max_bytes=7_000_000))
        if actual_file_sha != cp["history_file_sha256"]:
            raise RuntimeError("CUSTODY_MISMATCH: history.json byte hash differs from external checkpoint")

    # 3. Audit chain monotonic lineage check
    cp_audit_len = int(cp["audit_events"])
    cp_audit_head = cp["audit_head"]
    if len(audit_chain.entries) < cp_audit_len:
        raise RuntimeError(
            f"CUSTODY_MISMATCH: local audit_chain truncated ({len(audit_chain.entries)} < checkpoint {cp_audit_len})"
        )
    if cp_audit_len > 0 and audit_chain.entries[cp_audit_len - 1]["sha256"] != cp_audit_head:
        raise RuntimeError(
            f"CUSTODY_MISMATCH: local audit_chain diverged at index {cp_audit_len} from external checkpoint"
        )

    # 4. Usage ledger monotonic lineage check
    cp_usage_len = int(cp["usage_entries"])
    cp_usage_head = cp["usage_head"]
    if len(usage_ledger.entries) < cp_usage_len:
        raise RuntimeError(
            f"CUSTODY_MISMATCH: local usage_ledger truncated ({len(usage_ledger.entries)} < checkpoint {cp_usage_len})"
        )
    if cp_usage_len > 0 and usage_ledger.entries[cp_usage_len - 1]["sha256"] != cp_usage_head:
        raise RuntimeError(
            f"CUSTODY_MISMATCH: local usage_ledger diverged at index {cp_usage_len} from external checkpoint"
        )

    return {
        "checkpoint_present": True,
        "checkpoint_path": str(external_checkpoint_path.resolve()),
        "checkpoint_history_events": cp_hist_len,
        "local_history_events": len(events),
        "local_history_head": events[-1]["sha256"] if events else None,
        "local_audit_events": len(audit_chain.entries),
        "local_audit_head": audit_chain.head,
        "local_usage_entries": len(usage_ledger.entries),
        "local_usage_head": usage_ledger.head,
    }


def write_external_checkpoint(
    *,
    state_dir: Path,
    audit_chain: AuditChain,
    usage_ledger: UsageLedger,
    external_checkpoint_path: Path,
    runtime_pins: dict,
) -> dict:
    """Persist monotonic checkpoint receipt to external custody path.

    Intended to be run by the separate ProtoMindEvidence principal in production
    (or in read-write mode during isolated staging verification).
    """
    audit_chain.reload()
    events = load_verified_planner_history(state_dir)
    # Reconcile first if checkpoint already exists so even the writer cannot regress it!
    if external_checkpoint_path.exists() or external_checkpoint_path.is_symlink():
        reconcile_external_checkpoint(
            state_dir=state_dir,
            audit_chain=audit_chain,
            usage_ledger=usage_ledger,
            external_checkpoint_path=external_checkpoint_path,
            runtime_pins=runtime_pins,
        )
    history_path = state_dir / "history.json"
    history_file_sha = (
        sha256_bytes(assert_regular_single_link(history_path, max_bytes=7_000_000))
        if history_path.is_file()
        else None
    )
    body = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "history_events": len(events),
        "history_head": events[-1]["sha256"] if events else None,
        "history_file_sha256": history_file_sha,
        "audit_events": len(audit_chain.entries),
        "audit_head": audit_chain.head,
        "usage_entries": len(usage_ledger.entries),
        "usage_head": usage_ledger.head,
        "runtime_pins": runtime_pins,
    }
    checkpoint = {**body, "checkpoint_sha256": sha256_json(body)}
    external_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(external_checkpoint_path, checkpoint, indent=2)
    return checkpoint


def main(argv: list[str] | None = None) -> int:
    """Standalone CLI for ProtoMindEvidence to verify & seal external checkpoints."""
    parser = argparse.ArgumentParser(description="ProtoMind external evidence checkpoint verifier & writer")
    parser.add_argument("--planner-root", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--action", choices=("verify", "write-checkpoint"), required=True)
    args = parser.parse_args(argv)

    root = args.planner_root.resolve()
    state_dir = root / "state"
    audit_dir = root / "audit"
    records_dir = root / "role-records"

    pins = verify_planner_runtime_pins()
    audit_chain = AuditChain(audit_dir / "audit_chain.jsonl")
    usage_ledger = UsageLedger(audit_dir / "usage_ledger.json")
    events = load_verified_planner_history(state_dir)
    rec = verify_role_records(records_dir, audit_chain=audit_chain, history_events=events)

    if args.action == "verify":
        cust = reconcile_external_checkpoint(
            state_dir=state_dir,
            audit_chain=audit_chain,
            usage_ledger=usage_ledger,
            external_checkpoint_path=args.checkpoint,
            runtime_pins=pins,
        )
        print(canonical_json({"status": "VERIFIED", "records": rec, "custody": cust}))
        return 0

    cp = write_external_checkpoint(
        state_dir=state_dir,
        audit_chain=audit_chain,
        usage_ledger=usage_ledger,
        external_checkpoint_path=args.checkpoint,
        runtime_pins=pins,
    )
    print(canonical_json({"status": "CHECKPOINT_WRITTEN", "records": rec, "checkpoint": cp}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
