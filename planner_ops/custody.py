"""Tamper-evident operational audit chain, artifact verification, and external checkpoint reconciliation."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

from .runtime_pins import (
    assert_no_reparse_ancestors,
    assert_regular_single_link,
    atomic_write_bytes,
    atomic_write_json,
    canonical_json,
    sha256_bytes,
    sha256_json,
)
from .usage_gate import UsageLedger


class AuditChain:
    """Hash-chained JSONL operational audit log."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.entries: list[dict] = []
        self._load_and_verify()

    @property
    def head(self) -> str | None:
        return self.entries[-1]["sha256"] if self.entries else None

    def _load_and_verify(self) -> None:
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


def verify_role_records(records_dir: Path) -> dict:
    """Verify integrity of every completed role record directory (observation + raw events + answer + job)."""
    checked = 0
    if not records_dir.exists():
        return {"checked_records": 0}
    assert_no_reparse_ancestors(records_dir)
    for task_dir in sorted(p for p in records_dir.iterdir() if p.is_dir()):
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
        checked += 1
    return {"checked_records": checked}


def reconcile_external_checkpoint(
    *,
    state_dir: Path,
    audit_chain: AuditChain,
    usage_ledger: UsageLedger,
    external_checkpoint_path: Path | None,
) -> dict:
    """Detect local deletion, rollback, or rewrite by reconciling against an external checkpoint."""
    events = load_verified_planner_history(state_dir)
    if external_checkpoint_path is None or not (
        external_checkpoint_path.exists() or external_checkpoint_path.is_symlink()
    ):
        return {
            "checkpoint_present": False,
            "local_history_events": len(events),
            "local_history_head": events[-1]["sha256"] if events else None,
            "local_audit_events": len(audit_chain.entries),
            "local_audit_head": audit_chain.head,
            "local_usage_entries": len(usage_ledger.entries),
            "local_usage_head": usage_ledger.head,
        }

    cp_raw = assert_regular_single_link(external_checkpoint_path, max_bytes=256_000)
    cp = json.loads(cp_raw.decode("utf-8"))
    if cp.get("checkpoint_sha256") != sha256_json({k: v for k, v in cp.items() if k != "checkpoint_sha256"}):
        raise RuntimeError("CUSTODY_MISMATCH: external checkpoint self-hash invalid")

    # 1. History monotonic lineage check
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

    # 2. Audit chain monotonic lineage check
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

    # 3. Usage ledger monotonic lineage check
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
    """Persist monotonic checkpoint receipt to external custody path."""
    events = load_verified_planner_history(state_dir)
    history_path = state_dir / "history.json"
    history_file_sha = sha256_bytes(history_path.read_bytes()) if history_path.is_file() else None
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
