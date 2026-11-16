"""Cross-session state recovery & integrity verification for ephemeral Antigravity VMs.

Saves durable recovery pointers under `~/.gemini/jetski/pm_ag_recovery/` (persisted
across VM resets) and reconstructs a verified workspace from GitHub/Drive snapshots:
- Rebuilds `registry/events.sqlite` from `registry/events_snapshot.jsonl`
- Verifies SHA-256 hash chain & monotone `ResearchMemory` lineage
- Re-validates baseline and authority digests
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any, Dict, Optional

from .core import (
    AuthorityGate,
    Ledger,
    ResearchMemoryManager,
    RuntimePaths,
    atomic_write_json,
    load_json,
    sha_file,
    utc_now_iso,
)
from .drive_sync import PROTOMIND_RESEARCH_FOLDER_ID, TASK_QUEUE_FOLDER_ID


def default_pointer_path() -> Path:
    return Path.home() / ".gemini/jetski/pm_ag_recovery/LATEST_POINTER.json"


def save_recovery_pointer(
    paths: RuntimePaths,
    *,
    pointer_path: Optional[Path] = None,
    drive_receipt: Optional[Dict[str, Any]] = None,
) -> Path:
    """Persist lightweight session recovery manifest under persistent `~/.gemini`."""
    dest = pointer_path or default_pointer_path()
    dest.parent.mkdir(parents=True, exist_ok=True)
    snap_path = paths.research_root / "registry/events_snapshot.jsonl"
    mem_path = paths.research_root / "memory/LATEST.json"
    status_path = paths.research_root / "state/STATUS.json"

    git_head = None
    if (paths.repo_root / ".git").exists():
        proc = subprocess.run(
            ["git", "-C", str(paths.repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            git_head = proc.stdout.strip()

    status = load_json(status_path) if status_path.exists() else {}
    memory = load_json(mem_path) if mem_path.exists() else {}

    pointer = {
        "schema": "pm_ag_recovery_pointer_v1",
        "saved_at": utc_now_iso(),
        "agent_id": paths.agent_id,
        "git_branch": paths.agent_branch,
        "git_head": git_head,
        "baseline_commit": paths.baseline_commit,
        "completed_cycles": status.get("completed_cycles", 0),
        "status": status.get("status", "UNKNOWN"),
        "memory_revisions": memory.get("revisions", 0),
        "memory_sha256": sha_file(mem_path) if mem_path.exists() else None,
        "events_snapshot_sha256": sha_file(snap_path) if snap_path.exists() else None,
        "drive_folders": {
            "protomind_research": PROTOMIND_RESEARCH_FOLDER_ID,
            "task_queue_root": TASK_QUEUE_FOLDER_ID,
            "task_queue_antigravity": (drive_receipt or {}).get("task_queue_antigravity_folder_id"),
            "antigravity_continuous": (drive_receipt or {}).get("antigravity_continuous_folder_id"),
        },
        "research_root": str(paths.research_root),
    }
    atomic_write_json(dest, pointer)
    return dest


def restore_workspace_from_snapshot(
    paths: RuntimePaths,
    *,
    snapshot_jsonl: Optional[Path] = None,
    expected_snapshot_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Restore & cryptographically verify `events.sqlite` + `ResearchMemory` lineage on a clean VM."""
    paths.ensure_dirs()
    snap = snapshot_jsonl or (paths.research_root / "registry/events_snapshot.jsonl")
    if not snap.exists():
        raise RuntimeError(f"INTEGRITY_FAILURE:missing ledger snapshot {snap}")
    actual_snap_sha = sha_file(snap)
    if expected_snapshot_sha256 and actual_snap_sha != expected_snapshot_sha256:
        raise RuntimeError("INTEGRITY_FAILURE:snapshot_sha256_mismatch")

    db_path = paths.research_root / "registry/events.sqlite"
    ledger = Ledger.restore_from_jsonl(snap, db_path)
    try:
        head_hash = ledger.verify()
        completed = ledger.records("CYCLE_COMPLETED")
    finally:
        ledger.close()

    auth_reg = paths.research_root / "authority/AUTHORITY_REGISTRY.json"
    if auth_reg.exists():
        AuthorityGate(paths).verify_sources()

    mem_mgr = ResearchMemoryManager(paths.research_root)
    mem_rev = mem_mgr.verify_lineage() if mem_mgr.latest_path.exists() else 0

    return {
        "restored": True,
        "events_db": str(db_path),
        "snapshot_sha256": actual_snap_sha,
        "ledger_head_hash": head_hash,
        "completed_cycles_restored": len(completed),
        "memory_revisions_verified": mem_rev,
    }
