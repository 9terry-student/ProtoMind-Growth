"""Cross-session Google Drive sync for Antigravity Autonomous Research (Codex-isolated)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Optional

from .core import RuntimePaths, atomic_write_json, sha_file, utc_now_iso

PROTOMIND_RESEARCH_FOLDER_ID = "1CGWsm4DqQIUCdwO1V-bd0FLzdKRimwRu"
TASK_QUEUE_FOLDER_ID = "1GZPgtphrwTwSOcQCB_ZXWX9pJJgBl9h-"


def _run_gdrive(args: List[str]) -> str:
    proc = subprocess.run(["gdrive", *args], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"gdrive {' '.join(args)} failed: {proc.stderr.strip() or proc.stdout.strip()}")
    return proc.stdout


def _ls_folder(folder_id: str) -> List[Dict[str, Any]]:
    raw = _run_gdrive(["--json", "readonly", "ls", folder_id])
    data = json.loads(raw) if raw.strip() else []
    if isinstance(data, dict) and "files" in data:
        return list(data["files"])
    return list(data) if isinstance(data, list) else []


def ensure_drive_folder(parent_id: str, name: str) -> str:
    for item in _ls_folder(parent_id):
        if item.get("name") == name and "folder" in str(item.get("mimeType", item.get("type", ""))).lower():
            return str(item["id"])
    _run_gdrive(["mutate", "mkdir", name, "--parent", parent_id])
    for item in _ls_folder(parent_id):
        if item.get("name") == name and "folder" in str(item.get("mimeType", item.get("type", ""))).lower():
            return str(item["id"])
    raise RuntimeError(f"Failed to locate created Drive folder {name} under {parent_id}")


def upsert_file_in_folder(folder_id: str, local_path: Path, remote_name: Optional[str] = None) -> Dict[str, Any]:
    name = remote_name or local_path.name
    existing = next((it for it in _ls_folder(folder_id) if it.get("name") == name), None)
    with tempfile.TemporaryDirectory() as tmpdir:
        src = local_path
        if name != local_path.name:
            src = Path(tmpdir) / name
            shutil.copyfile(local_path, src)
        if existing:
            _run_gdrive(["mutate", "update", str(existing["id"]), str(src)])
            file_id = str(existing["id"])
        else:
            _run_gdrive(["mutate", "upload", str(src), "--parent", folder_id])
            created = next((it for it in _ls_folder(folder_id) if it.get("name") == name), None)
            if not created:
                raise RuntimeError(f"Uploaded file {name} not visible in folder {folder_id}")
            file_id = str(created["id"])

    with tempfile.TemporaryDirectory() as verify_dir:
        rb_path = Path(verify_dir) / name
        _run_gdrive(["readonly", "download", file_id, "-o", str(rb_path)])
        readback_sha = sha_file(rb_path)

    local_sha = sha_file(local_path)
    return {
        "file_id": file_id,
        "name": name,
        "local_sha256": local_sha,
        "readback_sha256": readback_sha,
        "verified": readback_sha == local_sha,
    }


def sync_antigravity_to_drive(paths: RuntimePaths, extra_files: Optional[List[Path]] = None) -> Dict[str, Any]:
    """Upload Antigravity status, claims, ledger snapshot, memory, and awaiting specs to dedicated Drive folders.

    NEVER touches Codex's TaskQueue/continuous/ folder.
    """
    tq_ag_id = ensure_drive_folder(TASK_QUEUE_FOLDER_ID, "antigravity")
    ag_root_id = ensure_drive_folder(PROTOMIND_RESEARCH_FOLDER_ID, "AntigravityContinuous")
    ag_await_id = ensure_drive_folder(ag_root_id, "awaiting_authority")

    receipts: List[Dict[str, Any]] = []
    for rel in (
        "state/STATUS.json",
        "state/STATUS.md",
        "state/GOAL.json",
        "state/LATEST_RESULT.json",
        "registry/claims/CLAIMS.json",
    ):
        lp = paths.research_root / rel
        if lp.exists():
            receipts.append(upsert_file_in_folder(tq_ag_id, lp))

    for rel in (
        "memory/LATEST.json",
        "registry/events_snapshot.jsonl",
        "authority/AUTHORITY_REGISTRY.json",
        "registry/claims/CLAIMS.json",
    ):
        lp = paths.research_root / rel
        if lp.exists():
            rname = "ResearchMemory_LATEST.json" if rel == "memory/LATEST.json" else lp.name
            receipts.append(upsert_file_in_folder(ag_root_id, lp, remote_name=rname))

    for p in sorted((paths.research_root / "hypotheses/awaiting_authority").glob("*.json")):
        receipts.append(upsert_file_in_folder(ag_await_id, p))

    for fp in extra_files or []:
        if Path(fp).is_file():
            receipts.append(upsert_file_in_folder(ag_root_id, Path(fp)))

    report = {
        "synced_at": utc_now_iso(),
        "task_queue_antigravity_folder_id": tq_ag_id,
        "antigravity_continuous_folder_id": ag_root_id,
        "all_sha256_verified": all(r.get("verified") for r in receipts),
        "files": receipts,
    }
    atomic_write_json(paths.research_root / "state/DRIVE_SYNC_RECEIPT.json", report)
    return report


def main() -> int:
    from .supervisor import default_runtime_paths
    parser = argparse.ArgumentParser(description="Sync Antigravity autonomous state to dedicated Drive folders")
    parser.add_argument("--extra", nargs="*", default=[], help="Additional artifact files to upload")
    args = parser.parse_args()
    paths = default_runtime_paths()
    res = sync_antigravity_to_drive(paths, [Path(x) for x in args.extra])
    print(json.dumps(res, indent=2))
    return 0 if res["all_sha256_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
