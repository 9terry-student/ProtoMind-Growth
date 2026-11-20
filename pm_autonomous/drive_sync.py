"""Cross-session Google Drive & GitHub snapshot backup for Antigravity Autonomous Research (Codex-isolated)."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from functools import partial
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import tarfile
import tempfile
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple
import uuid

from .core import (
    Ledger,
    RuntimePaths,
    atomic_write_json,
    digest,
    load_json,
    sha_file,
    utc_now_iso,
)

PROTOMIND_RESEARCH_FOLDER_ID = "1CGWsm4DqQIUCdwO1V-bd0FLzdKRimwRu"
TASK_QUEUE_FOLDER_ID = "1GZPgtphrwTwSOcQCB_ZXWX9pJJgBl9h-"

HISTORICAL_CYCLE_IDS = frozenset(
    {
        None,
        "ag-e3615165f9b14785",
        "ag-1528eb40fa3d4a7a",
        "ag-f39315869a994758",
        "ag-ceb017526e634a5b",
    }
)


def _run_bounded_command(args, *, start_guard=None, check_cancelled=None, timeout, mutation=False, env=None):
    # Regular files prevent inherited descendant pipes from delaying cleanup.
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        with start_guard() if start_guard else nullcontext():
            if check_cancelled:
                check_cancelled()
            proc = subprocess.Popen(args, stdout=out, stderr=err, env=env, stdin=subprocess.DEVNULL)
        deadline = time.monotonic() + timeout
        try:
            while True:
                if check_cancelled:
                    check_cancelled()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    category = "UNKNOWN_OUTCOME" if mutation else "WAIT_BACKUP"
                    raise RuntimeError(f"{category}:backup command exceeded its time limit")
                try:
                    status = proc.wait(timeout=min(.25, remaining))
                    if check_cancelled:
                        check_cancelled()
                    if time.monotonic() < deadline:
                        break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if proc.poll() is None:
                proc.kill()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
        out.seek(0)
        err.seek(0)
        return subprocess.CompletedProcess(args, status, out.read(), err.read())


def _run_gdrive(args: List[str], *, start_guard=None, check_cancelled=None, timeout=None, mutation=False) -> str:
    if timeout is None:
        proc = subprocess.run(["gdrive", *args], capture_output=True, text=True, check=False)
        stdout, stderr = proc.stdout, proc.stderr
    else:
        proc = _run_bounded_command(["gdrive", *args], start_guard=start_guard, check_cancelled=check_cancelled,
                                    timeout=timeout, mutation=mutation)
        stdout, stderr = proc.stdout.decode(errors="replace"), proc.stderr.decode(errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"gdrive {' '.join(args)} failed: {stderr.strip() or stdout.strip()}")
    return stdout


def _ls_folder(folder_id: str, *, read_runner=None) -> List[Dict[str, Any]]:
    raw = (read_runner or _run_gdrive)(["--json", "readonly", "ls", folder_id, "--max", "0"])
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


def upsert_file_in_folder(
    folder_id: str,
    local_path: Path,
    remote_name: Optional[str] = None,
    *,
    folder_listing: Optional[List[Dict[str, Any]]] = None,
    verify_tar_manifest: Optional[Dict[str, Dict[str, Any]]] = None,
    journal_dir: Optional[Path] = None,
    mutation_guard=None,
    read_runner=None,
    mutation_cancelled=None,
) -> Dict[str, Any]:
    def mutate(args):
        if mutation_guard is None:
            return _run_gdrive(args)
        return _run_gdrive(args, start_guard=mutation_guard, check_cancelled=mutation_cancelled, timeout=90, mutation=True)

    def list_folder():
        return _ls_folder(folder_id, read_runner=read_runner) if read_runner else _ls_folder(folder_id)

    name = remote_name or local_path.name
    items = folder_listing if folder_listing is not None else list_folder()
    matches = [it for it in items if it.get("name") == name]
    if len(matches) > 1:
        raise RuntimeError(f"INTEGRITY_FAILURE:duplicate Drive name {name} in {folder_id}")
    existing = matches[0] if matches else None
    local_sha = sha_file(local_path)
    journal = journal_dir / f"{digest([folder_id, name])}.json" if journal_dir is not None else None
    prior = load_json(journal) if journal and journal.is_file() else {}

    def readback(file_id: str) -> tuple[str, Optional[bool]]:
        with tempfile.TemporaryDirectory() as verify_dir:
            rb_path = Path(verify_dir) / name
            (read_runner or _run_gdrive)(["readonly", "download", file_id, "-o", str(rb_path)])
            members_verified = None
            if verify_tar_manifest is not None:
                members_verified = _verify_tar_members_sha256(rb_path, verify_tar_manifest)
            return sha_file(rb_path), members_verified

    readback_sha, members_verified = None, None
    if existing:
        file_id = str(existing["id"])
        readback_sha, members_verified = readback(file_id)
    if prior.get("status") == "INTENT":
        previous_id = prior.get("file_id")
        if (
            not existing or readback_sha != prior["sha256"]
            or (previous_id is not None and previous_id != file_id)
        ):
            raise RuntimeError(f"UNKNOWN_OUTCOME:Drive upload requires reconciliation for {name}")
        atomic_write_json(journal, {**prior, "status": "VERIFIED", "file_id": file_id})

    if existing and readback_sha == local_sha:
        return {
            "file_id": file_id, "name": name, "bytes": local_path.stat().st_size,
            "local_sha256": local_sha, "readback_sha256": readback_sha,
            "verified": members_verified is not False,
            **({"tar_members_verified": members_verified} if members_verified is not None else {}),
        }
    if journal is not None:
        atomic_write_json(journal, {
            "status": "INTENT", "folder_id": folder_id, "name": name, "sha256": local_sha,
            "file_id": str(existing["id"]) if existing else None,
        })
    with tempfile.TemporaryDirectory() as tmpdir:
        src = local_path
        if name != local_path.name:
            src = Path(tmpdir) / name
            shutil.copyfile(local_path, src)
        if existing:
            mutate(["mutate", "update", str(existing["id"]), str(src)])
            file_id = str(existing["id"])
        else:
            out = mutate(["mutate", "upload", str(src), "--parent", folder_id])
            m = re.search(r"\(ID:\s*([^)]+)\)", out)
            if m:
                file_id = m.group(1).strip()
            else:
                created = [it for it in list_folder() if it.get("name") == name]
                if len(created) != 1:
                    raise RuntimeError(f"UNKNOWN_OUTCOME:Drive upload ID not determined for {name}")
                file_id = str(created[0]["id"])

    readback_sha, members_verified = readback(file_id)
    verified = (readback_sha == local_sha) and (members_verified is None or members_verified is True)
    if verified and journal is not None:
        atomic_write_json(journal, {
            "status": "VERIFIED", "folder_id": folder_id, "name": name, "sha256": local_sha, "file_id": file_id,
        })
    res: Dict[str, Any] = {
        "file_id": file_id,
        "name": name,
        "bytes": local_path.stat().st_size,
        "local_sha256": local_sha,
        "readback_sha256": readback_sha,
        "verified": verified,
    }
    if members_verified is not None:
        res["tar_members_verified"] = members_verified
    return res


def _verify_tar_members_sha256(tar_path: Path, expected_manifest: Dict[str, Dict[str, Any]]) -> bool:
    found: Dict[str, str] = {}
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            fh = tf.extractfile(member)
            if fh is None:
                return False
            h = hashlib.sha256()
            while True:
                chunk = fh.read(65536)
                if not chunk:
                    break
                h.update(chunk)
            found[member.name] = h.hexdigest()
    if set(found.keys()) != set(expected_manifest.keys()):
        return False
    return all(found[k] == expected_manifest[k]["sha256"] for k in expected_manifest)


def _write_deterministic_tar_gz(dest_tar: Path, entries: List[Tuple[str, Path]]) -> Dict[str, Dict[str, Any]]:
    manifest: Dict[str, Dict[str, Any]] = {}
    dest_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest_tar, "w:gz", compresslevel=6) as tf:
        for rel_name, src_path in sorted(entries, key=lambda x: x[0]):
            info = tf.gettarinfo(str(src_path), arcname=rel_name)
            info.uid = 0
            info.gid = 0
            info.uname = "antigravity"
            info.gname = "antigravity"
            info.mtime = 0
            with open(src_path, "rb") as fh:
                tf.addfile(info, fh)
            manifest[rel_name] = {
                "sha256": sha_file(src_path),
                "bytes": src_path.stat().st_size,
            }
    return manifest


def build_memory_provenance(research_root: Path) -> Dict[str, Any]:
    """Classify each ResearchMemory revision into reconstructed-historical vs live-VM-original."""
    mem_dir = research_root / "memory"
    entries: List[Dict[str, Any]] = []
    for p in sorted(mem_dir.glob("revision-*.json")):
        data = load_json(p)
        rev_num = int(data.get("revisions", -1))
        cids = {c.get("cycle_id") for c in data.get("confirmed_facts", [])}
        falsified_cids = {f.get("cycle_id") for f in data.get("falsified", [])}
        all_cids = cids | falsified_cids
        is_reconstructed_historical = (rev_num <= 5) and all_cids.issubset(HISTORICAL_CYCLE_IDS)
        entries.append(
            {
                "file": p.name,
                "revision": rev_num,
                "sha256": sha_file(p),
                "bytes": p.stat().st_size,
                "provenance_class": (
                    "RECONSTRUCTED_HISTORICAL_DURING_VM_RECOVERY"
                    if is_reconstructed_historical
                    else "LIVE_VM_ORIGINAL"
                ),
                "note": (
                    "Historical Cycles 0-4 / wait-authority lineage reconstructed on 2026-11-16T16:42Z from Cycle 4 external snapshot & ledger during VM recovery; preserved read-only without modifying Cycle 0-4 facts."
                    if is_reconstructed_historical
                    else "Live VM original revision generated during post-upgrade continuous autonomous execution (Cycle 5+)."
                ),
                "confirmed_cycle_ids": [c.get("cycle_id") for c in data.get("confirmed_facts", []) if c.get("cycle_id")],
            }
        )
    latest_p = mem_dir / "LATEST.json"
    provenance = {
        "schema": "pm_ag_memory_provenance_v1",
        "latest_revision": load_json(latest_p).get("revisions") if latest_p.exists() else None,
        "latest_sha256": sha_file(latest_p) if latest_p.exists() else None,
        "revisions": entries,
    }
    provenance_path = mem_dir / "MEMORY_PROVENANCE.json"
    if provenance_path.exists():
        previous = load_json(provenance_path)
        generated_at = previous.pop("generated_at", None)
        if isinstance(generated_at, str) and previous == provenance:
            return {**provenance, "generated_at": generated_at}
    return {**provenance, "generated_at": utc_now_iso()}


def _collect_cycle_entries(research_root: Path, cycle_id: str) -> List[Tuple[str, Path]]:
    entries: List[Tuple[str, Path]] = []
    exp_dir = research_root / "experiments" / cycle_id
    if exp_dir.exists():
        for p in sorted(exp_dir.rglob("*")):
            if p.is_file():
                entries.append((f"experiments/{cycle_id}/{p.relative_to(exp_dir).as_posix()}", p))
    art_dir = research_root / "artifacts" / cycle_id
    if art_dir.exists():
        for p in sorted(art_dir.rglob("*")):
            if p.is_file():
                entries.append((f"artifacts/{cycle_id}/{p.relative_to(art_dir).as_posix()}", p))
    ckpt_dir = research_root / "checkpoints/antigravity" / cycle_id
    if ckpt_dir.exists():
        for p in sorted(ckpt_dir.rglob("*")):
            if p.is_file():
                entries.append((f"checkpoints/antigravity/{cycle_id}/{p.relative_to(ckpt_dir).as_posix()}", p))
    slots_root = research_root / "slots"
    if slots_root.exists():
        for slot_dir in sorted(slots_root.iterdir()):
            job_p = slot_dir / "job.json"
            if not job_p.is_file():
                continue
            try:
                job = load_json(job_p)
            except Exception:
                continue
            if job.get("cycle_id") == cycle_id:
                for p in sorted(slot_dir.rglob("*")):
                    if p.is_file():
                        entries.append((f"slots/{slot_dir.name}/{p.relative_to(slot_dir).as_posix()}", p))
    return entries


def _upsert_cached_file(
    *,
    folder_id: str,
    folder_items: List[Dict[str, Any]],
    local_path: Path,
    remote_name: str,
    cache: Dict[str, Any],
    cache_key: str,
    uploader=upsert_file_in_folder,
) -> Dict[str, Any]:
    local_sha = sha_file(local_path)
    matches = [it for it in folder_items if it.get("name") == remote_name]
    existing = matches[0] if len(matches) == 1 else None
    prev = cache.get(cache_key)
    if (
        existing
        and isinstance(prev, dict)
        and prev.get("verified") is True
        and prev.get("local_sha256") == local_sha
        and prev.get("file_id") == str(existing["id"])
    ):
        return {**prev, "name": remote_name, "cached": True}
    res = uploader(
        folder_id,
        local_path,
        remote_name=remote_name,
        folder_listing=folder_items,
    )
    res["cached"] = False
    cache[cache_key] = res
    return res


def _resolve_local_drive_research_root(explicit_root: Optional[Path] = None) -> Optional[Path]:
    if explicit_root is not None:
        return Path(explicit_root)
    env_root = os.environ.get("PM_DRIVE_RESEARCH_ROOT")
    if env_root:
        p = Path(env_root)
        if p.exists():
            return p
    default_win = Path(r"G:\내 드라이브\ProtoMind-Research")
    if default_win.is_dir():
        return default_win
    return None


def _verified_sqlite_backup(research_root: Path) -> Path:
    """Copy committed pages, including WAL, then verify against the portable snapshot."""
    registry = research_root / "registry"
    source = registry / "events.sqlite"
    staging = research_root / "state/backup-staging"
    staging.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=staging) as tmp:
        candidate = Path(tmp) / source.name
        live = sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)
        snapshot = sqlite3.connect(candidate)
        try:
            live.backup(snapshot)
            snapshot.execute("PRAGMA journal_mode=DELETE")
        finally:
            snapshot.close()
            live.close()
        verified = Ledger.restore_from_jsonl(registry / "events_snapshot.jsonl", candidate)
        verified.close()
        destination = staging / source.name
        os.replace(candidate, destination)
    return destination


def _backup_source(paths: RuntimePaths, relative: str) -> Path:
    source = paths.research_root / relative
    if relative == "registry/events.sqlite" and source.is_file():
        return _verified_sqlite_backup(paths.research_root)
    return source


def _atomic_copy_verified(
    src: Path,
    dest: Path,
    *,
    verify_tar_manifest: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    local_sha = sha_file(src)
    tmp = dest.with_name(f"{dest.name}.{uuid.uuid4().hex}.tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dest)
    readback_sha = sha_file(dest)
    members_verified: Optional[bool] = None
    if verify_tar_manifest is not None:
        members_verified = _verify_tar_members_sha256(dest, verify_tar_manifest)
    verified = (readback_sha == local_sha) and (members_verified is None or members_verified is True)
    res: Dict[str, Any] = {
        "file_id": f"local:{dest}",
        "name": dest.name,
        "path": str(dest),
        "bytes": src.stat().st_size,
        "local_sha256": local_sha,
        "readback_sha256": readback_sha,
        "verified": verified,
    }
    if members_verified is not None:
        res["tar_members_verified"] = members_verified
    return res


def sync_antigravity_to_local_drive(
    paths: RuntimePaths,
    drive_research_root: Path,
    extra_files: Optional[List[Path]] = None,
    *,
    stage_label: Optional[str] = None,
    include_cycles: bool = True,
    include_code_snapshot: bool = True,
) -> Dict[str, Any]:
    """Mirror Antigravity state, memory, ledger, cycles, and code to mounted Drive Desktop folder with SHA-256 readback."""
    drive_research_root = drive_research_root.resolve()
    if any(part.casefold().startswith("contramamba") for part in drive_research_root.parts):
        raise RuntimeError("CONFLICT:ProtoMind backup cannot use a ContraMamba Drive namespace")
    tq_ag_dir = drive_research_root / "TaskQueue/antigravity"
    ag_root_dir = drive_research_root / "AntigravityContinuous"
    ag_await_dir = ag_root_dir / "awaiting_authority"
    ag_runnable_dir = ag_root_dir / "runnable"
    ag_mem_dir = ag_root_dir / "memory"
    ag_cycles_dir = ag_root_dir / "cycles"
    ag_code_dir = ag_root_dir / "code_snapshot"
    for d in (tq_ag_dir, ag_root_dir, ag_await_dir, ag_runnable_dir, ag_mem_dir, ag_cycles_dir, ag_code_dir):
        d.mkdir(parents=True, exist_ok=True)

    receipts: List[Dict[str, Any]] = []
    for rel in (
        "state/STATUS.json",
        "state/STATUS.md",
        "state/GOAL.json",
        "state/LATEST_RESULT.json",
        "state/HEARTBEAT.json",
        "registry/claims/CLAIMS.json",
    ):
        lp = paths.research_root / rel
        if lp.exists():
            receipts.append(_atomic_copy_verified(lp, tq_ag_dir / lp.name))

    mem_prov = build_memory_provenance(paths.research_root)
    mem_prov_path = paths.research_root / "memory/MEMORY_PROVENANCE.json"
    atomic_write_json(mem_prov_path, mem_prov)

    for rel in (
        "memory/LATEST.json",
        "memory/MEMORY_PROVENANCE.json",
        "registry/events_snapshot.jsonl",
        "registry/events.sqlite",
        "authority/AUTHORITY_REGISTRY.json",
        "authority/RESEARCH_CONSTITUTION.md",
        "authority/USER_AUTHORITY_SCOPE.md",
        "authority/SCIENTIFIC_AUTHORITY.md",
        "authority/GRADIENT_OWNERSHIP_REGISTRY.json",
        "authority/DEV_SEED_REGISTRY.json",
        "authority/SEED_REGISTRY.json",
        "authority/FORBIDDEN_OPERATIONS.json",
        "registry/claims/CLAIMS.json",
        "state/HEARTBEAT.json",
        "logs/errors.jsonl",
    ):
        lp = _backup_source(paths, rel)
        if lp.exists():
            rname = "ResearchMemory_LATEST.json" if rel == "memory/LATEST.json" else lp.name
            receipts.append(_atomic_copy_verified(lp, ag_root_dir / rname))

    for mp in sorted((paths.research_root / "memory").glob("*.json")):
        receipts.append(_atomic_copy_verified(mp, ag_mem_dir / mp.name))

    for p in sorted((paths.research_root / "hypotheses/awaiting_authority").glob("*.json")):
        receipts.append(_atomic_copy_verified(p, ag_await_dir / p.name))

    for p in sorted((paths.research_root / "hypotheses/runnable").glob("*.json")):
        receipts.append(_atomic_copy_verified(p, ag_runnable_dir / p.name))

    cycle_receipts: Dict[str, Any] = {}
    if include_cycles and (paths.research_root / "experiments").exists():
        for cdir in sorted((paths.research_root / "experiments").iterdir()):
            if not cdir.is_dir():
                continue
            cid = cdir.name
            entries = _collect_cycle_entries(paths.research_root, cid)
            if not entries:
                continue
            inner_manifest = {
                rel: {"sha256": sha_file(src), "bytes": src.stat().st_size}
                for rel, src in entries
            }
            content_digest = digest(inner_manifest)
            bundle_name = f"cycle_{cid}.tar.gz"
            manifest_name = f"cycle_{cid}_MANIFEST_SHA256.json"
            dest_man = ag_cycles_dir / manifest_name
            dest_tar = ag_cycles_dir / bundle_name
            if dest_man.exists() and dest_tar.exists():
                try:
                    existing_man = load_json(dest_man)
                    if (
                        existing_man.get("content_digest") == content_digest
                        and sha_file(dest_tar) == existing_man.get("bundle_sha256")
                    ):
                        b_rec = {
                            "file_id": f"local:{dest_tar}",
                            "name": bundle_name,
                            "bytes": dest_tar.stat().st_size,
                            "local_sha256": existing_man["bundle_sha256"],
                            "readback_sha256": existing_man["bundle_sha256"],
                            "verified": True,
                            "cached": True,
                        }
                        m_rec = {
                            "file_id": f"local:{dest_man}",
                            "name": manifest_name,
                            "bytes": dest_man.stat().st_size,
                            "local_sha256": sha_file(dest_man),
                            "readback_sha256": sha_file(dest_man),
                            "verified": True,
                            "cached": True,
                        }
                        cycle_receipts[cid] = {
                            "cycle_id": cid,
                            "content_digest": content_digest,
                            "file_count": len(inner_manifest),
                            "verified": True,
                            "bundle": b_rec,
                            "manifest": m_rec,
                            "cached": True,
                        }
                        receipts.extend([b_rec, m_rec])
                        continue
                except Exception:
                    pass

            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                tar_p = td_p / bundle_name
                written_manifest = _write_deterministic_tar_gz(tar_p, entries)
                tar_sha = sha_file(tar_p)
                man_p = td_p / manifest_name
                atomic_write_json(
                    man_p,
                    {
                        "cycle_id": cid,
                        "generated_at": utc_now_iso(),
                        "content_digest": content_digest,
                        "bundle_name": bundle_name,
                        "bundle_sha256": tar_sha,
                        "bundle_bytes": tar_p.stat().st_size,
                        "file_count": len(written_manifest),
                        "files": written_manifest,
                    },
                )
                b_res = _atomic_copy_verified(tar_p, dest_tar, verify_tar_manifest=written_manifest)
                m_res = _atomic_copy_verified(man_p, dest_man)
            c_rec = {
                "cycle_id": cid,
                "content_digest": content_digest,
                "file_count": len(inner_manifest),
                "verified": bool(b_res.get("verified") and m_res.get("verified")),
                "bundle": b_res,
                "manifest": m_res,
                "cached": False,
            }
            cycle_receipts[cid] = c_rec
            receipts.extend([b_res, m_res])

    if include_code_snapshot and (paths.repo_root / "pm_autonomous").exists():
        code_entries: List[Tuple[str, Path]] = []
        for p in sorted((paths.repo_root / "pm_autonomous").rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
                code_entries.append((f"pm_autonomous/{p.relative_to(paths.repo_root / 'pm_autonomous').as_posix()}", p))
        code_manifest = {rel: {"sha256": sha_file(src), "bytes": src.stat().st_size} for rel, src in code_entries}
        code_digest = digest(code_manifest)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            tar_p = td_p / "pm_autonomous_code.tar.gz"
            written_manifest = _write_deterministic_tar_gz(tar_p, code_entries)
            man_p = td_p / "pm_autonomous_code_MANIFEST_SHA256.json"
            atomic_write_json(
                man_p,
                {
                    "generated_at": utc_now_iso(),
                    "content_digest": code_digest,
                    "bundle_sha256": sha_file(tar_p),
                    "file_count": len(written_manifest),
                    "files": written_manifest,
                },
            )
            cb_res = _atomic_copy_verified(tar_p, ag_code_dir / "pm_autonomous_code.tar.gz", verify_tar_manifest=written_manifest)
            cm_res = _atomic_copy_verified(man_p, ag_code_dir / "pm_autonomous_code_MANIFEST_SHA256.json")
        receipts.extend([cb_res, cm_res])

    for fp in extra_files or []:
        if Path(fp).is_file():
            receipts.append(_atomic_copy_verified(Path(fp), ag_root_dir / Path(fp).name))

    status_obj = load_json(paths.research_root / "state/STATUS.json") if (paths.research_root / "state/STATUS.json").exists() else {}
    backup_manifest = {
        "schema": "pm_ag_drive_backup_manifest_v2",
        "synced_at": utc_now_iso(),
        "sync_mode": "LOCAL_DRIVE_DESKTOP_VERIFIED",
        "stage_label": stage_label or status_obj.get("stage"),
        "completed_cycles": status_obj.get("completed_cycles"),
        "hypothesis_id": status_obj.get("hypothesis_id"),
        "memory_revisions": mem_prov.get("latest_revision"),
        "memory_provenance": mem_prov,
        "cycles_verified": {cid: {"file_count": v["file_count"], "bundle_sha256": v["bundle"]["local_sha256"], "verified": v["verified"]} for cid, v in cycle_receipts.items()},
        "all_sha256_verified": all(r.get("verified") for r in receipts),
    }
    manifest_local = paths.research_root / "state/BACKUP_MANIFEST.json"
    atomic_write_json(manifest_local, backup_manifest)
    receipts.append(_atomic_copy_verified(manifest_local, ag_root_dir / "BACKUP_MANIFEST.json"))

    report = {
        "synced_at": utc_now_iso(),
        "sync_mode": "LOCAL_DRIVE_DESKTOP_VERIFIED",
        "drive_research_root": str(drive_research_root),
        "stage_label": stage_label or status_obj.get("stage"),
        "task_queue_antigravity_folder_id": str(tq_ag_dir),
        "antigravity_continuous_folder_id": str(ag_root_dir),
        "all_sha256_verified": all(r.get("verified") for r in receipts),
        "total_files_checked": len(receipts),
        "files": receipts,
    }
    atomic_write_json(paths.research_root / "state/DRIVE_SYNC_RECEIPT.json", report)
    return report


def sync_antigravity_to_drive(
    paths: RuntimePaths,
    extra_files: Optional[List[Path]] = None,
    *,
    stage_label: Optional[str] = None,
    include_cycles: bool = True,
    include_code_snapshot: bool = True,
    drive_research_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Upload full Antigravity state, memory lineage, ledger, cycles, checkpoints, and code to Drive with SHA-256 readback.

    NEVER touches Codex's TaskQueue/continuous/ folder or overwrites newer state with older snapshots.
    """
    if drive_research_root is not None or shutil.which("gdrive") is None:
        local_root = _resolve_local_drive_research_root(drive_research_root)
        if local_root is not None:
            return sync_antigravity_to_local_drive(
                paths,
                local_root,
                extra_files=extra_files,
                stage_label=stage_label,
                include_cycles=include_cycles,
                include_code_snapshot=include_code_snapshot,
            )
    tq_ag_id = ensure_drive_folder(TASK_QUEUE_FOLDER_ID, "antigravity")
    ag_root_id = ensure_drive_folder(PROTOMIND_RESEARCH_FOLDER_ID, "AntigravityContinuous")
    ag_await_id = ensure_drive_folder(ag_root_id, "awaiting_authority")
    ag_runnable_id = ensure_drive_folder(ag_root_id, "runnable")
    ag_mem_id = ensure_drive_folder(ag_root_id, "memory")
    ag_cycles_id = ensure_drive_folder(ag_root_id, "cycles")
    ag_code_id = ensure_drive_folder(ag_root_id, "code_snapshot")

    cache_path = paths.research_root / "state/DRIVE_FILE_CACHE.json"
    journal_dir = paths.research_root / "state/drive-upload-journal"
    upsert = partial(upsert_file_in_folder, journal_dir=journal_dir)
    upsert_cached = partial(_upsert_cached_file, uploader=upsert)
    cache: Dict[str, Any] = load_json(cache_path) if cache_path.exists() else {}
    if any(load_json(intent).get("status") == "INTENT" for intent in journal_dir.glob("*.json")):
        cache = {}
    file_cache: Dict[str, Any] = dict(cache.get("files", {}))
    cycle_cache: Dict[str, Any] = dict(cache.get("cycles", {}))

    tq_items = _ls_folder(tq_ag_id)
    root_items = _ls_folder(ag_root_id)
    await_items = _ls_folder(ag_await_id)
    runnable_items = _ls_folder(ag_runnable_id)
    mem_items = _ls_folder(ag_mem_id)
    cycles_items = _ls_folder(ag_cycles_id)
    code_items = _ls_folder(ag_code_id)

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
            receipts.append(
                upsert_cached(
                    folder_id=tq_ag_id,
                    folder_items=tq_items,
                    local_path=lp,
                    remote_name=lp.name,
                    cache=file_cache,
                    cache_key=f"tq:{lp.name}",
                )
            )

    mem_prov = build_memory_provenance(paths.research_root)
    mem_prov_path = paths.research_root / "memory/MEMORY_PROVENANCE.json"
    atomic_write_json(mem_prov_path, mem_prov)

    for rel in (
        "memory/LATEST.json",
        "memory/MEMORY_PROVENANCE.json",
        "registry/events_snapshot.jsonl",
        "registry/events.sqlite",
        "authority/AUTHORITY_REGISTRY.json",
        "authority/RESEARCH_CONSTITUTION.md",
        "authority/USER_AUTHORITY_SCOPE.md",
        "authority/SCIENTIFIC_AUTHORITY.md",
        "authority/GRADIENT_OWNERSHIP_REGISTRY.json",
        "authority/DEV_SEED_REGISTRY.json",
        "authority/SEED_REGISTRY.json",
        "authority/FORBIDDEN_OPERATIONS.json",
        "registry/claims/CLAIMS.json",
    ):
        lp = _backup_source(paths, rel)
        if lp.exists():
            rname = "ResearchMemory_LATEST.json" if rel == "memory/LATEST.json" else lp.name
            receipts.append(
                upsert_cached(
                    folder_id=ag_root_id,
                    folder_items=root_items,
                    local_path=lp,
                    remote_name=rname,
                    cache=file_cache,
                    cache_key=f"root:{rname}",
                )
            )

    for mp in sorted((paths.research_root / "memory").glob("*.json")):
        receipts.append(
            upsert_cached(
                folder_id=ag_mem_id,
                folder_items=mem_items,
                local_path=mp,
                remote_name=mp.name,
                cache=file_cache,
                cache_key=f"mem:{mp.name}",
            )
        )

    for p in sorted((paths.research_root / "hypotheses/awaiting_authority").glob("*.json")):
        receipts.append(
            upsert_cached(
                folder_id=ag_await_id,
                folder_items=await_items,
                local_path=p,
                remote_name=p.name,
                cache=file_cache,
                cache_key=f"await:{p.name}",
            )
        )

    for p in sorted((paths.research_root / "hypotheses/runnable").glob("*.json")):
        receipts.append(
            upsert_cached(
                folder_id=ag_runnable_id,
                folder_items=runnable_items,
                local_path=p,
                remote_name=p.name,
                cache=file_cache,
                cache_key=f"runnable:{p.name}",
            )
        )

    cycle_receipts: Dict[str, Any] = {}
    if include_cycles and (paths.research_root / "experiments").exists():
        for cdir in sorted((paths.research_root / "experiments").iterdir()):
            if not cdir.is_dir():
                continue
            cid = cdir.name
            entries = _collect_cycle_entries(paths.research_root, cid)
            if not entries:
                continue
            inner_manifest = {
                rel: {"sha256": sha_file(src), "bytes": src.stat().st_size}
                for rel, src in entries
            }
            content_digest = digest(inner_manifest)
            bundle_name = f"cycle_{cid}.tar.gz"
            manifest_name = f"cycle_{cid}_MANIFEST_SHA256.json"
            existing_b = next((it for it in cycles_items if it.get("name") == bundle_name), None)
            existing_m = next((it for it in cycles_items if it.get("name") == manifest_name), None)
            prev_c = cycle_cache.get(cid)
            if (
                existing_b
                and existing_m
                and isinstance(prev_c, dict)
                and prev_c.get("content_digest") == content_digest
                and prev_c.get("verified") is True
                and prev_c.get("bundle", {}).get("file_id") == str(existing_b["id"])
                and prev_c.get("manifest", {}).get("file_id") == str(existing_m["id"])
            ):
                cycle_receipts[cid] = {**prev_c, "cached": True}
                receipts.append({**prev_c["bundle"], "cached": True})
                receipts.append({**prev_c["manifest"], "cached": True})
                continue

            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                tar_p = td_p / bundle_name
                written_manifest = _write_deterministic_tar_gz(tar_p, entries)
                tar_sha = sha_file(tar_p)
                man_p = td_p / manifest_name
                atomic_write_json(
                    man_p,
                    {
                        "cycle_id": cid,
                        "generated_at": utc_now_iso(),
                        "content_digest": content_digest,
                        "bundle_name": bundle_name,
                        "bundle_sha256": tar_sha,
                        "bundle_bytes": tar_p.stat().st_size,
                        "file_count": len(written_manifest),
                        "files": written_manifest,
                    },
                )
                b_res = upsert(
                    ag_cycles_id,
                    tar_p,
                    remote_name=bundle_name,
                    folder_listing=cycles_items,
                    verify_tar_manifest=written_manifest,
                )
                m_res = upsert(
                    ag_cycles_id,
                    man_p,
                    remote_name=manifest_name,
                    folder_listing=cycles_items,
                )
            c_rec = {
                "cycle_id": cid,
                "content_digest": content_digest,
                "file_count": len(inner_manifest),
                "verified": bool(b_res.get("verified") and m_res.get("verified")),
                "bundle": b_res,
                "manifest": m_res,
                "cached": False,
            }
            cycle_cache[cid] = c_rec
            cycle_receipts[cid] = c_rec
            receipts.append(b_res)
            receipts.append(m_res)

    if include_code_snapshot and (paths.repo_root / "pm_autonomous").exists():
        code_entries: List[Tuple[str, Path]] = []
        for p in sorted((paths.repo_root / "pm_autonomous").rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
                code_entries.append((f"pm_autonomous/{p.relative_to(paths.repo_root / 'pm_autonomous').as_posix()}", p))
        code_manifest = {rel: {"sha256": sha_file(src), "bytes": src.stat().st_size} for rel, src in code_entries}
        code_digest = digest(code_manifest)
        prev_code = cache.get("code_snapshot")
        existing_cb = next((it for it in code_items if it.get("name") == "pm_autonomous_code.tar.gz"), None)
        existing_cm = next((it for it in code_items if it.get("name") == "pm_autonomous_code_MANIFEST_SHA256.json"), None)
        if (
            existing_cb
            and existing_cm
            and isinstance(prev_code, dict)
            and prev_code.get("content_digest") == code_digest
            and prev_code.get("verified") is True
            and prev_code.get("bundle", {}).get("file_id") == str(existing_cb["id"])
            and prev_code.get("manifest", {}).get("file_id") == str(existing_cm["id"])
        ):
            receipts.append({**prev_code["bundle"], "cached": True})
            receipts.append({**prev_code["manifest"], "cached": True})
        else:
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                tar_p = td_p / "pm_autonomous_code.tar.gz"
                written_manifest = _write_deterministic_tar_gz(tar_p, code_entries)
                man_p = td_p / "pm_autonomous_code_MANIFEST_SHA256.json"
                atomic_write_json(
                    man_p,
                    {
                        "generated_at": utc_now_iso(),
                        "content_digest": code_digest,
                        "bundle_sha256": sha_file(tar_p),
                        "file_count": len(written_manifest),
                        "files": written_manifest,
                    },
                )
                cb_res = upsert(
                    ag_code_id,
                    tar_p,
                    remote_name="pm_autonomous_code.tar.gz",
                    folder_listing=code_items,
                    verify_tar_manifest=written_manifest,
                )
                cm_res = upsert(
                    ag_code_id,
                    man_p,
                    remote_name="pm_autonomous_code_MANIFEST_SHA256.json",
                    folder_listing=code_items,
                )
            cache["code_snapshot"] = {
                "content_digest": code_digest,
                "verified": bool(cb_res.get("verified") and cm_res.get("verified")),
                "bundle": cb_res,
                "manifest": cm_res,
            }
            receipts.append(cb_res)
            receipts.append(cm_res)

    for fp in extra_files or []:
        if Path(fp).is_file():
            receipts.append(upsert(ag_root_id, Path(fp), folder_listing=root_items))

    status_obj = load_json(paths.research_root / "state/STATUS.json") if (paths.research_root / "state/STATUS.json").exists() else {}
    backup_manifest = {
        "schema": "pm_ag_drive_backup_manifest_v2",
        "synced_at": utc_now_iso(),
        "stage_label": stage_label or status_obj.get("stage"),
        "completed_cycles": status_obj.get("completed_cycles"),
        "hypothesis_id": status_obj.get("hypothesis_id"),
        "memory_revisions": mem_prov.get("latest_revision"),
        "memory_provenance": mem_prov,
        "cycles_verified": {cid: {"file_count": v["file_count"], "bundle_sha256": v["bundle"]["local_sha256"], "verified": v["verified"]} for cid, v in cycle_receipts.items()},
        "all_sha256_verified": all(r.get("verified") for r in receipts),
    }
    manifest_local = paths.research_root / "state/BACKUP_MANIFEST.json"
    atomic_write_json(manifest_local, backup_manifest)
    receipts.append(
        upsert(
            ag_root_id,
            manifest_local,
            remote_name="BACKUP_MANIFEST.json",
            folder_listing=root_items,
        )
    )

    cache["files"] = file_cache
    cache["cycles"] = cycle_cache
    atomic_write_json(cache_path, cache)

    report = {
        "synced_at": utc_now_iso(),
        "stage_label": stage_label or status_obj.get("stage"),
        "task_queue_antigravity_folder_id": tq_ag_id,
        "antigravity_continuous_folder_id": ag_root_id,
        "subfolders": {
            "memory": ag_mem_id,
            "cycles": ag_cycles_id,
            "code_snapshot": ag_code_id,
            "awaiting_authority": ag_await_id,
            "runnable": ag_runnable_id,
        },
        "all_sha256_verified": all(r.get("verified") for r in receipts),
        "total_files_checked": len(receipts),
        "files": receipts,
    }
    atomic_write_json(paths.research_root / "state/DRIVE_SYNC_RECEIPT.json", report)
    return report


def sync_research_snapshot_to_repo(
    paths: RuntimePaths,
    *,
    stage_label: Optional[str] = None,
    commit_and_push: bool = True,
) -> Dict[str, Any]:
    """Mirror verified workspace research artifacts, checkpoints, memory, authority, and ledger into the repo branch and optionally commit+push."""
    snapshot_path = "research_snapshots/antigravity"
    git = ["git", "-C", str(paths.repo_root)]
    publish = commit_and_push and (paths.repo_root / ".git").exists()
    ref = f"refs/heads/{paths.agent_branch}"
    if publish:
        branch = subprocess.check_output([*git, "symbolic-ref", "--short", "HEAD"], text=True).strip()
        if branch != paths.agent_branch:
            raise RuntimeError(f"FORBIDDEN_OPERATION:refuse_backup_on_wrong_branch:{branch}!={paths.agent_branch}")
        if subprocess.check_output([*git, "status", "--porcelain=v1", "--untracked-files=all"], text=True).strip():
            raise RuntimeError("CONFLICT:Git research backup requires a clean worktree and index")
        remote_ref = subprocess.check_output([*git, "ls-remote", "origin", ref], text=True).split()
        if remote_ref and subprocess.run(
            [*git, "merge-base", "--is-ancestor", remote_ref[0], "HEAD"], capture_output=True,
        ).returncode != 0:
            raise RuntimeError("CONFLICT:remote research branch has changes outside local history")
    snap_root = paths.repo_root / snapshot_path
    snap_root.mkdir(parents=True, exist_ok=True)
    mem_prov = build_memory_provenance(paths.research_root)
    atomic_write_json(paths.research_root / "memory/MEMORY_PROVENANCE.json", mem_prov)

    manifest_entries: Dict[str, Dict[str, Any]] = {}

    def _mirror_file(src: Path, rel_dest: str) -> None:
        if not src.is_file():
            return
        dest = snap_root / rel_dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        src_sha = sha_file(src)
        if not dest.is_file() or sha_file(dest) != src_sha:
            shutil.copyfile(src, dest)
        dest_sha = sha_file(dest)
        if dest_sha != src_sha:
            raise RuntimeError(f"INTEGRITY_FAILURE:snapshot_copy_sha256_mismatch:{rel_dest}")
        manifest_entries[rel_dest] = {"sha256": dest_sha, "bytes": dest.stat().st_size}

    def _mirror_tree(src_dir: Path, rel_prefix: str) -> None:
        if not src_dir.exists():
            return
        for p in sorted(src_dir.rglob("*")):
            if p.is_file():
                _mirror_file(p, f"{rel_prefix}/{p.relative_to(src_dir).as_posix()}")

    _mirror_tree(paths.research_root / "memory", "memory")
    _mirror_tree(paths.research_root / "authority", "authority")
    _mirror_tree(paths.research_root / "hypotheses", "hypotheses")
    _mirror_tree(paths.research_root / "checkpoints/antigravity", "checkpoints")
    _mirror_tree(paths.research_root / "slots", "slots")
    _mirror_tree(paths.research_root / "program/development", "program/development")
    for rel in (
        "registry/events_snapshot.jsonl",
        "registry/events.sqlite",
        "registry/claims/CLAIMS.json",
        "state/STATUS.json",
        "state/STATUS.md",
        "state/GOAL.json",
        "state/LATEST_RESULT.json",
        "state/HEARTBEAT.json",
        "state/DRIVE_SYNC_RECEIPT.json",
        "state/BACKUP_MANIFEST.json",
        "logs/errors.jsonl",
    ):
        _mirror_file(_backup_source(paths, rel), rel)

    if (paths.research_root / "experiments").exists():
        for cdir in sorted((paths.research_root / "experiments").iterdir()):
            if cdir.is_dir():
                _mirror_tree(cdir, f"cycles/{cdir.name}")

    snap_manifest = {
        "schema": "pm_ag_git_snapshot_manifest_v1",
        "stage_label": stage_label,
        "file_count": len(manifest_entries),
        "memory_provenance": mem_prov,
        "files": manifest_entries,
    }
    manifest_path = snap_root / "SNAPSHOT_SHA256_MANIFEST.json"
    previous = load_json(manifest_path) if manifest_path.is_file() else {}
    generated_at = previous.pop("generated_at", None)
    if previous != snap_manifest or not isinstance(generated_at, str):
        atomic_write_json(manifest_path, {**snap_manifest, "generated_at": utc_now_iso()})

    git_result: Dict[str, Any] = {
        "snapshot_dir": str(snap_root),
        "file_count": len(manifest_entries),
        "all_sha256_verified": True,
        "committed": False,
        "pushed": False,
    }
    if publish:
        subprocess.run([*git, "add", "--", snapshot_path], check=True)
        diff_proc = subprocess.run(
            [*git, "diff", "--cached", "--quiet", "--", snapshot_path],
            check=False,
        )
        if diff_proc.returncode > 1:
            diff_proc.check_returncode()
        if diff_proc.returncode == 1:
            st = load_json(paths.research_root / "state/STATUS.json") if (paths.research_root / "state/STATUS.json").exists() else {}
            msg = (
                f"Antigravity backup: cycles={st.get('completed_cycles', 0)} "
                f"stage={stage_label or st.get('stage', 'SYNC')} "
                f"hypothesis={st.get('hypothesis_id', 'NONE')}"
            )
            subprocess.run([*git, "commit", "--only", "-m", msg, "--", snapshot_path], check=True)
            git_result["committed"] = True
        head_sha = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        if remote_ref and remote_ref[0] == head_sha:
            remote_sha = remote_ref[0]
        else:
            push_proc = subprocess.run(
                [*git, "push", "origin", f"{ref}:{ref}"], capture_output=True, text=True, check=False,
            )
            remote = subprocess.check_output([*git, "ls-remote", "origin", ref], text=True).split()
            remote_sha = remote[0] if remote else ""
            if push_proc.returncode != 0 and remote_sha != head_sha:
                raise RuntimeError(f"GIT_PUSH_FAILED:{push_proc.stderr.strip() or push_proc.stdout.strip()}")
        if remote_sha != head_sha:
            raise RuntimeError("GIT_PUSH_UNKNOWN:remote branch does not match local commit")
        git_result["pushed"] = True
        git_result["git_head"] = head_sha
        git_result["remote_head"] = remote_sha
    return git_result


def backup_all_external(
    paths: RuntimePaths,
    *,
    stage_label: Optional[str] = None,
    sync_drive: bool = True,
    sync_git: bool = True,
    extra_files: Optional[List[Path]] = None,
) -> Dict[str, Any]:
    """Perform synchronized Drive + GitHub external backup with SHA-256 verification and recovery pointer update."""
    from .restore import save_recovery_pointer

    drive_receipt: Optional[Dict[str, Any]] = None
    git_receipt: Optional[Dict[str, Any]] = None
    if sync_drive:
        drive_receipt = sync_antigravity_to_drive(paths, extra_files=extra_files, stage_label=stage_label)
    if sync_git:
        git_receipt = sync_research_snapshot_to_repo(paths, stage_label=stage_label, commit_and_push=True)
    pointer_path = save_recovery_pointer(paths, drive_receipt=drive_receipt)
    return {
        "backed_up_at": utc_now_iso(),
        "stage_label": stage_label,
        "drive": drive_receipt,
        "git": git_receipt,
        "pointer_path": str(pointer_path),
    }


def backup_research_boundary(paths: RuntimePaths, status: Dict[str, Any], *, sync_drive: bool, sync_git: bool) -> None:
    """Publish each durable cycle boundary once before another Codex turn may start."""
    root = paths.research_root
    if status.get("status") == "SUCCESSOR_READY":
        cycle_id = Path(status["cycle_path"]).name
        label = f"SUCCESSOR_{cycle_id}_READY"
    elif status.get("status") == "AWAITING_AGENT_TURN":
        from .slots import REPAIR_AUTHORIZATION, RoleSlotLedger, verify_response_repair_authorization

        pending = status["pending_slot"]
        ledger = RoleSlotLedger(root)
        slot = (ledger.slots_dir / pending["slot_id"]).resolve()
        if slot.parent != ledger.slots_dir.resolve() or slot != Path(pending["slot_dir"]).resolve():
            raise RuntimeError("INTEGRITY_FAILURE:role repair backup slot path mismatch")
        job = ledger.verify_slot_binding(slot)
        cycle_id = job["cycle_id"]
        if cycle_id != pending["cycle_id"]:
            raise RuntimeError("INTEGRITY_FAILURE:role repair backup cycle mismatch")
        failure_file = slot / "FAILURE.json"
        if any(slot.glob(f"CODEX_CLI/attempt-*/{REPAIR_AUTHORIZATION}")) and failure_file.is_file():
            verify_response_repair_authorization(slot, load_json(failure_file))
            label = f"ROLE_REPAIR_{slot.name}_AUTHORIZED"
        elif (slot / "RESULT_CAPSULE.json").is_file():
            from .succession import FILE as SUCCESSION_FILE, PROTOCOL_SUCCESSIONS

            succession = root / "experiments" / cycle_id / SUCCESSION_FILE
            protocol_successor = succession.is_file() and load_json(succession)["schema"] in PROTOCOL_SUCCESSIONS
            if not protocol_successor and not load_json(slot / "REQUEST.json").get("response_repair_of"):
                return
            ledger.load_verified_result(slot)
            label = f"ROLE_REPAIR_{slot.name}_RECEIVED"
        else:
            return
    elif status.get("status") == "WAIT_PROTOCOL":
        cycle_id = Path(status["cycle_path"]).name
        label = f"CYCLE_{cycle_id}_WAIT_PROTOCOL"
        from .seed_audit_job import REVIEW_EVENT, TASK_EVENT

        with (root / "registry/events_snapshot.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["kind"] in {TASK_EVENT, REVIEW_EVENT} and row["payload"]["source_cycle_id"] == cycle_id:
                    phase = "QUEUED" if row["kind"] == TASK_EVENT else "REVIEWED"
                    label = f"CYCLE_{cycle_id}_SEED_AUDIT_{phase}"
    elif status.get("status") == "IDLE" and status.get("reason") == "CYCLE_COMPLETED":
        result = load_json(root / "state/LATEST_RESULT.json")
        cycle_id = result["cycle_id"]
        label = f"CYCLE_{status['completed_cycles']}_{cycle_id}_COMPLETED"
    else:
        return
    receipt_path = root / "state/backup-receipts" / f"{label}.json"
    binding = {
        "cycle_id": cycle_id,
        "status_sha256": sha_file(root / "state/STATUS.json"),
        "ledger_sha256": sha_file(root / "registry/events_snapshot.jsonl"),
        "memory_sha256": sha_file(root / "memory/LATEST.json"),
    }
    receipt = load_json(receipt_path) if receipt_path.exists() else {"binding": binding}
    if receipt["binding"] != binding:
        raise RuntimeError("INTEGRITY_FAILURE:cycle boundary changed after backup")
    if sync_drive and not receipt.get("drive"):
        attachments = sorted((root / "hypotheses/preregistrations").glob("*.json"))
        attachments += sorted((root / "program/development").glob("dev-*.json"))
        for task in sorted((root / "program/development").glob("dev-*/TASK.json")):
            point = task.parent
            entries = [(p.relative_to(point).as_posix(), p) for p in sorted(point.rglob("*")) if p.is_file()]
            manifest = {name: {"sha256": sha_file(path), "bytes": path.stat().st_size} for name, path in entries}
            archive = root / "state/backup-staging" / f"{point.name}-{digest(manifest)[:16]}.tar.gz"
            if not archive.exists():
                staged = archive.with_name(f"{archive.name}.{uuid.uuid4().hex}.tmp")
                try:
                    _write_deterministic_tar_gz(staged, entries)
                    if not _verify_tar_members_sha256(staged, manifest):
                        raise RuntimeError("INTEGRITY_FAILURE:seed audit archive member verification")
                    os.replace(staged, archive)
                finally:
                    staged.unlink(missing_ok=True)
            if not _verify_tar_members_sha256(archive, manifest):
                raise RuntimeError("INTEGRITY_FAILURE:seed audit archive member verification")
            attachments.append(archive)
        drive = sync_antigravity_to_drive(paths, stage_label=label, extra_files=attachments)
        if drive.get("all_sha256_verified") is not True:
            raise RuntimeError("DRIVE_SYNC_FAILED:missing SHA-256 readback")
        receipt["drive"] = {
            "mode": drive["sync_mode"], "files": drive["total_files_checked"],
            "receipt_sha256": sha_file(root / "state/DRIVE_SYNC_RECEIPT.json"),
        }
        atomic_write_json(receipt_path, receipt)
    if sync_git and not receipt.get("git"):
        git = sync_research_snapshot_to_repo(paths, stage_label=label, commit_and_push=True)
        if not git.get("pushed") or git["git_head"] != git["remote_head"]:
            raise RuntimeError("GIT_PUSH_UNKNOWN:cycle boundary lacks verified remote HEAD")
        receipt["git"] = git
        atomic_write_json(receipt_path, receipt)


def main() -> int:
    from .adapters import get_platform_adapter
    from .supervisor import default_runtime_paths

    parser = argparse.ArgumentParser(description="Sync Antigravity autonomous state to Drive and GitHub")
    parser.add_argument("--extra", nargs="*", default=[], help="Additional artifact files to upload")
    parser.add_argument("--stage", default=None, help="Stage label for backup manifest & git commit")
    parser.add_argument("--push-git", action="store_true", help="Also mirror snapshot into research_snapshots/ and push Git branch")
    parser.add_argument("--save-pointer", action="store_true", help="Also update recovery pointer")
    args = parser.parse_args()
    paths = default_runtime_paths()
    adapter = get_platform_adapter()
    state_dir = paths.research_root / "state"
    with adapter.host_lock(state_dir / "codex-orchestrator.lock"), adapter.host_lock(state_dir / "controller.lock"):
        if args.push_git or args.save_pointer:
            res = backup_all_external(
                paths,
                stage_label=args.stage,
                sync_drive=True,
                sync_git=bool(args.push_git),
                extra_files=[Path(x) for x in args.extra],
            )
            ok = (res["drive"] or {}).get("all_sha256_verified", True) and (
                (res["git"] or {}).get("pushed", True) if args.push_git else True
            )
        else:
            res = sync_antigravity_to_drive(paths, [Path(x) for x in args.extra], stage_label=args.stage)
            ok = bool(res["all_sha256_verified"])
    print(json.dumps(res, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
