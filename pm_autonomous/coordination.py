"""Parallel Codex <-> Antigravity Coordination & Conflict Prevention.

Prevents duplicate hypothesis/port execution, branch collisions, checkpoint overwrites,
and Kaggle namespace conflicts while keeping Codex's live Windows & Drive paths untouched.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional

from .core import RuntimePaths, atomic_write_json, canonical, load_json, utc_now_iso


@dataclass(frozen=True)
class ClaimResult:
    acquired: bool
    reason: str
    claim_id: Optional[str] = None
    lock_scope: str = "LOCAL_SINGLE_HOST_ONLY"


class RemoteRefConflict(RuntimeError):
    """Raised when Compare-And-Swap on a remote Git ref loses a race."""


class RemoteRefTransport(ABC):
    """Abstract GitHub Git Refs CAS transport (testable across threads without live GitHub calls)."""

    @abstractmethod
    def get_ref_payload(self, ref_subpath: str) -> Optional[Dict[str, Any]]:
        """Return {'sha': str, 'payload': dict} or None if ref does not exist."""

    @abstractmethod
    def create_claim_ref(self, ref_subpath: str, tree_sha: str, payload: Dict[str, Any], parent_sha: str) -> str:
        """Atomically create `refs/heads/{ref_subpath}`. Raises RemoteRefConflict if already exists."""

    @abstractmethod
    def cas_update_claim_ref(
        self,
        ref_subpath: str,
        *,
        expected_sha: str,
        tree_sha: str,
        payload: Dict[str, Any],
    ) -> str:
        """Atomically advance `refs/heads/{ref_subpath}` iff current sha == expected_sha (fast-forward)."""

    @abstractmethod
    def delete_claim_ref(self, ref_subpath: str) -> None:
        """Delete a claim ref (cleanup)."""


class GhCliRefTransport(RemoteRefTransport):
    """Linearizable distributed lock via GitHub Git Data & Refs REST API (`gh api`)."""

    def __init__(self, repo_slug: str, anchor_sha: Optional[str] = None) -> None:
        self.repo_slug = repo_slug
        self._anchor_sha = anchor_sha
        self._tree_sha: Optional[str] = None

    def _gh(self, args: List[str], payload: Optional[Dict[str, Any]] = None) -> subprocess.CompletedProcess[str]:
        cmd = ["gh", "api", *args]
        stdin = json.dumps(payload) if payload is not None else None
        if payload is not None:
            cmd.extend(["--input", "-"])
        return subprocess.run(cmd, input=stdin, capture_output=True, text=True, check=False)

    def resolve_anchor(self) -> tuple[str, str]:
        if self._anchor_sha and self._tree_sha:
            return self._anchor_sha, self._tree_sha
        target = self._anchor_sha or "HEAD"
        proc = self._gh([f"repos/{self.repo_slug}/git/commits/{target}"])
        if proc.returncode != 0:
            # Fallback to default branch head via /commits/HEAD or /branches
            bproc = self._gh([f"repos/{self.repo_slug}/commits?per_page=1"])
            if bproc.returncode != 0:
                raise RuntimeError(f"DISTRIBUTED_LOCK_UNAVAILABLE:{bproc.stderr.strip()}")
            arr = json.loads(bproc.stdout)
            commit_sha = arr[0]["sha"]
            tree_sha = arr[0]["commit"]["tree"]["sha"]
        else:
            doc = json.loads(proc.stdout)
            commit_sha = doc["sha"]
            tree_sha = doc["tree"]["sha"]
        self._anchor_sha = commit_sha
        self._tree_sha = tree_sha
        return commit_sha, tree_sha

    def _create_commit(self, tree_sha: str, parent_sha: str, payload: Dict[str, Any]) -> str:
        proc = self._gh(
            [f"repos/{self.repo_slug}/git/commits", "-X", "POST"],
            {
                "message": canonical(payload),
                "tree": tree_sha,
                "parents": [parent_sha],
            },
        )
        if proc.returncode != 0:
            raise RuntimeError(f"DISTRIBUTED_LOCK_COMMIT_FAILED:{proc.stderr.strip()}")
        return str(json.loads(proc.stdout)["sha"])

    def get_ref_payload(self, ref_subpath: str) -> Optional[Dict[str, Any]]:
        proc = self._gh([f"repos/{self.repo_slug}/git/ref/{ref_subpath}"])
        if proc.returncode != 0:
            if "404" in proc.stdout or "404" in proc.stderr or "Not Found" in proc.stderr:
                return None
            raise RuntimeError(f"DISTRIBUTED_LOCK_READ_FAILED:{proc.stderr.strip()}")
        ref_doc = json.loads(proc.stdout)
        sha = ref_doc["object"]["sha"]
        cproc = self._gh([f"repos/{self.repo_slug}/git/commits/{sha}"])
        if cproc.returncode != 0:
            raise RuntimeError(f"DISTRIBUTED_LOCK_COMMIT_READ_FAILED:{cproc.stderr.strip()}")
        msg = json.loads(cproc.stdout).get("message", "{}")
        return {"sha": sha, "payload": json.loads(msg)}

    def create_claim_ref(self, ref_subpath: str, tree_sha: str, payload: Dict[str, Any], parent_sha: str) -> str:
        commit_sha = self._create_commit(tree_sha, parent_sha, payload)
        proc = self._gh(
            [f"repos/{self.repo_slug}/git/refs", "-X", "POST"],
            {"ref": f"refs/{ref_subpath}", "sha": commit_sha},
        )
        if proc.returncode != 0:
            err = (proc.stderr + proc.stdout).lower()
            if "422" in err or "already exists" in err:
                raise RemoteRefConflict("REF_ALREADY_EXISTS")
            raise RuntimeError(f"DISTRIBUTED_LOCK_CREATE_FAILED:{proc.stderr.strip()}")
        return commit_sha

    def cas_update_claim_ref(
        self,
        ref_subpath: str,
        *,
        expected_sha: str,
        tree_sha: str,
        payload: Dict[str, Any],
    ) -> str:
        # Setting parents=[expected_sha] + force=False yields linearizable fast-forward CAS on GitHub!
        commit_sha = self._create_commit(tree_sha, expected_sha, payload)
        proc = self._gh(
            [f"repos/{self.repo_slug}/git/refs/{ref_subpath}", "-X", "PATCH"],
            {"sha": commit_sha, "force": False},
        )
        if proc.returncode != 0:
            err = (proc.stderr + proc.stdout).lower()
            if "422" in err or "fast forward" in err or "update is not a fast forward" in err:
                raise RemoteRefConflict("CAS_FAST_FORWARD_CONFLICT")
            raise RuntimeError(f"DISTRIBUTED_LOCK_PATCH_FAILED:{proc.stderr.strip()}")
        return commit_sha

    def delete_claim_ref(self, ref_subpath: str) -> None:
        self._gh([f"repos/{self.repo_slug}/git/refs/{ref_subpath}", "-X", "DELETE"])


class InMemoryRefCasTransport(RemoteRefTransport):
    """Thread-safe atomic CAS test server simulating multiple independent hosts racing on GitHub refs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._refs: Dict[str, tuple[str, Dict[str, Any]]] = {}
        self._seq = 0

    def get_ref_payload(self, ref_subpath: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            entry = self._refs.get(ref_subpath)
            if not entry:
                return None
            return {"sha": entry[0], "payload": dict(entry[1])}

    def create_claim_ref(self, ref_subpath: str, tree_sha: str, payload: Dict[str, Any], parent_sha: str) -> str:
        with self._lock:
            if ref_subpath in self._refs:
                raise RemoteRefConflict("REF_ALREADY_EXISTS")
            self._seq += 1
            sha = hashlib.sha256(f"{self._seq}:{ref_subpath}".encode()).hexdigest()[:40]
            self._refs[ref_subpath] = (sha, dict(payload))
            return sha

    def cas_update_claim_ref(
        self,
        ref_subpath: str,
        *,
        expected_sha: str,
        tree_sha: str,
        payload: Dict[str, Any],
    ) -> str:
        with self._lock:
            entry = self._refs.get(ref_subpath)
            if not entry or entry[0] != expected_sha:
                raise RemoteRefConflict("CAS_FAST_FORWARD_CONFLICT")
            self._seq += 1
            sha = hashlib.sha256(f"{self._seq}:{ref_subpath}".encode()).hexdigest()[:40]
            self._refs[ref_subpath] = (sha, dict(payload))
            return sha

    def delete_claim_ref(self, ref_subpath: str) -> None:
        with self._lock:
            self._refs.pop(ref_subpath, None)


class ParallelCoordinator:
    """Coordinates Antigravity execution against peer Codex state without mutating Codex files.

    When ``distributed_transport`` is configured (e.g. ``GhCliRefTransport``), claims use
    server-side linearizable Compare-And-Swap on ``refs/heads/ag-claims/*``.
    Without a distributed backend, ``CLAIMS.json`` is strictly ``LOCAL_SINGLE_HOST_ONLY``.
    """

    def __init__(
        self,
        paths: RuntimePaths,
        *,
        codex_status_mirror: Optional[Path] = None,
        shared_claims_path: Optional[Path] = None,
        distributed_transport: Optional[RemoteRefTransport] = None,
        anchor_sha: Optional[str] = None,
        tree_sha: Optional[str] = None,
    ) -> None:
        self.paths = paths
        self.codex_status_mirror = codex_status_mirror
        self.shared_claims_path = shared_claims_path or (paths.research_root / "registry/claims/CLAIMS.json")
        self.shared_claims_path.parent.mkdir(parents=True, exist_ok=True)
        self.distributed_transport = distributed_transport
        self._anchor_sha = anchor_sha
        self._tree_sha = tree_sha

    @property
    def lock_scope(self) -> str:
        return "DISTRIBUTED_GITHUB_REF_CAS" if self.distributed_transport else "LOCAL_SINGLE_HOST_ONLY"

    @staticmethod
    def _ref_subpath(claim_key: str) -> str:
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", claim_key)[:40].strip("-") or "claim"
        suffix = hashlib.sha256(claim_key.encode("utf-8")).hexdigest()[:12]
        return f"heads/ag-claims/{slug}-{suffix}"

    def _resolve_tree_parent(self) -> tuple[str, str]:
        if isinstance(self.distributed_transport, GhCliRefTransport):
            return self.distributed_transport.resolve_anchor()
        return (self._anchor_sha or ("0" * 40), self._tree_sha or ("0" * 40))

    def _load_claims(self) -> Dict[str, Any]:
        if not self.shared_claims_path.exists():
            return {"schema": "pm_parallel_claims_v1", "lock_scope": self.lock_scope, "claims": {}}
        return load_json(self.shared_claims_path)

    def _save_claims(self, data: Dict[str, Any]) -> None:
        data["lock_scope"] = self.lock_scope
        atomic_write_json(self.shared_claims_path, data)

    def read_peer_codex_state(self) -> Optional[Dict[str, Any]]:
        if self.codex_status_mirror and self.codex_status_mirror.exists():
            try:
                return load_json(self.codex_status_mirror)
            except Exception:
                return None
        return None

    def check_namespace_safety(self, *, git_branch: str, kaggle_slug: Optional[str] = None) -> None:
        if git_branch == "main" or git_branch.startswith(("pm/", "pm-")):
            raise RuntimeError(f"CONFLICT:antigravity must not use Codex/main branch {git_branch}")
        if (self.paths.repo_root / ".git").exists():
            proc = subprocess.run(
                ["git", "-C", str(self.paths.repo_root), "rev-parse", "--abbrev-ref", "HEAD"],
                capture_output=True,
                text=True,
            )
            live_branch = proc.stdout.strip() if proc.returncode == 0 else ""
            if live_branch and (live_branch == "main" or live_branch.startswith(("pm/", "pm-"))):
                raise RuntimeError(f"CONFLICT:repo HEAD is on unsafe branch {live_branch}")
        if kaggle_slug and not kaggle_slug.startswith(self.paths.kaggle_prefix):
            raise RuntimeError(
                f"CONFLICT:kaggle slug {kaggle_slug} must start with {self.paths.kaggle_prefix}"
            )

    def claim(
        self,
        *,
        cycle_id: str,
        hypothesis_id: str,
        port_identity: str,
        proposal_fingerprint: str,
        ttl_seconds: float = 3600.0,
    ) -> ClaimResult:
        """Acquire a lease key `(hypothesis_id, port_identity)` across hosts/agents."""
        self.check_namespace_safety(git_branch=self.paths.agent_branch)

        peer = self.read_peer_codex_state()
        if peer and peer.get("status") == "RUNNING" and peer.get("hypothesis_id") == hypothesis_id:
            return ClaimResult(
                acquired=False,
                reason=f"PEER_CODEX_ACTIVE_ON_HYPOTHESIS:{hypothesis_id}",
                lock_scope=self.lock_scope,
            )

        now = time.time()
        claim_key = f"{hypothesis_id}:{port_identity}"
        entry = {
            "claim_key": claim_key,
            "lock_scope": self.lock_scope,
            "agent_id": self.paths.agent_id,
            "cycle_id": cycle_id,
            "hypothesis_id": hypothesis_id,
            "port_identity": port_identity,
            "proposal_fingerprint": proposal_fingerprint,
            "git_branch": self.paths.agent_branch,
            "checkpoint_namespace": f"checkpoints/{self.paths.agent_id}",
            "kaggle_namespace": self.paths.kaggle_prefix,
            "status": "ACTIVE",
            "claimed_at": utc_now_iso(),
            "expires_at": now + ttl_seconds,
        }

        if self.distributed_transport is not None:
            ref_sub = self._ref_subpath(claim_key)
            parent_sha, tree_sha = self._resolve_tree_parent()
            try:
                sha = self.distributed_transport.create_claim_ref(ref_sub, tree_sha, entry, parent_sha)
                entry["ref_sha"] = sha
            except RemoteRefConflict:
                existing_ref = self.distributed_transport.get_ref_payload(ref_sub)
                if not existing_ref:
                    return ClaimResult(False, "REMOTE_REF_RACE_LOST", lock_scope=self.lock_scope)
                existing_payload = existing_ref["payload"]
                if existing_payload.get("status") == "COMPLETED":
                    return ClaimResult(
                        False,
                        f"ALREADY_COMPLETED_BY:{existing_payload.get('agent_id')}",
                        lock_scope=self.lock_scope,
                    )
                if (
                    existing_payload.get("status") == "ACTIVE"
                    and existing_payload.get("agent_id") != self.paths.agent_id
                    and float(existing_payload.get("expires_at", 0.0)) > now
                ):
                    return ClaimResult(
                        False,
                        f"ACTIVE_CLAIM_HELD_BY:{existing_payload.get('agent_id')}",
                        lock_scope=self.lock_scope,
                    )
                try:
                    sha = self.distributed_transport.cas_update_claim_ref(
                        ref_sub,
                        expected_sha=existing_ref["sha"],
                        tree_sha=tree_sha,
                        payload=entry,
                    )
                    entry["ref_sha"] = sha
                except RemoteRefConflict:
                    return ClaimResult(False, "REMOTE_CAS_RACE_LOST", lock_scope=self.lock_scope)
            # Mirror locally as cache only (never source of truth).
            data = self._load_claims()
            data.setdefault("claims", {})[claim_key] = entry
            self._save_claims(data)
            return ClaimResult(acquired=True, reason="CLAIMED_DISTRIBUTED_CAS", claim_id=claim_key, lock_scope=self.lock_scope)

        # Single-host local fallback
        data = self._load_claims()
        claims: Dict[str, Any] = data.setdefault("claims", {})
        existing = claims.get(claim_key)
        if existing:
            if existing.get("status") == "COMPLETED":
                return ClaimResult(False, f"ALREADY_COMPLETED_BY:{existing.get('agent_id')}", lock_scope=self.lock_scope)
            if (
                existing.get("status") == "ACTIVE"
                and existing.get("agent_id") != self.paths.agent_id
                and float(existing.get("expires_at", 0.0)) > now
            ):
                return ClaimResult(False, f"ACTIVE_CLAIM_HELD_BY:{existing.get('agent_id')}", lock_scope=self.lock_scope)

        claims[claim_key] = entry
        self._save_claims(data)
        return ClaimResult(acquired=True, reason="CLAIMED_LOCAL_ONLY", claim_id=claim_key, lock_scope=self.lock_scope)

    def complete_claim(self, claim_key: str, *, cycle_id: str, verdict: str) -> None:
        data = self._load_claims()
        claims: Dict[str, Any] = data.setdefault("claims", {})
        entry = claims.get(claim_key, {"claim_key": claim_key, "agent_id": self.paths.agent_id})
        entry.update(
            {
                "status": "COMPLETED",
                "cycle_id": cycle_id,
                "verdict": verdict,
                "completed_at": utc_now_iso(),
            }
        )
        if self.distributed_transport is not None:
            ref_sub = self._ref_subpath(claim_key)
            cur = self.distributed_transport.get_ref_payload(ref_sub)
            if cur:
                _, tree_sha = self._resolve_tree_parent()
                entry["ref_sha"] = self.distributed_transport.cas_update_claim_ref(
                    ref_sub,
                    expected_sha=cur["sha"],
                    tree_sha=tree_sha,
                    payload=entry,
                )
        claims[claim_key] = entry
        self._save_claims(data)

    def release_claim(self, claim_key: str, *, reason: str) -> None:
        data = self._load_claims()
        claims: Dict[str, Any] = data.setdefault("claims", {})
        entry = claims.get(claim_key)
        if entry and entry.get("status") == "ACTIVE":
            entry["status"] = "RELEASED"
            entry["release_reason"] = reason
            entry["released_at"] = utc_now_iso()
            if self.distributed_transport is not None:
                ref_sub = self._ref_subpath(claim_key)
                cur = self.distributed_transport.get_ref_payload(ref_sub)
                if cur and cur["payload"].get("agent_id") == self.paths.agent_id:
                    _, tree_sha = self._resolve_tree_parent()
                    entry["ref_sha"] = self.distributed_transport.cas_update_claim_ref(
                        ref_sub,
                        expected_sha=cur["sha"],
                        tree_sha=tree_sha,
                        payload=entry,
                    )
            self._save_claims(data)

    def list_completed_keys(self) -> List[str]:
        data = self._load_claims()
        return [k for k, v in data.get("claims", {}).items() if v.get("status") == "COMPLETED"]

