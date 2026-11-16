"""Parallel Codex <-> Antigravity Coordination & Conflict Prevention.

Prevents duplicate hypothesis/port execution, branch collisions, checkpoint overwrites,
and Kaggle namespace conflicts while keeping Codex's live Windows & Drive paths untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

from .core import RuntimePaths, atomic_write_json, load_json, utc_now_iso


@dataclass(frozen=True)
class ClaimResult:
    acquired: bool
    reason: str
    claim_id: Optional[str] = None


class ParallelCoordinator:
    """Coordinates Antigravity execution against peer Codex state without mutating Codex files."""

    def __init__(
        self,
        paths: RuntimePaths,
        *,
        codex_status_mirror: Optional[Path] = None,
        shared_claims_path: Optional[Path] = None,
    ) -> None:
        self.paths = paths
        self.codex_status_mirror = codex_status_mirror
        self.shared_claims_path = shared_claims_path or (paths.research_root / "registry/claims/CLAIMS.json")
        self.shared_claims_path.parent.mkdir(parents=True, exist_ok=True)

    def _load_claims(self) -> Dict[str, Any]:
        if not self.shared_claims_path.exists():
            return {"schema": "pm_parallel_claims_v1", "claims": {}}
        return load_json(self.shared_claims_path)

    def _save_claims(self, data: Dict[str, Any]) -> None:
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
            import subprocess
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
        """Acquire a lease key `(hypothesis_id, port_identity)` across agents."""
        self.check_namespace_safety(git_branch=self.paths.agent_branch)

        # Check peer Codex status read-only: if Codex is actively running the same hypothesis, yield.
        peer = self.read_peer_codex_state()
        if peer and peer.get("status") == "RUNNING" and peer.get("hypothesis_id") == hypothesis_id:
            return ClaimResult(
                acquired=False,
                reason=f"PEER_CODEX_ACTIVE_ON_HYPOTHESIS:{hypothesis_id}",
            )

        data = self._load_claims()
        claims: Dict[str, Any] = data.setdefault("claims", {})
        now = time.time()
        claim_key = f"{hypothesis_id}:{port_identity}"

        existing = claims.get(claim_key)
        if existing:
            if existing.get("status") == "COMPLETED":
                return ClaimResult(acquired=False, reason=f"ALREADY_COMPLETED_BY:{existing.get('agent_id')}")
            if (
                existing.get("status") == "ACTIVE"
                and existing.get("agent_id") != self.paths.agent_id
                and float(existing.get("expires_at", 0.0)) > now
            ):
                return ClaimResult(acquired=False, reason=f"ACTIVE_CLAIM_HELD_BY:{existing.get('agent_id')}")

        claims[claim_key] = {
            "claim_key": claim_key,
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
        self._save_claims(data)
        return ClaimResult(acquired=True, reason="CLAIMED", claim_id=claim_key)

    def complete_claim(self, claim_key: str, *, cycle_id: str, verdict: str) -> None:
        data = self._load_claims()
        claims: Dict[str, Any] = data.setdefault("claims", {})
        entry = claims.get(claim_key, {})
        entry.update(
            {
                "status": "COMPLETED",
                "cycle_id": cycle_id,
                "verdict": verdict,
                "completed_at": utc_now_iso(),
            }
        )
        claims[claim_key] = entry
        self._save_claims(data)

    def release_claim(self, claim_key: str, *, reason: str) -> None:
        data = self._load_claims()
        claims: Dict[str, Any] = data.setdefault("claims", {})
        if claim_key in claims and claims[claim_key].get("status") == "ACTIVE":
            claims[claim_key]["status"] = "RELEASED"
            claims[claim_key]["release_reason"] = reason
            claims[claim_key]["released_at"] = utc_now_iso()
            self._save_claims(data)

    def list_completed_keys(self) -> List[str]:
        data = self._load_claims()
        return [k for k, v in data.get("claims", {}).items() if v.get("status") == "COMPLETED"]
