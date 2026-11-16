"""Standalone ProtoMind Kaggle adapter decoupled from ContraMamba runner.py.

Fixes Defect #2: Original providers/kaggle_adapter.py hardcoded a direct importlib load of
C:\\cm-b1-isolated\\lightweight_b1\\runner.py with an immutable hash pin, coupling PM to
ContraMamba's internal filesystem layout and Python environment.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from ..broker import ResourceBroker
from ..core import AuthorityGate, RuntimePaths, load_json, once_write_json


class KaggleTransport(ABC):
    """Transport abstraction for Kaggle kernel submission/status/download."""

    telemetry_mode: str = "OBSERVED"

    @abstractmethod
    def status(self, manifest: Dict[str, Any]) -> Dict[str, Any]:
        """Query remote kernel execution status."""

    @abstractmethod
    def push(self, manifest: Dict[str, Any], script_path: Path) -> Dict[str, Any]:
        """Push & trigger remote kernel execution."""

    @abstractmethod
    def download(
        self,
        manifest: Dict[str, Any],
        dest: Path,
        required_filenames: Iterable[str],
    ) -> Dict[str, Any]:
        """Download kernel outputs into ``dest``."""


class UnavailableKaggleTransport(KaggleTransport):
    """Fail-closed default when no Kaggle API credentials or remote runner are configured."""

    telemetry_mode = "OBSERVED"

    def __init__(self, reason: str = "KAGGLE_CREDENTIALS_UNCONFIGURED_IN_REMOTE_VM") -> None:
        self.reason = reason

    def status(self, manifest: Dict[str, Any]) -> Dict[str, Any]:
        raise RuntimeError(f"KAGGLE_UNAVAILABLE:{self.reason}")

    def push(self, manifest: Dict[str, Any], script_path: Path) -> Dict[str, Any]:
        raise RuntimeError(f"KAGGLE_UNAVAILABLE:{self.reason}")

    def download(
        self,
        manifest: Dict[str, Any],
        dest: Path,
        required_filenames: Iterable[str],
    ) -> Dict[str, Any]:
        raise RuntimeError(f"KAGGLE_UNAVAILABLE:{self.reason}")


class SimulatedKaggleTransport(KaggleTransport):
    """Explicitly tagged test double for workflow & idempotency verification ONLY.

    Never emits OBSERVED real-run results (honors P13 experimental honesty).
    """

    telemetry_mode = "SIMULATED"

    def __init__(self) -> None:
        self.pushed: list[str] = []
        self.statuses: Dict[str, str] = {}

    def status(self, manifest: Dict[str, Any]) -> Dict[str, Any]:
        kref = manifest["kernel_ref"]
        return {
            "kernel_ref": kref,
            "state": self.statuses.get(kref, "COMPLETE"),
            "telemetry_mode": self.telemetry_mode,
        }

    def push(self, manifest: Dict[str, Any], script_path: Path) -> Dict[str, Any]:
        kref = manifest["kernel_ref"]
        self.pushed.append(kref)
        self.statuses[kref] = "RUNNING"
        return {
            "kernel_ref": kref,
            "accepted": True,
            "telemetry_mode": self.telemetry_mode,
        }

    def download(
        self,
        manifest: Dict[str, Any],
        dest: Path,
        required_filenames: Iterable[str],
    ) -> Dict[str, Any]:
        dest.mkdir(parents=True, exist_ok=True)
        written = {}
        for name in required_filenames:
            target = dest / name
            once_write_json(target, {"simulated_test_output": True, "kernel_ref": manifest["kernel_ref"]})
            written[name] = str(target)
        return {"files": written, "telemetry_mode": self.telemetry_mode}


class PMKaggleAdapter:
    """ProtoMind-owned Kaggle orchestration guard with strict namespace & idempotency checks."""

    def __init__(
        self,
        *,
        paths: RuntimePaths,
        manifest: Dict[str, Any],
        transport: Optional[KaggleTransport] = None,
        allowed_prefixes: tuple[str, ...] = ("pm-ag-", "pm-"),
    ) -> None:
        self.paths = paths
        self.manifest = manifest
        self.transport = transport or UnavailableKaggleTransport()
        kernel_ref = str(manifest.get("kernel_ref", ""))
        if "/" not in kernel_ref:
            raise RuntimeError("FORBIDDEN_OPERATION:invalid kernel_ref format")
        slug = kernel_ref.split("/", 1)[1]
        if not any(slug.startswith(prefix) for prefix in allowed_prefixes):
            raise RuntimeError(f"FORBIDDEN_OPERATION:kernel namespace violation {slug}")
        if paths.agent_id == "antigravity" and not slug.startswith(paths.kaggle_prefix):
            raise RuntimeError(
                f"FORBIDDEN_OPERATION:antigravity must use namespace {paths.kaggle_prefix}, got {slug}"
            )
        self.authority_gate = AuthorityGate(paths)

    def submit(
        self,
        *,
        run_id: str,
        script_path: Path,
        proposal: Dict[str, Any],
        broker: ResourceBroker,
        approved_gpu_operations: frozenset[str] = frozenset(),
    ) -> Dict[str, Any]:
        # Always validate base Scientific Authority & proposal invariants first.
        self.authority_gate.validate_proposal(proposal)
        is_autonomous_gpu = (
            proposal.get("authority_id") == "PM-USER-20261116-CONTINUOUS-AUTONOMOUS"
            and proposal.get("gpu") is True
        )
        if not is_autonomous_gpu and proposal.get("operation") not in approved_gpu_operations:
            raise RuntimeError(
                "WAIT_AUTHORITY:No approved PM GPU/Kaggle training protocol registered; "
                "new gradient/architecture runs remain closed pending explicit authorization"
            )

        intent_path = self.paths.research_root / "registry" / run_id / "SUBMISSION_INTENT.json"
        broker.register_remote_intent(
            intent_key=f"{self.paths.agent_id}:{run_id}:{self.manifest['kernel_ref']}",
            resource="kaggle",
            agent_id=self.paths.agent_id,
            kernel_ref=self.manifest["kernel_ref"],
            payload={"run_id": run_id, "script_path": str(script_path)},
            intent_file=intent_path,
        )
        return self.transport.push(self.manifest, script_path)

    def recover(self, run_id: str) -> Dict[str, Any]:
        intent_path = self.paths.research_root / "registry" / run_id / "SUBMISSION_INTENT.json"
        intent = load_json(intent_path)
        if intent.get("kernel_ref") != self.manifest.get("kernel_ref"):
            raise RuntimeError("INTEGRITY_FAILURE:remote binding mismatch")
        # Read-only status query; never re-submits on unknown outcome.
        return self.transport.status(self.manifest)

    def collect(self, run_id: str, required_filenames: Iterable[str]) -> Dict[str, Any]:
        dest = self.paths.research_root / "artifacts" / run_id / "remote"
        return self.transport.download(self.manifest, dest, required_filenames)
