"""Standalone ProtoMind Kaggle adapter decoupled from ContraMamba runner.py.

Fixes Defect #2: Original providers/kaggle_adapter.py hardcoded a direct importlib load of
C:\\cm-b1-isolated\\lightweight_b1\\runner.py with an immutable hash pin, coupling PM to
ContraMamba's internal filesystem layout and Python environment.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from io import BytesIO
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
import base64
import hashlib
import json
import os
import re
import math
import shutil
import subprocess
import time
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, Optional

from ..broker import ResourceBroker
from ..core import AuthorityGate, RuntimePaths, atomic_write_json, digest, load_json, once_write_json, sha_file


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


# Private, CPU-only Kaggle experiment transport for the existing continuous-CPU lane.
# No Kaggle API call is made unless the user explicitly enables remote submissions.
# The payload and result format are also reusable by a preapproved Cloud Run worker.
_MAX_RESULT_BYTES = 12 * 1024 * 1024
_RUNTIME_FILES = (
    "__init__.py", "adapters/__init__.py", "adapters/base.py", "adapters/linux.py", "adapters/windows.py",
    "core.py", "isolation.py", "p18_contract.py", "research_runner.py",
)

_CPU_KERNEL_BODY = r'''
import base64, hashlib, json, sys, tempfile, time
from pathlib import Path

def execute():
    start = time.monotonic()
    parent_cpu_start = time.process_time()
    bundle = json.loads(base64.b64decode(PM_PAYLOAD_B64))
    checksum = bundle.pop("job_sha256")
    if hashlib.sha256(json.dumps(bundle, sort_keys=True, separators=(",", ":")).encode()).hexdigest() != checksum:
        raise RuntimeError("CPU payload checksum")
    with tempfile.TemporaryDirectory(prefix="pm-kaggle-cpu-") as temp:
        root = Path(temp)
        runtime = root / "runtime.zip"
        runtime.write_bytes(base64.b64decode(bundle["runtime_b64"]))
        sys.path.insert(0, str(runtime))
        from pm_autonomous.adapters import get_platform_adapter
        from pm_autonomous.core import digest, sha_file
        from pm_autonomous.research_runner import RESEARCH_HARNESS_CODE, make_remote_cpu_diagnostic, run_research_source

        source = base64.b64decode(bundle["source_b64"])
        inp = root / "INPUT.json"
        inp.write_bytes(base64.b64decode(bundle["input_b64"]))
        if (sha_file(inp) != bundle["input_sha256"]
                or hashlib.sha256(source).hexdigest() != bundle["source_sha256"]
                or hashlib.sha256(RESEARCH_HARNESS_CODE.encode()).hexdigest() != bundle["harness_sha256"]):
            raise RuntimeError("CPU input/source/harness checksum")
        core = None
        if bundle["core_b64"] is not None:
            core = root / "protomind_inquiry_core.py"
            core.write_bytes(base64.b64decode(bundle["core_b64"]))
            if sha_file(core) != bundle["core_sha256"]:
                raise RuntimeError("CPU Core checksum")
        work, artifacts = root / "work", root / "artifacts"
        try:
            result = run_research_source(
                source=source.decode("utf-8"), input_path=inp, output_path=work / "RESULT.json",
                work_dir=work, artifacts_dir=artifacts, repo_root=root, baseline_root=root,
                adapter=get_platform_adapter(), continuous_contract=True, core_source=core,
                require_torch=bundle["require_torch"], execution_backend="local",
                deadline=start + bundle["compute_budget_seconds"], max_rss_mib=2048.0,
                stall_timeout=30.0, spin_timeout=45.0,
            )
        except (RuntimeError, ValueError, OSError) as exc:
            detail = str(exc)
            if detail.startswith("TRANSIENT_FAILURE:RESEARCH_INVALID_JSON:"):
                failure = "RESEARCH_INVALID_JSON"
            elif detail.startswith("TRANSIENT_FAILURE:RESEARCH_CODE:") and any(
                    error in detail for error in ("NameError:", "TypeError:", "AssertionError:", "IndexError:")):
                failure = "RESEARCH_CODE"
            else:
                failure = "REMOTE_WORKER_DID_NOT_VERIFY"
            return {"schema": "pm_remote_cpu_result_v2", "job_sha256": checksum, "failure": failure,
                    "diagnostic": make_remote_cpu_diagnostic(exc, bundle)}
        try:
            execution, observation, artifacts_b64 = collect_worker(work, artifacts)
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            return {"schema": "pm_remote_cpu_result_v2", "job_sha256": checksum,
                    "failure": "REMOTE_WORKER_DID_NOT_VERIFY", "diagnostic": make_remote_cpu_diagnostic(
                        exc, bundle, collecting=True)}
        execution["elapsed_seconds"] = round(time.monotonic() - start, 3)
        if sys.platform.startswith("linux"):
            import resource
            usage = resource.getrusage(resource.RUSAGE_CHILDREN)
            execution["remote_cpu_seconds"] = round(
                time.process_time() - parent_cpu_start + usage.ru_utime + usage.ru_stime, 3)
            execution["remote_child_peak_rss_mib"] = round(usage.ru_maxrss / 1024, 2)
        return {
            "schema": "pm_remote_cpu_result_v2", "job_sha256": checksum,
            "result": result, "result_sha256": digest(result),
            "observation_b64": base64.b64encode(observation).decode(),
            "execution": execution, "artifacts_b64": artifacts_b64,
        }

def collect_worker(work, artifacts):
    from pm_autonomous.core import load_json, sha_file

    execution = load_json(work / "EXECUTION.json")
    observation = (work / "_input_observation.json").read_bytes()
    artifacts_b64, size = {}, 0
    for name, expected in execution["artifact_sha256"].items():
        path = artifacts / name
        size += path.stat().st_size
        if path.is_symlink() or size > 8 * 1024 * 1024 or len(artifacts_b64) >= 256 or sha_file(path) != expected:
            raise RuntimeError("CPU artifact bounds or checksum")
        artifacts_b64[name] = base64.b64encode(path.read_bytes()).decode()
    execution = {key: execution[key] for key in (
        "input_sha256", "source_sha256", "harness_sha256", "role_reads_restricted",
        "input_observation_sha256", "artifact_sha256", "rss_mib", "returncode", "timed_out_reason",
    )}
    return execution, observation, artifacts_b64

try:
    encoded = json.dumps(execute(), separators=(",", ":"), allow_nan=False).encode()
    if len(encoded) > 12 * 1024 * 1024:
        raise RuntimeError("CPU output bound")
    (Path("/kaggle/working") / "pm_remote_result.json").write_bytes(encoded)
except Exception:
    raise SystemExit("ProtoMind CPU wrapper failed") from None
'''


def _cpu_runtime():
    """Package the existing sandbox runner and its dependencies only."""
    package = Path(__file__).resolve().parents[1]
    contents = BytesIO()
    with ZipFile(contents, "w") as archive:
        for filename in _RUNTIME_FILES:
            archive.writestr(ZipInfo("pm_autonomous/" + filename), (package / filename).read_bytes(),
                             compress_type=ZIP_DEFLATED)
    return base64.b64encode(contents.getvalue()).decode("ascii")


def _cpu_provider_error(reply: str) -> RuntimeError:
    # Classify fixed diagnostics without passing provider text or credential paths onward.
    detail = reply.lower()
    if re.search(r"\b401\b", detail) or any(term in detail for term in (
            "unauthenticated", "could not find kaggle.json", "no kaggle credentials",
            "you must be authenticated", "invalid api token", "kaggle api credentials")):
        return RuntimeError("WAIT_CREDENTIALS:Kaggle authentication unavailable")
    if re.search(r"\b429\b", detail) or any(term in detail for term in (
            "resource exhausted", "too many requests", "session limit", "concurrent session", "quota")):
        return RuntimeError("WAIT_RESOURCE:Kaggle CPU request limited")
    if re.search(r"\b403\b", detail) or "permission denied" in detail:
        return RuntimeError("WAIT_RESOURCE:Kaggle CPU request denied")
    return RuntimeError("REMOTE_UNKNOWN_OUTCOME:Kaggle command not confirmed")


def _cpu_cli(args: list[str], *, timeout: int = 90) -> str:
    """No shell, no authentication fields in diagnostics or exceptions."""
    command = shutil.which(args[0])
    if command is None:
        raise RuntimeError("WAIT_RESOURCE:REMOTE_CLIENT_UNAVAILABLE")
    try:
        process = subprocess.run(
            [command, *args[1:]], capture_output=True, encoding="utf-8", errors="replace", timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        raise RuntimeError("REMOTE_UNKNOWN_OUTCOME:provider command failed or timed out") from None
    if process.returncode:
        raise _cpu_provider_error(process.stderr + "\n" + process.stdout)
    return process.stdout


class KaggleCliCpuTransport(KaggleTransport):
    """Actual free CPU Kaggle CLI transport; never requests GPU or paid resources."""

    def status(self, manifest: Dict[str, Any]) -> Dict[str, Any]:
        ref = manifest["kernel_ref"] + "/1"
        out = _cpu_cli(["kaggle", "kernels", "status", ref])
        match = re.search(r'^' + re.escape(ref) + r' has status "(?:KernelWorkerStatus\.)?([A-Z_]+)"$',
                          out, re.MULTILINE | re.IGNORECASE)
        state = match[1].upper() if match else "UNKNOWN"
        if state in {"QUEUED", "PENDING", "RUNNING", "INITIALIZING"}:
            state = "RUNNING"
        elif state in {"CANCELLED", "CANCELED", "ERROR"}:
            state = "ERROR"
        elif state != "COMPLETE":
            raise RuntimeError("REMOTE_UNKNOWN_OUTCOME:unrecognized Kaggle worker status")
        return {"state": state, "kernel_ref": manifest["kernel_ref"], "telemetry_mode": "OBSERVED"}

    def authenticated_owner(self) -> str:
        """Identify the linked owner with a read-only authenticated notebook query."""
        raw = _cpu_cli(["kaggle", "kernels", "list", "--mine", "--page-size", "1", "--format", "json"])
        try:
            notebooks = json.loads(raw)
            ref = notebooks[0]["ref"]
            owner, _, slug = ref.partition("/")
            if not slug or not re.fullmatch(r"[A-Za-z0-9_-]{3,50}", owner):
                raise ValueError
        except (IndexError, KeyError, AttributeError, TypeError, ValueError):
            raise RuntimeError("WAIT_CREDENTIALS:Kaggle notebook owner could not be verified") from None
        expected = os.environ.get("PM_KAGGLE_USERNAME")
        if expected and expected.casefold() != owner.casefold():
            raise RuntimeError("WAIT_CREDENTIALS:configured Kaggle owner differs from linked account")
        return owner

    def push(self, manifest: Dict[str, Any], script_path: Path) -> Dict[str, Any]:
        metadata = json.loads((script_path.parent / "kernel-metadata.json").read_text(encoding="utf-8"))
        allowed = {"id", "title", "code_file", "language", "kernel_type", "is_private", "enable_gpu",
                   "enable_tpu", "enable_internet", "dataset_sources", "competition_sources", "kernel_sources",
                   "model_sources"}
        if (set(metadata) - allowed or metadata.get("id") != manifest["kernel_ref"]
                or metadata.get("code_file") != "kernel.py" or script_path.name != "kernel.py"
                or metadata.get("language") != "python" or metadata.get("kernel_type") != "script"
                or any(metadata.get(key) is not False for key in ("enable_gpu", "enable_tpu", "enable_internet"))
                or any(metadata.get(key, []) != [] for key in ("dataset_sources", "competition_sources",
                                                               "kernel_sources", "model_sources"))
                or metadata.get("is_private") is not True):
            raise RuntimeError("FORBIDDEN_OPERATION:unsafe Kaggle CPU kernel metadata")
        out = _cpu_cli(["kaggle", "kernels", "push", "-p", str(script_path.parent), "--timeout", "180"], timeout=120)
        if "Kernel push error:" in out:
            raise _cpu_provider_error(out)
        ref = re.escape(manifest["kernel_ref"])
        if not re.search(r"^Kernel version 1 successfully pushed\.\s+Please check progress at "
                         r"https://www\.kaggle\.com/code/" + ref + r"/?\s*$", out, re.MULTILINE):
            raise RuntimeError("REMOTE_UNKNOWN_OUTCOME:Kaggle did not confirm the expected version 1")
        return {"kernel_ref": manifest["kernel_ref"], "accepted": True, "version": 1, "telemetry_mode": "OBSERVED"}

    def download(self, manifest: Dict[str, Any], dest: Path,
                 required_filenames: Iterable[str]) -> Dict[str, Any]:
        dest.mkdir(parents=True, exist_ok=True)
        _cpu_cli(["kaggle", "kernels", "output", manifest["kernel_ref"] + "/1", "-p", str(dest), "--force",
                  "--quiet", "--file-pattern", r"^pm_remote_result\.json$"])
        paths = {}
        for name in required_filenames:
            path = dest / name
            if path.name != name or not path.is_file() or path.is_symlink():
                raise RuntimeError("REMOTE_UNKNOWN_OUTCOME:missing Kaggle result")
            paths[name] = str(path)
        return {"files": paths, "telemetry_mode": "OBSERVED"}


def run_kaggle_cpu_source(
    *, source: str, input_path: Path, output_path: Path, work_dir: Path,
    artifacts_dir: Path, require_torch: bool, core_source: Optional[Path],
    harness_source: str, compute_budget_seconds: float,
    stop_path: Optional[Path] = None, broker: Optional[ResourceBroker] = None,
    agent_id: str = "antigravity",
) -> Dict[str, Any]:
    """Dispatch an ordinary private CPU job once, or recover its immutable version."""
    from ..adapters import get_platform_adapter

    if (type(compute_budget_seconds) not in (int, float) or not math.isfinite(compute_budget_seconds)
            or not 0 < compute_budget_seconds <= 60):
        raise RuntimeError("WAIT_RESOURCE:REMOTE_CPU_BUDGET_INVALID")
    workspace = work_dir / "_remote_kaggle"
    workspace.mkdir(parents=True, exist_ok=True)
    with get_platform_adapter().host_lock(workspace / "dispatch.lock"):
        return _run_kaggle_locked(
            source, input_path, output_path, work_dir, artifacts_dir, require_torch, core_source,
            harness_source, compute_budget_seconds, stop_path, broker, agent_id,
        )


def _run_kaggle_locked(source, input_path, output_path, work_dir, artifacts_dir, require_torch,
                       core_source, harness_source, compute_budget_seconds, stop_path, broker, agent_id):
    from .continuous_kaggle import ContinuousKaggleController, GPUFailure

    work_dir = Path(work_dir)
    artifacts_dir = Path(artifacts_dir)
    workspace = work_dir / "_remote_kaggle"
    workspace.mkdir(parents=True, exist_ok=True)
    intent = workspace / "SUBMIT_INTENT.json"
    intent_exists = intent.is_file()
    if stop_path is not None and stop_path.exists():
        raise RuntimeError("STOPPED:operator request before Kaggle CPU operation")
    transport = KaggleCliCpuTransport()
    def read(operation, call):
        try:
            return ContinuousKaggleController.read_provider(workspace, operation, call, namespace="CPU", redact=True)
        except GPUFailure as exc:
            if exc.evidence.get("cause") == "RATE_LIMIT":
                raise RuntimeError("WAIT_RESOURCE:Kaggle CPU read limited") from None
            raise RuntimeError("REMOTE_UNKNOWN_OUTCOME:Kaggle read deferred") from None

    if intent_exists:
        previous = _load_cpu_record(intent)
        recorded = previous.get("manifest")
        kernel_ref = recorded.get("kernel_ref") if isinstance(recorded, dict) else None
        if not isinstance(kernel_ref, str) or not re.fullmatch(r"[A-Za-z0-9_-]{3,50}/pm-ag-cpu-[a-f0-9]{24}", kernel_ref):
            raise RuntimeError("INTEGRITY_FAILURE:invalid remote CPU intent identity")
        username = kernel_ref.split("/", 1)[0]
    else:
        username = read("account", transport.authenticated_owner)
    source_sha = hashlib.sha256(source.encode("utf-8")).hexdigest()
    input_sha = sha_file(input_path)
    core_bytes = Path(core_source).read_bytes() if core_source is not None else None
    if input_path.stat().st_size + len(source.encode("utf-8")) + len(core_bytes or b"") > 512 * 1024:
        raise RuntimeError("WAIT_RESOURCE:Kaggle CPU inputs exceed upload bound")
    package = {
        "source_b64": base64.b64encode(source.encode("utf-8")).decode("ascii"),
        "input_b64": base64.b64encode(input_path.read_bytes()).decode("ascii"),
        "harness_b64": base64.b64encode(harness_source.encode("utf-8")).decode("ascii"),
        "source_sha256": source_sha, "input_sha256": input_sha,
        "harness_sha256": hashlib.sha256(harness_source.encode("utf-8")).hexdigest(),
        "core_b64": base64.b64encode(core_bytes).decode("ascii") if core_bytes is not None else None,
        "core_sha256": hashlib.sha256(core_bytes).hexdigest() if core_bytes is not None else None,
        "require_torch": bool(require_torch),
        "runtime_b64": None if intent_exists else _cpu_runtime(),
        "compute_budget_seconds": round(float(compute_budget_seconds), 3),
    }
    package_path = workspace / "PACKAGE.json"
    if intent_exists:
        if not package_path.is_file():
            raise RuntimeError("REMOTE_UNKNOWN_OUTCOME:existing CPU intent predates verified result contract")
        saved = _load_cpu_record(package_path)
        # A pending job remains bound to the staged runtime and harness through
        # its original job digest, even if this checkout has since been updated.
        if any(saved.get(key) != value for key, value in package.items()
               if key not in {"runtime_b64", "harness_b64", "harness_sha256"}):
            raise RuntimeError("INTEGRITY_FAILURE:remote CPU package inputs changed")
        package = saved
    immutable = json.dumps(package, sort_keys=True, separators=(",", ":")).encode("utf-8")
    package["job_sha256"] = hashlib.sha256(immutable).hexdigest()
    jobsha = package["job_sha256"]
    slug = "pm-ag-cpu-" + hashlib.sha256(
        (str(work_dir.resolve()) + jobsha).encode("utf-8")).hexdigest()[:24]
    manifest = {"kernel_ref": username + "/" + slug, "job_sha256": jobsha, "cpu_only": True}
    script_dir = workspace / "package"
    metadata_path = script_dir / "kernel-metadata.json"
    script_path = script_dir / "kernel.py"
    if intent_exists:
        if (previous.get("manifest") != manifest or previous.get("no_resubmit") is not True
                or not metadata_path.is_file() or sha_file(metadata_path) != previous.get("metadata_sha256")
                or _load_cpu_record(metadata_path).get("id") != manifest["kernel_ref"]
                or not script_path.is_file() or sha_file(script_path) != previous.get("script_sha256")):
            raise RuntimeError("INTEGRITY_FAILURE:remote CPU submission intent drift")
    else:
        script_dir.mkdir(parents=True, exist_ok=True)
        script_path.write_text(
            "import base64, json\nPM_PAYLOAD_B64 = " +
            repr(base64.b64encode(json.dumps(package).encode("utf-8")).decode("ascii")) +
            "\n" + _CPU_KERNEL_BODY, encoding="utf-8")
        metadata = {
            "id": manifest["kernel_ref"], "title": slug,
            "code_file": "kernel.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": False,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": [],
        }
        metadata_path.write_text(
            json.dumps(metadata, sort_keys=True), encoding="utf-8")
        once_write_json(package_path, {key: value for key, value in package.items() if key != "job_sha256"})
        if stop_path is not None and stop_path.exists():
            raise RuntimeError("STOPPED:operator request before Kaggle CPU submission")
        atomic_write_json(intent, {"manifest": manifest, "script_sha256": sha_file(script_path),
                                   "metadata_sha256": sha_file(metadata_path),
                                   "submitted_at": time.time(), "no_resubmit": True})
        if broker is not None:
            try:
                broker.register_remote_intent(intent_key=slug, resource="kaggle-cpu", agent_id=agent_id,
                                              kernel_ref=manifest["kernel_ref"], payload={"job_sha256": jobsha})
            except Exception:
                raise RuntimeError("REMOTE_UNKNOWN_OUTCOME:remote broker intent requires reconciliation") from None
        if stop_path is not None and stop_path.exists():
            raise RuntimeError("STOPPED:operator request before Kaggle CPU submission")
        try:
            receipt = transport.push(manifest, script_path)
        except RuntimeError as exc:
            if str(exc).startswith(("WAIT_CREDENTIALS:", "WAIT_RESOURCE:")):
                raise
            raise RuntimeError("REMOTE_UNKNOWN_OUTCOME:submission must be reconciled by status") from None
        except Exception:
            raise RuntimeError("REMOTE_UNKNOWN_OUTCOME:submission must be reconciled by status") from None
        if (not isinstance(receipt, dict) or receipt.get("accepted") is not True
                or receipt.get("kernel_ref") != manifest["kernel_ref"]):
            raise RuntimeError("REMOTE_UNKNOWN_OUTCOME:Kaggle submit acknowledgement not bound")
        once_write_json(workspace / "SUBMIT_RESULT.json", receipt)

    result_cache = workspace / "COLLECTED.json"

    if result_cache.is_file():
        result, execution, observation, artifacts = _verify_cpu_result(_load_cpu_result(result_cache), package)
    else:
        status = read("status", lambda: transport.status(manifest))
        if not isinstance(status, dict) or not isinstance(status.get("kernel_ref"), str):
            raise RuntimeError("REMOTE_UNKNOWN_OUTCOME:Kaggle status identity unconfirmed")
        if status["kernel_ref"] != manifest["kernel_ref"]:
            raise RuntimeError("INTEGRITY_FAILURE:remote CPU status identity")
        if status.get("state") == "RUNNING":
            raise RuntimeError("WAIT_RESOURCE:REMOTE_CPU_PENDING")
        if status.get("state") == "ERROR":
            raise RuntimeError("WAIT_RESOURCE:Kaggle CPU worker failed")
        if status.get("state") != "COMPLETE":
            raise RuntimeError("REMOTE_UNKNOWN_OUTCOME:Kaggle terminal non-success")
        if stop_path is not None and stop_path.exists():
            raise RuntimeError("STOPPED:operator request before Kaggle CPU collection")
        with TemporaryDirectory(prefix="download-", dir=workspace) as tmp:
            download_dir = Path(tmp)
            read("output", lambda: transport.download(manifest, download_dir, ["pm_remote_result.json"]))
            path = download_dir / "pm_remote_result.json"
            envelope = _load_cpu_result(path)
            try:
                result, execution, observation, artifacts = _verify_cpu_result(envelope, package)
            except RuntimeError as exc:
                if not str(exc).startswith("INTEGRITY_FAILURE:"):
                    path.replace(result_cache)
                raise
            # The verified download is the checkpoint. A same-filesystem rename
            # avoids a second in-memory JSON encoding and torn cache writes.
            path.replace(result_cache)
    if stop_path is not None and stop_path.exists():
        raise RuntimeError("STOPPED:operator request after Kaggle CPU collection")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    for name, content in artifacts.items():
        _write_verified_file(artifacts_dir.joinpath(*name.split("/")), content, root=artifacts_dir)
    _write_verified_file(work_dir / "_input_observation.json", observation, root=work_dir)
    for path, data in ((work_dir / "EXECUTION.json", execution), (output_path, result)):
        if path.exists():
            once_write_json(path, data)
        else:
            atomic_write_json(path, data)
    return result


def _load_cpu_record(path: Path):
    try:
        record = load_json(path)
        if not isinstance(record, dict):
            raise ValueError
        return record
    except ValueError:
        raise RuntimeError("INTEGRITY_FAILURE:malformed remote CPU submission evidence") from None


def _load_cpu_result(path: Path):
    if not path.is_file() or path.is_symlink() or path.stat().st_size > _MAX_RESULT_BYTES:
        raise RuntimeError("INTEGRITY_FAILURE:remote CPU result missing or too large")
    try:
        with path.open("rb") as file:
            data = file.read(_MAX_RESULT_BYTES + 1)
        if len(data) > _MAX_RESULT_BYTES:
            raise ValueError
        return json.loads(data)
    except ValueError:
        raise RuntimeError("INTEGRITY_FAILURE:malformed remote CPU result") from None


def _verify_cpu_result(envelope, package):
    from ..research_runner import CPU_THREAD_ENV, verify_remote_cpu_diagnostic

    try:
        if (envelope.get("schema") != "pm_remote_cpu_result_v2"
                or envelope.get("job_sha256") != package["job_sha256"]):
            raise ValueError
        if "failure" in envelope:
            keys = {"schema", "job_sha256", "failure"}
            if set(envelope) not in (keys, keys | {"diagnostic"}):
                raise ValueError
            category = verify_remote_cpu_diagnostic(envelope["diagnostic"], package) if "diagnostic" in envelope else None
            suffix = f" ({category})" if category else ""
            failure = envelope["failure"]
            if failure == "REMOTE_WORKER_DID_NOT_VERIFY":
                raise RuntimeError(f"WAIT_RESOURCE:remote worker ended without verified evidence{suffix}")
            if failure in {"RESEARCH_CODE", "RESEARCH_INVALID_JSON"}:
                raise RuntimeError(f"{failure}:Kaggle sandbox reported an experiment error{suffix}")
            raise ValueError
        execution, result = envelope["execution"], envelope["result"]
        raw_observation = base64.b64decode(envelope["observation_b64"], validate=True)
        observation = json.loads(raw_observation)
        environment = observation["environment"]
        if (any(execution[k] != package[k] for k in ("input_sha256", "source_sha256", "harness_sha256"))
                or any(observation[k] != package[k] for k in ("input_sha256", "source_sha256"))
                or type(observation["input_open_count"]) is not int or observation["input_open_count"] < 1
                or execution["input_observation_sha256"] != hashlib.sha256(raw_observation).hexdigest()
                or type(execution["elapsed_seconds"]) not in (int, float)
                or not 0 < execution["elapsed_seconds"] <= package["compute_budget_seconds"]
                or type(execution["rss_mib"]) not in (int, float) or not 0 < execution["rss_mib"] <= 2048
                or type(execution["returncode"]) is not int or execution["returncode"] != 0
                or execution["timed_out_reason"] is not None or execution["role_reads_restricted"] is not True
                or any(not isinstance(environment.get(key), str) or not environment[key].strip()
                       for key in ("python", "numpy"))
                or (package["require_torch"] and
                    (not isinstance(environment.get("torch"), str) or not environment["torch"].strip()))
                or environment["threads"] != CPU_THREAD_ENV or environment["core_sha256"] != package["core_sha256"]
                or not environment["native_pools"]
                or any(type(p["num_threads"]) is not int or p["num_threads"] != 1 for p in environment["native_pools"])
                or result["input_sha256"] != package["input_sha256"] or digest(result) != envelope["result_sha256"]):
            raise ValueError
        files, hashes = envelope["artifacts_b64"], execution["artifact_sha256"]
        if set(files) != set(hashes) or len(files) > 256:
            raise ValueError
        verified, folded, size = {}, set(), 0
        for name, body in files.items():
            if (len(name) > 200 or name.casefold() in folded
                    or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", part) or part.endswith(".")
                           or re.fullmatch(r"(CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])", part.split(".")[0], re.I)
                           for part in name.split("/"))):
                raise ValueError
            folded.add(name.casefold())
            content = base64.b64decode(body, validate=True)
            size += len(content)
            if size > 8 * 1024 * 1024 or hashlib.sha256(content).hexdigest() != hashes[name]:
                raise ValueError
            verified[name] = content
        if any(parent.as_posix().casefold() in folded
               for name in files for parent in PurePosixPath(name).parents if parent.parts):
            raise ValueError
    except (KeyError, TypeError, ValueError, AttributeError):
        raise RuntimeError("INTEGRITY_FAILURE:remote CPU result, observation or artifact binding") from None
    return result, execution, raw_observation, verified


def _write_verified_file(path, content, *, root):
    if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
        raise RuntimeError("INTEGRITY_FAILURE:unsafe remote evidence destination")
    if path.is_file():
        if path.read_bytes() != content:
            raise RuntimeError("INTEGRITY_FAILURE:local remote evidence conflict")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(content)
        tmp = Path(temp.name)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
