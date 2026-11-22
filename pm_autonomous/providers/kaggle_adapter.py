"""Standalone ProtoMind Kaggle adapter decoupled from ContraMamba runner.py.

Fixes Defect #2: Original providers/kaggle_adapter.py hardcoded a direct importlib load of
C:\\cm-b1-isolated\\lightweight_b1\\runner.py with an immutable hash pin, coupling PM to
ContraMamba's internal filesystem layout and Python environment.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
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


# Private, CPU-only Kaggle experiment transport for the existing continuous-CPU lane.
# No Kaggle API call is made unless the user explicitly enables remote submissions.
# The payload and result format are also reusable by a preapproved Cloud Run worker.
_CPU_KERNEL_BODY = r'''
import base64
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

bundle = json.loads(base64.b64decode(PM_PAYLOAD_B64).decode("utf-8"))
root = Path("/kaggle/working/pm_cpu")
work = root / "work"
artifacts = root / "artifacts"
work.mkdir(parents=True, exist_ok=True)
artifacts.mkdir(parents=True, exist_ok=True)
source = base64.b64decode(bundle["source_b64"])
input_bytes = base64.b64decode(bundle["input_b64"])
harness = base64.b64decode(bundle["harness_b64"])
assert hashlib.sha256(input_bytes).hexdigest() == bundle["input_sha256"]
assert hashlib.sha256(source).hexdigest() == bundle["source_sha256"]
assert hashlib.sha256(harness).hexdigest() == bundle["harness_sha256"]
code_path = work / "experiment_script.py"
input_path = work / "INPUT.json"
harness_path = work / "_research_harness.py"
code_path.write_bytes(source)
input_path.write_bytes(input_bytes)
harness_path.write_bytes(harness)
env = dict(os.environ)
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    env[key] = "1"
env["PM_CONTINUOUS_CPU_CONTRACT"] = "1"
env["PM_REQUIRE_TORCH"] = "1" if bundle["require_torch"] else "0"
env["PM_RESEARCH_READ_ROOTS"] = json.dumps(
    [str(work.resolve()), str(artifacts.resolve()), str(Path(sys.executable).resolve().parent)])
env["PM_RESEARCH_READ_FILES"] = json.dumps([str(input_path.resolve())])
env.pop("PYTHONPATH", None)
env.pop("PM_BASELINE_ROOT", None)
env["PYTHONDONTWRITEBYTECODE"] = "1"
if bundle["core_b64"] is not None:
    core_path = work / "protomind_inquiry_core.py"
    core_path.write_bytes(base64.b64decode(bundle["core_b64"]))
    assert hashlib.sha256(core_path.read_bytes()).hexdigest() == bundle["core_sha256"]
    env["PM_CONTINUOUS_CORE_SOURCE"] = str(core_path)
start = time.monotonic()
out_path = work / "_stdout.log"
err_path = work / "_stderr.log"
with out_path.open("wb") as stdout, err_path.open("wb") as stderr:
    process = subprocess.run(
        [sys.executable, "-X", "utf8", str(harness_path), str(code_path),
         str(input_path), bundle["input_sha256"], str(work), str(artifacts)],
        cwd=str(work), env=env, stdout=stdout, stderr=stderr,
        timeout=float(bundle["compute_budget_seconds"]), check=False)
elapsed = round(time.monotonic() - start, 3)
if process.returncode != 0:
    raise RuntimeError("REMOTE_RESEARCH_CHILD_FAILED")
last = out_path.read_text(encoding="utf-8").strip().splitlines()[-1]
result = json.loads(last)
if result.get("input_sha256") != bundle["input_sha256"]:
    raise RuntimeError("REMOTE_INPUT_HASH_DRIFT")
observation = json.loads((work / "_input_observation.json").read_text(encoding="utf-8"))
if (observation.get("input_sha256") != bundle["input_sha256"]
        or observation.get("source_sha256") != bundle["source_sha256"]
        or observation.get("input_open_count", 0) < 1):
    raise RuntimeError("REMOTE_OBSERVATION_DRIFT")
file_data = {}
file_hashes = {}
total_bytes = 0
for path in sorted(artifacts.rglob("*")):
    if path.is_symlink():
        raise RuntimeError("REMOTE_SYMLINK_DENIED")
    if not path.is_file():
        continue
    rel = path.relative_to(artifacts).as_posix()
    content = path.read_bytes()
    total_bytes += len(content)
    if total_bytes > 8 * 1024 * 1024 or len(file_data) >= 256:
        raise RuntimeError("REMOTE_ARTIFACT_LIMIT")
    file_data[rel] = base64.b64encode(content).decode("ascii")
    file_hashes[rel] = hashlib.sha256(content).hexdigest()
rss = round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024, 2)
if rss > 2048:
    raise RuntimeError("REMOTE_RSS_LIMIT")
execution = {
    "input_sha256": bundle["input_sha256"],
    "source_sha256": bundle["source_sha256"],
    "harness_sha256": bundle["harness_sha256"],
    "elapsed_seconds": elapsed,
    "rss_mib": rss,
    "artifact_sha256": file_hashes,
}
envelope = {
    "schema": "pm_remote_cpu_result_v1", "job_sha256": bundle["job_sha256"],
    "result": result, "observation": observation, "execution": execution,
    "artifacts_b64": file_data,
}
(Path("/kaggle/working") / "pm_remote_result.json").write_text(
    json.dumps(envelope, separators=(",", ":")), encoding="utf-8")
'''


def _cpu_cli(args: list[str], *, timeout: int = 90) -> str:
    """No shell, no authentication fields in diagnostics or exceptions."""
    command = shutil.which(args[0])
    if command is None:
        raise RuntimeError("WAIT_RESOURCE:REMOTE_CLIENT_UNAVAILABLE")
    try:
        process = subprocess.run(
            [command, *args[1:]], capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("REMOTE_UNKNOWN_OUTCOME:provider command failed or timed out") from exc
    if process.returncode:
        raise RuntimeError("REMOTE_UNKNOWN_OUTCOME:provider command returned nonzero")
    return process.stdout


class KaggleCliCpuTransport(KaggleTransport):
    """Actual free CPU Kaggle CLI transport; never requests GPU or paid resources."""

    def status(self, manifest: Dict[str, Any]) -> Dict[str, Any]:
        out = _cpu_cli(["kaggle", "kernels", "status", manifest["kernel_ref"]])
        normalized = out.lower()
        if "complete" in normalized:
            state = "COMPLETE"
        elif "error" in normalized or "cancel" in normalized:
            state = "ERROR"
        elif any(x in normalized for x in ("queued", "pending", "running", "initializing")):
            state = "RUNNING"
        else:
            raise RuntimeError("REMOTE_UNKNOWN_OUTCOME:unrecognized Kaggle worker status")
        return {"state": state, "kernel_ref": manifest["kernel_ref"], "telemetry_mode": "OBSERVED"}

    def push(self, manifest: Dict[str, Any], script_path: Path) -> Dict[str, Any]:
        metadata = json.loads((script_path.parent / "kernel-metadata.json").read_text(encoding="utf-8"))
        if (metadata.get("id") != manifest["kernel_ref"]
                or metadata.get("enable_gpu") is not False
                or metadata.get("enable_internet") is not False
                or metadata.get("is_private") is not True):
            raise RuntimeError("FORBIDDEN_OPERATION:unsafe Kaggle CPU kernel metadata")
        _cpu_cli(["kaggle", "kernels", "push", "-p", str(script_path.parent)], timeout=120)
        return {"kernel_ref": manifest["kernel_ref"], "accepted": True, "telemetry_mode": "OBSERVED"}

    def download(self, manifest: Dict[str, Any], dest: Path,
                 required_filenames: Iterable[str]) -> Dict[str, Any]:
        dest.mkdir(parents=True, exist_ok=True)
        _cpu_cli(["kaggle", "kernels", "output", manifest["kernel_ref"], "-p", str(dest), "--force"])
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
) -> Dict[str, Any]:
    """Resume one immutable Kaggle CPU submission; never resubmit ambiguous work."""
    from ..core import atomic_write_json, sha_file
    approval = os.environ.get("PM_REMOTE_SUBMISSION_APPROVAL", "")
    username = os.environ.get("PM_KAGGLE_USERNAME", "")
    work_dir = Path(work_dir)
    artifacts_dir = Path(artifacts_dir)
    workspace = work_dir / "_remote_kaggle"
    workspace.mkdir(parents=True, exist_ok=True)
    intent_exists = (workspace / "SUBMIT_INTENT.json").is_file()
    if not intent_exists and (not approval or not re.fullmatch(r"[A-Za-z0-9_-]{3,50}", username)):
        raise RuntimeError("WAIT_RESOURCE:REMOTE_APPROVAL_OR_KAGGLE_ACCOUNT_MISSING")
    if not shutil.which("kaggle"):
        raise RuntimeError("WAIT_RESOURCE:REMOTE_CLIENT_UNAVAILABLE")
    if intent_exists:
        existing_manifest = load_json(workspace / "SUBMIT_INTENT.json")["manifest"]
        username = existing_manifest["kernel_ref"].split("/", 1)[0]
    source_sha = hashlib.sha256(source.encode("utf-8")).hexdigest()
    input_sha = sha_file(input_path)
    core_bytes = Path(core_source).read_bytes() if core_source is not None else None
    package = {
        "source_b64": base64.b64encode(source.encode("utf-8")).decode("ascii"),
        "input_b64": base64.b64encode(input_path.read_bytes()).decode("ascii"),
        "harness_b64": base64.b64encode(harness_source.encode("utf-8")).decode("ascii"),
        "source_sha256": source_sha, "input_sha256": input_sha,
        "harness_sha256": hashlib.sha256(harness_source.encode("utf-8")).hexdigest(),
        "core_b64": base64.b64encode(core_bytes).decode("ascii") if core_bytes is not None else None,
        "core_sha256": hashlib.sha256(core_bytes).hexdigest() if core_bytes is not None else None,
        "require_torch": bool(require_torch),
        "compute_budget_seconds": round(float(compute_budget_seconds), 3),
    }
    immutable = json.dumps(package, sort_keys=True, separators=(",", ":")).encode("utf-8")
    package["job_sha256"] = hashlib.sha256(immutable).hexdigest()
    jobsha = package["job_sha256"]
    slug = "pm-ag-cpu-" + hashlib.sha256(
        (str(work_dir.resolve()) + jobsha).encode("utf-8")).hexdigest()[:24]
    manifest = {"kernel_ref": username + "/" + slug, "job_sha256": jobsha, "cpu_only": True}
    intent = workspace / "SUBMIT_INTENT.json"
    transport = KaggleCliCpuTransport()

    if intent.is_file():
        previous = load_json(intent)
        if previous.get("manifest") != manifest:
            raise RuntimeError("INTEGRITY_FAILURE:remote CPU submission intent drift")
    else:
        script_dir = workspace / "package"
        script_dir.mkdir(parents=True, exist_ok=True)
        (script_dir / "kernel.py").write_text(
            "import base64, json\nPM_PAYLOAD_B64 = " +
            repr(base64.b64encode(json.dumps(package).encode("utf-8")).decode("ascii")) +
            "\n" + _CPU_KERNEL_BODY, encoding="utf-8")
        metadata = {
            "id": manifest["kernel_ref"], "title": slug,
            "code_file": "kernel.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": False, "enable_internet": False,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
        }
        (script_dir / "kernel-metadata.json").write_text(
            json.dumps(metadata, sort_keys=True), encoding="utf-8")
        once_write_json(intent, {"manifest": manifest, "script_sha256": sha_file(script_dir / "kernel.py"),
                                 "metadata_sha256": sha_file(script_dir / "kernel-metadata.json"),
                                 "submitted_at": time.time(), "no_resubmit": True})
        try:
            receipt = transport.push(manifest, script_dir / "kernel.py")
        except Exception as exc:
            raise RuntimeError("REMOTE_UNKNOWN_OUTCOME:submission must be reconciled by status") from exc
        once_write_json(workspace / "SUBMIT_RESULT.json", receipt)

    result_cache = workspace / "COLLECTED.json"
    if result_cache.is_file():
        envelope = load_json(result_cache)
    else:
        status = transport.status(manifest)
        if status["state"] == "RUNNING":
            raise RuntimeError("WAIT_RESOURCE:REMOTE_CPU_PENDING")
        if status["state"] != "COMPLETE":
            raise RuntimeError("REMOTE_UNKNOWN_OUTCOME:Kaggle terminal non-success")
        download_dir = workspace / "download"
        files = transport.download(manifest, download_dir, ["pm_remote_result.json"])
        envelope = load_json(Path(files["files"]["pm_remote_result.json"]))
        once_write_json(result_cache, envelope)

    if envelope.get("schema") != "pm_remote_cpu_result_v1" or envelope.get("job_sha256") != jobsha:
        raise RuntimeError("INTEGRITY_FAILURE:remote CPU result identity mismatch")
    execution = envelope["execution"]
    observation = envelope["observation"]
    if (execution["input_sha256"] != input_sha or execution["source_sha256"] != source_sha
            or execution["harness_sha256"] != package["harness_sha256"]
            or observation.get("input_open_count", 0) < 1
            or observation.get("input_sha256") != input_sha
            or observation.get("source_sha256") != source_sha):
        raise RuntimeError("INTEGRITY_FAILURE:remote CPU source/input/harness verification failed")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    if set(envelope["artifacts_b64"]) != set(execution["artifact_sha256"]):
        raise RuntimeError("INTEGRITY_FAILURE:remote artifact manifest incomplete")
    for name, body in envelope["artifacts_b64"].items():
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts or "\\" in name:
            raise RuntimeError("INTEGRITY_FAILURE:unsafe remote artifact path")
        dest = artifacts_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        content = base64.b64decode(body, validate=True)
        if hashlib.sha256(content).hexdigest() != execution["artifact_sha256"].get(name):
            raise RuntimeError("INTEGRITY_FAILURE:remote artifact digest mismatch")
        if dest.exists() and dest.read_bytes() != content:
            raise RuntimeError("INTEGRITY_FAILURE:remote artifact conflict")
        if not dest.exists():
            dest.write_bytes(content)
    atomic_write_json(work_dir / "_input_observation.json", observation)
    atomic_write_json(work_dir / "EXECUTION.json", execution)
    if envelope["result"].get("input_sha256") != input_sha:
        raise RuntimeError("INTEGRITY_FAILURE:remote result input hash mismatch")
    if output_path.exists() and load_json(output_path) != envelope["result"]:
        raise RuntimeError("INTEGRITY_FAILURE:remote result conflict")
    if not output_path.exists():
        once_write_json(output_path, envelope["result"])
    return envelope["result"]
