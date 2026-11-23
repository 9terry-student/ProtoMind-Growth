"""Sandboxed research experiment execution, checkpoint manifest verification, and gradient-ownership auditor."""

from __future__ import annotations

import ast
import base64
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from .adapters import get_platform_adapter
from .adapters.base import PlatformAdapter
from .core import (
    append_error_log,
    atomic_write_json,
    canonical,
    digest,
    load_json,
    once_write_json,
    sha_file,
    utc_now_iso,
    validate_gradient_ownership_contract,
)
from .isolation import equivalent

ALLOWED_RESEARCH_IMPORT_ROOTS: frozenset[str] = frozenset(
    {
        "collections",
        "copy",
        "dataclasses",
        "decimal",
        "fractions",
        "functools",
        "hashlib",
        "itertools",
        "json",
        "math",
        "numpy",
        "pathlib",
        "pm_autonomous",
        "protomind_inquiry_core",
        "random",
        "re",
        "statistics",
        "sys",
        "time",
        "torch",
        "track_b_origin",
        "track_b_v05",
        "track_b_v10",
        "track_b_v101",
        "typing",
    }
)

FORBIDDEN_RESEARCH_NAMES: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "breakpoint",
        "input",
    }
)
CPU_THREAD_ENV = dict.fromkeys(("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"), "1")


def inspect_research_source(source: str, *, proposal: Optional[Dict[str, Any]] = None) -> bool:
    """AST static check for authorized research scripts (NumPy/Torch allowed, system escapes & Core leaks denied)."""
    from .p18_contract import audit_source_information_flow

    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root not in ALLOWED_RESEARCH_IMPORT_ROOTS:
                    raise RuntimeError(f"FORBIDDEN_OPERATION:research_import:{alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".", 1)[0]
            if root not in ALLOWED_RESEARCH_IMPORT_ROOTS:
                raise RuntimeError(f"FORBIDDEN_OPERATION:research_import_from:{mod}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_RESEARCH_NAMES:
            raise RuntimeError(f"FORBIDDEN_OPERATION:research_name:{node.id}")
    audit_source_information_flow(source, proposal)
    return True


RESEARCH_HARNESS_CODE = r"""
import hashlib, json, os, pathlib, sys

code_path = pathlib.Path(sys.argv[1]).resolve()
input_path = pathlib.Path(sys.argv[2]).resolve()
expected = sys.argv[3]
work_dir = pathlib.Path(sys.argv[4]).resolve()
artifacts_dir = pathlib.Path(sys.argv[5]).resolve()
artifacts_dir.mkdir(parents=True, exist_ok=True)
read_roots = tuple(pathlib.Path(p) for p in json.loads(os.environ.get("PM_RESEARCH_READ_ROOTS", "[]")))
read_files = {pathlib.Path(p) for p in json.loads(os.environ.get("PM_RESEARCH_READ_FILES", "[]"))}
input_observation = work_dir / "_input_observation.json"
observe_role = bool(read_roots)
input_opens = 0
continuous = os.environ.get("PM_CONTINUOUS_CPU_CONTRACT") == "1"

def inside(path, roots):
    return any(path == root or root in path.parents for root in roots)

try:
    import numpy  # Pre-load authorized NumPy native extensions before audit hook locks down ctypes.
except ImportError:
    if continuous:
        raise

require_torch = os.environ.get("PM_REQUIRE_TORCH") == "1"
if require_torch:
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

if continuous:
    # NumPy loads random on first access. Load only this approved submodule before
    # the audit fence, since Linux site-packages may be outside the interpreter root.
    import numpy.random
    from threadpoolctl import threadpool_info
    # Statistics (and its stdlib dependencies) are allowed experiment imports.
    # Load them before the file fence on split-prefix Linux images.
    import statistics
    sys.dont_write_bytecode = True
    core_path = os.environ.get("PM_CONTINUOUS_CORE_SOURCE")
    if core_path:
        import importlib.util
        core_spec = importlib.util.spec_from_file_location("protomind_inquiry_core", core_path)
        core_module = importlib.util.module_from_spec(core_spec)
        core_spec.loader.exec_module(core_module)
        sys.modules[core_spec.name] = core_module
    pools = threadpool_info()
    environment = {
        "python": sys.version,
        "numpy": numpy.__version__,
        "threads": {name: os.environ.get(name) for name in
                    ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "native_pools": [{key: pool[key] for key in ("internal_api", "version", "num_threads")}
                         for pool in pools],
        "core_sha256": hashlib.sha256(pathlib.Path(core_path).read_bytes()).hexdigest() if core_path else None,
    }
    if require_torch:
        environment["torch"] = str(torch.__version__)
    if (set(environment["threads"].values()) != {"1"} or
            not any(pool["user_api"] == "blas" for pool in pools) or
            any(pool["num_threads"] != 1 for pool in environment["native_pools"])):
        raise RuntimeError("RESEARCH_THREAD_LIMIT_UNVERIFIED")

def audit(event, args):
    global input_opens
    if event == "open":
        path, mode, flags = args
        is_write = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        )
        if is_write or read_roots:
            if not isinstance(path, (str, bytes, os.PathLike)):
                raise PermissionError("RESEARCH_OPEN_PATH_DENIED")
            resolved = pathlib.Path(os.fsdecode(path)).resolve()
            if observe_role:
                if resolved == input_observation:
                    raise PermissionError("RESEARCH_OBSERVATION_RECEIPT_RESERVED")
                if not is_write and resolved == input_path:
                    input_opens += 1
            if is_write and not inside(resolved, (work_dir, artifacts_dir)):
                raise PermissionError(f"RESEARCH_WRITE_OUTSIDE_SANDBOX:{resolved}")
            if not is_write and resolved not in read_files and not inside(resolved, read_roots):
                raise PermissionError(f"RESEARCH_READ_OUTSIDE_SANDBOX:{resolved}")
    if read_roots and event in {"os.listdir", "os.scandir"}:
        path = args[0] if args else None
        path = "." if path is None else path
        if not isinstance(path, (str, bytes, os.PathLike)) or not inside(pathlib.Path(os.fsdecode(path)).resolve(), read_roots):
            raise PermissionError("RESEARCH_DIRECTORY_READ_OUTSIDE_SANDBOX")
    if read_roots and event in {
        "os.remove", "os.rmdir", "os.mkdir", "os.rename", "os.truncate", "os.chmod", "os.utime",
        "os.link", "os.symlink",
    }:
        paths = args[:2] if event in {"os.rename", "os.link", "os.symlink"} else args[:1]
        if event in {"os.link", "os.symlink"} or any(
            not isinstance(p, (str, bytes, os.PathLike))
            or not inside(pathlib.Path(os.fsdecode(p)).resolve(), (work_dir, artifacts_dir))
            or (observe_role and pathlib.Path(os.fsdecode(p)).resolve() == input_observation)
            for p in paths
        ):
            raise PermissionError("RESEARCH_PATH_MUTATION_OUTSIDE_SANDBOX")
    if event.startswith(("socket.", "subprocess.", "ctypes.", "winreg.")) or event in {
        "os.system", "os.spawn", "os.posix_spawn", "os.exec", "os.startfile",
        "os.fork", "os.chdir",
    }:
        raise PermissionError("RESEARCH_SIDE_EFFECT_DENIED:" + event)

sys.addaudithook(audit)
sys.argv = [str(code_path), str(input_path), expected, str(artifacts_dir)]
code_bytes = code_path.read_bytes()
code = compile(code_bytes, str(code_path), "exec")
exec(code, {"__name__": "__main__", "__file__": str(code_path)})
if observe_role:
    observe_role = False
    with input_observation.open("x", encoding="utf-8") as receipt:
        observed = {"input_sha256": expected, "input_open_count": input_opens}
        if continuous:
            observed.update({
                "source_sha256": hashlib.sha256(code_bytes).hexdigest(),
                "environment": environment,
            })
        json.dump(observed, receipt)
"""


_REMOTE_CPU_FAILURES = {
    "dependency_startup": ("initialization", "ImportError", "Numerical runtime dependency initialization failed."),
    "environment": ("initialization", "RuntimeError", "Required worker environment could not be verified."),
    "sandbox_access": ("experiment", "PermissionError", "The research sandbox denied a file or system operation."),
    "source_runtime": ("experiment", "Exception", "The experiment process did not exit cleanly."),
    "time_budget": ("experiment", "TimeoutError", "The worker exceeded a time or progress limit."),
    "memory_limit": ("experiment", "MemoryError", "The worker exceeded its memory limit."),
    "input_integrity": ("verification", "RuntimeError", "The worker rejected the input binding."),
    "result_json": ("verification", "JSONDecodeError", "The experiment output did not contain a valid JSON object."),
    "receipt": ("verification", "Exception", "A valid execution or artifact receipt could not be collected."),
    "worker_unknown": ("experiment", "Exception", "The worker failed without a recognized diagnostic."),
}
_REMOTE_CPU_DIAGNOSTIC_VERSION = "pm_remote_cpu_worker_v3"
_REMOTE_CPU_DIAGNOSTIC_KEYS = ("input_sha256", "source_sha256", "harness_sha256")


def _remote_cpu_diagnostic_bindings(package: dict) -> dict:
    return {**{key: package[key] for key in _REMOTE_CPU_DIAGNOSTIC_KEYS},
            "runtime_sha256": sha256(base64.b64decode(package["runtime_b64"], validate=True)).hexdigest()}


def make_remote_cpu_diagnostic(exc: Exception, package: dict, *, collecting=False) -> dict:
    """Use fixed messages and emit only a digest of the original failure evidence."""
    detail = str(exc)
    if collecting:
        category = "receipt"
    elif detail.startswith("TRANSIENT_FAILURE:RESEARCH_RESOURCE_LIMIT:"):
        category = "memory_limit"
    elif detail.startswith(("TRANSIENT_FAILURE:RESEARCH_TOTAL_WALL_CEILING:",
                            "TRANSIENT_FAILURE:RESEARCH_UNIT_TIMEOUT:", "TRANSIENT_FAILURE:RESEARCH_STALLED:",
                            "TRANSIENT_FAILURE:RESEARCH_RUNAWAY_LOOP:")):
        category = "time_budget"
    elif detail.startswith("TRANSIENT_FAILURE:RESEARCH_INVALID_JSON:"):
        category = "result_json"
    elif detail.startswith("INTEGRITY_FAILURE:research input"):
        category = "input_integrity"
    elif detail.startswith("ENVIRONMENT_MISMATCH:research_python_dependencies_unavailable:"):
        category = "dependency_startup"
    elif detail.startswith("ENVIRONMENT_MISMATCH:"):
        category = "environment"
    elif detail.startswith("TRANSIENT_FAILURE:RESEARCH_CODE:"):
        category = "sandbox_access" if "PermissionError: RESEARCH_" in detail else "source_runtime"
    else:
        category = "worker_unknown"
    stage, kind, message = _REMOTE_CPU_FAILURES[category]
    return {
        "schema": "pm_remote_cpu_diagnostic_v1", "worker_contract": _REMOTE_CPU_DIAGNOSTIC_VERSION,
        "stage": stage, "category": category, "exception_type": kind, "message": message,
        "evidence_sha256": sha256(detail.encode("utf-8", errors="replace")).hexdigest(),
        **_remote_cpu_diagnostic_bindings(package),
    }


def verify_remote_cpu_diagnostic(diagnostic: dict, package: dict) -> str:
    """Validate the failure-only schema and bind it to the submitted worker."""
    bindings = _remote_cpu_diagnostic_bindings(package)
    keys = {"schema", "worker_contract", "stage", "category", "exception_type", "message", "evidence_sha256"}
    if (not isinstance(diagnostic, dict) or set(diagnostic) != keys | bindings.keys()
            or len(canonical(diagnostic).encode("utf-8")) > 2048
            or diagnostic["schema"] != "pm_remote_cpu_diagnostic_v1"
            or diagnostic["worker_contract"] != _REMOTE_CPU_DIAGNOSTIC_VERSION
            or not isinstance(diagnostic["category"], str)
            or any(diagnostic[k] != v for k, v in bindings.items())
            or not isinstance(diagnostic["evidence_sha256"], str)
            or len(diagnostic["evidence_sha256"]) != 64
            or any(ch not in "0123456789abcdef" for ch in diagnostic["evidence_sha256"])):
        raise ValueError("invalid remote CPU diagnostic")
    category = diagnostic["category"]
    if _REMOTE_CPU_FAILURES.get(category) != (diagnostic["stage"], diagnostic["exception_type"], diagnostic["message"]):
        raise ValueError("invalid remote CPU diagnostic classification")
    return category


def resolve_research_python(
    *,
    preferred: Optional[str] = None,
    adapter: Optional[PlatformAdapter] = None,
    require_torch: bool = True,
    extra_candidates: Optional[Sequence[str]] = None,
    require_threadpoolctl: bool = False,
) -> Dict[str, Any]:
    """Locate and verify a Python interpreter whose isolated subprocess env matches research dependencies."""
    active_adapter = adapter or get_platform_adapter()
    raw_candidates: List[str] = []
    for item in (
        preferred,
        os.environ.get("PM_RESEARCH_PYTHON"),
        sys.executable,
    ):
        if item:
            raw_candidates.append(str(item))
    home = Path.home()
    for rel in (
        ".venv/bin/python",
        "venv/bin/python",
        "pm_venv/bin/python",
        ".venv/Scripts/python.exe",
        "venv/Scripts/python.exe",
    ):
        cand = home / rel
        if cand.exists():
            raw_candidates.append(str(cand))
    for cmd in ("python3", "python"):
        found = shutil.which(cmd)
        if found:
            raw_candidates.append(found)
    for item in extra_candidates or ():
        if item:
            raw_candidates.append(str(item))

    seen: set[str] = set()
    candidates: List[str] = []
    for c in raw_candidates:
        try:
            key = str(Path(c).resolve()) if Path(c).exists() else c
        except OSError:
            key = c
        if key not in seen:
            seen.add(key)
            candidates.append(c)

    probe_code = (
        "import json, sys, numpy; "
        + ("import threadpoolctl; " if require_threadpoolctl else "")
        + ("import torch; tv = torch.__version__; " if require_torch else "tv = None; ")
        + "print(json.dumps({'executable': sys.executable, 'numpy': numpy.__version__, 'torch': tv}))"
    )
    probed: List[Dict[str, Any]] = []
    for cand in candidates:
        if not Path(cand).exists() and shutil.which(cand) is None:
            continue
        env = active_adapter.isolated_subprocess_env(python_exe=cand)
        env.update(CPU_THREAD_ENV)
        try:
            proc = subprocess.run(
                [cand, "-X", "utf8", "-c", probe_code],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=20,
            )
        except Exception as exc:
            probed.append({"candidate": cand, "ok": False, "error": str(exc)})
            continue
        if proc.returncode == 0:
            try:
                info = json.loads(proc.stdout.strip().splitlines()[-1])
                return {
                    "python_exe": cand,
                    "resolved_executable": info.get("executable", cand),
                    "numpy_version": info.get("numpy"),
                    "torch_version": info.get("torch"),
                    "probed": probed,
                }
            except Exception as exc:
                probed.append({"candidate": cand, "ok": False, "error": f"invalid_probe_output:{exc}"})
        else:
            err = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()[-300:]
            probed.append({"candidate": cand, "ok": False, "error": err})

    raise RuntimeError(f"ENVIRONMENT_MISMATCH:research_python_dependencies_unavailable:{json.dumps(probed)}")


RUN_UNIT_CHECKPOINT_SCHEMA = "pm_ag_unit_checkpoint_v1"
DEFAULT_STALL_TIMEOUT_SECONDS: float = 180.0
DEFAULT_SPIN_WITHOUT_PROGRESS_SECONDS: float = 360.0
DEFAULT_MAX_RSS_MIB: float = 4096.0
_TIMESTAMP_ONLY_KEYS: frozenset[str] = frozenset(
    {
        "updated_at",
        "unix_ts",
        "timestamp",
        "heartbeat",
        "wall_seconds",
        "elapsed_seconds",
    }
)


def arm_seed_unit_id(arm: str, seed: int) -> str:
    """Return canonical unit identifier for an (arm, seed) pair."""
    safe_arm = "".join(c if (c.isalnum() or c in "-_") else "_" for c in str(arm))
    return f"{safe_arm}__seed_{int(seed)}"


def report_research_progress(
    work_dir: Path,
    *,
    stage: str,
    arm: Optional[str] = None,
    seed: Optional[int] = None,
    completed_units: int = 0,
    total_units: Optional[int] = None,
    step: int = 0,
    epoch: int = 0,
    metric_snapshot: Optional[Dict[str, Any]] = None,
) -> Path:
    """Atomically emit genuine semantic progress for watchdog verification inside work_dir."""
    p = Path(work_dir) / "PROGRESS.json"
    payload = {
        "schema": "pm_ag_research_progress_v1",
        "stage": str(stage),
        "arm": arm,
        "seed": int(seed) if seed is not None else None,
        "completed_units": int(completed_units),
        "total_units": int(total_units) if total_units is not None else None,
        "step": int(step),
        "epoch": int(epoch),
        "metric_snapshot": metric_snapshot or {},
        "updated_at": utc_now_iso(),
    }
    for attempt in range(5):
        try:
            atomic_write_json(p, payload)
            return p
        except PermissionError:
            if attempt >= 4:
                p.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
                return p
            time.sleep(0.01)
    return p


class UnitCheckpointStore:
    """Atomic SHA-256 verified checkpoint store at arm x seed granularity."""

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.checkpoints_dir = self.artifacts_dir / "unit_checkpoints"
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

    def checkpoint_path(self, arm: str, seed: int) -> Path:
        return self.checkpoints_dir / f"{arm_seed_unit_id(arm, seed)}.json"

    @staticmethod
    def _record_digest(payload: Dict[str, Any]) -> str:
        body = {
            "schema": payload["schema"],
            "unit_id": payload["unit_id"],
            "arm": payload["arm"],
            "seed": payload["seed"],
            "input_sha256": payload["input_sha256"],
            "source_sha256": payload["source_sha256"],
            "init_signature": payload["init_signature"],
            "status": payload["status"],
            "artifact_files": payload["artifact_files"],
            "result": payload["result"],
        }
        return digest(body)

    def save_completed_unit(
        self,
        *,
        arm: str,
        seed: int,
        input_sha256: str,
        source_sha256: str,
        init_signature: str,
        result: Dict[str, Any],
        artifact_paths: Sequence[Path],
        elapsed_seconds: float,
    ) -> Dict[str, Any]:
        unit_id = arm_seed_unit_id(arm, seed)
        art_hashes: Dict[str, str] = {}
        art_root = self.artifacts_dir.resolve()
        for raw_p in artifact_paths:
            p = Path(raw_p).resolve()
            if not p.is_file():
                raise RuntimeError(f"INTEGRITY_FAILURE:unit_artifact_missing:{p}")
            try:
                rel = p.relative_to(art_root).as_posix()
            except ValueError as exc:
                raise RuntimeError(f"INTEGRITY_FAILURE:unit_artifact_outside_artifacts_dir:{p}") from exc
            art_hashes[rel] = sha_file(p)

        payload: Dict[str, Any] = {
            "schema": RUN_UNIT_CHECKPOINT_SCHEMA,
            "unit_id": unit_id,
            "arm": str(arm),
            "seed": int(seed),
            "input_sha256": str(input_sha256),
            "source_sha256": str(source_sha256),
            "init_signature": str(init_signature),
            "status": "COMPLETED",
            "artifact_files": art_hashes,
            "result": result,
            "elapsed_seconds": round(float(elapsed_seconds), 4),
            "saved_at": utc_now_iso(),
        }
        payload["record_sha256"] = self._record_digest(payload)
        atomic_write_json(self.checkpoint_path(arm, seed), payload)
        return payload

    def load_verified_unit(
        self,
        *,
        arm: str,
        seed: int,
        input_sha256: str,
        source_sha256: str,
        init_signature: str,
    ) -> Optional[Dict[str, Any]]:
        ckpt_p = self.checkpoint_path(arm, seed)
        if not ckpt_p.exists():
            return None
        try:
            payload = load_json(ckpt_p)
        except Exception:
            return None
        if not isinstance(payload, dict) or payload.get("schema") != RUN_UNIT_CHECKPOINT_SCHEMA:
            return None
        if payload.get("status") != "COMPLETED":
            return None
        if (
            payload.get("input_sha256") != str(input_sha256)
            or payload.get("source_sha256") != str(source_sha256)
            or payload.get("init_signature") != str(init_signature)
        ):
            return None
        try:
            if payload.get("record_sha256") != self._record_digest(payload):
                return None
        except Exception:
            return None
        art_files = payload.get("artifact_files")
        if not isinstance(art_files, dict):
            return None
        art_root = self.artifacts_dir.resolve()
        for rel, exp_h in art_files.items():
            fp = (art_root / rel).resolve()
            if art_root not in fp.parents or not fp.is_file():
                return None
            if sha_file(fp) != exp_h:
                return None
        return payload


def _artifacts_progress(artifacts_dir: Path) -> tuple[int, int, int]:
    count = 0
    total_bytes = 0
    latest_mtime_ns = 0
    if artifacts_dir.exists():
        for p in artifacts_dir.rglob("*"):
            if p.is_file():
                count += 1
                try:
                    st = p.stat()
                    total_bytes += int(st.st_size)
                    mt = int(st.st_mtime_ns)
                    if mt > latest_mtime_ns:
                        latest_mtime_ns = mt
                except OSError:
                    pass
    return count, total_bytes, latest_mtime_ns


def _semantic_progress_state(work_dir: Path) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Return (semantic_digest_excluding_timestamps, raw_content_digest, stage_label) from PROGRESS.json."""
    prog_path = Path(work_dir) / "PROGRESS.json"
    if not prog_path.exists():
        return None, None, None
    try:
        raw_bytes = prog_path.read_bytes()
        if not raw_bytes:
            return None, None, None
        raw_digest = digest(raw_bytes.decode("utf-8", errors="replace"))
        raw = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(raw, dict):
            return None, raw_digest, None
        semantic = {k: v for k, v in raw.items() if k not in _TIMESTAMP_ONLY_KEYS}
        return digest(semantic), raw_digest, str(raw.get("stage") or "")
    except Exception:
        return None, None, None


def run_research_source(
    *,
    source: str,
    input_path: Path,
    output_path: Path,
    work_dir: Path,
    artifacts_dir: Path,
    repo_root: Path,
    baseline_root: Path,
    adapter: PlatformAdapter,
    python_exe: Optional[str] = None,
    timeout: Optional[int] = None,
    unit_timeout: Optional[int] = None,
    stall_timeout: Optional[float] = DEFAULT_STALL_TIMEOUT_SECONDS,
    spin_timeout: Optional[float] = DEFAULT_SPIN_WITHOUT_PROGRESS_SECONDS,
    max_total_wall_seconds: Optional[float] = None,
    max_rss_mib: Optional[float] = DEFAULT_MAX_RSS_MIB,
    heartbeat_interval: float = 5.0,
    heartbeat_path: Optional[Path] = None,
    error_log_root: Optional[Path] = None,
    require_torch: bool = True,
    restrict_role_reads: bool = False,
    extra_env: Optional[Dict[str, str]] = None,
    deadline: Optional[float] = None,
    stop_path: Optional[Path] = None,
    continuous_contract: bool = False,
    core_source: Optional[Path] = None,
    python_info: Optional[Dict[str, Any]] = None,
    remote_compute_budget_seconds: Optional[float] = None,
    execution_backend: Optional[str] = None,
    remote_broker: Any = None,
    remote_agent_id: str = "antigravity",
    clock: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Dict[str, Any]:
    """Execute research via isolated CPU subprocess, or explicitly selected remote CPU backend."""
    inspect_research_source(source)
    backend = execution_backend
    if backend is None:
        backend = os.environ.get("PM_CONTINUOUS_CPU_BACKEND", "local") if continuous_contract else "local"
    backend = backend.strip().lower()
    if backend not in {"local", "kaggle", "remote", "cloudrun"}:
        raise RuntimeError("WAIT_RESOURCE:UNKNOWN_REMOTE_CPU_BACKEND")
    if backend != "local":
        if not continuous_contract:
            raise RuntimeError("WAIT_RESOURCE:REMOTE_LEGACY_CONTRACT_NOT_PORTED")
        if backend == "cloudrun":
            raise RuntimeError("WAIT_RESOURCE:CLOUDRUN_BUDGET_AND_IMAGE_NOT_VERIFIED")
        from .providers.kaggle_adapter import run_kaggle_cpu_source
        budget = remote_compute_budget_seconds if remote_compute_budget_seconds is not None else max_total_wall_seconds
        if budget is None or not 0 < float(budget) <= 60:
            raise RuntimeError("WAIT_RESOURCE:REMOTE_CPU_BUDGET_INVALID")
        try:
            return run_kaggle_cpu_source(
                source=source, input_path=input_path, output_path=output_path,
                work_dir=work_dir, artifacts_dir=artifacts_dir, require_torch=require_torch,
                core_source=core_source, harness_source=RESEARCH_HARNESS_CODE,
                compute_budget_seconds=float(budget), stop_path=stop_path,
                broker=remote_broker, agent_id=remote_agent_id,
            )
        except OSError:
            raise RuntimeError("WAIT_RESOURCE:local remote CPU evidence storage unavailable") from None
    work_dir = Path(work_dir)
    artifacts_dir = Path(artifacts_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    py_info = python_info or resolve_research_python(
        preferred=python_exe,
        adapter=adapter,
        require_torch=require_torch,
        require_threadpoolctl=continuous_contract,
    )
    resolved_py = py_info["python_exe"]

    code_path = work_dir / "experiment_script.py"
    if code_path.exists() and code_path.read_text(encoding="utf-8") != source:
        raise RuntimeError("INTEGRITY_FAILURE:research source conflict")
    if not code_path.exists():
        code_path.write_text(source, encoding="utf-8", newline="\n")

    harness_path = work_dir / "_research_harness.py"
    if not harness_path.exists() or harness_path.read_text(encoding="utf-8") != RESEARCH_HARNESS_CODE:
        harness_path.write_text(RESEARCH_HARNESS_CODE, encoding="utf-8", newline="\n")

    input_sha = sha_file(input_path)
    env = adapter.isolated_subprocess_env(python_exe=resolved_py)
    env["PYTHONPATH"] = os.pathsep.join([str(repo_root.resolve()), str(baseline_root.resolve())])
    env["PM_BASELINE_ROOT"] = str(baseline_root.resolve())
    env["PM_REQUIRE_TORCH"] = "1" if require_torch else "0"
    env["TORCHINDUCTOR_CACHE_DIR"] = str((work_dir / "_torch_cache").resolve())
    env["TORCH_HOME"] = str((work_dir / "_torch_home").resolve())
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    if extra_env:
        env.update({str(k): str(v) for k, v in extra_env.items()})
    if continuous_contract:
        env.update(CPU_THREAD_ENV)
        env["PM_CONTINUOUS_CPU_CONTRACT"] = "1"
        if core_source is not None:
            env["PM_CONTINUOUS_CORE_SOURCE"] = str(core_source.resolve())
        env.pop("PYTHONPATH", None)
        env.pop("PM_BASELINE_ROOT", None)
        restrict_role_reads = True
    if restrict_role_reads:
        source_roots = [] if continuous_contract else [
            path for root in (repo_root, baseline_root)
            for path in (root / "pm_autonomous", *root.glob("track_b_*")) if path.is_dir()
        ]
        interpreter = Path(resolved_py).resolve()
        env["PM_RESEARCH_READ_ROOTS"] = json.dumps([
            str(p.resolve()) for p in (work_dir, artifacts_dir, interpreter.parent, *source_roots)
        ])
        read_files = [input_path]
        if not continuous_contract:
            read_files.append(baseline_root / "evidence/v09/checkpoints/model0.pt")
        env["PM_RESEARCH_READ_FILES"] = json.dumps([str(p.resolve()) for p in read_files])

    effective_unit_timeout = unit_timeout if unit_timeout is not None else timeout

    stdout_log = work_dir / "_stdout.log"
    stderr_log = work_dir / "_stderr.log"
    work_hb = work_dir / "HEARTBEAT.json"

    start_ts = clock()
    if stop_path is not None and stop_path.exists():
        raise RuntimeError("STOPPED:operator request before CPU launch")
    if deadline is not None and start_ts >= deadline:
        raise RuntimeError("TRANSIENT_FAILURE:RESEARCH_TOTAL_WALL_CEILING:combined budget exhausted")
    last_progress_ts = start_ts
    last_cpu_activity_ts = start_ts
    last_hb_ts = start_ts - max(0.2, heartbeat_interval)
    prev_art_sig = _artifacts_progress(artifacts_dir)
    prev_sem_digest, prev_prog_raw, cur_stage = _semantic_progress_state(work_dir)
    prev_out_size = 0
    prev_err_size = 0
    prev_cpu_s: Optional[float] = None
    last_rss_mib: Optional[float] = None
    substantive_progress_count = 0
    heartbeat_only_updates_ignored = 0
    timed_out_reason: Optional[str] = None

    with open(stdout_log, "wb") as out_fh, open(stderr_log, "wb") as err_fh:
        popen_kwargs: Dict[str, Any] = {}
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            [
                resolved_py,
                "-X",
                "utf8",
                str(harness_path),
                str(code_path),
                str(input_path),
                input_sha,
                str(work_dir),
                str(artifacts_dir),
            ],
            cwd=work_dir,
            env=env,
            stdout=out_fh,
            stderr=err_fh,
            **popen_kwargs,
        )

        def _kill_proc() -> None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

        def _emit_hb(status: str, now_mono: float) -> None:
            art_cnt, art_bytes, art_mt = _artifacts_progress(artifacts_dir)
            payload = {
                "schema": "pm_ag_subprocess_heartbeat_v2",
                "updated_at": utc_now_iso(),
                "unix_ts": time.time(),
                "status": status,
                "pid": proc.pid,
                "python_exe": resolved_py,
                "elapsed_seconds": round(now_mono - start_ts, 3),
                "cpu_seconds": prev_cpu_s,
                "rss_mib": last_rss_mib,
                "artifact_count": art_cnt,
                "artifact_bytes": art_bytes,
                "latest_artifact_mtime_ns": art_mt,
                "progress_stage": cur_stage,
                "substantive_progress_count": substantive_progress_count,
                "heartbeat_only_updates_ignored": heartbeat_only_updates_ignored,
                "stdout_bytes": stdout_log.stat().st_size if stdout_log.exists() else 0,
                "stderr_bytes": stderr_log.stat().st_size if stderr_log.exists() else 0,
                "seconds_since_progress": round(now_mono - last_progress_ts, 3),
                "seconds_since_cpu_activity": round(now_mono - last_cpu_activity_ts, 3),
            }
            atomic_write_json(work_hb, payload)
            if heartbeat_path is not None:
                atomic_write_json(heartbeat_path, payload)

        try:
            while True:
                rc = proc.poll()
                now_mono = clock()
                art_sig = _artifacts_progress(artifacts_dir)
                sem_digest, prog_raw, prog_stage = _semantic_progress_state(work_dir)
                out_size = stdout_log.stat().st_size if stdout_log.exists() else 0
                err_size = stderr_log.stat().st_size if stderr_log.exists() else 0

                if (
                    art_sig != prev_art_sig
                    or (sem_digest is not None and sem_digest != prev_sem_digest)
                    or out_size != prev_out_size
                    or err_size != prev_err_size
                ):
                    last_progress_ts = now_mono
                    last_cpu_activity_ts = now_mono
                    substantive_progress_count += 1
                    prev_art_sig = art_sig
                    if sem_digest is not None:
                        prev_sem_digest = sem_digest
                    if prog_raw is not None:
                        prev_prog_raw = prog_raw
                    cur_stage = prog_stage or cur_stage
                    prev_out_size = out_size
                    prev_err_size = err_size
                elif prog_raw is not None and prog_raw != prev_prog_raw:
                    # Timestamp-only touch without semantic progress must NEVER reset progress timers.
                    heartbeat_only_updates_ignored += 1
                    prev_prog_raw = prog_raw

                pm = adapter.observe_process_metrics(proc.pid)
                if pm is not None:
                    if pm.cpu_seconds is not None:
                        if prev_cpu_s is None or pm.cpu_seconds > prev_cpu_s + 1e-6:
                            last_cpu_activity_ts = now_mono
                        prev_cpu_s = pm.cpu_seconds
                    if pm.rss_kib is not None:
                        last_rss_mib = round(pm.rss_kib / 1024.0, 2)

                if now_mono - last_hb_ts >= max(0.2, heartbeat_interval):
                    _emit_hb("RUNNING" if rc is None else "FINISHED", now_mono)
                    last_hb_ts = now_mono

                if rc is not None:
                    break

                if stop_path is not None and stop_path.exists():
                    timed_out_reason = "STOPPED:operator request during CPU execution"
                    _kill_proc()
                    break

                if max_rss_mib is not None and last_rss_mib is not None and last_rss_mib > float(max_rss_mib):
                    timed_out_reason = f"RESEARCH_RESOURCE_LIMIT:rss_{last_rss_mib}MiB_exceeded_{max_rss_mib}MiB"
                    _kill_proc()
                    break

                since_progress = now_mono - last_progress_ts
                since_cpu_or_progress = now_mono - max(last_progress_ts, last_cpu_activity_ts)

                if stall_timeout is not None and since_cpu_or_progress > float(stall_timeout):
                    timed_out_reason = f"RESEARCH_STALLED:no_progress_or_cpu_for_{round(since_cpu_or_progress, 1)}s"
                    _kill_proc()
                    break
                if spin_timeout is not None and since_progress > float(spin_timeout):
                    timed_out_reason = f"RESEARCH_RUNAWAY_LOOP:no_substantive_progress_for_{round(since_progress, 1)}s"
                    _kill_proc()
                    break
                if effective_unit_timeout is not None and (now_mono - start_ts) > float(effective_unit_timeout):
                    timed_out_reason = f"RESEARCH_UNIT_TIMEOUT:exceeded_{effective_unit_timeout}s"
                    _kill_proc()
                    break
                if max_total_wall_seconds is not None and (now_mono - start_ts) > float(max_total_wall_seconds):
                    timed_out_reason = f"RESEARCH_TOTAL_WALL_CEILING:exceeded_{max_total_wall_seconds}s"
                    _kill_proc()
                    break
                if deadline is not None and now_mono >= deadline:
                    timed_out_reason = "RESEARCH_TOTAL_WALL_CEILING:combined budget exhausted"
                    _kill_proc()
                    break
                sleep_fn(min(0.25, max(0.05, heartbeat_interval / 4.0)))
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

    elapsed_total = round(clock() - start_ts, 3)
    if max_total_wall_seconds is not None and timed_out_reason is None and elapsed_total > max_total_wall_seconds:
        timed_out_reason = f"RESEARCH_TOTAL_WALL_CEILING:exceeded_{max_total_wall_seconds}s"
    if deadline is not None and timed_out_reason is None and clock() > deadline:
        timed_out_reason = "RESEARCH_TOTAL_WALL_CEILING:combined budget exhausted"
    stdout_text = stdout_log.read_text(encoding="utf-8", errors="replace") if stdout_log.exists() else ""
    stderr_text = stderr_log.read_text(encoding="utf-8", errors="replace") if stderr_log.exists() else ""
    art_cnt, _, _ = _artifacts_progress(artifacts_dir)
    exec_doc = {
        "returncode": proc.returncode,
        "python_exe": resolved_py,
        "torch_version": py_info.get("torch_version"),
        "numpy_version": py_info.get("numpy_version"),
        "elapsed_seconds": elapsed_total,
        "cpu_seconds": prev_cpu_s,
        "rss_mib": last_rss_mib,
        "artifact_count": art_cnt,
        "progress_stage": cur_stage,
        "substantive_progress_count": substantive_progress_count,
        "heartbeat_only_updates_ignored": heartbeat_only_updates_ignored,
        "unit_timeout_seconds": effective_unit_timeout,
        "stall_timeout_seconds": stall_timeout,
        "spin_timeout_seconds": spin_timeout,
        "max_rss_mib": max_rss_mib,
        "timed_out_reason": timed_out_reason,
        "stdout_tail": stdout_text[-4000:],
        "stdout_sha256": sha_file(stdout_log),
        "stderr_tail": stderr_text[-4000:],
        "source_sha256": sha_file(code_path),
        "input_sha256": input_sha,
        "harness_sha256": sha_file(harness_path),
        "role_reads_restricted": restrict_role_reads,
    }
    if restrict_role_reads and timed_out_reason is None and proc.returncode == 0:
        observation = work_dir / "_input_observation.json"
        exec_doc["input_observation_sha256"] = sha_file(observation) if observation.is_file() else None
        exec_doc["artifact_sha256"] = {
            p.relative_to(artifacts_dir).as_posix(): sha_file(p)
            for p in sorted(artifacts_dir.rglob("*")) if p.is_file()
        }
    atomic_write_json(work_dir / "EXECUTION.json", exec_doc)

    def _log_err(cat: str, msg: str) -> None:
        if error_log_root is not None:
            append_error_log(
                error_log_root,
                stage="EXPERIMENT",
                category=cat,
                error=msg,
                details={
                    "work_dir": str(work_dir),
                    "python_exe": resolved_py,
                    "elapsed_seconds": elapsed_total,
                    "artifact_count": art_cnt,
                },
            )

    if timed_out_reason is not None:
        if timed_out_reason.startswith("STOPPED:"):
            raise RuntimeError(timed_out_reason)
        msg = f"TRANSIENT_FAILURE:{timed_out_reason}:{stderr_text[-800:]}"
        _log_err("TRANSIENT_FAILURE", msg)
        raise RuntimeError(msg)
    if proc.returncode != 0:
        if "RESEARCH_THREAD_LIMIT_UNVERIFIED" in stderr_text:
            raise RuntimeError("ENVIRONMENT_MISMATCH:loaded numerical libraries failed the single-thread check")
        msg = f"TRANSIENT_FAILURE:RESEARCH_CODE:{stderr_text[-1200:]}"
        _log_err("TRANSIENT_FAILURE", msg)
        raise RuntimeError(msg)
    raw_out = stdout_text.strip().splitlines()[-1] if stdout_text.strip() else ""
    try:
        value = json.loads(raw_out)
        if not isinstance(value, dict):
            raise ValueError("JSON object required")
    except ValueError as exc:
        msg = f"TRANSIENT_FAILURE:RESEARCH_INVALID_JSON:{raw_out[:400]}"
        _log_err("TRANSIENT_FAILURE", msg)
        raise RuntimeError(msg) from exc
    if value.get("input_sha256") != input_sha:
        msg = "INTEGRITY_FAILURE:research input sha256 mismatch"
        _log_err("INTEGRITY_FAILURE", msg)
        raise RuntimeError(msg)
    once_write_json(output_path, value)
    return value


def run_sharded_research_units(
    *,
    units: Sequence[Dict[str, Any]],
    source: str,
    input_path: Path,
    work_dir: Path,
    artifacts_dir: Path,
    repo_root: Path,
    baseline_root: Path,
    adapter: PlatformAdapter,
    aggregate_fn: Callable[[List[Dict[str, Any]], Dict[str, Any]], Dict[str, Any]],
    output_path: Optional[Path] = None,
    unit_timeout: Optional[int] = None,
    stall_timeout: Optional[float] = DEFAULT_STALL_TIMEOUT_SECONDS,
    spin_timeout: Optional[float] = DEFAULT_SPIN_WITHOUT_PROGRESS_SECONDS,
    max_rss_mib: Optional[float] = DEFAULT_MAX_RSS_MIB,
    heartbeat_interval: float = 5.0,
    heartbeat_path: Optional[Path] = None,
    error_log_root: Optional[Path] = None,
    require_torch: bool = True,
    clock: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Dict[str, Any]:
    """Execute research units (arm x seed) independently with atomic SHA-256 checkpoint/resume and no 300s global cutoff."""
    inspect_research_source(source)
    work_dir = Path(work_dir)
    artifacts_dir = Path(artifacts_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    base_input_sha = sha_file(input_path)
    source_sha = digest(source)
    store = UnitCheckpointStore(artifacts_dir)

    base_input_obj = load_json(input_path)
    completed_records: List[Dict[str, Any]] = []
    reused_count = 0
    executed_count = 0
    total_elapsed = 0.0

    for idx, unit in enumerate(units):
        arm = str(unit["arm"])
        seed = int(unit["seed"])
        init_sig = str(unit.get("init_signature") or f"seed:{seed}")
        unit_id = arm_seed_unit_id(arm, seed)

        cached = store.load_verified_unit(
            arm=arm,
            seed=seed,
            input_sha256=base_input_sha,
            source_sha256=source_sha,
            init_signature=init_sig,
        )
        if cached is not None:
            completed_records.append(cached)
            reused_count += 1
            continue

        unit_work_dir = work_dir / "units" / unit_id
        unit_work_dir.mkdir(parents=True, exist_ok=True)
        unit_inp_path = unit_work_dir / "UNIT_INPUT.json"
        unit_out_path = unit_work_dir / "UNIT_RESULT.json"
        unit_payload = dict(base_input_obj)
        unit_payload["unit_mode"] = True
        unit_payload["target_arm"] = arm
        unit_payload["target_seed"] = seed
        unit_payload["init_signature"] = init_sig
        unit_payload["parent_input_sha256"] = base_input_sha
        atomic_write_json(unit_inp_path, unit_payload)

        t0 = clock()
        unit_res = run_research_source(
            source=source,
            input_path=unit_inp_path,
            output_path=unit_out_path,
            work_dir=unit_work_dir,
            artifacts_dir=artifacts_dir,
            repo_root=repo_root,
            baseline_root=baseline_root,
            adapter=adapter,
            timeout=unit_timeout,
            unit_timeout=unit_timeout,
            stall_timeout=stall_timeout,
            spin_timeout=spin_timeout,
            max_rss_mib=max_rss_mib,
            heartbeat_interval=heartbeat_interval,
            heartbeat_path=heartbeat_path,
            error_log_root=error_log_root,
            require_torch=require_torch,
            clock=clock,
            sleep_fn=sleep_fn,
        )
        unit_elapsed = max(0.0, clock() - t0)
        total_elapsed += unit_elapsed

        raw_paths = []
        for val in (unit_res.get("raw_artifacts") or {}).values():
            vp = Path(val)
            if not vp.is_absolute():
                vp = artifacts_dir / vp
            if vp.is_file():
                raw_paths.append(vp)

        saved = store.save_completed_unit(
            arm=arm,
            seed=seed,
            input_sha256=base_input_sha,
            source_sha256=source_sha,
            init_signature=init_sig,
            result=unit_res,
            artifact_paths=raw_paths,
            elapsed_seconds=unit_elapsed,
        )
        completed_records.append(saved)
        executed_count += 1

    summary_meta = {
        "schema": "pm_ag_sharded_manifest_v1",
        "total_units": len(units),
        "reused_verified_units": reused_count,
        "executed_units": executed_count,
        "total_executed_wall_seconds": round(total_elapsed, 3),
        "base_input_sha256": base_input_sha,
        "source_sha256": source_sha,
    }
    atomic_write_json(store.checkpoints_dir / "SHARDED_MANIFEST.json", summary_meta)
    aggregated = aggregate_fn(completed_records, summary_meta)
    aggregated["sharded_execution_summary"] = summary_meta
    if output_path is not None:
        atomic_write_json(Path(output_path), aggregated)
    return aggregated


def verify_gradient_ownership_audit(
    contract: Dict[str, Any],
    audit: Any,
    *,
    training: bool,
    new_gradient: bool,
) -> Dict[str, Any]:
    """Empirically verify observed parameter hashes & deltas against preregistered gradient contract."""
    norm_contract = validate_gradient_ownership_contract(
        contract,
        require_trainable_nonempty=bool(training or new_gradient),
    )
    if not isinstance(audit, dict):
        raise RuntimeError("INTEGRITY_FAILURE:gradient_ownership_audit_missing")
    if audit.get("contract_satisfied") is not True:
        raise RuntimeError("INTEGRITY_FAILURE:gradient_ownership_audit_rejected")

    modules = audit.get("modules")
    if not isinstance(modules, dict):
        raise RuntimeError("INTEGRITY_FAILURE:gradient_ownership_modules_missing")

    for mod in norm_contract["frozen_modules"]:
        entry = modules.get(mod)
        if not isinstance(entry, dict):
            raise RuntimeError(f"INTEGRITY_FAILURE:frozen_module_not_audited:{mod}")
        if entry.get("pre_sha256") != entry.get("post_sha256"):
            raise RuntimeError(f"INTEGRITY_FAILURE:frozen_module_mutated:{mod}")
        if float(entry.get("max_abs_delta", 1.0)) != 0.0 or entry.get("updated") is not False:
            raise RuntimeError(f"INTEGRITY_FAILURE:frozen_module_updated:{mod}")

    for mod in norm_contract["forbidden_gradient_paths"]:
        entry = modules.get(mod)
        if isinstance(entry, dict) and entry.get("updated") is True:
            raise RuntimeError(f"FORBIDDEN_OPERATION:forbidden_gradient_path_updated:{mod}")

    for mod in norm_contract["trainable_modules"]:
        entry = modules.get(mod)
        if not isinstance(entry, dict):
            raise RuntimeError(f"INTEGRITY_FAILURE:trainable_module_not_audited:{mod}")

    return {
        "verified": True,
        "trainable_modules": norm_contract["trainable_modules"],
        "frozen_modules": norm_contract["frozen_modules"],
        "update_rule": norm_contract["update_rule"],
        "audited_modules": sorted(modules.keys()),
    }


NON_DETERMINISTIC_TIMING_METRIC_KEYS = frozenset(
    {
        "elapsed_seconds",
        "mean_wall_seconds",
        "wall_seconds",
        "wall_seconds_total",
    }
)


def verify_research_agreement(
    *,
    executor_result: Dict[str, Any],
    reviewer_result: Dict[str, Any],
    contract: Dict[str, Any],
    training: bool,
    new_gradient: bool,
    proposal: Optional[Dict[str, Any]] = None,
    require_p18_audits: bool = False,
) -> Dict[str, Any]:
    """Compare role reports and metrics before the Supervisor verifies raw evidence."""
    from .p18_contract import validate_runtime_p18_audits

    ex_audit = verify_gradient_ownership_audit(
        contract,
        executor_result.get("gradient_ownership_audit"),
        training=training,
        new_gradient=new_gradient,
    )
    rev_audit = verify_gradient_ownership_audit(
        contract,
        reviewer_result.get("gradient_ownership_audit"),
        training=training,
        new_gradient=new_gradient,
    )

    p18_audit: Optional[Dict[str, Any]] = None
    if require_p18_audits or "information_flow_audit" in executor_result or "information_flow_audit" in reviewer_result:
        p18_audit = validate_runtime_p18_audits(
            proposal=proposal or {},
            executor_result=executor_result,
            reviewer_result=reviewer_result,
        )

    ex_metrics = executor_result.get("metrics")
    rev_metrics = reviewer_result.get("metrics")
    if not isinstance(ex_metrics, dict) or not isinstance(rev_metrics, dict):
        raise RuntimeError("INTEGRITY_FAILURE:research_metrics_missing")

    # Compare all overlapping deterministic metric keys with tight tolerance;
    # exclude wall-clock timing telemetry which naturally varies between runs.
    all_shared_keys = sorted(set(ex_metrics.keys()) & set(rev_metrics.keys()))
    timing_excluded = [k for k in all_shared_keys if k in NON_DETERMINISTIC_TIMING_METRIC_KEYS]
    shared_keys = [k for k in all_shared_keys if k not in NON_DETERMINISTIC_TIMING_METRIC_KEYS]
    if not shared_keys:
        raise RuntimeError("INTEGRITY_FAILURE:reviewer_no_shared_verified_metrics")

    mismatches = []
    for k in shared_keys:
        if not equivalent(ex_metrics[k], rev_metrics[k], rel_tol=1e-5, abs_tol=1e-6):
            mismatches.append(k)
    if mismatches:
        raise RuntimeError(f"INTEGRITY_FAILURE:research_metric_mismatch:{mismatches}")

    return {
        "agreed_keys": shared_keys,
        "timing_keys_excluded": timing_excluded,
        "executor_audit": ex_audit,
        "reviewer_audit": rev_audit,
        "p18_audit": p18_audit,
    }
