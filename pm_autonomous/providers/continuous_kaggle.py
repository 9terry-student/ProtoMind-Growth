"""ContraMamba-equivalent Kaggle / GPU recovery & runtime overlay controller for ProtoMind.

Replaces ContraMamba's ``continuous_kaggle.py`` + ``continuous_runtime.py`` patterns as
an independent ProtoMind copy using strictly the ``pm-ag-`` namespace, zero dependency
on ``C:\\cm-b1-isolated``, bounded read retries with exponential backoff, non-resubmit
on UNKNOWN_OUTCOME, and automatic fallback (``park_gpu``) to CPU research cycles.
"""

from __future__ import annotations

import ast
from email.utils import parsedate_to_datetime
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Callable, Dict, Iterable, List, Optional
import uuid

from ..core import AuthorityGate, RuntimePaths, atomic_write_json, digest, load_json, once_write_json, sha_file, utc_now_iso
from .kaggle_adapter import KaggleTransport, UnavailableKaggleTransport


class GPUFailure(RuntimeError):
    def __init__(self, category: str, evidence: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(category)
        self.category = category
        self.evidence = evidence or {}


def gpu_code_check(text: str) -> ast.AST:
    """AST safety & signature check adapted from ContraMamba ``code_check()``."""
    if not isinstance(text, str) or not (0 < len(text.encode("utf-8")) <= 50000):
        raise GPUFailure("GPU_CODE_SIZE")
    tree = ast.parse(text)
    if not any(
        isinstance(n, ast.FunctionDef) and n.name == "run" and len(n.args.args) == 3
        for n in tree.body
    ):
        raise GPUFailure("GPU_RUN_SIGNATURE")
    forbidden = {"os", "sys", "subprocess", "socket", "requests", "urllib", "shutil", "importlib", "ctypes", "pickle"}
    denied_attrs = {"backward", "train", "load", "save", "from_pretrained"}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for alias in n.names:
                if alias.name.split(".")[0] in forbidden:
                    raise GPUFailure("GPU_IMPORT_DENIED", {"module": alias.name})
        elif isinstance(n, ast.ImportFrom):
            mod = (n.module or "").split(".")[0]
            if mod in forbidden:
                raise GPUFailure("GPU_IMPORT_DENIED", {"module": n.module})
        elif isinstance(n, ast.Name):
            if n.id in {"eval", "exec", "compile", "open", "__import__", "breakpoint"}:
                raise GPUFailure("GPU_DYNAMIC_CODE_DENIED", {"name": n.id})
        elif isinstance(n, ast.Attribute):
            if (n.attr.startswith("__") and n.attr != "__version__") or n.attr in denied_attrs:
                raise GPUFailure("GPU_ATTRIBUTE_DENIED", {"attr": n.attr, "line": getattr(n, "lineno", None)})
    return tree


def park_gpu(state: Dict[str, Any], cycle_dir: Path, evidence: Dict[str, Any], now: Optional[float] = None) -> None:
    """Park a pending/rate-limited GPU cycle so CPU cycles continue cleanly."""
    if not (cycle_dir / "GPU_SUBMIT_INTENT.json").exists():
        raise RuntimeError("PENDING_GPU_REQUIRES_EXISTING_INTENT")
    ts = time.time() if now is None else float(now)
    pending: List[Dict[str, Any]] = state.setdefault("pending_gpu", [])
    current = next((p for p in pending if p.get("directory") == str(cycle_dir)), None)
    if current is None:
        current = {"directory": str(cycle_dir), "cycle_id": cycle_dir.name, "parked_at": ts}
        pending.append(current)
    blocked = evidence.get("category") in (
        "GPU_READ_RETRY_EXHAUSTED",
        "GPU_AUTH_REQUIRED",
        "GPU_PERMISSION_REQUIRED",
        "GPU_REMOTE_TERMINATION_UNKNOWN",
    )
    details = evidence.get("details", {})
    current.update(
        last_error=evidence,
        next_retry_at=details.get("next_retry_at", ts + 60),
        manual_reconcile_required=blocked,
        no_resubmit=True,
        parked_memory_seq=state.get("memory", {}).get("seq", 0),
    )
    state.update(current_cycle=None, gpu_disabled="PENDING_GPU", remote_pending=evidence)
    state.setdefault("resource_feedback", {})["kaggle"] = {
        "status": "PENDING_EXISTING_JOB_CPU_ONLY",
        "pending_cycles": [p["cycle_id"] for p in pending],
        "no_new_gpu_submissions": True,
    }


def pending_gpu_due(state: Dict[str, Any], now: Optional[float] = None) -> Optional[Dict[str, Any]]:
    now_ts = time.time() if now is None else float(now)
    mem_seq = state.get("memory", {}).get("seq", 0)
    return next(
        (
            p
            for p in state.get("pending_gpu", [])
            if not p.get("manual_reconcile_required")
            and float(p.get("next_retry_at", 0)) <= now_ts
            and mem_seq > int(p.get("parked_memory_seq", -1))
        ),
        None,
    )


class ContinuousKaggleController:
    """ProtoMind Kaggle lifecycle state machine matching ContraMamba guarantees."""

    def __init__(
        self,
        paths: RuntimePaths,
        *,
        transport: Optional[KaggleTransport] = None,
        owner: str = "pm-antigravity",
        approved_gpu_operations: frozenset[str] = frozenset(),
    ) -> None:
        self.paths = paths
        self.transport = transport or UnavailableKaggleTransport()
        self.owner = owner
        self.approved_gpu_operations = approved_gpu_operations
        self.authority_gate = AuthorityGate(paths)
        self.read_session = uuid.uuid4().hex

    def manifest(self, cycle_id: str, datasets: Optional[List[str]] = None) -> Dict[str, Any]:
        slug = f"{self.paths.kaggle_prefix}{cycle_id[-32:]}"
        return {
            "owner": self.owner,
            "run_name": slug,
            "kernel_ref": f"{self.owner}/{slug}",
            "datasets": sorted(datasets or []),
            "gpu": {
                "machine_shape": "NvidiaTeslaT4",
                "device_count": 2,
                "wall_seconds": 600,
                "gpu_seconds": 1200,
            },
        }

    def preflight_quota(self, raw_quota: Any) -> Dict[str, Any]:
        """Exact ContraMamba quota preflight classification (never enables paid fallback)."""
        if raw_quota is None or getattr(raw_quota, "is_pay_to_scale_enabled", None) is not False:
            raise GPUFailure("PAID_EXPANSION_OR_QUOTA_UNKNOWN")
        fields = ("total_time_allowed", "minimum_time_allowed", "time_used", "time_reserved")
        values: Dict[str, float] = {}
        for f in fields:
            v = getattr(raw_quota, f, None)
            if v is None:
                raise GPUFailure("QUOTA_UNKNOWN")
            secs = float(v.total_seconds() if hasattr(v, "total_seconds") else v)
            if not math.isfinite(secs) or secs < 0:
                raise GPUFailure("QUOTA_UNKNOWN")
            values[f] = secs
        free = min(values["total_time_allowed"], values["minimum_time_allowed"]) - values["time_used"] - values["time_reserved"]
        q = {
            "available_free_seconds": free,
            "paid_expansion": False,
            "reserved_seconds": values["time_reserved"],
            "provider_values": values,
        }
        if values["time_reserved"] > 0:
            raise GPUFailure("RESOURCE_BUSY", q)
        if free < 1200:
            raise GPUFailure("QUOTA", q)
        return q

    def read_operation(self, directory: Path, operation: str, call: Callable[[], Any], now: Optional[float] = None) -> Any:
        return self.read_provider(directory, operation, call, now=now, read_session=self.read_session)

    @staticmethod
    def read_provider(
        directory: Path, operation: str, call: Callable[[], Any], *, now: Optional[float] = None,
        read_session: str = "cpu", namespace: str = "GPU", redact: bool = False,
    ) -> Any:
        """Bounded exponential backoff on reads only. Never retries submission."""
        path = directory / f"{namespace}_{operation.upper()}_RETRY.json"
        retry = load_json(path) if path.exists() else {}
        now_ts = time.time() if now is None else float(now)
        if retry.get("exhausted") and namespace == "GPU":
            raise GPUFailure("GPU_READ_RETRY_EXHAUSTED", retry)
        if now_ts < float(retry.get("next_retry_at", 0)):
            raise GPUFailure("GPU_READ_BACKOFF", retry)
        try:
            result = call()
        except GPUFailure:
            raise
        except Exception as exc:
            if namespace == "CPU" and str(exc).startswith("WAIT_CREDENTIALS:"):
                raise
            resp = getattr(exc, "response", None)
            code = getattr(resp, "status_code", None)
            body = getattr(resp, "content", b"") or b""
            text = body.decode("utf-8", errors="replace").lower() if isinstance(body, bytes) else str(exc).lower()
            info: Dict[str, Any] = {
                "error_type": type(exc).__name__,
                "message": None if redact else str(exc)[:500],
                "http_status": code,
                "response_sha256": hashlib.sha256(body).hexdigest() if isinstance(body, bytes) else None,
            }
            if str(exc) in ("GPU_REMOTE_BINDING", "GPU_REMOTE_IDENTITY_CHANGED", "GPU_TERMINAL_STATUS_CHANGED"):
                raise GPUFailure(str(exc), info) from exc
            if code == 401 or (
                code == 403 and any(x in text for x in ("invalid api key", "invalid authentication", "unauthenticated"))
            ):
                raise GPUFailure("GPU_AUTH_REQUIRED", info) from exc
            if code == 403 and any(x in text for x in ("permission denied", "not authorized to access", "revoked")):
                raise GPUFailure("GPU_PERMISSION_REQUIRED", info) from exc

            cause = "READ_UNCONFIRMED"
            if namespace == "CPU" and str(exc) == "WAIT_RESOURCE:Kaggle CPU request limited":
                cause = "RATE_LIMIT"
            elif code == 403:
                if any(x in text for x in ("cloudflare", "captcha", "challenge")):
                    cause = "SERVICE_CHALLENGE"
                elif "quota" in text:
                    cause = "PROVIDER_QUOTA_RESPONSE"
                elif any(x in text for x in ("concurrent session", "session limit")):
                    cause = "PROVIDER_SESSION_LIMIT"
                else:
                    cause = "FORBIDDEN_UNCLASSIFIED"
            elif code == 429:
                cause = "RATE_LIMIT"
            elif code and code >= 500:
                cause = "SERVICE_TEMPORARY"

            count = min(8, int(retry.get("failures", 0)) + 1)
            delay = float(min(300, 10 * 2 ** min(count - 1, 5)))
            if namespace == "CPU" and cause == "RATE_LIMIT":
                delay = max(60.0, delay)
            header = (getattr(resp, "headers", {}) or {}).get("Retry-After")
            if header:
                try:
                    delay = max(delay, float(header))
                except (TypeError, ValueError):
                    try:
                        delay = max(delay, parsedate_to_datetime(str(header)).timestamp() - now_ts)
                    except (TypeError, ValueError, OverflowError):
                        pass
            next_state = {
                "session": read_session,
                "operation": operation,
                "failures": count,
                "cause": cause,
                "last_error": info,
                "next_retry_at": now_ts + delay,
                "exhausted": count >= 8,
                "no_resubmit": True,
            }
            atomic_write_json(path, next_state)
            with (path.parent / f"{namespace}_READ_HISTORY.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"observed_at": now_ts, **next_state}, sort_keys=True) + "\n")
            raise GPUFailure(
                "GPU_READ_RETRY_EXHAUSTED" if next_state["exhausted"] else "GPU_READ_BACKOFF",
                next_state,
            ) from exc

        if retry:
            atomic_write_json(
                path,
                {
                    "session": read_session,
                    "operation": operation,
                    "failures": 0,
                    "next_retry_at": 0,
                    "exhausted": False,
                    "last_success_at": now_ts,
                },
            )
        return result

    def step(
        self,
        *,
        cycle_dir: Path,
        proposal: Dict[str, Any],
        executor_source: str,
        reviewer_source: str,
    ) -> Dict[str, Any]:
        """Single idempotent Kaggle GPU step enforcing authority, non-resubmit, and read backoff."""
        self.authority_gate.validate_proposal(proposal)
        op = proposal.get("operation")
        is_autonomous_gpu = (
            proposal.get("authority_id") == "PM-USER-20261116-CONTINUOUS-AUTONOMOUS"
            and proposal.get("gpu") is True
        )
        if not is_autonomous_gpu and op not in self.approved_gpu_operations:
            raise RuntimeError("WAIT_AUTHORITY:gpu_operation_not_authorized")

        gpu_code_check(executor_source)
        gpu_code_check(reviewer_source)

        m = self.manifest(cycle_dir.name)
        pkg_path = cycle_dir / "GPU_PACKAGE.json"
        script = f"# ProtoMind Kaggle Execution Wrapper\nEXECUTOR_SOURCE = {executor_source!r}\nREVIEWER_SOURCE = {reviewer_source!r}\n"
        if pkg_path.exists():
            pkg = load_json(pkg_path)
            if pkg["manifest"]["kernel_ref"] != m["kernel_ref"]:
                raise GPUFailure("GPU_KERNEL_IDENTITY_DRIFT")
            m = pkg["manifest"]
            if (
                pkg.get("executor_sha256") != digest(executor_source)
                or pkg.get("reviewer_sha256") != digest(reviewer_source)
            ):
                raise GPUFailure("GPU_PACKAGE_DRIFT")
        else:
            once_write_json(
                pkg_path,
                {
                    "manifest": m,
                    "script_sha256": digest(script),
                    "executor_sha256": digest(executor_source),
                    "reviewer_sha256": digest(reviewer_source),
                    "created_at": utc_now_iso(),
                },
            )
        script_path = cycle_dir / "kernel.py"
        if not script_path.exists():
            script_path.write_text(script, encoding="utf-8", newline="\n")

        intent_path = cycle_dir / "GPU_SUBMIT_INTENT.json"
        if not intent_path.exists():
            once_write_json(
                intent_path,
                {
                    "kernel_ref": m["kernel_ref"],
                    "package_sha256": sha_file(pkg_path),
                    "created_at": time.time(),
                    "no_resubmit": True,
                },
            )
            try:
                res = self.transport.push(m, script_path)
                once_write_json(cycle_dir / "GPU_SUBMIT_RESULT.json", res)
            except Exception as exc:
                once_write_json(
                    cycle_dir / "GPU_SUBMISSION_UNKNOWN.json",
                    {"error_type": type(exc).__name__, "message": None if redact else str(exc)[:500], "no_resubmit": True},
                )

        remote = self.read_operation(cycle_dir, "remote", lambda: self.transport.status(m))
        status = str(remote.get("state", "UNKNOWN"))
        if status not in ("COMPLETE", "ERROR", "CANCELED"):
            intent_doc = load_json(intent_path)
            if time.time() - float(intent_doc.get("created_at", time.time())) > 7200:
                raise GPUFailure("GPU_REMOTE_TERMINATION_UNKNOWN", {"status": status})
            return {"status": status, "identity": m["kernel_ref"]}

        receipt_path = cycle_dir / "GPU_COLLECTED.json"
        if not receipt_path.exists():
            dl_dir = cycle_dir / f"download-{uuid.uuid4().hex}"
            dl_dir.mkdir(parents=True, exist_ok=True)
            files = self.read_operation(
                cycle_dir,
                "download",
                lambda: self.transport.download(m, dl_dir, ["continuous_result.json"]),
            )
            once_write_json(
                receipt_path,
                {"directory": str(dl_dir), "files": files, "status": status, "kernel_ref": m["kernel_ref"]},
            )
        collected = load_json(receipt_path)
        if status != "COMPLETE":
            raise GPUFailure("GPU_EXPERIMENT_FAILED", {"status": status})
        return {"status": "COMPLETE", "collected": collected}
