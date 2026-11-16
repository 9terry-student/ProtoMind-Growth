"""Sandboxed research experiment execution, checkpoint manifest verification, and gradient-ownership auditor."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, Iterable, Optional

from .adapters.base import PlatformAdapter
from .core import atomic_write_json, load_json, once_write_json, sha_file, validate_gradient_ownership_contract
from .isolation import equivalent

ALLOWED_RESEARCH_IMPORT_ROOTS: frozenset[str] = frozenset(
    {
        "collections",
        "copy",
        "dataclasses",
        "decimal",
        "functools",
        "hashlib",
        "itertools",
        "json",
        "math",
        "numpy",
        "pathlib",
        "pm_autonomous",
        "random",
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


def inspect_research_source(source: str) -> bool:
    """AST static check for authorized research scripts (NumPy/Torch allowed, system escapes denied)."""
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
    return True


RESEARCH_HARNESS_CODE = r"""
import json, os, pathlib, sys

code_path = pathlib.Path(sys.argv[1]).resolve()
input_path = pathlib.Path(sys.argv[2]).resolve()
expected = sys.argv[3]
work_dir = pathlib.Path(sys.argv[4]).resolve()
artifacts_dir = pathlib.Path(sys.argv[5]).resolve()
artifacts_dir.mkdir(parents=True, exist_ok=True)

try:
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
except Exception:
    pass

def audit(event, args):
    if event == "open":
        path, mode, flags = args
        if not isinstance(mode, str):
            return
        is_write = any(c in mode for c in "wax+") or (
            isinstance(flags, int) and bool(flags & (1 | 2 | 64 | 512 | 1024))
        )
        if is_write:
            if not isinstance(path, (str, bytes, os.PathLike)):
                raise PermissionError("RESEARCH_WRITE_PATH_DENIED")
            resolved = pathlib.Path(os.fsdecode(path)).resolve()
            allowed = (
                resolved == work_dir
                or work_dir in resolved.parents
                or resolved == artifacts_dir
                or artifacts_dir in resolved.parents
            )
            if not allowed:
                raise PermissionError(f"RESEARCH_WRITE_OUTSIDE_SANDBOX:{resolved}")
    if event.startswith(("socket.", "subprocess.", "ctypes.", "winreg.")) or event in {
        "os.system", "os.spawn", "os.posix_spawn", "os.exec", "os.startfile",
        "os.fork", "os.chdir",
    }:
        raise PermissionError("RESEARCH_SIDE_EFFECT_DENIED:" + event)

sys.addaudithook(audit)
sys.argv = [str(code_path), str(input_path), expected, str(artifacts_dir)]
code = compile(code_path.read_bytes(), str(code_path), "exec")
exec(code, {"__name__": "__main__", "__file__": str(code_path)})
"""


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
    python_exe: str = sys.executable,
    timeout: int = 240,
) -> Dict[str, Any]:
    """Execute authorized NumPy/PyTorch research code inside write-fenced CPU subprocess."""
    inspect_research_source(source)
    work_dir = Path(work_dir)
    artifacts_dir = Path(artifacts_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    code_path = work_dir / "experiment_script.py"
    if code_path.exists() and code_path.read_text(encoding="utf-8") != source:
        raise RuntimeError("INTEGRITY_FAILURE:research source conflict")
    if not code_path.exists():
        code_path.write_text(source, encoding="utf-8", newline="\n")

    harness_path = work_dir / "_research_harness.py"
    if not harness_path.exists() or harness_path.read_text(encoding="utf-8") != RESEARCH_HARNESS_CODE:
        harness_path.write_text(RESEARCH_HARNESS_CODE, encoding="utf-8", newline="\n")

    input_sha = sha_file(input_path)
    env = adapter.isolated_subprocess_env()
    env["PYTHONPATH"] = os.pathsep.join([str(repo_root.resolve()), str(baseline_root.resolve())])
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    proc = subprocess.run(
        [
            python_exe,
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
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
    )
    atomic_write_json(
        work_dir / "EXECUTION.json",
        {
            "returncode": proc.returncode,
            "stdout_tail": proc.stdout[-4000:],
            "stderr_tail": proc.stderr[-4000:],
            "source_sha256": sha_file(code_path),
            "input_sha256": input_sha,
        },
    )
    if proc.returncode != 0:
        raise RuntimeError(f"TRANSIENT_FAILURE:RESEARCH_CODE:{proc.stderr[-1200:]}")
    raw_out = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    try:
        value = json.loads(raw_out)
    except ValueError as exc:
        raise RuntimeError(f"TRANSIENT_FAILURE:RESEARCH_INVALID_JSON:{raw_out[:400]}") from exc
    if value.get("input_sha256") != input_sha:
        raise RuntimeError("INTEGRITY_FAILURE:research input sha256 mismatch")
    once_write_json(output_path, value)
    return value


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


def verify_research_agreement(
    *,
    executor_result: Dict[str, Any],
    reviewer_result: Dict[str, Any],
    contract: Dict[str, Any],
    training: bool,
    new_gradient: bool,
) -> Dict[str, Any]:
    """Verify both Executor & Independent Reviewer pass gradient-ownership and numeric equivalence."""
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

    ex_metrics = executor_result.get("metrics")
    rev_metrics = reviewer_result.get("metrics")
    if not isinstance(ex_metrics, dict) or not isinstance(rev_metrics, dict):
        raise RuntimeError("INTEGRITY_FAILURE:research_metrics_missing")

    # Compare all overlapping metric keys (or full dict if schema matches) with tight tolerance.
    shared_keys = sorted(set(ex_metrics.keys()) & set(rev_metrics.keys()))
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
        "executor_audit": ex_audit,
        "reviewer_audit": rev_audit,
    }
