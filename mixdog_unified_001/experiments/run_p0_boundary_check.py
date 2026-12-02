"""Automated P0 Boundary, Gradient-Lock, and Seed-Collision Checker for NOUS-OPERA.

Verifies:
1. ZERO imports of eval/, scripts_*, or worlds* anywhere inside mixdog_unified_001/core/.
2. ZERO .backward() / optimizer.step() execution in non-gradient mode; GradientLockedNeuralJEPA
   enforces GRADIENT_EXECUTION_LOCK = True and raises GradientAuthorizationError on unlock attempt.
3. ZERO seed collision between mixdog_unified_001/records/SEED_REGISTRY.json DEV ranges
   and protected confirmation seeds or prior F015-O reserved ranges.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

FORBIDDEN_IMPORT_FRAGMENTS = ("eval", "worlds", "scripts_f015o", "scripts_r012", "baselines")


def check_ast_import_boundary() -> tuple[bool, list[str]]:
    core_dir = ROOT / "core"
    violations: list[str] = []
    for py_file in sorted(core_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for frag in FORBIDDEN_IMPORT_FRAGMENTS:
                        if frag in alias.name.split("."):
                            violations.append(f"{py_file.name}:{node.lineno} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for frag in FORBIDDEN_IMPORT_FRAGMENTS:
                    if frag in mod.split("."):
                        violations.append(f"{py_file.name}:{node.lineno} imports from {mod}")
    return len(violations) == 0, violations


def check_gradient_lock() -> tuple[bool, dict]:
    import torch
    from mixdog_unified_001.core.neural_jepa import (
        GRADIENT_EXECUTION_LOCK,
        GradientLockedNeuralJEPA,
        get_executed_gradient_steps,
    )
    from mixdog_unified_001.core.types import GradientAuthorizationError

    model = GradientLockedNeuralJEPA(
        obs_dim=6, action_dim=3, horizon=2, y_dim=1, action_rank=2, passive_rank=2, seed=995999
    )
    plan = model.inspect_plan_no_grad(batch_size=8)

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    obs = torch.zeros(4, 6)
    act = torch.zeros(4, 3)
    fut = torch.zeros(4, 2, 6)
    y = torch.zeros(4, 1)
    lock_raised = False
    try:
        model.train_step(obs, act, fut, y, opt, authorization_token=None)
    except GradientAuthorizationError:
        lock_raised = True

    steps = get_executed_gradient_steps()
    ok = bool(
        GRADIENT_EXECUTION_LOCK
        and lock_raised
        and steps == 0
        and plan.ok
        and plan.gradient_buffers_ok
        and plan.no_grad_executed
        and len(plan.unowned_parameters) == 0
        and len(plan.multiply_owned_parameters) == 0
    )
    return ok, {
        "lock_flag": GRADIENT_EXECUTION_LOCK,
        "lock_raised_error": lock_raised,
        "measured_gradient_steps": steps,
        "plan_ok": plan.ok,
        "gradient_buffers_ok": plan.gradient_buffers_ok,
        "no_grad_executed": plan.no_grad_executed,
        "unowned_parameters": len(plan.unowned_parameters),
        "multiply_owned_parameters": len(plan.multiply_owned_parameters),
        "total_params": plan.total_parameters,
        "issues": list(plan.issues),
    }


def check_seed_collisions() -> tuple[bool, dict]:
    reg = json.loads((ROOT / "records" / "SEED_REGISTRY.json").read_text(encoding="utf-8"))
    protected = set(reg["protected_confirmation_seeds_DO_NOT_USE"])
    prior_ranges = []
    for rng_str in reg["prior_f015o_reserved_ranges_DO_NOT_REUSE"]:
        lo, hi = map(int, rng_str.split("-"))
        prior_ranges.append((lo, hi))

    collisions: list[str] = []
    dev_ranges = []
    range_items = list(reg["mixdog_unified_001_dev_nongrad_ranges"].items())
    grad_sec = reg.get("mixdog_unified_001_gradient_approved_dev", {})
    for k, v in grad_sec.items():
        if isinstance(v, str) and "-" in v and v.replace("-", "").isdigit():
            range_items.append((k, v))
    for name, rng_str in range_items:
        lo, hi = map(int, rng_str.split("-"))
        for s in protected:
            if lo <= s <= hi:
                collisions.append(f"{name} hits protected seed {s}")
        for plo, phi in prior_ranges:
            if not (hi < plo or lo > phi):
                collisions.append(f"{name} ({lo}-{hi}) overlaps prior range ({plo}-{phi})")
        for other_name, olo, ohi in dev_ranges:
            # Allow active subset range inside its own reserved range
            if name.startswith("study_g_mixdog_01_") and other_name.startswith("study_g_mixdog_01_"):
                continue
            if not (hi < olo or lo > ohi):
                collisions.append(f"{name} ({lo}-{hi}) overlaps {other_name} ({olo}-{ohi})")
        dev_ranges.append((name, lo, hi))

    # Also scan AST integer literals in core/, experiments/, and tests/ for protected seed usage
    code_files_scanned = 0
    for folder in (ROOT / "core", ROOT / "experiments", ROOT / "tests"):
        for py_file in sorted(folder.glob("*.py")):
            code_files_scanned += 1
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, int) and node.value in protected:
                    collisions.append(f"{py_file.name}:{node.lineno} references protected seed {node.value}")
    return len(collisions) == 0, {
        "collisions": collisions,
        "checked_dev_ranges": len(dev_ranges),
        "code_files_scanned": code_files_scanned,
    }


def main() -> int:
    ok_ast, viol = check_ast_import_boundary()
    ok_grad, grad_info = check_gradient_lock()
    ok_seed, seed_info = check_seed_collisions()
    report = {
        "p0_overall": "PASS" if (ok_ast and ok_grad and ok_seed) else "FAIL",
        "ast_boundary": {"pass": ok_ast, "violations": viol},
        "gradient_lock": {"pass": ok_grad, **grad_info},
        "seed_collision": {"pass": ok_seed, **seed_info},
    }
    print(json.dumps(report, indent=2))
    return 0 if report["p0_overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
