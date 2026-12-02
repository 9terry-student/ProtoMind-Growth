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
    from mixdog_unified_001.core.gradient_ledger import GradientAuthorityLedger, is_authority_locked
    from mixdog_unified_001.core.neural_jepa import (
        GRADIENT_EXECUTION_LOCK,
        GradientLockedNeuralJEPA,
        get_executed_gradient_steps,
    )
    from mixdog_unified_001.core.neural_opera_g2 import NeuralOperaG2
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

    # Verify G-MIXDOG-02 NeuralOperaG2 and GradientAuthorityLedger are hard-locked (0 steps)
    g2 = NeuralOperaG2(obs_dim=6, action_dim=3, horizon=2, y_dim=1, action_rank=2, passive_rank=2, residual_rank=2, seed=995998)
    opt_g2 = torch.optim.SGD(g2.shared_grounded_parameters(), lr=1e-3)
    g2_lock_raised = False
    try:
        g2.train_step(obs, act, fut, torch.zeros(4, 12), opt_g2, lease=None, loss_key=g2.OWNER_GROUNDED, model_tag="p0")
    except GradientAuthorizationError:
        g2_lock_raised = True

    # Verify G-MIXDOG-02 NeuralOperaG2 and GradientAuthorityLedger using a scratch ledger (NEVER touches real ledger!)
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        reg_path = ROOT / "records" / "GRADIENT_REGISTRATION.json"
        scratch_ledger = GradientAuthorityLedger(Path(td) / "p0_scratch.jsonl", reg_path)
        g01_closed_blocked = False
        try:
            scratch_ledger.reserve_lease("G-MIXDOG-01", reserved_steps=1, reserved_cpu_h=0.001, run_kind="PROBE")
        except GradientAuthorizationError:
            g01_closed_blocked = True

        g02_auth = scratch_ledger.load_path_authorization("G-MIXDOG-02")
        g02_pending_blocked = False
        if g02_auth.approval_state == "PENDING_USER_APPROVAL":
            try:
                scratch_ledger.reserve_lease("G-MIXDOG-02", reserved_steps=1, reserved_cpu_h=0.001, run_kind="PROBE")
            except GradientAuthorizationError:
                g02_pending_blocked = True
        else:
            mock_reg = Path(td) / "mock_pending.json"
            mock_reg.write_text(
                json.dumps({"registered_paths": [{"path_id": "G-MIXDOG-02", "approval_state": "PENDING_USER_APPROVAL", "proposed_total_steps_cap": 100, "proposed_cpu_hours_cap": 0.1}]}),
                encoding="utf-8",
            )
            try:
                GradientAuthorityLedger(Path(td) / "mock.jsonl", mock_reg).reserve_lease("G-MIXDOG-02", 1, 0.001, "PROBE")
            except GradientAuthorizationError:
                g02_pending_blocked = True

    steps = get_executed_gradient_steps()
    ok = bool(
        GRADIENT_EXECUTION_LOCK
        and is_authority_locked()
        and lock_raised
        and g2_lock_raised
        and g01_closed_blocked
        and g02_pending_blocked
        and steps == 0
        and g2.model_gradient_steps == 0
        and plan.ok
        and plan.gradient_buffers_ok
        and plan.no_grad_executed
        and len(plan.unowned_parameters) == 0
        and len(plan.multiply_owned_parameters) == 0
    )
    return ok, {
        "lock_flag": GRADIENT_EXECUTION_LOCK,
        "authority_locked": is_authority_locked(),
        "lock_raised_error": lock_raised,
        "g2_lock_raised_error": g2_lock_raised,
        "g01_closed_blocked": g01_closed_blocked,
        "g02_pending_blocked": g02_pending_blocked,
        "measured_gradient_steps": steps,
        "g2_measured_gradient_steps": int(g2.model_gradient_steps),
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
    for sec_key in (
        "mixdog_unified_001_gradient_approved_dev",
        "mixdog_unified_001_gradient_closed_g01",
        "mixdog_unified_001_gradient_proposed_g02",
    ):
        sec = reg.get(sec_key, {})
        for k, v in sec.items():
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
            if name.startswith("study_g_mixdog_01_") and other_name.startswith("study_g_mixdog_01_"):
                continue
            if not (hi < olo or lo > ohi):
                collisions.append(f"{name} ({lo}-{hi}) overlaps {other_name} ({olo}-{ohi})")
        dev_ranges.append((name, lo, hi))

    # Also scan AST integer literals in core/, eval/, experiments/, and tests/ for protected seed usage
    code_files_scanned = 0
    for folder in (ROOT / "core", ROOT / "eval", ROOT / "experiments", ROOT / "tests"):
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
