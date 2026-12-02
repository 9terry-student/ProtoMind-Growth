from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from mixdog_unified_003.core.bayesian_inquiry_dag import ClosedLoopBayesianInquirer
from mixdog_unified_003.core.gradient_ledger_v3 import (
    GradientAuthorityLedgerV3,
    GradientAuthorizationError,
    atomic_write_lf_json,
)

PKG = Path(__file__).resolve().parents[1]
TEST_PATH = "TEST-PATH-NOT-A-REGISTERED-GRADIENT-PATH"


def _write_registration(path: Path, state: str) -> None:
    entry = {
        "path_id": TEST_PATH,
        "approval_state": state,
        "proposed_total_steps_cap": 10,
        "proposed_cpu_hours_cap": 1.0,
        "proposed_step_cap_per_model": 5,
        "proposed_dev_seeds": "1-5",
        "proposed_smoke_seed_non_reporting": 9,
    }
    if state == "APPROVED":
        entry.update(
            approved_total_steps_cap=10,
            approved_cpu_hours_cap=1.0,
            approved_step_cap_per_model=5,
            approved_dev_seeds="1-5",
            approved_smoke_seed_non_reporting=9,
        )
    path.write_text(json.dumps({"registered_paths": [entry]}), encoding="utf-8")


def test_core_never_imports_evaluator_modules():
    offenders = []
    for py in sorted((PKG / "core").glob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if "eval" in mod.split("."):
                    offenders.append((py.name, mod, node.level))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if "eval" in alias.name.split("."):
                        offenders.append((py.name, alias.name, 0))
    assert offenders == []


def test_unapproved_path_cannot_reserve_and_writes_no_ledger(tmp_path):
    reg = tmp_path / "reg.json"
    _write_registration(reg, "PENDING_USER_APPROVAL")
    ledger = GradientAuthorityLedgerV3(tmp_path / "ledger.jsonl", reg)
    with pytest.raises(GradientAuthorizationError):
        ledger.reserve_lease(TEST_PATH, 1, 0.01, run_kind="ROOT", root_seed=1)
    assert not (tmp_path / "ledger.jsonl").exists()


def test_commit_anchors_artifact_hashes_and_detects_tamper_and_truncation(tmp_path):
    reg = tmp_path / "reg.json"
    _write_registration(reg, "APPROVED")
    lp = tmp_path / "ledger.jsonl"
    ledger = GradientAuthorityLedgerV3(lp, reg)
    digest = hashlib.sha256(b"root-artifact").hexdigest()
    with ledger.execution_lease(TEST_PATH, 3, 0.5, run_kind="ROOT", root_seed=2) as lease:
        lease.consume_step("m")
        lease.attach_artifact_hashes({"root_json_sha256": digest})
    with pytest.raises(GradientAuthorizationError):
        lease.consume_step("m")
    roots = ledger.committed_roots(TEST_PATH)
    assert roots[2]["actual_steps"] == 1
    assert roots[2]["artifact_hashes"] == {"root_json_sha256": digest}

    original = lp.read_bytes()
    lp.write_bytes(original.replace(b'"actual_steps":1', b'"actual_steps":0'))
    with pytest.raises(GradientAuthorizationError):
        ledger.inspect_summary(TEST_PATH)

    lines = original.splitlines(keepends=True)
    lp.write_bytes(b"".join(lines[:-1]))
    with pytest.raises(GradientAuthorizationError):
        ledger.inspect_summary(TEST_PATH)


def test_protected_and_unregistered_root_seeds_rejected(tmp_path):
    reg = tmp_path / "reg.json"
    _write_registration(reg, "APPROVED")
    ledger = GradientAuthorityLedgerV3(tmp_path / "ledger.jsonl", reg)
    for seed in (63083277394004022, 77):
        with pytest.raises(GradientAuthorizationError):
            ledger.reserve_lease(TEST_PATH, 1, 0.01, run_kind="ROOT", root_seed=seed)


def test_lf_json_writer_hash_matches_file_bytes(tmp_path):
    out = tmp_path / "x.json"
    sha = atomic_write_lf_json(out, {"b": [1, 2], "a": "z"})
    data = out.read_bytes()
    assert b"\r" not in data
    assert sha == hashlib.sha256(data).hexdigest()


def test_shannon_eig_equals_half_posterior_logdet_reduction():
    rng = np.random.default_rng(999801)
    inq = ClosedLoopBayesianInquirer(feature_dim=5, prior_var=1.7, noise_var=0.3)
    for _ in range(6):
        phi = rng.normal(size=5)
        eig = float(inq.shannon_eig(phi[None, :])[0])
        ld0 = np.linalg.slogdet(inq.Sigma)[1]
        inq.update(phi, float(rng.normal()))
        ld1 = np.linalg.slogdet(inq.Sigma)[1]
        assert eig == pytest.approx(0.5 * (ld0 - ld1), rel=1e-9, abs=1e-12)


def test_cooperation_study_executes_end_to_end():
    from mixdog_unified_003.experiments.run_ufr003_nongrad_suite import run_study_2

    s2 = run_study_2(n_roots=1, seed_base=999861)
    for k in ("complementary_regime_accuracy", "poison_quarantine_rate", "valid_sublearner_false_quarantine_rate"):
        assert 0.0 <= s2[k] <= 1.0
