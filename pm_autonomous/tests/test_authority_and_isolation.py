"""Tests for Scientific Authority Gate, AST isolation, and Ledger tamper detection."""

from __future__ import annotations

from pathlib import Path
import sqlite3

import pytest

from pm_autonomous.adapters import get_platform_adapter
from pm_autonomous.core import AuthorityGate, Ledger, RuntimePaths
from pm_autonomous.engine import bootstrap_workspace
from pm_autonomous.isolation import inspect_source, run_isolated_source
from pm_autonomous.supervisor import default_runtime_paths


def _paths(tmp_path: Path) -> RuntimePaths:
    d = default_runtime_paths()
    return RuntimePaths(
        research_root=tmp_path / "research",
        broker_root=tmp_path / "broker",
        workspaces_root=tmp_path / "workspaces",
        baseline_root=d.baseline_root,
        repo_root=Path(__file__).resolve().parents[2],
    )


def _valid_proposal(baseline_commit: str) -> dict:
    return {
        "question": "q", "evidence": "e", "competing_hypotheses": "c", "mechanism": "m",
        "falsifier": "f", "implementation": "v101_event_summary_v1", "data_split": "d", "controls": "ctrl",
        "ablations": "a", "independent_validation": "iv", "resources": "cpu",
        "success": "s", "failure": "fail", "unresolved": "u",
        "hypothesis_id": "H-TEST", "parent_hypothesis_id": "ROOT",
        "authority_id": "PM-USER-20261116-DIAGNOSTIC",
        "baseline_commit": baseline_commit,
        "operation": "stored_evidence_diagnostic",
        "training": False, "oracle_to_model": False, "new_gradient": False,
        "external_data": False, "gpu": False,
    }


def test_authority_blocks_training_oracle_new_gradient_gpu(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    bootstrap_workspace(paths)
    gate = AuthorityGate(paths)

    base = _valid_proposal(paths.baseline_commit)
    assert len(gate.validate_proposal(base)) == 64

    for flag in ("training", "oracle_to_model", "new_gradient", "external_data", "gpu"):
        bad = {**base, flag: True}
        with pytest.raises(RuntimeError, match=f"WAIT_AUTHORITY:{flag}"):
            gate.validate_proposal(bad)

    bad_op = {**base, "operation": "unapproved_training"}
    with pytest.raises(RuntimeError, match="WAIT_AUTHORITY:operation"):
        gate.validate_proposal(bad_op)


def test_isolation_blocks_forbidden_imports_and_file_writes(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="FORBIDDEN_OPERATION:import:os"):
        inspect_source("import os\nprint(os.getcwd())\n")
    with pytest.raises(RuntimeError, match="FORBIDDEN_OPERATION:name:eval"):
        inspect_source("eval('1+1')\n")
    with pytest.raises(RuntimeError, match="MAMBA_FIXED_HARNESS_NOT_PM"):
        inspect_source("def analyze_row(r):\n    return 'TIE'\n")

    inp = tmp_path / "inp.json"
    inp.write_text('{"x": 1}\n', encoding="utf-8")
    out = tmp_path / "out.json"
    # Runtime open(..., 'w') even with builtin open MUST be denied by audit hook
    src_write = "open('escape.txt', 'w').write('bad')\n"
    with pytest.raises(RuntimeError, match="TRANSIENT_FAILURE:CPU_CODE"):
        run_isolated_source(
            source=src_write,
            input_path=inp,
            output_path=out,
            work_dir=tmp_path / "w",
            adapter=get_platform_adapter(),
        )


def test_ledger_append_only_triggers_and_jsonl_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "events.sqlite"
    ledger = Ledger(db_path)
    h1 = ledger.add("TEST_A", {"x": 1})
    h2 = ledger.add("TEST_B", {"y": 2})
    assert ledger.verify() == h2 and h1 != h2

    with pytest.raises(sqlite3.DatabaseError, match="append only"):
        ledger.db.execute("UPDATE events SET payload='{}' WHERE seq=1")
    with pytest.raises(sqlite3.DatabaseError, match="append only"):
        ledger.db.execute("DELETE FROM events WHERE seq=1")

    snap = tmp_path / "events.jsonl"
    ledger.export_jsonl(snap)
    ledger.close()

    restored = Ledger.restore_from_jsonl(snap, tmp_path / "restored.sqlite")
    assert restored.verify() == h2
    assert len(restored.records("TEST_A")) == 1
    restored.close()
