"""Tests for parallel Codex <-> Antigravity coordination & collision prevention."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pm_autonomous.coordination import ParallelCoordinator
from pm_autonomous.core import RuntimePaths


def test_parallel_coordinator_blocks_codex_overlap_and_bad_namespaces(tmp_path: Path) -> None:
    codex_status = tmp_path / "codex_STATUS.json"
    codex_status.write_text(
        json.dumps({"status": "RUNNING", "hypothesis_id": "H01"}),
        encoding="utf-8",
    )
    paths = RuntimePaths(
        research_root=tmp_path / "ag_research",
        broker_root=tmp_path / "ag_broker",
        workspaces_root=tmp_path / "ag_ws",
        baseline_root=Path("/home/antigravity/pm_workspace/baselines/v101-a5c9713"),
        repo_root=Path("/home/antigravity/ProtoMind-Growth-worktree"),
    )
    paths.ensure_dirs()
    coord = ParallelCoordinator(paths, codex_status_mirror=codex_status)

    # Codex actively running H01 -> Antigravity yields cleanly
    res1 = coord.claim(cycle_id="ag-1", hypothesis_id="H01", port_identity="p1", proposal_fingerprint="fp1")
    assert not res1.acquired and "PEER_CODEX_ACTIVE_ON_HYPOTHESIS" in res1.reason

    # Distinct hypothesis H03 -> claimed cleanly
    res2 = coord.claim(cycle_id="ag-1", hypothesis_id="H03", port_identity="p2", proposal_fingerprint="fp2")
    assert res2.acquired and res2.claim_id == "H03:p2"

    # Once completed, cannot re-claim identical (hypothesis, port)
    coord.complete_claim("H03:p2", cycle_id="ag-1", verdict="VERIFIED_DIAGNOSTIC")
    res3 = coord.claim(cycle_id="ag-2", hypothesis_id="H03", port_identity="p2", proposal_fingerprint="fp2")
    assert not res3.acquired and "ALREADY_COMPLETED_BY" in res3.reason

    # Namespace collision checks
    with pytest.raises(RuntimeError, match="CONFLICT"):
        coord.check_namespace_safety(git_branch="main")
    with pytest.raises(RuntimeError, match="CONFLICT"):
        coord.check_namespace_safety(git_branch="pm/cycle1")
    with pytest.raises(RuntimeError, match="CONFLICT"):
        coord.check_namespace_safety(git_branch=paths.agent_branch, kaggle_slug="pm-codex-kernel")
