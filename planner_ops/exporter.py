"""Read-only verified exporter from approved ResearchMemory Rev.23 to Planner inbox.

Reads official artifacts strictly read-only, validates every provenance hash,
and writes only a sanitized basis.json to the Planner's isolated inbox.
"""

from __future__ import annotations

import json
from pathlib import Path

from .runtime_pins import (
    assert_disjoint_from_official,
    assert_no_reparse_ancestors,
    atomic_write_json,
    sha256_bytes,
)

BASELINE_MEMORY_SHA256 = "7cae685f0980e6ac9ecacc895554b9271b61c7073bf043c3478e9ddbc92799bb"
BASELINE_GOAL_SHA256 = "e0d783934486d636871658d6d385d935b1a644c3d5feb144754d2b08d0a75e95"
BASELINE_E0_ARCHIVE_SHA256 = "1d56c41e35ddeb2e2d70495e6aa6863c4d7f4873c55bd0c6af9361c8d5a7007a"

DEFAULT_OFFICIAL_ROOT = Path(r"C:\pm-ag-workspace\research")
DEFAULT_AUDIT_EVIDENCE_ROOT = Path(r"C:\pm-runner-final-evidence")
DEFAULT_E0_ARCHIVE_PATH = Path(r"C:\pm-e0-phase4-validation\ANALYSIS_RECHECK.json")


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise RuntimeError(reason)


def _to_text(value: object) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)


def verify_official_memory_rev23(official_root: Path = DEFAULT_OFFICIAL_ROOT) -> tuple[dict, str]:
    """Verify full Rev.0..Rev.23 ResearchMemory provenance chain read-only."""
    memory_dir = official_root / "memory"
    provenance = json.loads((memory_dir / "MEMORY_PROVENANCE.json").read_bytes())
    latest_raw = (memory_dir / "LATEST.json").read_bytes()
    latest_sha = sha256_bytes(latest_raw)
    _require(
        latest_sha == provenance["latest_sha256"] == BASELINE_MEMORY_SHA256,
        "EXPORTER_ERROR: approved ResearchMemory Rev.23 hash mismatch",
    )

    confirmed: list = []
    evaluations: list = []
    last_data: dict | None = None
    for index, item in enumerate(provenance["revisions"]):
        expected_name = f"revision-{index:06d}.json"
        _require(item["file"] == expected_name and item["revision"] == index, "EXPORTER_ERROR: memory revision gap")
        raw = (memory_dir / expected_name).read_bytes()
        _require(
            len(raw) == item["bytes"] and sha256_bytes(raw) == item["sha256"],
            f"EXPORTER_ERROR: provenance mismatch at {expected_name}",
        )
        data = json.loads(raw)
        _require(
            data["revisions"] == index
            and data["confirmed_facts"][: len(confirmed)] == confirmed
            and data.get("cycle_evaluations", [])[: len(evaluations)] == evaluations,
            f"EXPORTER_ERROR: memory content regressed at {expected_name}",
        )
        confirmed = data["confirmed_facts"]
        evaluations = data.get("cycle_evaluations", [])
        last_data = data

    _require(
        sorted(memory_dir.glob("revision-*.json"))
        == [memory_dir / item["file"] for item in provenance["revisions"]],
        "EXPORTER_ERROR: unexpected revision files in memory directory",
    )
    _require(
        last_data is not None
        and json.loads(latest_raw) == last_data
        and last_data["revisions"] == provenance["latest_revision"] == 23,
        "EXPORTER_ERROR: memory head drifted from Rev.23",
    )
    return last_data, provenance["latest_sha256"]


def build_basis_packet(
    *,
    official_root: Path = DEFAULT_OFFICIAL_ROOT,
    audit_evidence_root: Path = DEFAULT_AUDIT_EVIDENCE_ROOT,
    include_archive_summary: bool = False,
    archive_recheck_path: Path = DEFAULT_E0_ARCHIVE_PATH,
) -> dict:
    """Build a sanitized read-only Planner basis packet from verified official sources."""
    memory, memory_sha = verify_official_memory_rev23(official_root)

    status_raw = (official_root / "state" / "STATUS.json").read_bytes()
    status = json.loads(status_raw)
    _require(status.get("status") == "SCIENTIFIC_HOLD", "EXPORTER_ERROR: official E0 status is not SCIENTIFIC_HOLD")

    goal_raw = (official_root / "state" / "GOAL.json").read_bytes()
    _require(sha256_bytes(goal_raw) == BASELINE_GOAL_SHA256, "EXPORTER_ERROR: official GOAL.json hash drift")
    goal = json.loads(goal_raw)

    hold = json.loads((audit_evidence_root / "scientific-boundary.json").read_bytes())
    _require(
        hold.get("status") == "SCIENTIFIC_HOLD" and hold.get("execution_authorized") is False,
        "EXPORTER_ERROR: scientific-boundary.json hold drift",
    )

    evidence: dict[str, dict[str, str]] = {}
    history: list[str] = []

    for idx, fact in enumerate(memory["confirmed_facts"][:5]):
        values = {k: fact[k] for k in ("fact", "status", "scope", "metrics") if k in fact}
        evidence[f"MEMORY-FACT-{idx}"] = {
            "source": f"ResearchMemory Rev.{memory['revisions']} confirmed_facts[{idx}]",
            "summary": _to_text(values),
        }

    for idx, row in enumerate(memory["cycle_evaluations"]):
        keys = ("hypothesis_id", "capability_progress", "falsification_result", "causal_evidence")
        parts = [f"{k}: {_to_text(row[k])[:600]}" for k in keys if k in row]
        evidence[f"MEMORY-EVAL-{idx}"] = {
            "source": f"ResearchMemory Rev.{memory['revisions']} cycle_evaluations[{idx}]",
            "summary": "\n".join(parts),
        }

    for item in memory["unconfirmed"]:
        history.append(_to_text(item["question"])[:900])

    for wake_path in sorted(audit_evidence_root.glob("live-wake-*.json")):
        sel = json.loads(wake_path.read_bytes()).get("hypothesis_selection", {})
        if isinstance(sel.get("question"), str):
            history.append(sel["question"])

    evidence["E0-HOLD"] = {
        "source": "Final Runner audit scientific-boundary.json",
        "summary": _to_text(hold),
    }

    if include_archive_summary:
        raw = archive_recheck_path.read_bytes()
        _require(
            sha256_bytes(raw) == BASELINE_E0_ARCHIVE_SHA256,
            "EXPORTER_ERROR: archived E0 Phase 4 aggregate hash mismatch",
        )
        archive = json.loads(raw)
        agg_keys = (
            "fixed_formation_worlds",
            "formal_independent_pairs",
            "candidate_occurrences",
            "candidate_distinct_rules",
            "admitted_distinct_rules",
            "natural_positive_formation_clusters",
            "natural_positive_distinct_rules",
            "verification_pass_occurrences",
            "verification_fail_occurrences",
            "reuse_by_mode",
        )
        evidence["E0-ARCHIVE-SUMMARY"] = {
            "source": "E0 Phase 4 ANALYSIS_RECHECK.json, audited diagnostic aggregate, no raw rows",
            "summary": _to_text({k: archive[k] for k in agg_keys}),
        }

    return {
        "revision": memory["revisions"],
        "memory_sha256": memory_sha,
        "research": {
            "objective": goal["objective"],
            "evidence": evidence,
            "historical_questions": list(dict.fromkeys(history)),
            "protected_status": {"e0": "SCIENTIFIC_HOLD", "cycle_15": "PROTECTED"},
        },
    }


def export_basis_to_inbox(
    inbox_dir: Path,
    *,
    official_root: Path = DEFAULT_OFFICIAL_ROOT,
    audit_evidence_root: Path = DEFAULT_AUDIT_EVIDENCE_ROOT,
    include_archive_summary: bool = False,
    archive_recheck_path: Path = DEFAULT_E0_ARCHIVE_PATH,
) -> dict:
    """Export verified basis.json into inbox_dir (must be disjoint from official roots)."""
    assert_disjoint_from_official(inbox_dir)
    inbox_dir.mkdir(parents=True, exist_ok=True)
    assert_no_reparse_ancestors(inbox_dir)
    packet = build_basis_packet(
        official_root=official_root,
        audit_evidence_root=audit_evidence_root,
        include_archive_summary=include_archive_summary,
        archive_recheck_path=archive_recheck_path,
    )
    target = inbox_dir / "basis.json"
    atomic_write_json(target, packet, indent=2)
    raw = target.read_bytes()
    return {
        "basis_path": str(target.resolve()),
        "basis_file_sha256": sha256_bytes(raw),
        "basis_bytes": len(raw),
        "revision": packet["revision"],
        "memory_sha256": packet["memory_sha256"],
        "include_archive_summary": include_archive_summary,
    }
