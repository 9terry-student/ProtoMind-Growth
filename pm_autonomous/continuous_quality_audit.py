"""Read-only, hash-bound quality audit of a completed Continuous CPU revision."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import re
import sqlite3

from .continuous_portfolio import LEGACY_TOPIC, family
from .core import canonical, digest, load_json, sha_file


def index_ledger(lane: Path) -> tuple[dict, int]:
    completed = {}
    failures = 0
    expected = "0" * 64
    with sqlite3.connect((lane / "registry/events.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        db.execute("PRAGMA query_only=ON")
        for n, (seq, kind, payload, previous, sha) in enumerate(db.execute(
                "SELECT seq,kind,payload,previous,hash FROM events ORDER BY seq"), 1):
            if (seq, previous, sha) != (n, expected, digest([seq, kind, payload, previous])):
                raise ValueError("continuous ledger chain mismatch")
            expected = sha
            if kind == "CYCLE_COMPLETED":
                row = json.loads(payload)
                if row["cycle_id"] in completed:
                    raise ValueError("duplicate completed cycle")
                completed[row["cycle_id"]] = row
            failures += int(kind == "TECHNICAL_FAILURE")
    return completed, failures


def core_imports(source: str) -> bool:
    prefixes = ("track_a", "track_b", "p18_", "protomind_inquiry_core")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            if any(alias.name.startswith(prefixes) for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").startswith(prefixes):
                return True
    return False


def audit(lane: Path, revision: int) -> dict:
    path = lane / "memory" / f"revision-{revision:06d}.json"
    memory = load_json(path)
    if revision != memory["revision"] or revision != len(memory["completed_cycles"]):
        raise ValueError("continuous memory revision mismatch")
    ledger, failures = index_ledger(lane)
    by_topic: dict[str, Counter] = {}
    by_verdict: Counter = Counter()
    all_roots: list[int] = []
    profiles = []
    for n, entry in enumerate(memory["completed_cycles"], 1):
        cycle = entry["cycle_id"]
        if not re.fullmatch(r"cc-[0-9a-f]{12}", cycle):
            raise ValueError("invalid cycle identifier")
        folder = lane / "cycles" / cycle
        record_path = folder / "EXPERIMENT_RECORD.json"
        result_path = folder / "EXECUTOR_RESULT.json"
        verify_path = folder / "VERIFICATION_RECEIPT.json"
        input_path = folder / "INPUT.json"
        record = load_json(record_path)
        result = load_json(result_path)
        verify = load_json(verify_path)
        if (sha_file(record_path) != ledger[cycle]["record_sha256"]
                or sha_file(result_path) != record["result_sha256"]
                or sha_file(verify_path) != record["verification_sha256"]
                or sha_file(input_path) != verify["input_sha256"]
                or verify["run1_sha256"] != digest(result)
                or not record["assessment"] == entry["assessment"] == ledger[cycle]["assessment"]):
            raise ValueError(f"published cycle binding mismatch: {cycle}")
        attempt = verify["attempt"]
        suffix = "" if attempt == 1 else f"-repair-{attempt-1}"
        source = load_json(folder / f"EXECUTOR_CODE{suffix}.json")["python_source"]
        if digest(source) != verify["source_sha256"]:
            raise ValueError(f"executor code digest mismatch: {cycle}")
        roots = load_json(input_path)["dev_seeds"]
        all_roots.extend(roots)
        measured = result["per_seed"]
        observed_roots = [r.get("seed") for r in measured if isinstance(r, dict)]
        deltas = [r["delta"] for r in measured
                  if isinstance(r, dict) and type(r.get("delta")) in (int, float)]
        has_exact_flat_contrast = len(deltas) >= 2 and len(deltas) == len(measured) and len(set(deltas)) == 1
        core_workers = [w for w in verify.get("workers", []) if w.get("core_sha256")]
        core_witness = (len(core_workers) == 2 and bool(record.get("core_intervention"))
                        and all(w["artifact_sha256"].get("core_causal_trace.json") for w in core_workers))
        topic = entry.get("research_topic", LEGACY_TOPIC)
        family_key = family(entry)
        repetition = (family_key is not None and
                      sum(x["family"] == family_key for x in profiles[-12:]) >= 2)
        flags = {
            "controls_passed": bool(result["controls_passed"]),
            "roots_exact_order": observed_roots == roots,
            "has_computable_root_deltas": len(deltas) >= 2 and len(deltas) == len(measured),
            "exact_flat_contrast": has_exact_flat_contrast,
            "core_import_ast": core_imports(source),
            "core_component_runtime_receipt": bool(core_workers),
            "core_causal_witness": bool(core_witness),
            "repeated_family_and_flat": bool(repetition and has_exact_flat_contrast),
        }
        by_topic.setdefault(topic, Counter()).update({"completed": 1, **{k: int(v) for k, v in flags.items()}})
        by_verdict[entry["assessment"]] += 1
        profiles.append({"ordinal": n, "cycle_id": cycle, "topic": topic, "family": family_key,
                         "assessment": entry["assessment"], "issued_dev_roots": len(roots), **flags})
    totals = Counter()
    for counts in by_topic.values():
        totals.update(counts)
    tail = 0
    for row in reversed(profiles):
        if not row["exact_flat_contrast"]:
            break
        tail += 1
    return {
        "schema": "pm_cpu_quality_audit_v1", "revision": revision, "memory_revision_sha256": sha_file(path),
        "by_topic": dict(by_topic), "totals": dict(totals), "verdicts_as_recorded": dict(by_verdict),
        "ledger_technical_failures_at_read": failures,
        "issued_dev_roots": len(all_roots), "unique_issued_dev_roots": len(set(all_roots)),
        "trailing_exact_flat_contrast_cycles": tail,
        "scientific_information_scope": "Recurrent naming-family plus invariant contrast is a review flag, "
                                        "not a verdict. Causal Core execution needs trusted runtime witnesses.",
        "profiles": profiles,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lane", required=True, type=Path)
    parser.add_argument("--revision", required=True, type=int)
    args = parser.parse_args()
    print(canonical(audit(args.lane.resolve(), args.revision)))
