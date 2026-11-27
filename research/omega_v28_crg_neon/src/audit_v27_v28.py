"""Read-only audit of archived v2.7 outcomes under the prospective eligibility rule."""
import argparse
import json
import zipfile
from pathlib import Path

from run_v28 import STUDY
from infra_v26 import atomic_write_json, sha256_file


def audit(drive_dir=None):
    baseline = STUDY.parent / "omega_v27_neon"
    manifest = json.loads((baseline / "SHA256_MANIFEST.json").read_text(encoding="utf-8"))
    report = {"baseline": "92b818346d9f0fe6413cd6ba8d62d9b00959fe89", "files": {}, "cohorts": {}}
    for relative in ("CPU_DEV_RAW.zip", "SOURCE_INPUTS.zip", "reports/summary_v27.json",
                     "OMEGA_V27_DEV_CONTRACT.json", "OMEGA_V27_LINEAGE_FOLLOWUP_CONTRACT.json",
                     "OMEGA_V27_RNG_FOLLOWUP_CONTRACT.json", "MATHEMATICAL_SPEC_KO.md",
                     "V26_ADDITIONAL_AUDIT_KO.md", "RESEARCH_LEDGER_KO.md", "RESULTS_KO.md",
                     "src/core_v27.py", "src/lifecycle_v27.py", "src/followup_v27.py",
                     "src/lineage_v27.py", "src/inquiry_v27.py", "src/run_v27.py"):
        path = baseline / relative
        raw = sha256_file(path)
        from hashlib import sha256
        normalized = sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        approved = manifest["files"][relative]
        matches = raw == approved["sha256"] or normalized == approved.get("sha256_lf")
        if not matches:
            raise RuntimeError(f"Baseline integrity mismatch {relative}")
        report["files"][relative] = {"checkout_sha256": raw, "matches_published_manifest": matches}
        if drive_dir is not None:
            remote = Path(drive_dir) / path.name
            if remote.is_file():
                report["files"][relative]["drive_bytes_match"] = sha256_file(remote) == approved["sha256"]
                if not report["files"][relative]["drive_bytes_match"]:
                    raise RuntimeError(f"Drive integrity mismatch {relative}")
    with zipfile.ZipFile(baseline / "CPU_DEV_RAW.zip") as raw:
        for variant, run, arm in [
            ("single", "v27single001", "single108"), ("rng_isolated", "v27rng003", "single108"),
            ("parallel", "v27timing001", "parallel108"), ("bounded_parallel", "v27timing001", "parallel_budget108"),
        ]:
            entries = []
            for root in range(93101, 93109):
                data = json.loads(raw.read(f"runs/{run}/K1_recursive_chain_matched__{arm}__{root}.json"))
                events = data["event_log"]
                d1 = [e for e in events if e["action"] == "PROMOTE_CERTIFIED_IMMUTABLE" and e["depth"] == 1]
                spawned = [e for e in events if e["action"] == "SPAWN_REVISION" and e["depth"] >= 2]
                certified = [e for e in events if e["action"] == "PROMOTE_CERTIFIED_IMMUTABLE" and e["depth"] >= 2]
                active = {(e["cid"], e["rev"]) for e in certified}
                entries.append({
                    "root": root, "first_depth1_at": d1[0]["block"] if d1 else None,
                    "first_birth": spawned[0] if spawned else None, "depth2_births": len(spawned),
                    "depth2_certifications": len(certified),
                    "first_birth_eventually_certified": bool(spawned and (spawned[0]["cid"], spawned[0]["rev"]) in active),
                    "legacy_time_censored": data["depth2_censored"],
                })
            report["cohorts"][variant] = entries
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-dir")
    args = parser.parse_args()
    result = audit(args.drive_dir)
    atomic_write_json(STUDY / "reports" / "v27_audit.json", result)
    for cohort, rows in result["cohorts"].items():
        print(cohort, "readiness", sum(r["first_depth1_at"] is not None for r in rows),
              "birth", sum(r["first_birth"] is not None for r in rows),
              "first-cert", sum(r["first_birth_eventually_certified"] for r in rows))
