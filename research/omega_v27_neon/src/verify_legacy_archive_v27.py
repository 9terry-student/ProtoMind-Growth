"""Read-only verification of the v2.6 archive and the four exact F2 reruns."""
import argparse
import json
from pathlib import Path

from run_v27 import HERE, K1, LEGACY_SRC
from infra_v26 import atomic_write_json, sha256_file


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drive_archive", type=Path)
    args = parser.parse_args()
    archive = args.drive_archive
    baseline = LEGACY_SRC.parent
    manifest = read(archive / "SHA256_MANIFEST_V26_KRC.json")
    checks = {}
    for relative, entry in manifest["files"].items():
        archive_file = archive / relative
        relative_git = "summaries/" + Path(relative).name if relative.startswith("cpu_dev_results/") else relative
        git_file = baseline / relative_git
        a, b = archive_file.read_bytes(), git_file.read_bytes()
        checks[relative] = {"drive_manifest_match": sha256_file(archive_file) == entry["sha256"],
                            "same_bytes": a == b,
                            "same_with_lf": a.replace(b"\r\n", b"\n") == b.replace(b"\r\n", b"\n")}
    comparisons = {}
    for version in ("krc001_dev1", "krc001_dev2"):
        paths = sorted((archive / "cpu_dev_results" / version / "jobs").glob(f"*{K1}*KRC_Unified*.json"))
        comparisons[version] = []
        for file in paths:
            old = read(file)
            root = old["root"]
            f2 = old["child_creation_causal_test"]
            overlap = [key for key in f2["real_parents"] if key in f2["irrelevant_parents"]]
            row = {
                "root": root, "raw_sha256": sha256_file(file), "original_source_provenance": old["provenance"],
                "f2_overlap": overlap, "f2_same_parent_count": len(f2["real_parents"]) == len(f2["irrelevant_parents"]),
                "f2_real_count": len(f2["real_parents"]), "f2_comparison_count": len(f2["irrelevant_parents"]),
                "f2_nats": {k: v for k, v in f2.items() if k.startswith("delta_")},
            }
            if version == "krc001_dev2":
                replay = HERE.parent / "runs" / "v27audit002" / f"{K1}__audit__{root}.json"
                row["exact_f2_reproduction"] = f2 == read(replay)["legacy_f2"]
            comparisons[version].append(row)
    atomic_write_json(HERE.parent / "reports" / "v26_archive_verification.json", {"files": checks, "f2": comparisons})
    if not all(v["drive_manifest_match"] and v["same_with_lf"] for v in checks.values()):
        raise SystemExit("v2.6 source integrity mismatch")
    if not all(row["exact_f2_reproduction"] for row in comparisons["krc001_dev2"]):
        raise SystemExit("v2.6 F2 replay mismatch")


if __name__ == "__main__":
    main()
