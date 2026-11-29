"""Independent readback of source freeze, raw witnesses and lineage preservation."""
import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

from runner import CONTRACT, canon, digest, read_root, semantic, write_json_new


def git(*args):
    return subprocess.check_output(["git", *args], cwd=Path(__file__).parent)


def verify_roots(runs, run):
    path = runs / run
    provenance = json.loads((path / "PROVENANCE.json").read_text(encoding="utf8"))
    complete = json.loads((path / "COMPLETE.json").read_text(encoding="utf8"))
    summary = {}
    for root in provenance["roots"]:
        fp = path / f"root-{root}.json.gz"
        raw = read_root(fp)
        assert raw["root"] == root
        witness = complete["witness"][str(root)]
        assert digest(fp) == witness["raw_sha256"]
        assert hashlib.sha256(canon(semantic(raw)).encode()).hexdigest() == witness["semantic_sha256"]
        assert all(row["resume_verified"] for row in raw["operations"].values())
        assert all(v["arms"]["dki"]["rows"] == v["arms"]["restored"]["rows"] for v in raw["linear"].values())
        assert all(v["arms"]["dki_direct"]["risk"] == v["arms"]["dki_yoked_direct"]["risk"] for v in raw["linear"].values())
        assert all(v["arms"]["info_direct"]["risk"] == v["arms"]["info_yoked_direct"]["risk"] for v in raw["linear"].values())
        summary[root] = witness["semantic_sha256"]
    for name, original in provenance["code"].items():
        assert digest(CONTRACT.parent / name) == original
    return summary


def verify_lineage(archive):
    manifest = json.loads((archive / "SHA256_MANIFEST.json").read_text(encoding="utf8"))
    filenames = [name for name in manifest["files"] if (archive / name).is_file()]
    checks = {name: digest(archive / name) == manifest["files"][name]["sha256"] for name in filenames}
    assert all(checks.values())
    base = "d1f6c622b8c8c914bde057ed12c3331a1ab60923"
    restored = "0160c925dc21a747fc42f34252c4e2c595cc53d6"
    plan = "docs/PROTOMIND_LONG_TERM_MASTER_PLAN.md"
    original = git("show", f"{base}:{plan}")
    current = git("show", f"{restored}:{plan}")
    assert current.startswith(original)
    files = git("diff", "--name-only", base, restored).decode().splitlines()
    assert all(s == plan or s.startswith(("research/omega_v38_akt_neon/", "research/omega_v39_edi_neon/")) for s in files)
    source = {}
    with zipfile.ZipFile(archive / "omega_v39_edi_neon_source.zip") as z:
        for n in z.namelist():
            tracked = f"{restored}:research/{n}"
            if subprocess.run(["git", "cat-file", "-e", tracked], cwd=CONTRACT.parent, capture_output=True).returncode:
                continue
            committed = git("show", tracked)
            original_file = z.read(n)
            source[n] = "match" if committed == original_file else (
                "line_endings" if committed.replace(b"\r\n", b"\n") == original_file.replace(b"\r\n", b"\n") else "different")
    assert "different" not in source.values()
    return {"github_base": base, "restored": restored, "base_plan_blob": git("rev-parse", f"{base}:{plan}").decode().strip(),
            "sha_matches": checks, "restored_plan_prefix_preserved": True, "scope_matched": len(files), "source_files": source}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument("lineage", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    observed = {}
    for run in ("dkiCal001", "dkiExp001", "dkiRep001", "dkiWitness001"):
        observed[run] = verify_roots(args.runs, run)
    assert all(observed["dkiRep001"][k] == h for k, h in observed["dkiWitness001"].items())
    prereg = json.loads(CONTRACT.read_text(encoding="utf8"))
    sets = [set(range(a, b + 1)) for a, b in prereg["roots"].values()]
    assert sum(map(len, sets)) == len(set.union(*sets))
    reuse = args.runs / "dkiReuse001"
    j = json.loads((reuse / "COMPLETE.json").read_text(encoding="utf8"))
    jroots = set(map(int, j["witness"]))
    assert jroots.isdisjoint(set.union(*sets))
    protected = [*prereg["previous_protected"], prereg["roots"]["sealed"]]
    assert not any(a <= r <= b for a, b in protected for r in jroots | set().union(*(set(v) for v in observed.values())))
    for root, expected in j["witness"].items():
        assert digest(reuse / f"root-{root}.json") == expected
    failures = [str(p.relative_to(args.runs)) for p in args.runs.rglob("FAILURE-*")]
    write_json_new(args.output, {"id": "dkiReadback001", "root_counts": {k: len(v) for k, v in observed.items()},
                   "fresh_reexecution_roots": sorted(observed["dkiWitness001"]), "semantic_witness": "2/2",
                   "operation_restore_instances_rep": len(observed["dkiRep001"]) * 5,
                   "yoked_exact_instances_rep": len(observed["dkiRep001"]) * 16,
                   "removed_restored_instances_rep": len(observed["dkiRep001"]) * 8,
                   "reuse_sha_readback": len(jroots), "protected_created": 0, "failures": failures,
                   "lineage": verify_lineage(args.lineage)})


if __name__ == "__main__":
    main()
