
"""Capture publishable read-only evidence and identify protected registry overlaps."""
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import zipfile

BASE = Path(__file__).resolve().parents[1]
EVIDENCE = BASE / "wdg_c5/evidence"
V4 = "2dbbfbc84f41ff0382d4aef354faa1f6f603e2a3"
V3 = "386e58aa2416fae92705a2a2a30e4f52c21530b6"
H007 = "a069df9a56cafb90bb9384846bf35af66040b21d"
INQUIRY_FINAL = "7ca598399b1be4b22449325747715f07009b26ad"
INQUIRY_FROZEN = "968c993545a4a1676822751edb4f189261b08c6f"


def inspect(path):
    return json.loads(path.read_bytes().decode("utf-8-sig"))


def write(name, data):
    with (EVIDENCE / name).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=BASE)


def checksum(blob):
    return sha256(blob).hexdigest()


def c4_custody():
    raw = Path("C:/ProtoMind-WDG-01c4-2dbbfbc8-c5-independent-readback.zip")
    manifest = inspect(BASE / "wdg_c4/evidence/MANIFEST.json")
    with zipfile.ZipFile(raw) as z:
        assert not z.testzip()
        assert json.loads(z.read("wdg_c4/evidence/MANIFEST.json")) == manifest
        for name, expected in manifest["sha256"].items():
            assert checksum((BASE / name).read_bytes()) == checksum(git("show", f"{V4}:{name}")) == checksum(z.read(name)) == expected, name
        snapshots = inspect(BASE / "wdg_c4/evidence/state_custody.json")
        assert {"wdg_c4/evidence/" + x["archive"] for x in snapshots} == {x for x in manifest["sha256"] if "/states/" in x}
        for item in snapshots:
            p = "wdg_c4/evidence/" + item["archive"]
            contents = gzip.decompress(z.read(p))
            assert len(contents) == item["raw_bytes"] and checksum(contents) == item["raw_binary_sha256"], p
    assert len(snapshots) == 98
    assert checksum(raw.read_bytes()) == "0df966c1317c2b24efd6cc8a580bc60b29b5109849d934211c577d0da5583113"
    write("c4_custody.json", {
        "commit": V4, "manifest_files_verified_against_git_worktree_and_fresh_drive_download": len(manifest["sha256"]),
        "state_archives_verified": len(snapshots), "drive_id": "1OqeFkFwDDakCeO2NYEs9X9ty3mZAqu3U",
        "zip_sha256": checksum(raw.read_bytes()), "zip_bytes": raw.stat().st_size,
        "all_98_execution_restore": "NOT_EXECUTED",
        "selected_restore_source": inspect(BASE / "wdg_c5/design.json")["continuation"],
    })


def operations():
    paths = [Path(f"C:/pm-wdg-c5-ops-{k}.json") for k in ("before", "after")]
    before, after = map(inspect, paths)
    kept = ("refs", "operating_checkout", "current_cycle", "roles", "cursor", "quota", "research_memory", "ledger",
            "leases", "remote", "unknown_outcomes", "official_status", "protected", "publication",
            "state_generation_unchanged_during_capture", "active_processes_during_capture")
    driver = {k: after["driver"][k] for k in ("status", "running", "reason", "runtime_identity", "auto_resume")}
    scheduler = [{k: v for k, v in row.items()
                  if k not in {"last_run", "last_run_time", "next_run", "next_run_time", "last_result"}}
                 for row in after["scheduler"]]
    write("operations.json", {
        "started": before["started_utc"], "last_read": after["finished_utc"],
        "capture_sha256": {p.name: checksum(p.read_bytes()) for p in paths},
        "critical_fields_equal": {k: before[k] == after[k] for k in kept},
        "current": {k: after[k] for k in kept}, "driver": driver, "scheduler": scheduler,
        "driver_volatile_keys": [k for k in before["driver"] if before["driver"][k] != after["driver"][k]],
        "scheduler_volatile_keys": [sorted(k for k in a if a[k] != b[k])
                                    for a,b in zip(before["scheduler"],after["scheduler"],strict=True)],
        "development_operational_writes": 0, "kaggle_submissions": 0,
    })
    gov = after["governance"]
    refs = {}
    for stage, commit in (("wdg_c3", V3), ("wdg_c4", V4)):
        for track in ("P18", "TRACK_B"):
            path = f"{stage}/HANDOFF_{track}_KO.md"
            raw = git("show", f"{commit}:{path}")
            refs[path] = {"sha256": checksum(raw), "lines": len(raw.splitlines()), "commit": commit}
    constitution = git("show", f"{gov['head']}:docs/RESEARCH_CONSTITUTION.md").decode("utf-8")
    assert all(f"P{i:02}" in constitution for i in range(1, 19))
    write("governance_readback.json", {**gov, "constitution_seen": [f"P{i:02}" for i in range(1, 19)],
        "baseline_handoffs_read": refs, "development_parent": V4,
        "readback": ["원장·동결 시드 보호", "생성·학습·평가 권한 구분", "사전 예측·반증 보존",
                     "외부 실험자 출처 구분", "독립 표본과 Replay 구분", "후속 승인과 기존 판정 보존"]})


def latest_cores():
    refs = {ref.removeprefix("refs/heads/"): commit for commit, ref in
            (line.split() for line in git("ls-remote","--heads","origin").decode().splitlines())}
    h = refs["research/ag-p18-h007-structural-growth"]
    q = refs["development/track-b-inquiry-007-20261124"]
    next_refs = {name: v for name,v in refs.items() if
                 re.search(r"(?:h00[89]|h0[1-9]\d|inquiry-00[89]|inquiry-0[1-9]\d)", name, re.I)}
    refs_readback = {}
    for label, commit in (("P18",h),("Track B",q)):
        out = subprocess.run(["git","grep","-in","-E","386e58aa|2dbbfbc8|wdg-01c[34]",commit,"--"],
                             cwd=BASE,capture_output=True,check=False)
        assert out.returncode in (0,1)
        refs_readback[label] = {"explicit_handoff_ref_matches": out.stdout.decode().splitlines(),
                                "document_exists": True,"receipt_of_handoff":"UNVERIFIED",
                                "hypothesis_incorporation":"UNVERIFIED", "implementation_incorporation":"UNVERIFIED",
                                "improved_in_independent_evaluation":"UNVERIFIED"}
    assert git("rev-parse", "968c9935").decode().strip() == INQUIRY_FROZEN
    write("handoff_audit.json", {"observed_utc": datetime.now(timezone.utc).isoformat(), "p18_remote": h,
        "p18_tested": H007, "inquiry_007_remote": q, "inquiry_007_readonly_final": INQUIRY_FINAL,
        "inquiry_007_actual_prereg": INQUIRY_FROZEN,
        "inquiry_007_declared_prereg": "968c993545a4a1676822751edb4f9a9a72d249e8",
        "successor_remote_candidates": next_refs,"adoption": refs_readback,
        "operations_head_remote": refs["research/antigravity-autonomous"],
        "inquiry_sources": ["StructuralSubsetLearner.build_masks", "development report and final evidence"],
        "original_team_results_count_as_ai_edison_runs": False})


def seed_audit():
    old = inspect(BASE / "wdg_c4/evidence/seed_audit.json")
    design = inspect(BASE / "wdg_c5/design.json")
    roots = {x["root"] for x in design["roots"]}
    roots.update({inspect(BASE / "wdg_c5/diagnostic.json")["root"], design["continuation"]["new_seed"]})
    checks = {}
    for path, expected in old["protected_registries_hashed"].items():
        raw = (BASE / path).read_bytes()
        h = checksum(raw)
        assert h == expected, path
        integers = set(map(int,re.findall(rb"(?<![A-Za-z0-9])\d+(?![A-Za-z0-9])", raw)))
        overlap = {i for i in integers if any(root-200_000 <= i <= root+200_000 for root in roots)}
        assert not overlap, path
        checks[path] = {"sha256": h, "overlap": len(overlap)}
    write("seed_audit.json", {"development_roots": sorted(roots), "retained_root": design["continuation"]["root"],
                             "seed_registries": checks, "confirmation_executions": 0})


if __name__ == "__main__":
    c4_custody()
    seed_audit()
    latest_cores()
    operations()
    write("restoration.json", inspect(Path("C:/pm-wdg-c5-restore.json")))
