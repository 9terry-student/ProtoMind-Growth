"""Read-only SFK archive, source and resource audit."""
import hashlib
import json
from pathlib import Path
from statistics import mean
import subprocess
from zipfile import ZipFile

REPO = Path(__file__).resolve().parents[3]
SFK = REPO / "research/omega_v30_sfk_neon"
RESULTS = Path(__file__).resolve().parents[1] / "reports"
BASE = "1b8ed67b8cab08fdcd45de53e932391695a7b916"
ARCHIVES = ("SFK_SOURCE_INPUTS.zip", "SFK_CPU_DEV.zip", "SFK_CHECKPOINTS.zip")
AUDIT_FILES = ("OMEGA_V30_SFK_DEV_CONTRACT.json", "TARGETS_FROZEN.json", "LIFECYCLE_CONTRACT.json",
               "FOLLOWUP_CONTRACT.json", "HANDOFF_CONTRACT.json", "RESEARCH_LEDGER_KO.md",
               "src/core_sfk.py", "src/run_sfk.py", "src/world_sfk.py", "src/life_sfk.py",
               "src/followup_sfk.py", "src/handoff_sfk.py", "reports/summary_sfk.json",
               "reports/v29_platform_parity.json", "reports/checkpoint_readback.json")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    manifest = json.loads((SFK / "SHA256_MANIFEST.json").read_bytes())
    counts = {}
    frozen = {}
    for name in ARCHIVES:
        payload = SFK / name
        assert sha(payload.read_bytes()) == manifest["files"][name]["sha256"]
        with ZipFile(payload) as archive:
            digest = {k: sha(archive.read(k)) for k in archive.namelist()}
            assert digest == manifest["archive_members"][name]
            counts[name] = len(digest)
            if name == ARCHIVES[0]:
                for member in archive.namelist():
                    _, address, path = member.split("/", 2)
                    data = archive.read(member)
                    assert sha(data) == address
                    local = REPO / path
                    assert data.replace(b"\r\n", b"\n") == local.read_bytes().replace(b"\r\n", b"\n"), member
                    frozen[path] = address
    review = {}
    for path in AUDIT_FILES:
        blob = subprocess.check_output(["git", "show", f"{BASE}:research/omega_v30_sfk_neon/{path}"], cwd=REPO)
        checkout = (SFK / path).read_bytes()
        assert blob.replace(b"\r\n", b"\n") == checkout.replace(b"\r\n", b"\n")
        assert sha(blob.replace(b"\r\n", b"\n")) == manifest["files"][path]["sha256_lf"]
        review[path] = sha(blob.replace(b"\r\n", b"\n"))
    effects, latency, negative = {}, {}, {}
    with ZipFile(SFK / ARCHIVES[1]) as archive:
        load = lambda key: [json.loads(archive.read(n)) for n in archive.namelist()
                            if n.startswith("runs/" + key + "/") and "__" in n]
        for r in load("sfkRep001"):
            family = r["family"]
            a = r["arms"]
            delta = [x["common_real"]["nll"]-y["common_real"]["nll"] for x,y in
                     zip(a["Blocked"]["curve"][:8], a["PredictiveState"]["curve"][:8])]
            effects.setdefault(family, {})[r["root"]] = {"effect":mean(delta),
                "source":r["parents"]["predictive"]["source_transitions"],
                "warm_source":r["parents"]["WarmGRU"]["source_transitions"],
                "parent_cpu":a["PredictiveState"]["training_parent_call_cpu_seconds"],
                "cached_bytes":a["PredictiveState"]["parent_feature_cache_bytes"], "blocked_b0":a["Blocked"]["curve"][0]["common_real"]["nll"], "blocked_b7":a["Blocked"]["curve"][7]["common_real"]["nll"], "real_b7":a["PredictiveState"]["curve"][7]["common_real"]["nll"]}
        for r in load("sfkLatency002"):
            latency.setdefault(r["family"], {})[r["root"]] = {
                a: {"actual_updates": row["candidate_updates"], "age": row["restricted_age"],
                    "certified": row["certified"], "CPU":row["training_cpu_seconds"],
                    "eligible_future_train_transitions":8*48*row["restricted_age"],
                    "fresh_certification_transitions":12*48*row["restricted_age"]}
                for a,row in r["arms"].items()
            }
        for r in load("sfkLife001"):
            if r["family"] in ("SFK_strict_null_dev","SFK_mixed_dev"):
                negative.setdefault(r["family"], {})[r["root"]] = {
                    arm: {"attempted": row["attempts"], "certified": row["certificates"]}
                    for arm,row in r["arms"].items()
                }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "v30_audit.json").write_text(json.dumps({
        "base":BASE, "archive_members":counts,"frozen_inputs":frozen,"reviewed_normalized_git_blobs":review,
        "replication":effects,"latency":latency,"negative":negative}, indent=2)+"\n", encoding="utf-8")
    print(counts)


if __name__ == "__main__":
    main()
