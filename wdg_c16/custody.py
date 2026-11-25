"""Read-only operational and parent publication receipts."""
import argparse
import contextlib
import json
from hashlib import sha256
from pathlib import Path

from wdg01a.common import check, encode
from wdg01a import operational_audit
from wdg_c15.verify import archive


EVIDENCE = Path(__file__).resolve().parent/"evidence"
BASE = "174e35afcf506ab9d02fefb8f1c852996b22725c"


def save(file, value):
    with file.open("xb") as out:
        out.write(encode(value)+b"\n")


def snapshot(side):
    run = operational_audit.run

    def local(*args):
        if args[0] == "kaggle":
            return "UNVERIFIED_LOCAL_EVIDENCE_ONLY"
        return run(*args)

    operational_audit.run = local
    with Path(f"C:/pm-wdg-c16-ops-{side}.json").open("x", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        operational_audit.main()


def records():
    a, b = [json.loads(Path(f"C:/pm-wdg-c16-ops-{s}.json").read_bytes()) for s in ("before", "after")]
    keys = ("refs", "operating_checkout", "current_cycle", "cursor", "roles", "quota", "research_memory",
            "ledger", "remote", "unknown_outcomes", "official_status", "protected", "publication")

    def schedule(d):
        return sorted((r["name"], r["state"] != "Disabled", r["repeat"], r["multiple_instances"])
                      for r in d["scheduler"])

    save(EVIDENCE/"operations.json", {"protected_identical": {k: a[k] == b[k] for k in keys},
         "schedule_identical": schedule(a) == schedule(b),
         "remote_intents_identical": a["leases"]["remote_intents"] == b["leases"]["remote_intents"],
         "lease_state_counts": [a["leases"]["states"], b["leases"]["states"]],
         "observed": {k: b[k] for k in keys}, "driver": b["driver"],
         "provider_requery": "NOT_EXECUTED", "operations_mutations": 0, "official_runs": 0})
    parent = archive(Path("C:/ProtoMind-01c15-c16-api-readback.zip"), BASE)
    check(parent["archive_sha256"] == "c2334325e56771a3ad20b8a06af50224959a00c0fc008bb24fb6e350f38dbbf0", "parent zip")
    save(EVIDENCE/"prior_custody.json", parent | {"api_redownload": True,
         "drive_id": "1SbtoVav4Iyyy0FJkqU72aCRT0u0UNsVM", "prior_science_reruns": 0})


def governance():
    a = json.loads(Path("C:/pm-wdg-c16-ops-before.json").read_bytes())
    common = Path("C:/Users/Home1/Downloads/# ProtoMind-Growth 공통 연구 관리 지침.txt")
    EVIDENCE.mkdir(exist_ok=True)
    save(EVIDENCE/"governance_readback.json", {"base": BASE, "governance": a["governance"],
         "P01_P18_read": True, "program": "AI-Edison external development", "branch": "development/wdg-01c16-sensory-transfer",
         "branch_initial_head": BASE, "research_state": a["driver"]["status"],
         "protected_asset_fingerprints": a["protected"],
         "common_instructions_sha256": sha256(common.read_bytes()).hexdigest(),
         "core_vs_external_origin": "EXTERNAL_METHOD_STUDY with experience-fitted donor transitions and interventional sensor correspondence",
         "next_falsifiable_question": "Do learned intervention relations improve world-to-world transfer beyond direct correspondence and strong same-budget baselines?",
         "external_core_runs": 0, "official_runs": 0})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("before", "after", "records", "governance"))
    side = p.parse_args().phase
    if side in ("before", "after"):
        snapshot(side)
    elif side == "records":
        records()
    else:
        governance()
