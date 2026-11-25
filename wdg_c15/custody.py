"""Read-only operational and parent publication receipts."""
import argparse
import contextlib
import json
from hashlib import sha256
from pathlib import Path

from wdg01a.common import check, encode
from wdg01a import operational_audit
from wdg_c14.verify import archive


EVIDENCE = Path(__file__).resolve().parent/"evidence"
BASE = "b7987abde2531d43cdeba2608c2435babf266718"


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
    with Path(f"C:/pm-wdg-c15-ops-{side}.json").open("x", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        operational_audit.main()


def records():
    a, b = [json.loads(Path(f"C:/pm-wdg-c15-ops-{s}.json").read_bytes()) for s in ("before", "after")]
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
    parent = archive(Path("C:/ProtoMind-01c14-c15-api-readback.zip"), BASE)
    check(parent["archive_sha256"] == "9091d08389d29a59467781ed8a3846482b15194a2ef4a9d7fb8a4e336d5f674a", "parent zip")
    save(EVIDENCE/"prior_custody.json", parent | {"api_redownload": True,
         "drive_id": "1S-Vyt256CEQ1_Q9qIZB9nCdsWNYUrey1", "prior_science_reruns": 0})


def governance():
    a = json.loads(Path("C:/pm-wdg-c15-ops-before.json").read_bytes())
    common = Path("C:/Users/Home1/Downloads/# ProtoMind-Growth 공통 연구 관리 지침.txt")
    EVIDENCE.mkdir(exist_ok=True)
    save(EVIDENCE/"governance_readback.json", {"base": BASE, "governance": a["governance"],
         "P01_P18_read": True, "program": "AI-Edison external development", "branch": "development/wdg-01c15-selective-revision",
         "branch_initial_head": BASE, "research_state": a["driver"]["status"],
         "protected_asset_fingerprints": a["protected"],
         "common_instructions_sha256": sha256(common.read_bytes()).hexdigest(),
         "core_vs_external_origin": "EXTERNAL_METHOD_STUDY with experience-fitted transition edits and scoped residuals",
         "next_falsifiable_question": "Can paired prospective intervention evidence distinguish local interaction, changed primitives and unchanged dynamics, and preserve action accuracy?",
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
