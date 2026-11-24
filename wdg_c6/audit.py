
"""Collect fixed-source, operations, and archival provenance without writing upstream."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DST = HERE/"evidence"
CITES = {
    "wdg_c3": "386e58aa2416fae92705a2a2a30e4f52c21530b6",
    "wdg_c4": "2dbbfbc84f41ff0382d4aef354faa1f6f603e2a3",
    "wdg_c5": "a8a065ecc7f5da233d3c54ac9635b110592dd0cf",
}
DRIVE = {
    "wdg_c3": ("1VShtWXKpqZq5vzergQSbZXG56ddqX19Z", "C:/ProtoMind-WDG-01c3-386e58aa-readback.zip"),
    "wdg_c4": ("1OqeFkFwDDakCeO2NYEs9X9ty3mZAqu3U", "C:/ProtoMind-WDG-01c4-2dbbfbc8-c5-independent-readback.zip"),
    "wdg_c5": ("1XnANf6aDArd4tp06N3B0-s_5TZ5uAure", "C:/ProtoMind-WDG-01c5-a8a065ec-c6-readback.zip")
}


def fingerprint(raw):
    return sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes().decode("utf-8-sig"))


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT)


def save(name, payload):
    with (DST/name).open("xb") as f:
        f.write((json.dumps(payload,ensure_ascii=False,indent=2)+"\n").encode())


def prior_archives():
    out = {}
    for sub, commit in CITES.items():
        did, p = DRIVE[sub]
        zpath = Path(p)
        meta_path = f"{sub}/evidence/MANIFEST.json"
        manifest = read(ROOT/meta_path)["sha256"]
        with ZipFile(zpath) as z:
            assert z.testzip() is None
            assert json.loads(z.read(meta_path))["sha256"]==manifest
            for name, h in manifest.items():
                assert fingerprint(z.read(name)) == fingerprint((ROOT/name).read_bytes()) == h, name
                if sub=="wdg_c5":
                    assert fingerprint(git("show",commit+":"+name))==h, name
            if sub == "wdg_c4":
                states = read(ROOT/sub/"evidence/state_custody.json")
                for r in states:
                    a = gzip.decompress(z.read(f"{sub}/evidence/"+r["archive"]))
                    assert fingerprint(a)==r["raw_binary_sha256"] and len(a)==r["raw_bytes"]
            elif sub=="wdg_c5":
                states = read(ROOT/sub/"evidence/state_custody.json").values()
                for r in states:
                    a = gzip.decompress(z.read(f"{sub}/evidence/"+r["path"]))
                    assert fingerprint(a)==r["sha256"] and len(a)==r["bytes"]
            else:
                states = []
        out[sub] = {"commit":commit,"drive_id":did,"remote_metadata_observed_this_cycle":True,
                    "api_download_this_cycle":sub=="wdg_c5","path_uses_prior_api_readback":sub!="wdg_c5",
                    "zip_sha256":fingerprint(zpath.read_bytes()),"zip_bytes":zpath.stat().st_size,
                    "manifest_entries":len(manifest),"raw_state_count":len(states),
                    "old_experiment_reexecution":False}
    save("prior_custody.json",out)
    cases = read(HERE/"knowledge.json")
    indexed = []
    for case in cases:
        path = case["path"]
        commit = CITES[path.split("/")[0]]
        h = fingerprint(git("show",commit+":"+path))
        assert h==fingerprint((ROOT/path).read_bytes())
        indexed.append({"id":case["id"],"path":path,"commit":commit,"sha256":h,"relations":case["links"]})
    save("knowledge_provenance.json",{"records":indexed,"learning_origin":"EXTERNAL_RESEARCH_AGENT",
         "upstream_inquiry_fixed":"968c993545a4a1676822751edb4f189261b08c6f",
         "upstream_inquiry_result":"7ca598399b1be4b22449325747715f07009b26ad",
         "operating_research_memory_modified":False})


def current_state():
    paths = [Path(f"C:/pm-wdg-c6-ops-{when}.json") for when in ("before","after")]
    first, last = map(read,paths)
    stable = ("refs","operating_checkout","current_cycle","cursor","roles","quota","research_memory",
              "ledger","leases","remote","unknown_outcomes","official_status","protected","publication",
              "state_generation_unchanged_during_capture")
    checks = {k:first[k]==last[k] for k in stable}
    assert all(checks.values()), checks
    schedule = lambda r: [{k:x[k] for k in ("name","repeat","multiple_instances")}
                         | {"enabled":x["state"]!="Disabled"} for x in r["scheduler"]]
    assert schedule(first)==schedule(last)
    save("operations.json",{"capture_times":[first["started_utc"],last["finished_utc"]],
         "snapshot_sha256":{p.name:fingerprint(p.read_bytes()) for p in paths},"identical_protected_fields":checks,
         "last_protected_fields":{k:last[k] for k in stable},"driver":last["driver"],"scheduler":last["scheduler"],
         "schedule_unchanged":True, "active_processes":last["active_processes_during_capture"],
         "development_operational_writes":0,"kaggle_submissions":0})
    g = last["governance"]
    ref = g["head"]
    for p, d in g["read_files"].items():
        text = git("show",ref+":"+p)
        assert fingerprint(text)==d["sha256"], p
        if p=="docs/RESEARCH_CONSTITUTION.md":
            assert all(f"P{i:02}" in text.decode("utf-8") for i in range(1,19))
    contract_files = ["pm_autonomous/core.py", "pm_autonomous/providers/kaggle_adapter.py", "pm_autonomous/research_runner.py"]
    contracts = {f:fingerprint(git("show",last["operating_checkout"]["head"]+":"+f)) for f in contract_files}
    save("governance_readback.json",{**g,"development_parent":CITES["wdg_c5"],"track":"AI-Edison",
        "constitution_principles":[f"P{i:02}" for i in range(1,19)],"operating_contract_files":contracts,
        "governing_conflict":"NONE_OBSERVED","origin":"EXTERNAL_RESEARCH_AGENT","readback":"wdg_c6/GOVERNANCE_READBACK_KO.md"})


def successors():
    heads = {r.removeprefix("refs/heads/"):v for v,r in
             (line.split() for line in git("ls-remote","--heads","origin").decode().splitlines())}
    newer = {r:v for r,v in heads.items() if re.search(r"h00[89]|h0[1-9]\d|inquiry-00[89]|inquiry-0[1-9]\d",r,re.I)}
    observed = {k:heads[k] for k in ("research/ag-p18-h007-structural-growth",
                                  "development/track-b-inquiry-007-20261124",
                                  "research/ag-blind-compositional-v1010","research/antigravity-autonomous")}
    old_handoffs = {}
    for phase, ref in CITES.items():
        for track in ("P18","TRACK_B"):
            path = f"{phase}/HANDOFF_{track}_KO.md"
            old_handoffs[path] = {"commit":ref,"sha256":fingerprint(git("show",ref+":"+path))}
    for k in ("research/ag-p18-h007-structural-growth","development/track-b-inquiry-007-20261124"):
        target = observed[k]
        evidence = subprocess.run(["git","grep","-in","-E","386e58aa|2dbbfbc8|a8a065ec|wdg-01c[345]",target,"--"],
                                  cwd=ROOT,capture_output=True,check=False)
        assert evidence.returncode in (0,1)
        observed[k+" explicit handoff refs"] = evidence.stdout.decode().splitlines()
    save("handoff_audit.json",{"heads":observed,"candidate_refs":newer,"candidate_status":
         "CANDIDATE_NOT_READY" if not newer else "ADDITIONAL_READONLY_REVIEW_REQUIRED","old_handoff_refs":old_handoffs,
         "status":{k:("HANDOFF_CREATED" if k=="created" else "UNVERIFIED") for k in
                   ("created","delivered","acknowledged","hypothesis_adopted","implementation_confirmed",
                    "independent_improvement_verified")}})


if __name__ == "__main__":
    prior_archives()
    current_state()
    successors()
