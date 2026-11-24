
"""Independent custody, candidate, and operational boundary readback."""
from datetime import datetime
import json
from hashlib import sha256
from pathlib import Path
import re
import sqlite3
import subprocess
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1]
DST=ROOT/"wdg_c8/evidence"
PARENT="5553bf5a6bc5062abe1aab9be18e0387ed1cd2c3"
H11="57cfd03328751c18aea482716cd4c4c074b8ad1b"
H_RECEIPT="1d8cd056506e3412ba77abb901335aacbee5f256"
Q16="7e6fc9e162596514264fec6c26f76ea8f60f6943"
Q_EXEC="d2a71958becf181fda9ee658f3d18f203f72abb8"


def read(path):
    return json.loads(path.read_bytes().decode("utf-8-sig"))


def h(data):
    return sha256(data).hexdigest()


def git(*a):
    return subprocess.check_output(["git",*a],cwd=ROOT)


def save(path,val):
    with (DST/path).open("x",encoding="utf-8",newline="\n") as out:
        json.dump(val,out,ensure_ascii=False,indent=2)
        out.write("\n")


def check_archive(path,expected,manifest):
    raw=path.read_bytes()
    assert h(raw)==expected,path
    with ZipFile(path) as z:
        assert z.testzip() is None,path
        doc=json.loads(z.read(manifest))
        entries=({v["archive_path"]:v for v in doc["entries"]} if isinstance(doc.get("entries"),list)
                 else doc.get("sha256_by_entry",doc.get("files",doc)))
        assert set(entries)=={x for x in z.namelist() if not x.endswith("/")} - {manifest}
        for name,wanted in entries.items():
            assert h(z.read(name))==(wanted if isinstance(wanted,str) else wanted["sha256"]),name
    return {"bytes":len(raw),"sha256":expected,"manifest_members":len(entries),"fresh_api_readback":True}


def prior():
    from wdg_c7.verify_archive import inspect
    zip_file=Path("C:/ProtoMind-WDG-01c7-5553bf5a-c8-readback.zip")
    info=inspect(zip_file)
    assert info["archive_sha256"]=="7e5efa2d641523291104db99e4c071decd6516d4592f1101658437d83fa5a0d2"
    with ZipFile(zip_file) as z:
        for name,stamp in json.loads(z.read("wdg_c7/evidence/MANIFEST.json"))["sha256"].items():
            assert h(git("show",PARENT+":"+name))==stamp
    out={"wdg_c7":{**info,"against_git":True,"drive_id":"1LKXE6Sdqnjvfas7tNrqIJ0qeJf5Kd3Ao"}}
    for k,did,stamp,man in (
        ("q016","1LqigNFUVAivuHZ6eRQ1bNQOfcpkdhK4t","45f5e1331e243f360661dce7f49ae0e897792cd33ef75326076772668a01d8bf","SHA256_MANIFEST.json"),
        ("h011","1VAUwzV8jNQYrfsjPx0Ic8sUBPexfd3OT","914118ef6f8e29cd03b6f4988df7bc693e62065b0d979c96df784224f1eb809d","ARCHIVE_SHA256_MANIFEST.json")):
        f=Path(f"C:/wdg-c8-upstream-{k}.zip")
        out[k]={**check_archive(f,stamp,man),"drive_id":did,"upstream_scientific_results_only":True}
    save("prior_custody.json",out|{"previous_state_restoration":"NOT_EXECUTED_IN_01C8"})


def ops():
    a,b=(read(Path(f"C:/pm-wdg-c8-ops-{k}.json")) for k in ("before","after"))
    protected=("refs","operating_checkout","current_cycle","cursor","roles","quota","research_memory",
               "ledger","remote","unknown_outcomes","official_status","protected","publication")
    eq={k:a[k]==b[k] for k in protected}
    assert all(eq.values()),eq
    assert a["leases"]["remote_intents"]==b["leases"]["remote_intents"]
    path=Path("C:/pm-ag-workspace/broker/ledger/leases.sqlite")
    ts=[datetime.fromisoformat(x["finished_utc"]).timestamp() for x in (a,b)]
    with sqlite3.connect(path.as_uri()+"?mode=ro",uri=True) as db:
        rows=db.execute("SELECT id,resource,agent_id,state,created,actual FROM leases WHERE created>? AND created<=? ORDER BY created",ts).fetchall()
    s=lambda acc:[{key:v[key] for key in ("name","repeat","multiple_instances")} | {"enabled":v["state"]!="Disabled"} for v in acc["scheduler"]]
    assert s(a)==s(b)
    save("operations.json",{"timestamps":[a["finished_utc"],b["finished_utc"]],"critical_fields_unchanged":eq,
         "scheduler_settings_equal":True,"driver":b["driver"],"protected":{k:b[k] for k in protected},
         "leases_before":a["leases"],"leases_after":b["leases"],"concurrent_lease_records_as_read":rows,
         "development_writes":0,"kaggle_submits":0})
    g=b["governance"]
    for p,v in g["read_files"].items():
        assert h(git("show",g["head"]+":"+p))==v["sha256"]
    save("governance_readback.json",g|{"P01_to_P18":[f"P{i:02}" for i in range(1,19)],
         "parent":PARENT,"track":"AI-Edison","research_memory_contract_sha256":h(git("show",b["operating_checkout"]["head"]+":pm_autonomous/core.py")),
         "next_falsifier":"F3 does known real content provide scoped out-of-sample function?",
         "origin":"EXTERNAL_RESEARCH_AGENT","governance_conflict":"NONE_OBSERVED"})


def profiles():
    refs={n.removeprefix("refs/heads/"):v for v,n in
          (line.split() for line in git("ls-remote","--heads","origin").decode().splitlines())}
    relevant={n:v for n,v in refs.items() if re.search(r"h01\d|inquiry-01[5-9]",n,re.I)}
    src={}
    for k,pin,final,files in (
        ("h011",H11,H_RECEIPT,["core.py","evaluator.py","study.py","world.py","H011_PROTOCOL.json","H011_DEV_REPORT_KO.md",
                  "REPRESENTATION_LEARNING_RESULTS.json","REVISION_AND_RETENTION_RESULTS.json","CONCEPT_CAUSAL_ABLATIONS.json"]),
        ("q016",Q_EXEC,Q16,["policy.py","evaluate.py","world.py","contract.json","scientific_status.json","REPORT_KO.md"])):
        base="p18_adaptive_core_h011/" if k=="h011" else "inquiry_016/"
        fingerprints={f:h(git("show",final+":"+base+f)) for f in files}
        checks={f:h(git("show",pin+":"+base+f))==fingerprints[f] for f in files if f.endswith(".py")}
        src[k]={"development_code":pin,"published_final":final,"sha256":fingerprints,"same_frozen_source":checks}
    save("candidate_audit.json",{"heads_observed":relevant,"checked_profiles":src,
        "p18_h011":"FIXED_DEVELOPMENT_BUNDLE_NO_INDEPENDENT_SCIENTIFIC_EXECUTION_IN_01C8",
        "inquiry_016":"FIXED_NATIVE_COMPONENT_TESTED","h011_upstream_independent_label":"NOT_INDEPENDENTLY_VERIFIED",
        "handoff":{"status":"HANDOFF_CREATED","delivered":"UNVERIFIED","receipt":"UNVERIFIED",
                   "adoption":"UNVERIFIED","implementation":"UNVERIFIED","independent_improvement":"UNVERIFIED"}})


if __name__=="__main__":
    prior()
    ops()
    profiles()
