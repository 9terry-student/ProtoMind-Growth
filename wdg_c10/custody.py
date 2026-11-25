"""Read-only provenance, upstream archives and live operations comparison."""
import json
from hashlib import sha256
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile
from wdg_c8.audit import check_archive
from wdg_c9.verify_archive import inspect

HERE=Path(__file__).resolve().parent
OUT=HERE/"evidence"
PARENT="09a31d4729a13a5f3d9ff9bb7481579f7eaa3655"
H_HEAD="2a27039733e415ebbc71de6a956988fc26607595"
H_DATA="6333249df351569d20da2d81f3dc9cf983259458"
H_CODE="e754d27172e83aba629d1949c61a315342bcf192"
Q_HEAD="835bdf37102faee58c73faba35d2b7e9a206bcee"
Q_CODE="66e92acf281a8a27d6ff4a8bf0766e36c38920de"

def h(b):
    return sha256(b).hexdigest()

def git(*command):
    return subprocess.check_output(["git",*command],cwd=HERE.parent)

def load(path):
    return json.loads(path.read_bytes())

def blob(commit,path):
    return git("show",commit+":"+path)

def save(name,data):
    with (OUT/name).open("x",encoding="utf-8",newline="\n") as f:
        json.dump(data,f,ensure_ascii=False,indent=2)
        f.write("\n")

def prior():
    p=Path("C:/ProtoMind-01c9-c10-api-readback.zip")
    verified=inspect(p)
    assert verified["archive_sha256"]=="2c98ba2885ef69cd99453d0f55ec162d23211e41604f10b01a4f71818ba2ea4c"
    with ZipFile(p) as z:
        names=[n for n in z.namelist() if not n.endswith("/")]
        for n in names:
            assert blob(PARENT,n)==z.read(n),n
    save("prior_custody.json",verified|{"git_entries_compared":len(names),"parent":PARENT,
              "raw_drive_api_readback":True,"existing_state_execution":"NOT_EXECUTED",
              "01c9_receipt":"15pbyRBA_oLsEU7MxOdPLtXkHDtoAeJIs"})

def profile():
    names={n.removeprefix("refs/heads/"):v for v,n in
           (s.split() for s in git("ls-remote","--heads","origin").decode().splitlines())}
    refs={n:v for n,v in names.items() if re.search(r"h01[2-9]|inquiry-0(19|2[0-9])|antigravity-autonomous",n,re.I)}
    hdir="p18_discovery_core_h013/"
    qdir="inquiry_019/"
    hdata=json.loads(blob(H_HEAD,hdir+"evidence/PUBLICATION_RECEIPT.json"))
    assert hdata["study_verification"]["frozen_execution_fingerprint"]=="2ea4419455cb8934caed57f7a3bbc5a91b797e77e5a71c683e600c431351f178"
    matches={k:h(blob(H_HEAD,k))==v["sha256"] for k,v in hdata["key_files_sha256"].items()}
    assert all(matches.values()),matches
    qdata=json.loads(blob(Q_HEAD,qdir+"scientific_status.json"))
    assert qdata["precommit"]==Q_CODE
    c={
        "h013":{"final":H_HEAD,"raw_data_commit":H_DATA,"execution_code_anchor":H_CODE,
                "execution_fingerprint":hdata["study_verification"]["frozen_execution_fingerprint"],
                "verified_git_receipt_files":matches,"scientific_status":hdata["scientific_status"],
                "prior_own_results":hdata["study_verification"],"native_full_local_test":"NOT_EXECUTED"},
        "q019":{"final":Q_HEAD,"frozen_code":Q_CODE,"scientific_status":qdata["verdict"],
                "prior_own_results":qdata,"native_full_local_test":"NOT_EXECUTED"},
    }
    for key,did,wanted in (
        ("h013","1SfOg6ivo4aC7meLcwyNKKefPNYzJa5R_","7c1313631fb99d8d3ff6bb3b37aaf81efd29d4f91af8daf58ce42407d592e8c9"),
        ("q019","1lAtY7Q4hEcWkwC42OK_bfYim91bKM_6z","d489f01f56ef9638ae447db690d3a274c2bf8f161a4b3c5c9b39dd48ae40e55e")):
        p=Path(f"C:/pm-wdg-c10-upstream-{key}.zip")
        doc={"drive_id":did}
        if p.is_file():
            with ZipFile(p) as z:
                manifest=next(name for name in z.namelist() if name.endswith("SHA256_MANIFEST.json"))
            doc.update(check_archive(p,wanted,manifest))
        else:
            doc["fresh_api_readback"]="UNVERIFIED"
        c[key]["archive"]=doc
    save("candidate_audit.json",{"latest_remote_refs":refs,"candidates":c,
          "operator_and_track_worktrees_written":False,"handoff_ack":"UNVERIFIED"})

def ops():
    a,b=[load(Path(f"C:/pm-wdg-c10-ops-{x}.json")) for x in ("before","after")]
    fields=("refs","operating_checkout","current_cycle","cursor","roles","quota","research_memory","ledger","remote",
            "unknown_outcomes","official_status","protected","publication")
    same={k:a[k]==b[k] for k in fields}
    def s(doc):
        return [{k:v[k] for k in ("name","repeat","multiple_instances")} | {"enabled":v["state"]!="Disabled"}
                for v in doc["scheduler"]]
    g=b["governance"]
    for name,v in g["read_files"].items():
        assert h(blob(g["head"],name))==v["sha256"],name
    mem={"path":"pm_autonomous/core.py","head":b["operating_checkout"]["head"]}
    src=blob(mem["head"],mem["path"])
    assert b"class ResearchMemory" in src
    mem["sha256"]=h(src)
    save("governance_readback.json",{"frozen_docs":g,"P01_to_P18_read":[f"P{i:02d}" for i in range(1,19)],
        "research_memory":mem,"origin":"EXTERNAL_RESEARCH_AGENT","conflict":"NONE_OBSERVED",
        "next_falsifier":"Do previous program contents enable decisions in unseen compositions at the same observation budget?",
        "base":PARENT,"track":"AI-Edison"})
    save("operations.json",{"timestamps_utc":[a["finished_utc"],b["finished_utc"]],"unchanged":same,
        "protection_status":{k:b[k] for k in fields},"schedules_unchanged":s(a)==s(b),
        "leases_before":a["leases"],"leases_after":b["leases"],"remote_intents_unchanged":a["leases"]["remote_intents"]==b["leases"]["remote_intents"],
        "driver_after":b["driver"],"operation_writes_from_c10":0,"new_kaggle_submissions":0,
        "official_seed_draws":0,"official_confirmation_runs":0,
        "operating_recovery":"BLOCKED_NO_VERIFIED_REPLAY"})

if __name__=="__main__":
    import sys
    {"prior":prior,"profile":profile,"ops":ops}[sys.argv[1]]()
