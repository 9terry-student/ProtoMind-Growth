
"""Source and custody audit with read-only operational evidence."""
from hashlib import sha256
import json
from datetime import datetime
import sqlite3
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
DST=HERE/"evidence"
PARENT="f936aacbaf9bf222ba54713ac92f68260870f0a6"
H_DATA="facd15c3052b960122840b802224c9e0932aae46"
H_FINAL="fde24d80338ce6c8d9fb430e63dcc12c720391cc"
ARCHIVES={
    "h010":("1XH5t21NgunfTjYHHyhVTY-0DVBmahpSI","ca6f0a694b55f99ac7dbe9a4d5576fb4868d1f8c76d1eb265b925420d33c4e12"),
    "q009":("1jx2Lobv1deU8u_ZA27HEjMJe4EwQRZCM","cc7896f180a7a87847bc51218f77d22dc437eb2dbde20ea67abd84392b61f0a2"),
    "q010":("1XF_CETPtcbSa8t3XbtuUtPktD7UTk4tS","fba1434a662ea0823c7db90baf1be21adbafc15b9d4b814e831b1f89ea08f291"),
    "q014":("1fYJz-t3q7ideSUz05w0cLe1z18iQB2P5","d132ac4f5ee50029d0d315fda731eb71f0541aee90e4a02e161aef505cc50de3"),
    "q015":("1zwhO1UpJeoRF4DiQ9-JTtOHd7ljJOZ8z","0baf0f4647aed76228c1eaf264320f2217eedd7eb14065baac6529891371b66f"),
}


def h(raw):
    return sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes().decode("utf-8-sig"))


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT)


def save(name,result):
    with (DST/name).open("x",encoding="utf-8",newline="\n") as out:
        json.dump(result,out,indent=2,ensure_ascii=False)
        out.write("\n")


def custody():
    z7=Path("C:/ProtoMind-WDG-01c6-f936aacb-c7-readback.zip")
    from wdg_c6.verify_archive import inspect
    previous=inspect(z7)
    assert previous["archive_sha256"]=="b642a6471c3921ada0a7dbd99e2b125c945720303f12f408d4126d468efa32e5"
    with ZipFile(z7) as z:
        m=json.loads(z.read("wdg_c6/evidence/MANIFEST.json"))["sha256"]
        for p,d in m.items():
            assert h(git("show",PARENT+":"+p))==d,p
    out={}
    for key,(file,expected) in ARCHIVES.items():
        p=Path(f"C:/wdg-c7-upstream-{key}.zip")
        raw=p.read_bytes()
        assert h(raw)==expected,key
        with ZipFile(p) as z:
            assert z.testzip() is None
            name="ARCHIVE_SHA256_MANIFEST.json" if key=="h010" else "SHA256_MANIFEST.json"
            root=json.loads(z.read(name))
            entries=root.get("sha256_by_entry",root.get("files",root))
            for member,descriptor in entries.items():
                actual=h(z.read(member))
                expected_item=descriptor if isinstance(descriptor,str) else descriptor["sha256"]
                assert actual==expected_item,(key,member)
            assert set(entries)=={n for n in z.namelist() if not n.endswith("/")} - {name}
        out[key]={"drive_id":file,"bytes":len(raw),"archive_sha256":expected,
                  "verified_entries":len(entries),"downloaded_via_api":True,"scientific_replay":False}
    save("prior_custody.json",{"wdg01c6":{**previous,"commit":PARENT,"drive_id":"1BKU9BkiqR4fa9S6pZ20MZScqldvRiqkJ",
           "verified_against_git":True},"upstream":out,"prior_experiments_reexecuted":False})


def operations():
    a,b=(read(Path(f"C:/pm-wdg-c7-ops-{k}.json")) for k in ("before","after"))
    keys=("refs","operating_checkout","current_cycle","cursor","roles","quota","research_memory",
          "ledger","remote","unknown_outcomes","official_status","protected","publication")
    eq={k:a[k]==b[k] for k in keys}
    assert all(eq.values()),eq
    assert a["leases"]["remote_intents"]==b["leases"]["remote_intents"]
    lease_db=Path("C:/pm-ag-workspace/broker/ledger/leases.sqlite")
    timestamps=[datetime.fromisoformat(x["finished_utc"]).timestamp() for x in (a,b)]
    with sqlite3.connect(lease_db.as_uri()+"?mode=ro",uri=True) as connection:
        new=connection.execute("SELECT id,resource,agent_id,state,created,actual FROM leases WHERE created>? AND created<=? ORDER BY created",timestamps).fetchall()
    assert all(x[3]=="RELEASED" and x[2].startswith(("antigravity-track-b","codex-track-b")) for x in new),new
    def schedule(x):
        return [{k:r[k] for k in ("name","repeat","multiple_instances")}|{"enabled":r["state"]!="Disabled"}
                for r in x["scheduler"]]
    assert schedule(a)==schedule(b)
    save("operations.json",{"start_utc":a["started_utc"],"end_utc":b["finished_utc"],
         "protected_fields_unchanged":eq, "schedule_unchanged":True,
         "official_observation":{k:b[k] for k in keys},"driver_status":b["driver"]["status"],
         "driver_reason":b["driver"]["reason"],"development_operational_writes":0,
         "lease_counts_before_and_after":[a["leases"],b["leases"]],"external_concurrent_leases":new})
    g=b["governance"]
    for p, meta in g["read_files"].items():
        assert h(git("show",g["head"]+":"+p))==meta["sha256"]
    src=b["operating_checkout"]["head"]
    contract={p:h(git("show",src+":"+p)) for p in (
        "pm_autonomous/core.py","pm_autonomous/research_runner.py","pm_autonomous/providers/kaggle_adapter.py")}
    save("governance_readback.json",{**g,"constitution_principles":[f"P{i:02}" for i in range(1,19)],
           "operations_code_sha256":contract,"parent_commit":PARENT,
           "worktree_track":"AI-Edison","next_falsifier":"F2 sealed independent candidate approval",
           "authority_conflict":"NONE_OBSERVED","origin":"EXTERNAL_RESEARCH_AGENT"})


def candidates():
    heads={ref.removeprefix("refs/heads/"):commit for commit,ref in
           (l.split() for l in git("ls-remote","--heads","origin").decode().splitlines())}
    relevant={k:v for k,v in heads.items() if re.search(
        r"p18[-\w]*h(?:00[89]|01\d)|inquiry-0(?:0[89]|1\d)",k,re.I)}
    results={}
    for branch,commit in relevant.items():
        try:
            paths=git("ls-tree","-r","--name-only",commit).decode().splitlines()
        except subprocess.CalledProcessError:
            results[branch]={"head":commit,"status":"REMOTE_HEAD_ONLY"}
            continue
        if "inquiry" in branch:
            m=re.search(r"inquiry-(\d+)",branch)
            base="inquiry_"+m[1]+"/"
            status_path=base+"scientific_status.json"
            status=json.loads(git("show",commit+":"+status_path)) if status_path in paths else {}
            declared={k:status[k] for k in ("source_commit","code_commit","scientific_status","confirmation","independent_worlds")
                      if k in status}
            docs=[p for p in paths if p.startswith(base) and p.rsplit("/",1)[-1]
                  in ("scientific_status.json","CONTRACT_KO.md","contract.json","REPORT_KO.md","DRIVE_RECEIPT.json","HANDOFF_KO.md")]
            pin=declared.get("source_commit",declared.get("code_commit"))
        else:
            m=re.search(r"h(\d{3})",branch)
            base="p18_wdg02_h"+m[1]+"/"
            docs=[p for p in paths if p.startswith(base) and (p.endswith(("DEV_REPORT_KO.md",
                   "ARCHITECTURE_DECISION_KO.md","PROTOCOL.json","PUBLICATION_RECEIPT.json","H010_CAUSAL_REUSE_ANALYSIS.json")))]
            declared={"scientific_status":"DEVELOPMENT_ONLY / SCIENTIFIC_HOLD"} if docs else {}
            pin=H_DATA if m[1]=="010" else None
        fingerprints={p:h(git("show",commit+":"+p)) for p in docs}
        execution=[p for p in paths if p.startswith(base) and p.rsplit("/",1)[-1] in ("core.py","policy.py","study.py","models.py","core_worker.py")]
        entry={"remote_head":commit,"declared":declared,"reports_and_contract_sha256":fingerprints,
               "pinned_execution_commit":pin, "native_execution_sha256":{k:h(git("show",commit+":"+k)) for k in execution}}
        if pin:
            entry["sources_equal_pin"]={k:git("show",pin+":"+k)==git("show",commit+":"+k) for k in execution}
        entry["old_wdg_handoff_reference_files"]=[p for p in docs if re.search(
            rb"\bf936aacb|\bwdg[-_ ]01c6\b|\ba8a065ec",git("show",commit+":"+p),re.I)]
        results[branch]=entry
    save("candidate_audit.json",{"profiles":results,
          "h011_remote_candidate":any(re.search(r"p18[-\w]*h01[1-9]",k,re.I) for k in relevant),
          "h010_data_commit":H_DATA,"h010_publication_commit":H_FINAL,
          "native_01c7_panels":["Inquiry-010","P18 H010"],
          "handoff":{"status":"HANDOFF_CREATED","delivered":"UNVERIFIED","acknowledged":"UNVERIFIED",
                     "adoption":"UNVERIFIED","implementation":"UNVERIFIED","independent_improvement":"UNVERIFIED"}})


if __name__=="__main__":
    custody()
    operations()
    candidates()
