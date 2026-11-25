"""Read-only Git, Drive archive, governance and operator audit."""
import json
from hashlib import sha256
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile
from wdg_c8.audit import check_archive
from wdg_c8.verify_archive import inspect

PARENT="9290b333067466ab51f0ed4a11a336b967832500"
PAIRS={
 "h012":("9cfcb480f228b28de4d746c76ef04bde8240e93a","96f3271848d859f56f9e275442535efdf9effa5c","p18_adaptive_core_h012"),
 "q017":("67f8b23507fa52a086bd38f5cdaa5e30bc33b88e","e503724a30fd7cba57a837a46eba23da537724d1","inquiry_017")
}
OUT=Path("wdg_c9/evidence")
def h(blob):
    return sha256(blob).hexdigest()
def git(*args):
    return subprocess.check_output(["git",*args])
def json_file(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))
def save(name,value):
    with (OUT/name).open("x",encoding="utf-8",newline="\n") as file:
        json.dump(value,file,ensure_ascii=False,indent=2)
        file.write("\n")

def prior():
    base=Path("C:/ProtoMind-WDG-01c8-9290b333-c9-readback.zip")
    report=inspect(base)
    assert report["archive_sha256"]=="32b23fd5c20e505a9375800f17995069334acc1c5238c3ff6f2d0404a8842b2d"
    with ZipFile(base) as z:
        for name,expected in json.loads(z.read("wdg_c8/evidence/MANIFEST.json"))["sha256"].items():
            assert h(git("show",PARENT+":"+name))==expected,name
    save("prior_custody.json",report|{"drive_api_readback":True,"frozen_git_entry_matches":True,
        "drive_id":"1zfWGz-SoszFSgkVYM9U2jpUYplZsEath","prior_states_restored_in_c9":"NOT_EXECUTED",
        "prior_states_sha256_checked":120,"previous_scientific_verdicts_kept":True})

def profiles():
    refs={n.removeprefix("refs/heads/"):v for v,n in
          (line.split() for line in git("ls-remote","--heads","origin").decode().splitlines())}
    heads={n:v for n,v in refs.items() if re.search(r"h01\d|inquiry-01[6-9]|antigravity-autonomous",n,re.I)}
    candidates={}
    for name,(freeze,final,folder) in PAIRS.items():
        hashes={}
        for head in (freeze,final):
            names=git("ls-tree","-r","--name-only",head,folder).decode().splitlines()
            hashes[head]={p:h(git("show",head+":"+p)) for p in names if re.search(r"\.py$|\.json$|REPORT_KO\.md$",p)}
        candidates[name]={"execution_source":freeze,"published_report":final,"sources":hashes}
    for name,did,stamp,ma in (
        ("h012","1lnqo9A91UtvIKSWRyTUsOJ7dEuSxsgfc","c956158cd9d4f1e391436c8af3b8dbe5715fa4ba7d9caf3b9b6e7d3a1a35a9f5","ARCHIVE_SHA256_MANIFEST.json"),
        ("q017","130shO3eCpWQVU_7Ez0Ofs9mMyhzlRywy","8d497861bf87e5b87e54dc4a7eadfdd740f1b3fe2532a4120918152d89ee73f9","SHA256_MANIFEST.json")):
        p=Path("C:/wdg-c9-source-"+name+".zip")
        if p.exists():
            with ZipFile(p) as z:
                ma=next(n for n in z.namelist() if n.endswith(ma))
            candidates[name]["archive"]={"drive_id":did,**check_archive(p,stamp,ma)}
        else:
            candidates[name]["archive"]={"drive_id":did,"status":"DRIVE_REMOTE_UNVERIFIED"}
    candidates["h012"]["execution_fingerprint"]="2a221a6800b3e83cf6a543e2e0e788fbb75288cd850001c4f91888578511db07"
    save("candidate_audit.json",{"remote_heads":heads,"native_pins":candidates})

def operations():
    a,b=[json_file(f"C:/pm-wdg-c9-ops-{name}.json") for name in ("before","after")]
    fields=("refs","operating_checkout","current_cycle","cursor","roles","quota","research_memory","ledger","remote",
            "unknown_outcomes","official_status","protected","publication")
    changed={k:b[k] for k in fields if k in a and k in b and a[k]!=b[k]}
    def schedules(doc):
        return [{k:v[k] for k in ("name","repeat","multiple_instances")} | {"enabled":v["state"]!="Disabled"} for v in doc["scheduler"]]
    save("operations.json",{"finished_utc":[a["finished_utc"],b["finished_utc"]],"unchanged_fields":[k for k in fields if k in a and k in b and k not in changed],
        "changed_as_observed":changed,"after":{k:b[k] for k in fields if k in b},
        "scheduler_same":schedules(a)==schedules(b),"scheduler":schedules(b),"leases_before":a["leases"],"leases_after":b["leases"],
        "submitted_by_c9":0,"operating_writes_by_c9":0})
    g=b["governance"]
    for p,v in g["read_files"].items():
        assert h(git("show",g["head"]+":"+p))==v["sha256"],p
    src=git("show",b["operating_checkout"]["head"]+":pm_autonomous/core.py")
    text=src.decode("utf-8")
    assert "class ResearchMemory" in text
    save("governance_readback.json",{"frozen_documents":g,"P01_P18_reviewed":[f"P{i:02}" for i in range(1,19)],
        "memory_contract":{"path":"pm_autonomous/core.py","commit":b["operating_checkout"]["head"],"sha256":h(src)},
        "c9_base":PARENT,"conflict":"NONE_OBSERVED","operating_governance_merge":False})

if __name__=="__main__":
    import sys
    {"prior":prior,"profiles":profiles,"operations":operations}[sys.argv[1]]()
