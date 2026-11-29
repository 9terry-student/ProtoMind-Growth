"""Check frozen AFI Git/Drive evidence without executing any historical roots."""
import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

AFI="64097909ddea52e0d0064c006a104104bd98679a"
DIR="research/omega_v41_afi_neon"
FILES=("OMEGA_V41_AFI_DEV_CONTRACT.json","CALIBRATION_LOCK.json","LIFETIME_DEV_CONTRACT.json",
       "MECHANISM_DEV_CONTRACT.json","core.py","world.py","main_study.py","formation.py",
       "lifetime.py","mechanism.py","process_audit.py","formation_audit.py","MATH_KO.md","RESEARCH_LEDGER_KO.md","RESULTS_KO.md")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("previous",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    receipt=json.loads((a.previous/"PUBLICATION_RECEIPT.json").read_bytes())
    local=a.previous/"readback"
    manifest=json.loads((local/"SHA256_MANIFEST.json").read_bytes())
    readback={row["name"]:row["sha256"] for row in receipt["drive"]["files"]}
    audit={}
    for name in ("AFI_SOURCE_REPORTS.zip","SHA256_MANIFEST.json","VERIFICATION.json"):
        content=(local/name).read_bytes()
        assert sha(content)==readback[name]
        audit[name]=sha(content)
    verified={}
    with zipfile.ZipFile(local/"AFI_SOURCE_REPORTS.zip") as source:
        for name in FILES:
            raw=source.read("omega_v41_afi_neon/"+name)
            git=subprocess.check_output(["git","show",f"{AFI}:{DIR}/{name}"],cwd=Path(__file__).parent)
            assert raw==git and sha(raw)==manifest["files"][name]["sha256"]
            verified[name]=sha(raw)
    with a.output.open("x",encoding="utf8") as f:
        json.dump({"id":"rpiAuditAFI001","scopes":["AFI Git blobs","Drive readback","SFK published results and source"],
                   "AFI_commit":AFI,"AFI_matched_files":verified,"Drive_files":audit,
                   "historical_environment_executions":0},f,indent=2)


if __name__=="__main__":
    main()
