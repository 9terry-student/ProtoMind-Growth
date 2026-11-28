"""Verify and bundle frozen source, reports, and complete and invalid run data."""
from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
from shutil import copyfile
import zipfile

from common_mdi import REPO, STUDY, np, sha, write_json

BASE = "903387c0bc950fcaf488c793e8d9c8e93c73ddaf"
STUDY_PREFIX = STUDY.relative_to(REPO).as_posix()
RUNS = ("mdiCal001","mdiExp001","mdiExp002","mdiRep001","mdiRep002","mdiFollow001")
MAX_BYTES = 20_000_000


def describe(path):
    return {"size":path.stat().st_size,"sha256":sha(path)}


def archive(output, name, items):
    assert len(items)==len(set(items))
    file=output/name
    with zipfile.ZipFile(file,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=4) as out:
        for member,p in sorted(items.items()):
            out.write(p,member)
    records={}
    with zipfile.ZipFile(file) as z:
        assert len(z.namelist())==len(items)
        for member,p in items.items():
            digest=hashlib.sha256(z.read(member)).hexdigest()
            assert digest==sha(p), member
            records[member]={"sha256":digest,"size":p.stat().st_size}
    return {**describe(file),"members":records}


def split(output, runs):
    packages={}
    pending={}
    size=0
    batch=1
    for run in runs:
        files=sorted((STUDY/"runs"/run).iterdir())
        grouped=defaultdict(list)
        for p in files:
            matched=re.search(r"(?:__|root_)(\d+)\.",p.name)
            grouped[int(matched[1]) if matched else 0].append(p)
        for group in grouped.values():
            group_size=sum(p.stat().st_size for p in group)
            if size and size+group_size>MAX_BYTES:
                name=f"MDI_CPU_DEV_{batch:02d}.zip"
                packages[name]=archive(output,name,pending)
                batch+=1
                pending={}
                size=0
            for p in group:
                pending[p.relative_to(STUDY).as_posix()]=p
            size+=group_size
    if pending:
        name=f"MDI_CPU_DEV_{batch:02d}.zip"
        packages[name]=archive(output,name,pending)
    return packages


def verify_runs():
    checks={}
    for run in RUNS:
        folder=STUDY/"runs"/run
        completion=folder/("failure.json" if run=="mdiRep001" else "completion.json")
        final=json.loads(completion.read_bytes())
        assert final["status"]==("invalid" if run=="mdiRep001" else "complete")
        count=0
        for p in folder.glob("*.json"):
            if p.name in ("provenance.json","completion.json","failure.json"):
                continue
            value=json.loads(p.read_bytes())
            checksum=value.get("checkpoint_sha256",value.get("hash"))
            if checksum:
                assert sha(p.with_suffix(".npz"))==checksum
                count+=1
        if run=="mdiFollow001":
            for name,digest in final["record_hashes"].items():
                assert sha(folder/name)==digest
        origin=json.loads((folder/"provenance.json").read_bytes())
        assert origin["device"] in ("CPU","cpu")
        checks[run]={"status":final["status"],"checkpoint_pairs":count,"roots":origin["roots"],
                     "git":origin.get("git"),"file_count":len(list(folder.iterdir()))}
    return checks


def factorial_readback():
    folder=STUDY/"runs"/"mdiRep002"
    pairs=0
    noise_delta=0.
    for root in range(113201,113249):
        ref=None
        for m in (0,1):
            for x in (0,1):
                pair=[]
                for v in (0,1):
                    key=f"{m}{v}{x}__{root}.npz"
                    with np.load(folder/key,allow_pickle=False) as d:
                        observed=(d["rows"].copy(),d["outcomes"].copy(),d["bank"].copy(),d["actual_mean"].copy(),d["panel_truth"].copy())
                    if ref is None:
                        ref=observed
                    assert np.array_equal(observed[0][:,0],ref[0][:,0])
                    assert np.array_equal(observed[0][:528],ref[0][:528])
                    assert np.array_equal(observed[1][:528],ref[1][:528])
                    assert np.array_equal(observed[2],ref[2])
                    pair.append(observed)
                a,b=pair
                assert np.array_equal(a[0],b[0]) and np.array_equal(a[4],b[4])
                d0=(a[1][528:]-a[3][528:])/.09
                d1=(b[1][528:]-b[3][528:])/.29
                noise_delta=max(noise_delta,float(np.max(abs(d0-d1))))
                assert np.allclose(d0,d1,atol=1e-14,rtol=0.)
                pairs+=1
    return {"paired_variance_interventions":pairs,"maximum_common_noise_difference":noise_delta,
            "prechange_observations_actions_and_bank":"exact","variance_intervention_mean":"exact"}


def frozen_mdi(output):
    result={}
    for run in RUNS:
        record=json.loads((STUDY/"runs"/run/"provenance.json").read_bytes())
        tag=record.get("git") or "e23e5f2"
        for name,digest in record.get("source",record.get("sha256",{})).items():
            if "/" in name:
                path=name
            else:
                parent="src/" if name.endswith(".py") else ""
                path=f"{STUDY_PREFIX}/{parent}{name}"
            if not path.startswith(STUDY_PREFIX+"/"):
                continue
            target=output/"frozen_mdi"/tag[:10]/path
            if not target.exists():
                payload=subprocess.check_output(["git","show",f"{tag}:{path}"],cwd=REPO)
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(payload)
            assert sha(target)==digest, (run, path, tag)
            result[target.relative_to(output).as_posix()]=target
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("archive")
    parser.add_argument("--reuse")
    args=parser.parse_args()
    if not re.fullmatch(r"archive[0-9]+",args.archive):
        raise ValueError("Use a fresh numbered archive name")
    if args.reuse and not re.fullmatch(r"archive[0-9]+",args.reuse):
        raise ValueError("Reuse needs a numbered archive name")
    output=STUDY/"delivery"/args.archive
    output.mkdir(exist_ok=False,parents=True)
    checks=verify_runs()
    write_json(output/"VERIFICATION.json",{"runs":checks,"factorial_readback":factorial_readback()})
    source_paths=[*STUDY.glob("*.md"),*STUDY.glob("*CONTRACT.json"),*STUDY.glob(".*attributes"),
                  *STUDY.glob(".*ignore"),*STUDY.glob("src/*.py"),*STUDY.glob("reports/*")]
    items={p.relative_to(REPO).as_posix():p for p in source_paths if p.is_file()}
    refs=["docs/PROTOMIND_LONG_TERM_MASTER_PLAN.md"]
    for line in subprocess.check_output(["git","ls-tree","-r","--name-only",BASE,"research"],cwd=REPO,text=True).splitlines():
        if any(line.startswith(f"research/omega_v{v}_") for v in (32,33,34,35,36)):
            if "/src/" in line and line.endswith(".py") or line.endswith("_CONTRACT.json"):
                refs.append(line)
    items.update({name:REPO/name for name in refs if (REPO/name).is_file()})
    patch=output/"omega_v37_mdi_neon.patch"
    subprocess.run(["git","diff","--binary",BASE,"HEAD","--",STUDY_PREFIX,"docs/PROTOMIND_LONG_TERM_MASTER_PLAN.md"],
                   cwd=REPO,stdout=patch.open("xb"),check=True)
    items["omega_v37_mdi_neon.patch"]=patch
    items["VERIFICATION.json"]=output/"VERIFICATION.json"
    early=output.parent/"archive001"/"failure.json"
    if early.is_file():
        items["format_failures/archive001.json"]=early
    items.update(frozen_mdi(output))
    source_name="MDI_SOURCE_REPORTS.zip"
    bundles={source_name:archive(output,source_name,items)}
    if args.reuse:
        previous=output.parent/args.reuse
        ranges=json.loads((previous/"SHA256_MANIFEST.json").read_bytes())["archives"]
        for name,meta in ranges.items():
            if not name.startswith("MDI_CPU_DEV_"):
                continue
            copyfile(previous/name,output/name)
            assert describe(output/name)=={k:meta[k] for k in ("size","sha256")}
            bundles[name]=meta
    else:
        bundles.update(split(output,RUNS))
    contents={m for k,b in bundles.items() if k!=source_name for m in b["members"]}
    original={p.relative_to(STUDY).as_posix() for r in RUNS for p in (STUDY/"runs"/r).iterdir()}
    assert contents==original
    write_json(output/"SHA256_MANIFEST.json",{"study":"H-OMEGA-MDI-001","baseline":BASE,"runs":checks,"archives":bundles})
    print(len(contents),len(bundles),sum(x["size"] for x in bundles.values()),flush=True)


if __name__=="__main__":
    main()
