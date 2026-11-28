"""Build independent archive parts and a SHA-256 index for every enclosed file."""
from pathlib import Path
import argparse
import json
import shutil
import zipfile

from common_aci import REPO, STUDY, dump, sha

LIMIT=27*1024*1024


def record(path):
    return {"sha256":sha(path),"size":path.stat().st_size}


def bundle(root, target, files):
    index={}
    with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in files:
            name=p.relative_to(root).as_posix()
            z.write(p,name)
            index[name]=record(p)
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(index) and set(z.namelist())==set(index)
    return {**record(target),"members":index}


def main(original_patch, output):
    out=STUDY/"delivery"/output
    out.mkdir(parents=True,exist_ok=False)
    parts={}
    start, size, counter=[],0,0
    for p in sorted((STUDY/"runs").rglob("*")):
        if not p.is_file():
            continue
        n=p.stat().st_size
        if start and size+n>LIMIT:
            counter+=1
            target=out/f"ACI_CPU_DEV_{counter:02}.zip"
            parts[target.name]=bundle(STUDY,target,start)
            start,size=[],0
        start.append(p)
        size+=n
    if start:
        target=out/f"ACI_CPU_DEV_{counter+1:02}.zip"
        parts[target.name]=bundle(STUDY,target,start)
    top=[p for p in STUDY.iterdir() if p.is_file() and p.suffix in (".md",".json") and p.name!="SHA256_MANIFEST.json"]
    reports=sorted((STUDY/"reports").glob("*"))
    pre=sorted((STUDY/"runs").glob("*/provenance.json"))
    deps=set()
    for p in pre:
        for name in json.loads(p.read_bytes())["sha256"]:
            target=REPO/name
            if "/" in name and target.is_file():
                deps.add(target)
    for folder in ("omega_v32_luk_neon","omega_v33_bku_neon","omega_v34_csi_neon","omega_v35_sri_neon"):
        previous=REPO/"research"/folder
        for p in (previous/"src").glob("*.py"):
            deps.add(p)
        deps.update(previous.glob("*CONTRACT.json"))
    src=sorted(set([*top,*reports,*(STUDY/"src").glob("*.py"),*pre,*deps]))
    target=out/"ACI_SOURCE_INPUTS.zip"
    parts[target.name]=bundle(REPO,target,src)
    original=out/original_patch.name
    shutil.copyfile(original_patch,original)
    originals={original.name:record(original)}
    files=sorted([*top,*reports])
    for p in files:
        shutil.copyfile(p,out/p.name)
    all_records={"archives":parts,"historical_original":originals,
                 "standalone":{p.name:record(p) for p in files}}
    dump(STUDY/"SHA256_MANIFEST.json",all_records)
    shutil.copyfile(STUDY/"SHA256_MANIFEST.json",out/"SHA256_MANIFEST.json")
    print(len(parts),sum(len(r["members"]) for r in parts.values()),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("original_patch",type=Path)
    parser.add_argument("output")
    args=parser.parse_args()
    main(args.original_patch,args.output)
