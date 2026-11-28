"""Build content-addressed run inputs and portable raw/checkpoint archives."""
import hashlib
import json
from zipfile import ZIP_DEFLATED, ZipFile

from world_rsl import REPO, STUDY
from run_sfk import atomic_write_json

LIMIT=38_000_000


def sha(b):
    return hashlib.sha256(b).hexdigest()


def reject_nonfinite(value):
    raise ValueError(value)


def add_files(target,files):
    items={}
    with ZipFile(target,"x",ZIP_DEFLATED,compresslevel=6) as z:
        for name,content in sorted(files.items()):
            z.writestr(name,content)
            items[name]=sha(content)
    with ZipFile(target) as z:
        if {key:sha(z.read(key)) for key in z.namelist()}!=items or z.testzip():
            raise RuntimeError(f"Archive readback failed: {target}")
    return items


def split(checkpoints):
    chunk,total,part={},0,1
    for file,data in sorted(checkpoints.items()):
        if total+len(data)>LIMIT and chunk:
            yield f"RSL_CHECKPOINTS_part{part}.zip",chunk
            chunk,total,part={},0,part+1
        chunk[file]=data
        total+=len(data)
    if chunk:
        yield f"RSL_CHECKPOINTS_part{part}.zip",chunk


def main():
    raw,ck,inputs,provenance={}, {}, {}, {}
    for run in sorted((STUDY/"runs").iterdir()):
        receipt=json.loads((run/"completion.json").read_bytes())
        files=list(run.glob("*__*.json"))
        if receipt["failed"] or receipt["jobs"]!=len(files) or receipt["completed"]!=len(files):
            raise RuntimeError(f"Incomplete run: {run}")
        provenance[run.name]=receipt
        ref=json.loads((run/"provenance.json").read_bytes())
        for path,digest in ref["inputs"].items():
            data=(REPO/path).read_bytes()
            if sha(data)!=digest:
                raise RuntimeError(f"Frozen input changed: {path}")
            inputs[f"sha256/{digest}/{path}"]=data
        for file in run.glob("*.json"):
            data=file.read_bytes()
            json.loads(data,parse_constant=reject_nonfinite)
            raw[file.relative_to(STUDY).as_posix()]=data
        count=0
        for file in files:
            p=json.loads(file.read_bytes()).get("checkpoint")
            if p:
                saved=run/p["file"]
                payload=saved.read_bytes()
                if sha(payload)!=p["sha256"]:
                    raise ValueError(saved)
                ck[saved.relative_to(STUDY).as_posix()]=payload
                count+=1
        if count!=sum(1 for _ in run.glob("*.pt")):
            raise RuntimeError(f"Unindexed checkpoint: {run}")
    for file in (STUDY/"src").glob("*.py"):
        blob=file.read_bytes()
        path=file.relative_to(REPO).as_posix()
        inputs[f"sha256/{sha(blob)}/{path}"]=blob
    bundles={"RSL_CPU_DEV.zip":raw,"RSL_SOURCE_INPUTS.zip":inputs,**dict(split(ck))}
    members={name:add_files(STUDY/name,content) for name,content in bundles.items()}
    files={}
    for file in sorted(STUDY.rglob("*")):
        path=file.relative_to(STUDY)
        if not file.is_file() or {"runs","__pycache__"}&set(path.parts) or file.name=="SHA256_MANIFEST.json":
            continue
        content=file.read_bytes()
        files[path.as_posix()]={"sha256":sha(content),"bytes":len(content)}
        if file.suffix in (".json",".md",".py"):
            files[path.as_posix()]["sha256_lf"]=sha(content.replace(b"\r\n",b"\n"))
    atomic_write_json(STUDY/"SHA256_MANIFEST.json",{"files":files,"archive_members":members,
                      "checkpoint_count":len(ck),"runs":provenance})


if __name__=="__main__":
    main()
