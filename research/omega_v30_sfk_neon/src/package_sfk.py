"""Package and verify SFK raw DEV jobs, exact execution inputs, and checkpoint members."""
import hashlib
import json
import zipfile

from run_sfk import REPO, SRC, STUDY, atomic_write_json


def sha(content):
    return hashlib.sha256(content).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_archive(path, files):
    with zipfile.ZipFile(path, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as out:
        for name, data in sorted(files.items()):
            out.writestr(name,data)
    with zipfile.ZipFile(path) as inp:
        if inp.testzip() is not None or set(inp.namelist())!=set(files):
            raise RuntimeError(f"Archive readback failed {path}")
        return {name:sha(inp.read(name)) for name in inp.namelist()}


def main():
    run_dir=STUDY/"runs"
    raw, checkpoints, inputs, run_meta = {}, {}, {}, {}
    for d in sorted(run_dir.iterdir()):
        done=read(d/"completion.json")
        jobs=list(d.glob("*__*.json"))
        if done["failed"] or len(jobs)!=done["jobs"] or any(read(p).get("error") for p in jobs):
            raise RuntimeError(f"Incomplete phase {d.name}")
        run_meta[d.name]=done
        raw.update((p.relative_to(STUDY).as_posix(),p.read_bytes()) for p in d.glob("*.json"))
        local={}
        for job in jobs:
            result=read(job)
            ck=result.get("checkpoint")
            if not ck:
                continue
            file=d/ck["file"]
            payload=file.read_bytes()
            if sha(payload)!=ck["sha256"]:
                raise ValueError(f"Bad checkpoint {file}")
            local[file.relative_to(STUDY).as_posix()]=payload
        if len(local)!=len(list(d.glob("*.pt"))):
            raise ValueError(f"Unindexed checkpoints {d.name}")
        checkpoints.update(local)
        for name, digest in read(d/"provenance.json")["inputs"].items():
            data=(REPO/name).read_bytes()
            if sha(data)!=digest:
                raise ValueError(f"Recorded execution bytes changed: {d.name}: {name}")
            inputs[f"sha256/{digest}/{name}"]=data
    audit_inputs = [*SRC.glob("*.py"),*(REPO/"research/omega_v29_kro_neon/src").glob("*.py"),
                    REPO/"research/omega_v28_crg_neon/src/core_v28.py",
                    REPO/"research/omega_v27_neon/src/core_v27.py",
                    REPO/"research/omega_v27_neon/src/lifecycle_v27.py"]
    for p in audit_inputs:
        data=p.read_bytes()
        inputs[f"sha256/{sha(data)}/{p.relative_to(REPO).as_posix()}"]=data
    bundles={"SFK_CPU_DEV.zip":raw,"SFK_SOURCE_INPUTS.zip":inputs}
    if sum(len(blob) for blob in checkpoints.values())<=45_000_000:
        bundles["SFK_CHECKPOINTS.zip"]=checkpoints
    else:
        chunk, total, index={},0,1
        for name, data in sorted(checkpoints.items()):
            if total + len(data) > 45_000_000 and chunk:
                bundles[f"SFK_CHECKPOINTS_part{index}.zip"]=chunk
                chunk,total,index={},0,index+1
            chunk[name]=data
            total+=len(data)
        if chunk:
            bundles[f"SFK_CHECKPOINTS_part{index}.zip"]=chunk
    members={}
    for name,entries in bundles.items():
        hashed=write_archive(STUDY/name,entries)
        if hashed != {n:sha(contents) for n,contents in entries.items()}:
            raise ValueError(f"ZIP member integrity mismatch {name}")
        members[name]=hashed
    files={}
    for p in sorted(STUDY.rglob("*")):
        rel=p.relative_to(STUDY)
        if not p.is_file() or {"runs","__pycache__"} & set(rel.parts) or p.name=="SHA256_MANIFEST.json":
            continue
        content=p.read_bytes()
        row={"bytes":len(content),"sha256":sha(content)}
        if p.suffix in (".json",".py",".md"):
            row["sha256_lf"]=sha(content.replace(b"\r\n",b"\n"))
        files[rel.as_posix()]=row
    atomic_write_json(STUDY/"SHA256_MANIFEST.json",{"files":files,"archive_members":members,
                       "checkpoint_count":len(checkpoints),"runs":run_meta})


if __name__=="__main__":
    main()
