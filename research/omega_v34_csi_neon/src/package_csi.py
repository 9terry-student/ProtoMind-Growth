"""Pack immutable inputs, operational receipts and exact checkpoints."""
import json
from zipfile import ZipFile,ZIP_DEFLATED
from common_csi import REPO, STUDY, dump, sha

RUNS=STUDY/"runs"
COUNTS={"csiCal001":28,"csiExplore001":42,"csiRep001":84,"csiGuard003":56}
FIXED={"csiLinearCal001":8,"csiLinearRep001":24,"csiInquiry002R":240,"csiResource005":84,"csiTiming004":24}


def fail(v):
    raise ValueError(v)


def verify():
    for k,n in COUNTS.items():
        p=RUNS/k
        d=json.loads((p/"completion.json").read_bytes())
        assert d["jobs"]==n and d["failed"]==0 and len(list(p.glob("*__*.json")))==n
    for k,n in FIXED.items():
        p=RUNS/k/"raw.json"
        assert len(json.loads(p.read_bytes(),parse_constant=fail))==n
    assert (RUNS/"csiInquiry002/FAILED.json").is_file()


def package(file,rows):
    path=STUDY/file
    with ZipFile(path,"x",ZIP_DEFLATED,compresslevel=5) as z:
        for name,content in sorted(rows.items()):
            z.writestr(name,content)
    with ZipFile(path) as z:
        actual={k:sha(z.read(k)) for k in z.namelist()}
    assert actual=={k:sha(v) for k,v in rows.items()}
    return actual


def chunks(records):
    if sum(len(v) for v in records.values())<=38_000_000:
        yield "CSI_CHECKPOINTS.zip",records
        return
    part=1
    p={}
    n=0
    for k,v in sorted(records.items()):
        if n+len(v)>38_000_000 and p:
            yield f"CSI_CHECKPOINTS_part{part}.zip",p
            part+=1
            p={}
            n=0
        p[k]=v
        n+=len(v)
    if p:
        yield f"CSI_CHECKPOINTS_part{part}.zip",p


def main():
    verify()
    raw,inputs,states={}, {}, {}
    for f in sorted(RUNS.rglob("*")):
        if not f.is_file():
            continue
        k=f.relative_to(STUDY).as_posix()
        if f.suffix==".json":
            b=f.read_bytes()
            d=json.loads(b,parse_constant=fail)
            raw[k]=b
            if f.name=="provenance.json":
                for original,h in d["sha256"].items():
                    p=(REPO/original)
                    v=p.read_bytes()
                    if sha(v)!=h:
                        v=(f.parent/"frozen"/p.name).read_bytes()
                    assert sha(v)==h,original
                    inputs[f"sha256/{h}/{original}"]=v
        elif f.suffix==".npz":
            b=f.read_bytes()
            d=json.loads(f.with_suffix(".json").read_bytes())
            assert sha(b)==d["checkpoint"]["sha256"]
            states[k]=b
    for f in (STUDY/"src").glob("*.py"):
        v=f.read_bytes()
        inputs[f"sha256/{sha(v)}/{f.relative_to(REPO).as_posix()}"]=v
    assert len(states)==182
    bundles={f:package(f,v) for f,v in (("CSI_CPU_DEV.zip",raw),("CSI_SOURCE_INPUTS.zip",inputs),*chunks(states))}
    index={}
    for f in sorted(STUDY.rglob("*")):
        p=f.relative_to(STUDY)
        if not f.is_file() or {"runs","__pycache__"}&set(p.parts) or f.name=="SHA256_MANIFEST.json":
            continue
        data=f.read_bytes()
        row={"sha256":sha(data),"bytes":len(data)}
        if f.suffix in (".json",".md",".py"):
            row["sha256_lf"]=sha(data.replace(b"\r\n",b"\n"))
        index[p.as_posix()]=row
    dump(STUDY/"SHA256_MANIFEST.json",{"files":index,"archive_members":bundles,"checkpoints":len(states),
         "per_run_units":COUNTS|FIXED,"failed_runs":["csiInquiry002"]})
    print({k:len(v) for k,v in bundles.items()},len(index))


if __name__=="__main__":
    main()
