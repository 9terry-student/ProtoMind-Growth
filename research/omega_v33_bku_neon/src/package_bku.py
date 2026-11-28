"""Freeze byte-exact inputs, all observed CPU outputs and actual checkpoints."""
import json
from zipfile import ZipFile,ZIP_DEFLATED
from common_bku import LUK, REPO, STUDY, dump, sha

RUNS=STUDY/"runs"
EXPECT={"bkuCal001":6,"bkuExplore001":6,"bkuRep001":24,"bkuNull001":8,"utility001":24}
AGGREGATES={"inquiry001":{"raw.json":384},"inquiryRegional002":{"raw.json":240},
            "principle001":{"raw.json":32},"diagnostic003":{"oracle.json":24,"harm.json":10}}


def pack(name,contents):
    p=STUDY/name
    with ZipFile(p,"x",ZIP_DEFLATED,compresslevel=5) as z:
        for key,value in sorted(contents.items()):
            z.writestr(key,value)
    with ZipFile(p) as z:
        readback={k:sha(z.read(k)) for k in z.namelist()}
    assert readback=={k:sha(v) for k,v in contents.items()}
    return readback


def reject_value(value):
    raise ValueError(value)


def main():
    raw,bank,inputs={}, {}, {}
    for run,n in EXPECT.items():
        d=RUNS/run
        done=json.loads((d/"completion.json").read_bytes())
        assert done["jobs"]==n and not done["errors"]
        assert len(list(d.glob("*__*.json")))==n
    for run,items in AGGREGATES.items():
        for file,n in items.items():
            assert len(json.loads((RUNS/run/file).read_bytes(),parse_constant=reject_value))==n
    for p in RUNS.rglob("*"):
        if not p.is_file():
            continue
        key=p.relative_to(STUDY).as_posix()
        if p.suffix==".json":
            data=p.read_bytes()
            j=json.loads(data,parse_constant=reject_value)
            if p.name=="provenance.json":
                for k,d in j["inputs"].items():
                    src=(REPO/k).read_bytes()
                    assert sha(src)==d,k
                    inputs[f"sha256/{d}/{k}"]=src
            raw[key]=data
        elif p.suffix==".npz":
            a=json.loads(p.with_suffix(".json").read_bytes())["notes"]["checkpoint"]
            b=p.read_bytes()
            assert sha(b)==a["sha256"]
            bank[key]=b
    assert len(bank)==38
    for p in (STUDY/"src").glob("*.py"):
        b=p.read_bytes()
        inputs[f"sha256/{sha(b)}/{p.relative_to(REPO).as_posix()}"]=b
    m={}
    for f,contents in (("BKU_CPU_DEV.zip",raw),("BKU_CHECKPOINTS.zip",bank),("BKU_SOURCE_INPUTS.zip",inputs)):
        m[f]=pack(f,contents)
    index={}
    for p in sorted(STUDY.rglob("*")):
        path=p.relative_to(STUDY)
        if not p.is_file() or {"runs","__pycache__"}&set(path.parts) or p.name=="SHA256_MANIFEST.json":
            continue
        b=p.read_bytes()
        row={"bytes":len(b),"sha256":sha(b)}
        if p.suffix in (".json",".py",".md"):
            row["sha256_lf"]=sha(b.replace(b"\r\n",b"\n"))
        index[path.as_posix()]=row
    dump(STUDY/"SHA256_MANIFEST.json",{"files":index,"archive_members":m,"checkpoint_count":len(bank),
          "root_family_run_counts":EXPECT,"aggregate_result_counts":AGGREGATES,
          "original_luk_patch_sha256":sha((LUK/"omega_v32_luk_neon.patch").read_bytes())})
    print({k:len(v) for k,v in m.items()},len(index))


if __name__=="__main__":
    main()
