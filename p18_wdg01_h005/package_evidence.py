"""Preserve the development run and compare exact bytes on readback."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from p18_open_concept_h004.wire import file_hash


def verify_archive(path, manifest):
    with ZipFile(path) as z:
        names=z.namelist()
        files=manifest["files"]
        if len(names)!=len(files)+1 or set(names)!=set(files)|{"MANIFEST.json"}:
            raise ValueError("unexpected archive membership")
        if json.loads(z.read("MANIFEST.json"))!=manifest:
            raise ValueError("archive manifest differs")
        for name,info in files.items():
            b=z.read(name)
            if len(b)!=info["bytes"] or sha256(b).hexdigest()!=info["sha256"]:
                raise ValueError(f"archive bytes differ at {name}")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("evidence",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    index=a.source/"evidence/MANIFEST.json"
    paths={f"source/{p.relative_to(a.source).as_posix()}":p for p in a.source.rglob("*")
           if p.is_file() and "__pycache__" not in p.parts and p!=index}
    paths.update({f"raw/{p.relative_to(a.evidence).as_posix()}":p for p in (a.evidence/"dev-v1").rglob("*") if p.is_file()})
    for category in ("failed","analysis-attempts"):
        paths.update({f"raw/{p.relative_to(a.evidence).as_posix()}":p for p in (a.evidence/category).rglob("*") if p.is_file()})
    info={"scope":"DEVELOPMENT_ONLY / SCIENTIFIC_HOLD","run":"H-P18-H005-CROSS-WORLD-KNOWLEDGE-TRANSFER",
          "files":{name:{"bytes":f.stat().st_size,"sha256":file_hash(f)} for name,f in sorted(paths.items())}}
    with index.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(info,f,sort_keys=True,indent=2)
        f.write("\n")
    with ZipFile(a.out,"x",compression=ZIP_DEFLATED,compresslevel=5) as z:
        for name,path in sorted(paths.items()):
            z.write(path,name)
        z.write(index,"MANIFEST.json")
    verify_archive(a.out,info)
    print(json.dumps({"filename":str(a.out.resolve()),"sha256":file_hash(a.out),"size":a.out.stat().st_size,
                      "manifest_sha256":file_hash(index),"entries":len(paths)},sort_keys=True))


if __name__=="__main__":
    main()
