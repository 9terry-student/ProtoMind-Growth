"""Deterministic archive container, CRC, exact readback, per-object checksums and receipt."""
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_STORED
from hashlib import sha256
import argparse,json
def package(source,out):
    files=sorted(source.glob("*/*.json.gz"))
    if not files: raise ValueError("no runs")
    with ZipFile(out,"x",compression=ZIP_STORED) as z:
        for f in files:
            i=ZipInfo(f.relative_to(source).as_posix(),date_time=(2026,12,12,0,0,0));z.writestr(i,f.read_bytes())
    with ZipFile(out) as z:
        assert not z.testzip()
        for f in files:assert z.read(f.relative_to(source).as_posix())==f.read_bytes()
    return {f.relative_to(source).as_posix():sha256(f.read_bytes()).hexdigest() for f in files}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    print(json.dumps(package(a.source,a.out),indent=2))

