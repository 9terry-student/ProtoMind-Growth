"""Verify raw certificates and regenerate all independent scientific readouts."""
from hashlib import sha256
import json
from zipfile import ZipFile

from .composition import run as compose
from .readout import readout
from .source import PHASE


def equal(a,b,keys,name):
    for row in a["seeds"]+b["seeds"]:
        for key in keys:
            del row[key]
    if json.loads(json.dumps(a))!=b:
        raise ValueError(f"Readout mismatch for {name}")
    print(f"Verified {name}",flush=True)


def verify():
    f=PHASE/"results"
    for line in (f/"SHA256SUMS").read_text().splitlines():
        digest,name=line.split()
        if sha256((f/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Checksum mismatch for {name}")
    print("Verified artifact checksums",flush=True)
    raw={}
    for x in ("e1","e2"):
        with ZipFile(f/f"{x}_learner_raw.zip") as z:
            if z.namelist()!=[f"{x}.json"] or z.testzip() is not None:
                raise ValueError("Malformed archived run")
            raw[x]=json.loads(z.read(f"{x}.json"))
    equal(readout(raw["e1"],raw["e2"]),json.loads((f/"summary.json").read_bytes()),
          ["assessment_cpu_ns"],"native probes, repairs and finite term closure")
    equal(compose(f/"e2_learner_raw.zip"),json.loads((f/"d1_composition.json").read_bytes()),
          ["assessment_cpu_ns","composition_cpu_ns"],"certified proof composition")


if __name__=="__main__":
    verify()
