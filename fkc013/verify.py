"""Verify frozen conditional-learning traces and scientific readouts."""
from hashlib import sha256
import json
from zipfile import ZipFile

from .limits import run as limit_audit
from .readout import readout
from .source import PHASE


def equal(a, b, name, time_key):
    for row in (*a[name], *b[name]):
        del row[time_key]
    if json.loads(json.dumps(a)) != b:
        raise ValueError("Frozen readout changed")
    print(f"Verified {name} in archived readout", flush=True)


def verify():
    root = PHASE / "results"
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Invalid checksum for {name}")
    print("Verified artifact hashes", flush=True)
    archive = root/"e1_learner_raw.zip"
    assessed = root/"e1_summary.json"
    with ZipFile(archive) as z:
        if z.namelist() != ["e1.json"] or z.testzip() is not None:
            raise ValueError("Invalid conditional-learning archive")
        a = readout(json.loads(z.read("e1.json")))
    equal(a, json.loads(assessed.read_bytes()), "seeds", "assessment_cpu_ns")
    d = limit_audit(archive,assessed)
    equal(d,json.loads((root/"d1_limits.json").read_bytes()),"rows","analysis_cpu_ns")


if __name__ == "__main__":
    verify()
