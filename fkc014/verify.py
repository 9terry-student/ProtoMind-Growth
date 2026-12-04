"""Verify raw FKC-014 source traces and reproduce the independent readout."""
from hashlib import sha256
import json
from zipfile import ZipFile

from .readout import readout
from .source import PHASE


def verify():
    folder = PHASE / "results"
    for line in (folder/"SHA256SUMS").read_text().splitlines():
        digest,name = line.split()
        if sha256((folder/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}")
    print("Verified artifact checksums", flush=True)
    raw = {}
    for tag in ("e1","e2"):
        with ZipFile(folder/f"{tag}_learner_raw.zip") as z:
            if z.namelist() != [f"{tag}.json"] or z.testzip() is not None:
                raise ValueError("Wrong raw archive members")
            raw[tag] = json.loads(z.read(f"{tag}.json"))
    result = readout(raw["e1"],raw["e2"])
    original = json.loads((folder/"summary.json").read_bytes())
    for row in result["seeds"] + original["seeds"]:
        del row["assessment_cpu_ns"]
    if json.loads(json.dumps(result)) != original:
        raise ValueError("Independent scientific readout did not reproduce")
    print("Verified recovery, finite proofs and independent transfer", flush=True)


if __name__ == "__main__":
    verify()
