"""Verify checksums, learner archive integrity and the independent readout."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .mask_control import readout as mask_readout
from .readout import readout
from .trial import PHASE


def verify():
    root = PHASE / "results"
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}")
    print("Verified artifact checksums", flush=True)
    with TemporaryDirectory() as folder, ZipFile(root / "e1_learner_raw.zip") as z:
        if set(z.namelist()) != {f"learner/s{i}.json" for i in range(3)} or z.testzip() is not None:
            raise ValueError("Malformed learner archive")
        z.extractall(folder)
        values = readout(Path(folder) / "learner")
    expected = json.loads((root / "e1_summary.json").read_bytes())
    for row in (values, expected):
        del row["assessment_cpu_ns"]
    if json.loads(json.dumps(values)) != expected:
        raise ValueError("Scientific readout differs by value")
    print("Verified live organization readout", flush=True)
    with ZipFile(root / "d1_learner_raw.zip") as z:
        if z.namelist() != ["mask.json"] or z.testzip() is not None:
            raise ValueError("Malformed mask control archive")
        values = mask_readout(json.loads(z.read("mask.json")))
    expected = json.loads((root / "d1_mask_control.json").read_bytes())
    for row in (values, expected):
        del row["assessment_cpu_ns"]
    if json.loads(json.dumps(values)) != expected:
        raise ValueError("Mask control readout differs by value")
    print("Verified size-matched mask control", flush=True)


if __name__ == "__main__":
    verify()
