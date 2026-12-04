"""Verify archived developmental experiments independently of learner execution."""
from hashlib import sha256
import json
from zipfile import ZipFile

from .readout import direction, persistence
from .source import PHASE


def check(actual, name):
    expected = json.loads((PHASE / "results" / name).read_bytes())
    if "assessment_cpu_ns" in actual:
        for row in (actual, expected):
            del row["assessment_cpu_ns"]
    else:
        for report in (actual, expected):
            for row in report["seeds"].values():
                del row["assessment_cpu_ns"]
    if json.loads(json.dumps(actual)) != expected:
        raise ValueError(f"Frozen readout changed: {name}")
    print(f"Verified {name}", flush=True)


def verify():
    folder = PHASE / "results"
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        code, name = line.split()
        if sha256((folder / name).read_bytes()).hexdigest() != code:
            raise ValueError(f"Hash mismatch for {name}")
    print("Verified artifact hashes", flush=True)
    sensitivity = PHASE / "registry/E2_R1_OPPORTUNITY.json"
    enrolled = json.loads(sensitivity.read_bytes())["e2_archive_sha256"]
    if sha256((folder / "e2_learner_raw.zip").read_bytes()).hexdigest() != enrolled:
        raise ValueError("The original E2 archive changed")
    for tag in ("e1", "e2", "e2_r1"):
        with ZipFile(folder / f"{tag}_learner_raw.zip") as z:
            if z.namelist() != [f"{tag}.json"] or z.testzip() is not None:
                raise ValueError(f"Invalid learner archive for {tag}")
            raw = json.loads(z.read(f"{tag}.json"))
        if tag == "e1":
            scored = persistence(raw)
        elif tag == "e2":
            scored = direction(raw)
        else:
            scored = direction(raw, sensitivity)
        check(scored, f"{tag}_summary.json")


if __name__ == "__main__":
    verify()
