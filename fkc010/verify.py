"""Regenerate scientific readouts from the phase's frozen endogenous evidence."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .organization import run as organization
from .prediction import run as prediction
from .reuse import run as reuse
from .source import PHASE
from .verdict import summarize


def load(name):
    return json.loads((PHASE / "results" / name).read_bytes())


def equal(observed, original, name):
    if json.loads(json.dumps(observed)) != original:
        raise ValueError(f"Frozen analysis changed for {name}")
    print(f"Verified {name}", flush=True)


def verify():
    root = PHASE / "results"
    for line in (root / "SHA256SUMS").read_text().splitlines():
        check, name = line.split()
        if sha256((root / name).read_bytes()).hexdigest() != check:
            raise ValueError(f"SHA-256 mismatch for {name}")
    print("Verified artifact checksums", flush=True)
    raw = root / "e1_experience.zip"
    with TemporaryDirectory() as temp, ZipFile(raw) as z:
        if set(z.namelist()) != {f"experience/s{i}.json" for i in range(3)} or z.testzip() is not None:
            raise ValueError("Malformed experience archive")
        z.extractall(temp)
        unpacked = Path(temp) / "experience"
        observed = prediction(unpacked)
        expected = load("e1_scored.json")
        for item in observed["rows"] + expected["rows"]:
            for stage in item["stages"].values():
                for k in ("setup_cpu_ns", "candidate_cpu_ns", "independent_cpu_ns"):
                    del stage[k]
        equal(observed, expected, "E1 prospective scores")
        equal(summarize(observed), load("e1_summary.json"), "E1 interpretation")
        observed = organization(unpacked)
    expected = load("d1_organization.json")
    for item in observed["rows"] + expected["rows"]:
        del item["cpu_ns"]
    equal(observed, expected, "D1 reversible omission")

    observed = reuse(raw, root / "e1_scored.json", root / "d2_fresh_cohorts.json")
    expected = load("d2_reuse_scope.json")
    for item in observed["rows"] + expected["rows"]:
        del item["assessment_cpu_ns"]
    equal(observed, expected, "D2 repeated-work scope")


if __name__ == "__main__":
    verify()
