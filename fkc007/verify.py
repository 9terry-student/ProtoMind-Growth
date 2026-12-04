"""Verify FKC-007 artifact checksums and reproduce readouts from frozen traces."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .abstraction_readout import readout as abstraction
from .readout import readout as guidance


ROOT = Path(__file__).parent
RESULTS = ROOT / "results"


def check_zip(filename, output, directory):
    with ZipFile(RESULTS / filename) as z:
        expected = {f"{directory}/s{i}.json" for i in range(3)}
        if set(z.namelist()) != expected or z.testzip() is not None:
            raise ValueError(f"Invalid archive {filename}")
        z.extractall(output)
    return output / directory


def check_summary(observed, name):
    expected = json.loads((RESULTS / name).read_bytes())
    del expected["assessment_cpu_ns"]
    del observed["assessment_cpu_ns"]
    if json.loads(json.dumps(observed)) != expected:
        raise ValueError(f"Readout does not agree with {name}")
    print(f"Verified {name}")


def verify():
    for line in (RESULTS / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split(maxsplit=1)
        if hashlib.sha256((RESULTS / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Checksum mismatch for {name}")
    print("Verified artifact checksums")
    with TemporaryDirectory() as temp:
        out = Path(temp)
        guides = check_zip("e1_learner_raw.zip", out, "learner")
        preflight = json.loads((RESULTS / "headroom_preflight.json").read_bytes())
        check_summary(guidance(guides, preflight), "e1_summary.json")
        for tag, registry in (("e2", "E2_ABSTRACTION.json"), ("e2_r1", "E2_R1_OPPORTUNITY.json")):
            raw = check_zip(f"{tag}_learner_raw.zip", out / tag, "abstraction")
            revised = abstraction(RESULTS / "e1_learner_raw.zip", raw, ROOT / "registry" / registry)
            check_summary(revised, f"{tag}_summary.json")


if __name__ == "__main__":
    verify()
