"""Preregistered CPU stages and immutable output provenance."""
import hashlib
import json
from pathlib import Path
import sys

STUDY = Path(__file__).resolve().parents[1]
REPO = STUDY.parents[1]
CONTRACT = STUDY / "OMEGA_V37_MDI_DEV_CONTRACT.json"
SPEC = json.loads(CONTRACT.read_bytes())
DEV = SPEC["development"]
ACI = REPO / "research/omega_v36_aci_neon"
sys.path.insert(0, str(ACI / "src"))
from common_aci import np, seed


def roots(stage):
    if stage not in ("calibration", "exploration", "replication"):
        raise ValueError("Only registered MDI DEV stages are executable")
    start, stop = SPEC["roots"][stage]
    for lower, upper in (*SPEC["inherited_sealed"], SPEC["roots"]["sealed"]):
        if start <= upper and lower <= stop:
            raise ValueError("Sealed roots overlap this stage")
    return range(start, stop + 1)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as fp:
        json.dump(value, fp, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        fp.write("\n")
