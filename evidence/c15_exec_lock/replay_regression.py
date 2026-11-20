"""Stage hash-verified legacy checkpoints in a disposable checkout, then run pytest."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil

import pytest


class LegacyCheckpoint:
    def __init__(self, checkpoint):
        self.checkpoint = checkpoint

    def pytest_collection_modifyitems(self, items):
        for item in items:
            if item.path.name == "test_v06_online.py":
                item.module.FORMAL_CKPT = self.checkpoint


def stage(fixtures, target, pins):
    for relative, expected in pins.items():
        source = fixtures / relative
        destination = target / relative
        data = source.read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"legacy fixture SHA-256 mismatch at {relative}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if destination.read_bytes() != data:
                raise FileExistsError(destination)
        else:
            shutil.copyfile(source, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path, help="legacy_fixtures from the recovery ZIP, or original evidence root")
    parser.add_argument("limit_receipts", type=Path, help="folder with cpu/METER.json and wall/METER.json")
    parser.add_argument("junit", type=Path)
    args = parser.parse_args()
    pins = json.loads(Path("evidence/c15_causal/RECHECK_RELEASE_RECEIPT.json").read_bytes())
    files = pins["regression"]["legacy_fixture_sha256"]
    stage(args.fixtures, Path("evidence"), files)
    graph = next((Path("evidence") / name).resolve() for name in files if name.startswith("formal/"))
    os.environ["C15_JOB_LIMIT_RECEIPTS"] = str(args.limit_receipts.resolve())
    paths = ["pm_autonomous", "track_b_origin", *(p.name for p in sorted(Path.cwd().glob("track_b_v*")) if p.is_dir()),
             "cycle15_residual_a", "cycle15_followup_b", "cycle15_causal/test_infrastructure.py"]
    return pytest.main(["-q", f"--junitxml={args.junit.resolve()}", *paths], plugins=[LegacyCheckpoint(graph)])


if __name__ == "__main__":
    raise SystemExit(main())
