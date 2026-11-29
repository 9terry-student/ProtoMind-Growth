"""Execute the shipped cells against a local Kaggle-like layout."""
import argparse
import json
import os
from pathlib import Path


def run(args):
    n = json.loads(args.notebook.read_bytes())
    root = args.workspace.resolve()
    working = root / "working"
    dataset = root / "input"
    working.mkdir(parents=True, exist_ok=True)
    dataset.mkdir(parents=True, exist_ok=True)
    if args.r41 is not None:
        target = working / "renamed-r41.bin"
        if not target.exists():
            os.link(args.r41, target)
    state = {"__name__": "__main__"}
    code = ["".join(c["source"]) for c in n["cells"] if c["cell_type"] == "code"]
    exec(compile(code[0], "official-settings", "exec"), state)
    assert state["STAGE"] == "VERIFY" and state["OFFICIAL_APPROVAL_SHA256"] is None
    state.update(STAGE=args.stage, WORKING_ROOT=str(working), INPUT_ROOT=str(dataset),
                 EXTRA_INPUT_ROOTS=list(args.extra))
    for index, cell in enumerate(code[1:], 1):
        exec(compile(cell, f"official-cell-{index}", "exec"), state)
    records = sorted(working.glob("SRPD_V3_OFFICIAL_WORKSPACE/.srpd-v3-*/diagnostics/RUN_RECORD.json"),
                     key=lambda p: p.stat().st_mtime_ns)
    last = records[-1]
    rec = json.loads(last.read_bytes())
    assert rec["status"] == args.expect, (rec, last)
    if args.stage == "VERIFY":
        assert rec["inputs"]["tau"]["npz_verified"] == 48
        assert rec["inputs"]["qualification"]["original_result_zip_verified"] is False
        assert rec["inputs"]["tau"]["delivery"] == "RECONSTRUCTED_48_NPZ"
    assert not (working / "SRPD_V3_OFFICIAL_WORKSPACE/state/ENV_ROOTS.json").exists()
    assert rec["counters"]["new_probes"] == 0
    assert (last.parent.parent / "SRPD_OFFICIAL_RESULTS.zip.sha256").is_file()
    print(f"MOCK_NOTEBOOK_PASS {last}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--notebook", type=Path, required=True)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--r41", type=Path)
    p.add_argument("--extra", nargs="+", default=[])
    p.add_argument("--stage", choices=("VERIFY", "OFFICIAL"), required=True)
    p.add_argument("--expect", required=True)
    run(p.parse_args())
