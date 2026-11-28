"""Exercise the CLI science-eligibility boundary with a synthetic complete fixture."""
import subprocess
import sys
import tempfile
from pathlib import Path

from stage0a.common import jdump
from stage0a.integrity import read_json
from test_a3_faults import fixture

with tempfile.TemporaryDirectory() as tmp:
    base = Path(tmp)
    pred, tgt, ctx = fixture(base)
    meta, verdict = base / "meta.json", base / "STAGE0A_VERDICT.json"
    py = [sys.executable, "-B", "-m"]
    worker_paths = ["--pred", pred, "--tgt", tgt]
    collect = [*py, "stage0a.collect_meta", *worker_paths, "--context", ctx, "--scope", "full", "--out", meta]
    analyze = [*py, "stage0a.analyze", *worker_paths, "--meta", meta, "--out", verdict]
    subprocess.run(collect, check=True, capture_output=True)
    subprocess.run(analyze, check=True, capture_output=True)
    result = read_json(verdict)
    assert result["status"] == "STAGE0A_SCIENTIFIC_FAIL" and result["STAGE0A_PASS"] is False
    verdict.unlink()
    path = pred / "pred_W1_276001_K32.json"
    path.write_bytes(path.read_bytes() + b"\n")
    bad = subprocess.run(analyze, capture_output=True, text=True)
    assert bad.returncode != 0 and not verdict.exists() and "collection digest mismatch" in bad.stderr
    jdump(Path(__file__).with_name("A3_SCIENCE_BOUNDARY_STUB.json"),
          dict(synthetic_only=True, full_integrity_passed=True, complete_status=result["status"],
               modified_json_verdict_created=False, modified_json_exit=bad.returncode))
print("Synthetic CLI distinguished scientific failure from invalid evidence")
