import base64
import hashlib
import io
import os
import signal
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

if STAGE not in ("VERIFY", "OFFICIAL"):
    raise ValueError("STAGE must be VERIFY or OFFICIAL")
work_root = Path(WORKING_ROOT)
work_root.mkdir(parents=True, exist_ok=True)
workspace = work_root / "SRPD_V3_OFFICIAL_WORKSPACE"
workspace.mkdir(exist_ok=True)
run = Path(tempfile.mkdtemp(prefix=".srpd-v3-", dir=workspace))
payload = base64.b64decode(PACKAGE_B64, validate=True)
if hashlib.sha256(payload).hexdigest() != PACKAGE_ZIP_SHA256:
    raise RuntimeError("Embedded V3 package SHA mismatch")
with zipfile.ZipFile(io.BytesIO(payload)) as package:
    files = package.namelist()
    if len(files) != len(set(files)) or any(not n.startswith("SRPD_EXECUTION_PACKAGE_V3/") or ".." in Path(n).parts for n in files):
        raise RuntimeError("Unsafe embedded package member")
    package.extractall(run / "package")
pkg = run / "package" / "SRPD_EXECUTION_PACKAGE_V3"
runner = pkg / "srpd" / "srpd_v3_official.py"
scratch = run / "diagnostics"
state = workspace / "state"
cmd = [sys.executable, "-B", "-u", str(runner), "--stage", STAGE, "--package-sha256", PACKAGE_FILE_DIGEST,
       "--scratch", str(scratch), "--work", str(state), "--roots", str(INPUT_ROOT), str(work_root),
       *map(str, EXTRA_INPUT_ROOTS)]
if OFFICIAL_APPROVAL_SHA256 is not None:
    cmd.extend(("--approval-sha256", OFFICIAL_APPROVAL_SHA256))
if WORKERS is not None:
    cmd.extend(("--workers", str(WORKERS)))
if RESUME_BUNDLE is not None:
    cmd.extend(("--resume", *map(str, RESUME_BUNDLE)))
env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}}
env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0", CUDA_VISIBLE_DEVICES="",
           OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
print(f"Stage {STAGE} | immutable package {PACKAGE_ZIP_SHA256} | output {workspace}", flush=True)
with subprocess.Popen(cmd, env=env, cwd=run, start_new_session=True, stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
    interrupted = False
    try:
        for line in process.stdout:
            print(line.rstrip(), flush=True)
    except KeyboardInterrupt:
        interrupted = True
        os.kill(process.pid, signal.SIGTERM)
        for line in process.stdout:
            print(line.rstrip(), flush=True)
    rc = process.wait()
    print(f"Runner exit {rc} | diagnostics {run} | official output {workspace}", flush=True)
    if interrupted:
        print("Session interrupted. Keep the verified result and checkpoint key archives for resume.", flush=True)
