"""Build a self-contained Kaggle script kernel for one config.

python scripts/make_kernel.py --config configs/stage1_smoke.json --slug exp2-stage1-smoke [--groups 2]
       [--resume-from terryterry9/<previous-kernel-slug>] [--no-tests]
The kernel embeds exp2/, tests/, data/ and the config (base64 zip), runs the real-model engine tests, then runs
the config (one process per GPU group) and leaves results under /kaggle/working/results/<run_name>/.
"""
import argparse
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWNER = "terryterry9"

LAUNCHER = r'''
import base64, io, json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path
PAYLOAD = "{payload}"
CFG = "{cfg}"
GROUPS = {groups}
RUN_TESTS = {tests}
RESUME = {resume}
SRC = Path("/tmp/exp2src")
OUT = Path("/kaggle/working/results")
zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(SRC)
cfg = json.load(open(SRC / CFG))
run_dir = OUT / cfg["run_name"]
run_dir.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, HF_HOME="/tmp/hf", PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false",
           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
def sh(cmd, log, extra=None):
    with open(log, "a") as f:
        return subprocess.run(cmd, cwd=SRC, env=dict(env, **(extra or {{}})), stdout=f, stderr=subprocess.STDOUT).returncode
info = {{"payload_sha256": "{payload_sha}", "config": CFG, "groups": GROUPS, "started": time.time()}}
info["nvidia_smi"] = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
info["pip"] = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
if RESUME:
    for p in Path("/kaggle/input").rglob("*.summary.json"):
        if p.parent.name == cfg["run_name"]:
            for q in p.parent.iterdir():
                if not (run_dir / q.name).exists() and not q.name.startswith(("log_", "env", "tests_")):
                    shutil.copy2(q, run_dir / q.name)
    info["resumed_files"] = len(list(run_dir.glob("*.summary.json")))
subprocess.run([sys.executable, "-c",
                "import sys; from huggingface_hub import snapshot_download as s; s(sys.argv[1], revision=sys.argv[2])",
                cfg.get("model_id", "Qwen/Qwen3-1.7B"), cfg.get("revision", "{rev}")],
               env=env, check=True)
print("[launcher] model ready", flush=True)
if RUN_TESTS:
    rc = sh([sys.executable, "-m", "pytest", "tests/test_engine.py", "-q", "-x"], run_dir / "tests_real.log",
            {{"EXP2_REAL": "1", "CUDA_VISIBLE_DEVICES": "0"}})
    info["tests_real_rc"] = rc
    print(f"[launcher] tests_real rc={{rc}}", flush=True)
    if rc != 0:
        json.dump(info, open(run_dir / "env.json", "w"), indent=1)
        raise SystemExit("real-model tests failed; see tests_real.log")
procs = []
for g in range(GROUPS):
    log = open(run_dir / f"log_g{{g}}.txt", "a")
    cmd = [sys.executable, "-m", "exp2.run", "--config", CFG, "--out", str(OUT)] + (["--group", str(g)] if GROUPS > 1 else [])
    procs.append(subprocess.Popen(cmd, cwd=SRC, env=dict(env, CUDA_VISIBLE_DEVICES=str(g)), stdout=log, stderr=subprocess.STDOUT))
info["return_codes"] = [p.wait() for p in procs]
info["finished"] = time.time()
json.dump(info, open(run_dir / "env.json", "w"), indent=1)
for g in range(GROUPS):
    print(open(run_dir / f"log_g{{g}}.txt").read()[-3000:])
if any(info["return_codes"]):
    raise SystemExit(f"group failure {{info['return_codes']}}")
'''


def build(config, slug, groups, tests, resume_from):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for sub in ("exp2", "tests", "data"):
            for p in sorted((ROOT / sub).rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    z.write(p, p.relative_to(ROOT).as_posix())
        z.write(ROOT / config, Path(config).as_posix())
    raw = buf.getvalue()
    payload = base64.b64encode(raw).decode()
    from exp2.engine import REVISION
    code = LAUNCHER.format(payload=payload, cfg=Path(config).as_posix(), groups=groups, tests=tests,
                           resume=bool(resume_from), rev=REVISION, payload_sha=hashlib.sha256(raw).hexdigest())
    kdir = ROOT.parents[2] / "kaggle" / slug
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / "run.py").write_text(code, encoding="utf-8")
    meta = {"id": f"{OWNER}/{slug}", "title": slug, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [],
            "kernel_sources": [resume_from] if resume_from else []}
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(kdir, hashlib.sha256(raw).hexdigest(), len(raw))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT))
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--groups", type=int, default=2)
    ap.add_argument("--no-tests", action="store_true")
    ap.add_argument("--resume-from", default=None)
    a = ap.parse_args()
    build(a.config, a.slug, a.groups, not a.no_tests, a.resume_from)
