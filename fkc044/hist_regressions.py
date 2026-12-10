"""Historical regressions FKC-043..FKC-036, each verified from a `git archive` export of its own final commit.

usage: python -B -u fkc044/hist_regressions.py <work_dir> [names comma-separated]

fkc043 runs without --require-clean: that flag compares the live git HEAD with the manifest
git_head (e586c9a, the run-time commit), which an export of the final commit cannot satisfy.
"""
import hashlib
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASE = Path(sys.argv[1]).resolve()
BASE.mkdir(parents=True, exist_ok=False)

SNAPS = [
    ("fkc043", "6a45e11dd0b381bdaa44145455f5c3be7504f84b", "8a3463dcf81c9d58577d565683bf6bd0add9f6fc9b39f0cbbdb983ebecfc3143", ["-m", "fkc043.verify", "--results-dir", "fkc043/results"]),
    ("fkc042", "bbc00b99d4d6074dbce43a6f0b5b557f552fd8bf", "9e3be74b79deab26d3c381196be2fd37fe573e00fcbbcd20be9460c83508c7af", ["fkc042/verify.py", "--skip-replay", "--out-dir", "fkc042/results"]),
    ("fkc041", "054b3ffc02eff3097a0ae45a28ccb701a6b0a867", "b560817ec1f06777f07bbd23a6d1118859a05723f2aad49b371fc472e088a363", ["fkc041/verify.py", "--skip-replay", "--zip", "fkc041/results/run.zip"]),
    ("fkc040", "f92be29b79b7196d36310511766d89d72fb6d6da", "0dc41e00504a9aa8ee25c54abc6a3e3ec0528f929b8f0888fa34004a779328c2", ["fkc040/verify.py", "--allow-code-drift", "fkc040/results/run.zip"]),
    ("fkc039", "71c6ab8c4d5b24e4a03b311f8516f7404d9fabda", "10a3a23d5e4f9e824bdf230e70bc9e1f95045ce40e965d3ce5705d2acbc2393e", ["fkc039/verify.py", "--skip-live-e4-ckpt", "--archive", "fkc039/results/run.zip"]),
    ("fkc038", "3235e7079b00d3d09bc07f1f13456dfc8ab0447f", "980e58bf43f37f60717a3a1e0b1752a2bf75b62c280001ea058770bcf634efd8", ["fkc038/verify.py", "--pkg", "fkc038/results"]),
    ("fkc037", "16fb0ac0e3844e498e6f6345498c3d0fe6e8fd78", "aef5fcd4fa7fc2ad95e2e583de836379b4a440bc23df09bf4eb0cad6ce53ae2c", ["fkc037/verify.py", "--pkg", "fkc037/results"]),
    ("fkc036", "a6c08666b40d57b974149c9fc6357300bc20cb90", "e4c76e6bbc584139d140b7e036cc41b305b426fc46356b6ad81023a29749a54d", ["fkc036/verify.py", "fkc036/results"]),
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


selected = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else {s[0] for s in SNAPS}
all_ok = True
for name, sha, exp_zip_sha, cmd_args in SNAPS:
    if name not in selected:
        continue
    t0 = time.perf_counter()
    dest = BASE / name
    dest.mkdir(parents=True)
    arc = BASE / f"{name}.zip"
    subprocess.run(["git", "-c", "core.autocrlf=false", "-C", str(REPO), "archive", "--format=zip", "-o", str(arc), sha], check=True)
    with zipfile.ZipFile(arc, "r") as zf:
        zf.extractall(dest)
    arc.unlink()
    rel = Path(name) / "results" / "run.zip"
    live_sha = sha256(REPO / rel)
    snap_sha = sha256(dest / rel)
    sha_ok = live_sha == exp_zip_sha == snap_sha
    env = dict(os.environ)
    env["PYTHONPATH"] = str(dest)
    proc = subprocess.run([sys.executable, "-B", "-u"] + cmd_args, cwd=str(dest), env=env, capture_output=True, text=True)
    dt = round(time.perf_counter() - t0, 2)
    tail = (proc.stdout.strip().splitlines() or proc.stderr.strip().splitlines())[-3:]
    ok = sha_ok and proc.returncode == 0
    all_ok = all_ok and ok
    print(f"[{name}@{sha[:7]}] rc={proc.returncode} run_zip_sha_ok={sha_ok} wall={dt}s", flush=True)
    for ln in tail:
        print(f"  {ln}", flush=True)
    if proc.returncode != 0 and proc.stderr.strip():
        print("  STDERR:", proc.stderr.strip()[-400:], flush=True)

print(f"OVERALL_HIST_OK={all_ok}", flush=True)
sys.exit(0 if all_ok else 1)
