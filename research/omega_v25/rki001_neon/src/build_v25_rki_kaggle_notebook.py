"""Builds the self-contained Kaggle Tesla T4x2 Dual-GPU Notebook for OMEGA v2.5-RKI (RKI-001).

Strict compliance with Master Plan Section 10 & v2.5 Section 11:
- 5 code cells ONLY (0 markdown cells), AST-validated, 0 hardcoded secrets.
- Self-contained embedded base64 ZIP of verified v2.5 source & contract files with SHA-256 verification.
- Explicit EXECUTION_MODE banner (default: 'GPU_DEV'; separate 'VERIFY_ONLY', 'SMOKE', 'RESUME', 'EXPORT_PARTIAL').
- Actual Dual-GPU parallel worker utilization via ThreadPool/ProcessPool across cuda:0 & cuda:1 when N_GPUS >= 2!
- Atomic per-job checkpoints, fail-closed SHA-256 resume (prevents duplicate execution of completed verified jobs),
  strict _COMPLETE.zip vs _PARTIAL.zip separation, /kaggle/working exposure, explicit error on missing ZIP,
  and optional RCLONE_CONF_B64 Kaggle Secret upload to Google Drive.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import io
import json
import pathlib
import zipfile

SRC_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent

EMBED_FILES = [
    'RKI_001_DEV_CONTRACT.json',
    'src/envs_v25_rki.py',
    'src/omega_v25_rki_core.py',
    'src/rki_interventions_v25.py',
    'src/infra_v25.py',
    'src/verify_v25_rki_mech.py',
    'src/run_cpu_dev_v25.py',
]


def build_embedded_zip_b64() -> tuple[str, str, int]:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in EMBED_FILES:
            p = ROOT_DIR / rel
            assert p.exists(), f'Missing source file: {p}'
            zf.write(p, arcname=rel)
    raw = buf.getvalue()
    return base64.b64encode(raw).decode('ascii'), hashlib.sha256(raw).hexdigest(), len(raw)


def make_code_cell(src: str) -> dict:
    ast.parse(src)
    lines = [ln + '\n' for ln in src.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip('\n')
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': lines}


def build_notebook(out_path: pathlib.Path) -> dict:
    b64, zip_sha, zip_len = build_embedded_zip_b64()
    chunks = [b64[i:i + 120] for i in range(0, len(b64), 120)]
    b64_lit = '(\n' + '\n'.join(f'    {c!r}' for c in chunks) + '\n)'

    cell1 = """# CELL 1: Mode Configuration, Dual-GPU Hardware Detection & Provenance Banner
import os, sys, json, time, pathlib, platform, torch

EXECUTION_MODE = os.environ.get('OMEGA_V25_EXECUTION_MODE', 'GPU_DEV')  # 'GPU_DEV' | 'VERIFY_ONLY' | 'SMOKE' | 'RESUME' | 'EXPORT_PARTIAL'
RUN_ID = os.environ.get('OMEGA_V25_RUN_ID', 'rki001_gpu_dev1')
DEV_ROOTS_STR = os.environ.get('OMEGA_V25_DEV_ROOTS', '81001,81002,81003,81004,81005,81006,81007,81008')
UPLOAD_TO_DRIVE = os.environ.get('OMEGA_V25_UPLOAD_DRIVE', '0') == '1'
DRIVE_REMOTE_DIR = os.environ.get('OMEGA_V25_DRIVE_DIR', 'gdrive:ProtoMind-Archive/omega_v25_rki_neon/gpu_runs')

VALID_MODES = ('GPU_DEV', 'VERIFY_ONLY', 'SMOKE', 'RESUME', 'EXPORT_PARTIAL')
assert EXECUTION_MODE in VALID_MODES, f'Invalid EXECUTION_MODE={EXECUTION_MODE}'

WORK_ROOT = pathlib.Path(os.environ.get('OMEGA_V25_WORK_ROOT', '/kaggle/working/omega_v25_rki_run' if pathlib.Path('/kaggle/working').exists() else str(pathlib.Path.cwd() / 'omega_v25_rki_work')))
WORK_ROOT.mkdir(parents=True, exist_ok=True)
EXPOSED_DIR = pathlib.Path('/kaggle/working') if pathlib.Path('/kaggle/working').exists() else WORK_ROOT

USE_CUDA = torch.cuda.is_available()
N_GPUS = torch.cuda.device_count() if USE_CUDA else 0
PRIMARY_DEVICE = 'cuda:0' if USE_CUDA else 'cpu'

print('=' * 74)
print(f'[OMEGA v2.5-RKI] EXECUTION_MODE = {EXECUTION_MODE} | RUN_ID = {RUN_ID}')
print(f'  PyTorch={torch.__version__} | Python={platform.python_version()} | CUDA={USE_CUDA} (n_gpus={N_GPUS}) | PRIMARY={PRIMARY_DEVICE}')
if USE_CUDA:
    for g in range(N_GPUS):
        print(f'  GPU {g}: {torch.cuda.get_device_name(g)}')
else:
    print('  [NOTICE] CUDA NOT AVAILABLE -> Running on CPU (CUDA verification & GPU DEV remain NOT_EXECUTED!)')
print(f'  WORK_ROOT={WORK_ROOT} | EXPOSED_DIR={EXPOSED_DIR}')
print('=' * 74)
"""

    cell2 = f"""# CELL 2: Self-Contained Source Unpack & Cryptographic SHA-256 Verification
import base64, hashlib, zipfile

EMBEDDED_ZIP_SHA256 = {zip_sha!r}
EMBEDDED_ZIP_BYTES = {zip_len}
EMBEDDED_B64 = {b64_lit}

raw_zip = base64.b64decode(EMBEDDED_B64)
actual_sha = hashlib.sha256(raw_zip).hexdigest()
assert len(raw_zip) == EMBEDDED_ZIP_BYTES, f'Size mismatch: {{len(raw_zip)}} != {{EMBEDDED_ZIP_BYTES}}'
assert actual_sha == EMBEDDED_ZIP_SHA256, f'SHA-256 mismatch: {{actual_sha}} != {{EMBEDDED_ZIP_SHA256}}'

BUNDLE_DIR = WORK_ROOT / 'bundle'
BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
z_tmp = WORK_ROOT / '_embedded_v25_src.zip'
z_tmp.write_bytes(raw_zip)
with zipfile.ZipFile(z_tmp, 'r') as zf:
    zf.extractall(BUNDLE_DIR)
z_tmp.unlink(missing_ok=True)

SRC_DIR = BUNDLE_DIR / 'src'
CONTRACT_PATH = BUNDLE_DIR / 'RKI_001_DEV_CONTRACT.json'
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import envs_v25_rki as envs
import infra_v25 as infra
import omega_v25_rki_core as core
import rki_interventions_v25 as inter
import verify_v25_rki_mech as mech
import run_cpu_dev_v25 as runner

PROVENANCE = infra.compute_provenance_bundle(SRC_DIR, CONTRACT_PATH, RUN_ID, PRIMARY_DEVICE)
print(f'[UNPACK OK] Embedded ZIP SHA-256 verified: {{actual_sha[:16]}}... ({{EMBEDDED_ZIP_BYTES}} B)')
print(f'[PROVENANCE] combined={{PROVENANCE["combined_provenance_sha256"][:16]}}... core={{PROVENANCE["core_sha256"][:12]}}')
"""

    cell3 = """# CELL 3: Mandatory 11-Point Mechanical, Functional-Invariance & Causal Verification Gate
VERIFY_OUT = WORK_ROOT / 'reports' / f'v25_rki_mech_verification_{"cuda" if USE_CUDA else "cpu"}.json'
VERIFY_RES = mech.run_verification(device=PRIMARY_DEVICE, out_json=VERIFY_OUT)
print(f"[MECH GATE] VERDICT={VERIFY_RES['verdict']} ({VERIFY_RES['passed']}) in {VERIFY_RES['wall_seconds']}s on {PRIMARY_DEVICE}")
for k, v in VERIFY_RES['checks'].items():
    print(f"  [{'PASS' if v['pass'] else 'FAIL'}] {k}")
assert VERIFY_RES['verdict'] == 'MECHANICAL_PASS', f"ABORTED: Mechanical verification failed ({VERIFY_RES['passed']})!"
"""

    cell4 = """# CELL 4: Dual-GPU Parallel Isolated Execution with Fail-Closed Resume & Live Progress
import concurrent.futures

RUN_DIR = WORK_ROOT / 'runs' / RUN_ID
RUN_DIR.mkdir(parents=True, exist_ok=True)
allow_reuse = (EXECUTION_MODE == 'RESUME')

if EXECUTION_MODE == 'VERIFY_ONLY':
    roots_use = [81001]
    s1_all, s2_all = runner.build_dev_specs(RUN_DIR, PROVENANCE, roots_use, device=PRIMARY_DEVICE)
    F235_SPECS = [s for s in s1_all if s['family'] == 'V2_k1_k2_k3_chain_long' and s['arm'] in ('Monolithic_MaxMatched_StdReplay', 'RKI_Unified')]
    F4_SPECS = [s for s in s2_all if s['family'] == 'E7_action_disambig']
elif EXECUTION_MODE == 'SMOKE':
    roots_use = [81001, 81002]
    s1_all, s2_all = runner.build_dev_specs(RUN_DIR, PROVENANCE, roots_use, device=PRIMARY_DEVICE)
    F235_SPECS = [s for s in s1_all if s['family'] in ('V2_k1_k2_k3_chain_long', 'E3_counterexample_local', 'E5_null_noise')]
    F4_SPECS = [s for s in s2_all if s['family'] == 'E7_action_disambig']
elif EXECUTION_MODE in ('GPU_DEV', 'RESUME'):
    roots_use = [int(x.strip()) for x in DEV_ROOTS_STR.split(',') if x.strip()]
    for rt in roots_use:
        assert rt not in envs.LOCKED_CONFIRM_ROOTS, f'FORBIDDEN locked confirm root: {rt}'
    F235_SPECS, F4_SPECS = runner.build_dev_specs(RUN_DIR, PROVENANCE, roots_use, device=PRIMARY_DEVICE)
else:
    F235_SPECS, F4_SPECS = [], []

for idx, sp in enumerate(F235_SPECS):
    sp['allow_verified_reuse'] = allow_reuse
    if USE_CUDA and N_GPUS >= 2:
        sp['device'] = f'cuda:{idx % N_GPUS}'
for idx, sp in enumerate(F4_SPECS):
    sp['allow_verified_reuse'] = allow_reuse
    if USE_CUDA and N_GPUS >= 2:
        sp['device'] = f'cuda:{idx % N_GPUS}'

EXPECTED_TOTAL = len(F235_SPECS) + len(F4_SPECS)
R_F235, R_F4 = [], []
RUN_ERROR = None

if EXECUTION_MODE != 'EXPORT_PARTIAL':
    max_w = N_GPUS if (USE_CUDA and N_GPUS >= 2) else 1
    print(f'[EXEC] Mode={EXECUTION_MODE} | F235={len(F235_SPECS)} + F4={len(F4_SPECS)} = {EXPECTED_TOTAL} jobs (gpu_workers={max_w})')
    t_run = time.perf_counter()
    try:
        done = 0
        if max_w >= 2:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as ex:
                f1 = {ex.submit(runner.run_f235_job, sp): sp for sp in F235_SPECS}
                f2 = {ex.submit(runner.run_f4_bundle, sp): sp for sp in F4_SPECS}
                for fut in concurrent.futures.as_completed(list(f1.keys()) + list(f2.keys())):
                    r = fut.result()
                    done += 1
                    if fut in f1:
                        R_F235.append(r)
                        print(f'  [{done}/{EXPECTED_TOTAL}] F235 {r["family"]} | {r["arm"]} | r{r["root"]} -> end={r["eval_end"]["eval_nll"]:.4f} ({r["wall_seconds"]:.1f}s)', flush=True)
                    else:
                        R_F4.append(r)
                        print(f'  [{done}/{EXPECTED_TOTAL}] F4 {r["family"]} | r{r["root"]} -> Active={r["policies"]["RKI_Active_InquiryGoal"]["eval_end"]["eval_nll"]:.4f} ({r["wall_seconds"]:.1f}s)', flush=True)
        else:
            for sp in F235_SPECS:
                r = runner.run_f235_job(sp)
                R_F235.append(r); done += 1
                print(f'  [{done}/{EXPECTED_TOTAL}] F235 {r["family"]} | {r["arm"]} | r{r["root"]} -> end={r["eval_end"]["eval_nll"]:.4f} ({r["wall_seconds"]:.1f}s)', flush=True)
            for sp in F4_SPECS:
                r = runner.run_f4_bundle(sp)
                R_F4.append(r); done += 1
                print(f'  [{done}/{EXPECTED_TOTAL}] F4 {r["family"]} | r{r["root"]} -> Active={r["policies"]["RKI_Active_InquiryGoal"]["eval_end"]["eval_nll"]:.4f} ({r["wall_seconds"]:.1f}s)', flush=True)
    except Exception as exc:
        RUN_ERROR = repr(exc)
        print(f'[ERROR] Interrupted at {len(R_F235) + len(R_F4)}/{EXPECTED_TOTAL}: {RUN_ERROR}')
    print(f'[EXEC DONE] {len(R_F235) + len(R_F4)}/{EXPECTED_TOTAL} in {time.perf_counter() - t_run:.1f}s')
else:
    jdir = RUN_DIR / 'jobs'
    if jdir.exists():
        for jf in sorted(jdir.glob('F235__*.json')):
            R_F235.append(json.loads(jf.read_text(encoding='utf-8')))
        for jf in sorted(jdir.glob('F4__*.json')):
            R_F4.append(json.loads(jf.read_text(encoding='utf-8')))
    print(f'[EXPORT_PARTIAL] Loaded {len(R_F235)} F235 + {len(R_F4)} F4 existing jobs')
"""

    cell5 = """# CELL 5: Atomic Summary, _COMPLETE.zip vs _PARTIAL.zip Exposure, Missing-File Guard & Optional Drive Upload
import shutil, subprocess

COMPLETED = len(R_F235) + len(R_F4)
IS_COMPLETE = (RUN_ERROR is None) and (EXPECTED_TOTAL > 0) and (COMPLETED == EXPECTED_TOTAL) and (EXECUTION_MODE != 'EXPORT_PARTIAL')

SUMMARY_PATH = None
if COMPLETED > 0:
    SUMMARY_PATH = RUN_DIR / f'summary_{RUN_ID}_{EXECUTION_MODE.lower()}.json'
    runner.aggregate_summary(R_F235, R_F4, PROVENANCE, SUMMARY_PATH)
    print(f'[SUMMARY] {SUMMARY_PATH} ({SUMMARY_PATH.stat().st_size} B)')
else:
    print('[CRITICAL WARNING] ZERO jobs completed; summary not written!')

rep_dst = RUN_DIR / 'reports'
rep_dst.mkdir(parents=True, exist_ok=True)
if VERIFY_OUT.exists():
    shutil.copy2(VERIFY_OUT, rep_dst / VERIFY_OUT.name)

ZIP_BASE = EXPOSED_DIR / f'PM_OMEGA_V25_{RUN_ID.upper()}_{EXECUTION_MODE}'
OUT_ZIP = infra.export_verified_zip(RUN_DIR, ZIP_BASE, is_complete=IS_COMPLETE, expected_job_count=max(1, EXPECTED_TOTAL), completed_job_count=COMPLETED)
OUT_ZIP_SHA = infra.sha256_file(OUT_ZIP)

REQ = [VERIFY_OUT, OUT_ZIP] + ([SUMMARY_PATH] if SUMMARY_PATH else [])
MISSING = [str(p) for p in REQ if (p is None or not p.exists() or p.stat().st_size == 0)]
if MISSING:
    raise RuntimeError(f'[CRITICAL ERROR] Expected outputs missing or empty: {MISSING}')

print('=' * 74)
print(f'[FINAL] EXECUTION_MODE={EXECUTION_MODE} | COMPLETE={IS_COMPLETE} ({COMPLETED}/{EXPECTED_TOTAL})')
print(f'  ZIP    : {OUT_ZIP} ({OUT_ZIP.stat().st_size} B)')
print(f'  SHA256 : {OUT_ZIP_SHA}')
print(f'  DEVICE : {PRIMARY_DEVICE} (CUDA={USE_CUDA}, n_gpus={N_GPUS})')
print('=' * 74)

if UPLOAD_TO_DRIVE:
    rclone_b64 = None
    try:
        from kaggle_secrets import UserSecretsClient
        rclone_b64 = UserSecretsClient().get_secret('RCLONE_CONF_B64')
    except Exception:
        rclone_b64 = os.environ.get('RCLONE_CONF_B64')
    if not rclone_b64:
        print('[WARNING] UPLOAD_TO_DRIVE=1 but RCLONE_CONF_B64 secret unavailable; skipping upload.')
    else:
        rc = WORK_ROOT / '.rclone_runtime.conf'
        rc.write_bytes(base64.b64decode(rclone_b64))
        try:
            subprocess.run(['rclone', '--config', str(rc), 'copy', str(OUT_ZIP), DRIVE_REMOTE_DIR, '--checksum'], check=True)
            print(f'[DRIVE UPLOAD OK] {OUT_ZIP.name} -> {DRIVE_REMOTE_DIR}')
        finally:
            rc.unlink(missing_ok=True)
"""

    nb = {
        'nbformat': 4, 'nbformat_minor': 5,
        'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python', 'version': '3.10.0'}},
        'cells': [make_code_cell(c) for c in (cell1, cell2, cell3, cell4, cell5)],
    }
    out_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding='utf-8')
    return {
        'notebook_path': str(out_path),
        'notebook_bytes': out_path.stat().st_size,
        'notebook_sha256': hashlib.sha256(out_path.read_bytes()).hexdigest(),
        'embedded_zip_bytes': zip_len,
        'embedded_zip_sha256': zip_sha,
        'n_code_cells': 5,
        'n_markdown_cells': 0,
    }


if __name__ == '__main__':
    print(json.dumps(build_notebook(ROOT_DIR / 'PM_OMEGA_V25_RKI001_GPU_DEV.ipynb'), indent=2))
