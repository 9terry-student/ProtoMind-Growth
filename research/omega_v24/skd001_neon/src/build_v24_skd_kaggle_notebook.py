"""Builds the self-contained Kaggle Tesla T4x2 GPU Notebook for OMEGA v2.4-SKD (SKD-001).

Strict compliance with ProtoMind Master Plan Section 10 & v2.4 Phase D requirements:
- Code cells ONLY (0 markdown cells).
- Self-contained embedded base64 ZIP of all verified v2.4 source & contract files (with SHA-256 verification on unpack).
- Explicit EXECUTION_MODE selector (default: 'GPU_DEV'; separate 'VERIFY_ONLY', 'SMOKE', 'RESUME', 'EXPORT_PARTIAL').
- Prints actual EXECUTION_MODE, device, CUDA status, and provenance hashes loudly on start and finish.
- Strictly separates _COMPLETE.zip vs _PARTIAL.zip and raises loud warnings/errors if expected artifacts are missing.
- Optional RCLONE_CONF_B64 Kaggle Secret upload (zero hardcoded secrets or tokens!).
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
    'SKD_001_DEV_CONTRACT.json',
    'src/envs_v24_skd.py',
    'src/omega_v24_skd_core.py',
    'src/skd_interventions_v24.py',
    'src/infra_v24.py',
    'src/verify_v24_skd_mech.py',
    'src/run_cpu_dev_v24.py',
]


def build_embedded_zip_b64() -> tuple[str, str, int]:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in EMBED_FILES:
            p = ROOT_DIR / rel
            assert p.exists(), f'Missing file to embed: {p}'
            zf.write(p, arcname=rel)
    raw = buf.getvalue()
    sha = hashlib.sha256(raw).hexdigest()
    b64 = base64.b64encode(raw).decode('ascii')
    return b64, sha, len(raw)


def make_code_cell(src: str) -> dict:
    # Validate syntax via AST before writing!
    ast.parse(src)
    lines = [ln + '\n' for ln in src.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip('\n')
    return {
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': lines,
    }


def build_notebook(out_path: pathlib.Path) -> dict:
    b64, zip_sha, zip_len = build_embedded_zip_b64()
    b64_chunks = [b64[i:i + 120] for i in range(0, len(b64), 120)]
    b64_literal = '(\n' + '\n'.join(f'    {c!r}' for c in b64_chunks) + '\n)'

    cell1 = f"""# CELL 1: Configuration, Execution Mode & Runtime Provenance Banner
import os, sys, json, time, pathlib, platform, torch

EXECUTION_MODE = os.environ.get('OMEGA_V24_EXECUTION_MODE', 'GPU_DEV')  # 'GPU_DEV' | 'VERIFY_ONLY' | 'SMOKE' | 'RESUME' | 'EXPORT_PARTIAL'
RUN_ID = os.environ.get('OMEGA_V24_RUN_ID', 'skd001_gpu_dev1')
DEV_ROOTS_STR = os.environ.get('OMEGA_V24_DEV_ROOTS', '71001,71002,71003,71004,71005,71006,71007,71008')
UPLOAD_TO_DRIVE = os.environ.get('OMEGA_V24_UPLOAD_DRIVE', '0') == '1'
DRIVE_REMOTE_DIR = os.environ.get('OMEGA_V24_DRIVE_DIR', 'gdrive:ProtoMind-Archive/omega_v24_skd_neon/gpu_runs')

VALID_MODES = ('GPU_DEV', 'VERIFY_ONLY', 'SMOKE', 'RESUME', 'EXPORT_PARTIAL')
assert EXECUTION_MODE in VALID_MODES, f'Invalid EXECUTION_MODE={{EXECUTION_MODE}}; expected one of {{VALID_MODES}}'

WORK_ROOT = pathlib.Path(os.environ.get('OMEGA_V24_WORK_ROOT', '/kaggle/working/omega_v24_skd_run' if pathlib.Path('/kaggle/working').exists() else str(pathlib.Path.cwd() / 'omega_v24_skd_work')))
WORK_ROOT.mkdir(parents=True, exist_ok=True)
OUT_EXPOSED_DIR = pathlib.Path('/kaggle/working') if pathlib.Path('/kaggle/working').exists() else WORK_ROOT

USE_CUDA = torch.cuda.is_available()
N_GPUS = torch.cuda.device_count() if USE_CUDA else 0
DEVICE = 'cuda:0' if USE_CUDA else 'cpu'

print('=' * 72)
print(f'[OMEGA v2.4-SKD] EXECUTION_MODE = {{EXECUTION_MODE}} | RUN_ID = {{RUN_ID}}')
print(f'  PyTorch={{torch.__version__}} | Python={{platform.python_version()}} | CUDA={{USE_CUDA}} (n_gpus={{N_GPUS}}) | DEVICE={{DEVICE}}')
if USE_CUDA:
    for g in range(N_GPUS):
        print(f'  GPU {{g}}: {{torch.cuda.get_device_name(g)}}')
else:
    print('  [NOTICE] CUDA NOT AVAILABLE -> Running on CPU (DO NOT report CPU results as GPU/CUDA verified!)')
print(f'  WORK_ROOT={{WORK_ROOT}} | EXPOSED_DIR={{OUT_EXPOSED_DIR}}')
print('=' * 72)
"""

    cell2 = f"""# CELL 2: Self-Contained Source Unpack & Cryptographic SHA-256 Integrity Verification
import base64, hashlib, zipfile

EMBEDDED_ZIP_SHA256 = {zip_sha!r}
EMBEDDED_ZIP_BYTES = {zip_len}
EMBEDDED_B64 = {b64_literal}

raw_zip = base64.b64decode(EMBEDDED_B64)
actual_sha = hashlib.sha256(raw_zip).hexdigest()
assert len(raw_zip) == EMBEDDED_ZIP_BYTES, f'Size mismatch: {{len(raw_zip)}} != {{EMBEDDED_ZIP_BYTES}}'
assert actual_sha == EMBEDDED_ZIP_SHA256, f'SHA-256 mismatch: {{actual_sha}} != {{EMBEDDED_ZIP_SHA256}}'

BUNDLE_DIR = WORK_ROOT / 'bundle'
BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
zip_tmp = WORK_ROOT / '_embedded_v24_src.zip'
zip_tmp.write_bytes(raw_zip)
with zipfile.ZipFile(zip_tmp, 'r') as zf:
    zf.extractall(BUNDLE_DIR)
zip_tmp.unlink(missing_ok=True)

SRC_DIR = BUNDLE_DIR / 'src'
CONTRACT_PATH = BUNDLE_DIR / 'SKD_001_DEV_CONTRACT.json'
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import envs_v24_skd as envs
import infra_v24 as infra
import omega_v24_skd_core as core
import skd_interventions_v24 as inter
import verify_v24_skd_mech as mech
import run_cpu_dev_v24 as runner

PROVENANCE = infra.compute_provenance_bundle(SRC_DIR, CONTRACT_PATH, RUN_ID, DEVICE)
print(f'[UNPACK OK] Embedded ZIP SHA-256 verified: {{actual_sha[:16]}}... ({{EMBEDDED_ZIP_BYTES}} B)')
print(f'[PROVENANCE] combined_sha256={{PROVENANCE["combined_provenance_sha256"][:16]}}... core={{PROVENANCE["core_sha256"][:12]}}')
"""

    cell3 = """# CELL 3: Mandatory 10-Point Mechanical & Causal Verification Gate
VERIFY_OUT = WORK_ROOT / 'reports' / f'v24_skd_mech_verification_{"cuda" if USE_CUDA else "cpu"}.json'
VERIFY_RES = mech.run_verification(device=DEVICE, out_json=VERIFY_OUT)
print(f"[MECH GATE] VERDICT={VERIFY_RES['verdict']} ({VERIFY_RES['passed']}) in {VERIFY_RES['wall_seconds']}s on {DEVICE}")
for k, v in VERIFY_RES['checks'].items():
    print(f"  [{'PASS' if v['pass'] else 'FAIL'}] {k}")
assert VERIFY_RES['verdict'] == 'MECHANICAL_PASS', f"ABORTED: Mechanical verification failed ({VERIFY_RES['passed']})!"
"""

    cell4 = """# CELL 4: Staged Execution Engine (VERIFY_ONLY | SMOKE | GPU_DEV | RESUME | EXPORT_PARTIAL)
import concurrent.futures

RUN_DIR = WORK_ROOT / 'runs' / RUN_ID
RUN_DIR.mkdir(parents=True, exist_ok=True)
allow_reuse = (EXECUTION_MODE == 'RESUME')

if EXECUTION_MODE == 'VERIFY_ONLY':
    roots_to_run = [71001]
    s1_all, s2_all = runner.build_dev_specs(RUN_DIR, PROVENANCE, roots_to_run, device=DEVICE)
    s1_specs = [s for s in s1_all if s['family'] == 'E2_compositional_reemerge' and s['arm'] in ('Monolithic_MaxMatched', 'SKD_Unified')]
    s2_specs = [s for s in s2_all if s['family'] == 'E7_action_disambig']
elif EXECUTION_MODE == 'SMOKE':
    roots_to_run = [71001, 71002]
    s1_all, s2_all = runner.build_dev_specs(RUN_DIR, PROVENANCE, roots_to_run, device=DEVICE)
    s1_specs = [s for s in s1_all if s['family'] in ('E1_monolithic_dense', 'E2_compositional_reemerge', 'E5_null_noise')]
    s2_specs = [s for s in s2_all if s['family'] == 'E7_action_disambig']
elif EXECUTION_MODE in ('GPU_DEV', 'RESUME'):
    roots_to_run = [int(x.strip()) for x in DEV_ROOTS_STR.split(',') if x.strip()]
    for rt in roots_to_run:
        assert rt not in envs.LOCKED_CONFIRM_ROOTS, f'FORBIDDEN locked confirmation root: {rt}'
    s1_specs, s2_specs = runner.build_dev_specs(RUN_DIR, PROVENANCE, roots_to_run, device=DEVICE)
elif EXECUTION_MODE == 'EXPORT_PARTIAL':
    s1_specs, s2_specs = [], []

for sp in s1_specs + s2_specs:
    sp['allow_verified_reuse'] = allow_reuse

# Distribute across 2 GPUs if N_GPUS >= 2
if USE_CUDA and N_GPUS >= 2:
    for idx, sp in enumerate(s1_specs):
        sp['device'] = f'cuda:{idx % N_GPUS}'
    for idx, sp in enumerate(s2_specs):
        sp['device'] = f'cuda:{idx % N_GPUS}'

EXPECTED_TOTAL = len(s1_specs) + len(s2_specs)
S1_RESULTS, S2_RESULTS = [], []
RUN_ERROR = None

if EXECUTION_MODE != 'EXPORT_PARTIAL':
    print(f'[EXEC] Mode={EXECUTION_MODE} | S1={len(s1_specs)} + S2={len(s2_specs)} = {EXPECTED_TOTAL} jobs')
    t_run = time.perf_counter()
    try:
        done = 0
        for sp in s1_specs:
            r = runner.run_s1_job(sp)
            S1_RESULTS.append(r)
            done += 1
            if done <= 4 or done % 8 == 0 or done == EXPECTED_TOTAL:
                print(f'  [{done}/{EXPECTED_TOTAL}] S1 {r["family"]} | {r["arm"]} | r{r["root"]} -> end={r["eval_end"]["eval_nll"]:.4f} ({r["wall_seconds"]:.1f}s)')
        for sp in s2_specs:
            r = runner.run_s2_root_bundle(sp)
            S2_RESULTS.append(r)
            done += 1
            act_e = r['policies']['Active_SKD_Inquiry']['eval_end']['eval_nll']
            pas_e = r['policies']['Passive_Exogenous']['eval_end']['eval_nll']
            print(f'  [{done}/{EXPECTED_TOTAL}] S2 {r["family"]} | r{r["root"]} -> Active={act_e:.4f} vs Passive={pas_e:.4f} ({r["wall_seconds"]:.1f}s)')
    except Exception as exc:
        RUN_ERROR = repr(exc)
        print(f'[ERROR] Interrupted with partial results ({len(S1_RESULTS) + len(S2_RESULTS)}/{EXPECTED_TOTAL}): {RUN_ERROR}')
    print(f'[EXEC FINISHED] Completed {len(S1_RESULTS) + len(S2_RESULTS)}/{EXPECTED_TOTAL} in {time.perf_counter() - t_run:.1f}s')
else:
    jobs_dir = RUN_DIR / 'jobs'
    if jobs_dir.exists():
        for jf in sorted(jobs_dir.glob('S1__*.json')):
            S1_RESULTS.append(json.loads(jf.read_text(encoding='utf-8')))
        for jf in sorted(jobs_dir.glob('S2__*.json')):
            S2_RESULTS.append(json.loads(jf.read_text(encoding='utf-8')))
    print(f'[EXPORT_PARTIAL] Loaded {len(S1_RESULTS)} S1 + {len(S2_RESULTS)} S2 existing job JSONs from {jobs_dir}')
"""

    cell5 = """# CELL 5: Fail-Safe Archive Export (_COMPLETE.zip vs _PARTIAL.zip), Missing-File Warnings & Optional Drive Upload
import shutil, subprocess

COMPLETED_TOTAL = len(S1_RESULTS) + len(S2_RESULTS)
IS_COMPLETE = (RUN_ERROR is None) and (EXPECTED_TOTAL > 0) and (COMPLETED_TOTAL == EXPECTED_TOTAL) and (EXECUTION_MODE != 'EXPORT_PARTIAL')

if COMPLETED_TOTAL > 0:
    SUMMARY_PATH = RUN_DIR / f'summary_{RUN_ID}_{EXECUTION_MODE.lower()}.json'
    SUMMARY_OBJ = runner.aggregate_dev_summary(S1_RESULTS, S2_RESULTS, PROVENANCE, SUMMARY_PATH)
    print(f'[SUMMARY WRITTEN] {SUMMARY_PATH} ({SUMMARY_PATH.stat().st_size} B)')
else:
    print('[WARNING] ZERO completed jobs — summary JSON NOT generated!')
    SUMMARY_PATH = None

# Copy mechanical verification report into RUN_DIR/reports so everything is bundled
rep_dst = RUN_DIR / 'reports'
rep_dst.mkdir(parents=True, exist_ok=True)
if VERIFY_OUT.exists():
    shutil.copy2(VERIFY_OUT, rep_dst / VERIFY_OUT.name)

ZIP_BASE = OUT_EXPOSED_DIR / f'PM_OMEGA_V24_{RUN_ID.upper()}_{EXECUTION_MODE}'
OUT_ZIP = infra.export_verified_zip(
    RUN_DIR, ZIP_BASE,
    is_complete=IS_COMPLETE,
    expected_job_count=max(1, EXPECTED_TOTAL),
    completed_job_count=COMPLETED_TOTAL,
)
OUT_ZIP_SHA = infra.sha256_file(OUT_ZIP)

# Explicit existence & non-empty verification warning check
EXPECTED_OUTPUTS = [VERIFY_OUT, OUT_ZIP] + ([SUMMARY_PATH] if SUMMARY_PATH else [])
MISSING = [str(p) for p in EXPECTED_OUTPUTS if (p is None or not p.exists() or p.stat().st_size == 0)]
if MISSING:
    print(f'[CRITICAL WARNING] Expected output files missing or empty: {MISSING}')
    raise RuntimeError(f'Missing expected artifacts: {MISSING}')

print('=' * 72)
print(f'[FINAL STATUS] EXECUTION_MODE={EXECUTION_MODE} | COMPLETE={IS_COMPLETE} ({COMPLETED_TOTAL}/{EXPECTED_TOTAL})')
print(f'  ARCHIVE : {OUT_ZIP.name} ({OUT_ZIP.stat().st_size} B)')
print(f'  SHA-256 : {OUT_ZIP_SHA}')
print(f'  DEVICE  : {DEVICE} (CUDA={USE_CUDA})')
print('=' * 72)

if UPLOAD_TO_DRIVE:
    rclone_b64 = None
    try:
        from kaggle_secrets import UserSecretsClient
        rclone_b64 = UserSecretsClient().get_secret('RCLONE_CONF_B64')
    except Exception:
        rclone_b64 = os.environ.get('RCLONE_CONF_B64')
    if not rclone_b64:
        print('[WARNING] UPLOAD_TO_DRIVE=1 but RCLONE_CONF_B64 secret not found; skipping Drive upload.')
    else:
        rconf = WORK_ROOT / '.rclone_runtime.conf'
        rconf.write_bytes(base64.b64decode(rclone_b64))
        try:
            subprocess.run(['rclone', '--config', str(rconf), 'copy', str(OUT_ZIP), DRIVE_REMOTE_DIR, '--checksum'], check=True)
            print(f'[DRIVE UPLOAD OK] Uploaded {OUT_ZIP.name} -> {DRIVE_REMOTE_DIR}')
        finally:
            rconf.unlink(missing_ok=True)
"""

    nb = {
        'nbformat': 4,
        'nbformat_minor': 5,
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': '3.10.0'},
        },
        'cells': [
            make_code_cell(cell1),
            make_code_cell(cell2),
            make_code_cell(cell3),
            make_code_cell(cell4),
            make_code_cell(cell5),
        ],
    }
    out_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding='utf-8')
    return {
        'notebook_path': str(out_path),
        'notebook_bytes': out_path.stat().st_size,
        'notebook_sha256': hashlib.sha256(out_path.read_bytes()).hexdigest(),
        'embedded_zip_bytes': zip_len,
        'embedded_zip_sha256': zip_sha,
        'n_code_cells': len(nb['cells']),
        'n_markdown_cells': 0,
    }


if __name__ == '__main__':
    out = ROOT_DIR / 'PM_OMEGA_V24_SKD001_GPU_DEV.ipynb'
    info = build_notebook(out)
    print(json.dumps(info, indent=2))
