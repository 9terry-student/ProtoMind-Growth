"""Builds self-contained executable Kaggle Tesla T4 x 2 GPU notebook for ProtoMind-OMEGA v2.3-RPC (RKG-002).

Strictly complies with Research Constitution Section 10 & RKG-002 Phase D requirements:
  - Code cells ONLY (0 markdown cells).
  - Default EXECUTION_MODE = 'GPU_DEV' (clearly separated from 'VERIFY_ONLY', 'SMOKE', 'RESUME', 'EXPORT_PARTIAL').
  - Self-contained SHA-256 verified embedded source + contract ZIP.
  - Strict separation of COMPLETE vs PARTIAL ZIPs (`_COMPLETE.zip` vs `_PARTIAL.zip`).
  - Automatic fail-safe PARTIAL ZIP creation on interruption or failure + explicit warning if no ZIP exists.
  - Exposes final ZIPs directly in `/kaggle/working/` + SHA-256 full-member verification.
  - Optional rclone Google Drive backup via Kaggle Secret `RCLONE_CONF_B64` (zero hardcoded secrets) + clear manual save paths.
  - Never re-runs completed lifetimes (`--resume` skips RESULT_COMMITTED & groups unequal checkpoints cleanly).
  - Zero cross-experiment mixing (`experiment_id` + `run_id` + `runtime_identity` isolation).
"""
from __future__ import annotations
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

PACK_SRC_FILES = [
    'envs_v23_next.py',
    'omega_v23_rpc_core.py',
    'rkg_interventions_v23_next.py',
    'infra_v23_next.py',
    'runner_v23_next.py',
    'verify_v23_rpc_mech.py',
]
PACK_ROOT_FILES = [
    'RKG_002_FOLLOWUP_DEV_CONTRACT.json',
]


def build_notebook(project_root: Path, out_ipynb: Path):
    src_dir = project_root / 'src'
    manifest = {'files': {}}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name in PACK_SRC_FILES:
            data = (src_dir / name).read_bytes()
            manifest['files'][name] = {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
            zf.writestr(name, data)
        for name in PACK_ROOT_FILES:
            data = (project_root / name).read_bytes()
            manifest['files'][name] = {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
            zf.writestr(name, data)
        zf.writestr('INPUT_MANIFEST.json', json.dumps(manifest, indent=2).encode('utf-8'))

    raw_zip = buf.getvalue()
    zip_sha = hashlib.sha256(raw_zip).hexdigest()
    b64 = base64.b64encode(raw_zip).decode('ascii')

    cell0 = f"""# Cell 0: ProtoMind-OMEGA v2.3-RPC (RKG-002) — Setup, Mode Switch, SHA-256 Unpack & Drive Helpers
import os, sys, hashlib, base64, io, zipfile, json, subprocess, time, shutil
from datetime import datetime, timezone
from pathlib import Path

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_k] = '1'

# =============================================================================
# EXECUTION MODE SWITCH (Default: 'GPU_DEV' — separated cleanly from 'VERIFY_ONLY'!)
#   'GPU_DEV'        -> Setup -> Integrity -> Cached/Necessary CUDA Verify -> Canary -> Full 100-Job RKG-002 GPU DEV -> Export
#   'VERIFY_ONLY'    -> Force full 15-point CUDA Mechanical & Phase A Verification + Canary ONLY (no DEV training!)
#   'SMOKE'          -> Setup -> Integrity -> Verify -> Isolated 12-block Smoke Run -> Export
#   'RESUME'         -> Restore previous PARTIAL ZIP & cache from /kaggle/input or Drive -> Resume remaining jobs ONLY!
#   'EXPORT_PARTIAL' -> Immediately package race-free PARTIAL ZIP of current checkpoints/results + Drive backup
# =============================================================================
EXECUTION_MODE = 'GPU_DEV'
BATCH_SIZE = 8                     # Safe deterministic FP32 batch size for Tesla T4 x 2
HEARTBEAT_SEC = 30.0               # Guaranteed <=30s live progress heartbeat
FORCE_REVERIFY = False             # Set True to bypass validation cache
RESTORE_FROM_KAGGLE_INPUT = True   # Auto-discover previous cache / PARTIAL ZIP in /kaggle/input/
RESTORE_FROM_DRIVE = True          # Pull cache / PARTIAL ZIP via RCLONE_CONF_B64 if available
RESUME_ARCHIVE_PATH = ''           # Optional explicit path to PM_OMEGA_V23_RKG002_*_PARTIAL.zip
UPLOAD_TO_DRIVE = True             # Uses Kaggle Secret RCLONE_CONF_B64 (ZERO hardcoded secrets!)
DRIVE_REMOTE_DIR = 'gdrive:ProtoMind-Archive/omega_v23_rkg_followup_neon/kaggle_runs'
ALLOW_CPU_DRYRUN = False           # Keep False on Kaggle GPU; set True ONLY for local CPU dry-run testing!

import torch
print('Python:', sys.version.split()[0], '| PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())
for _i in range(torch.cuda.device_count()):
    _p = torch.cuda.get_device_properties(_i)
    print(f'  GPU {{_i}}: {{_p.name}} ({{_p.total_memory / 1024**3:.1f}} GB, SM {{_p.major}}.{{_p.minor}})')
if EXECUTION_MODE != 'EXPORT_PARTIAL' and (not ALLOW_CPU_DRYRUN):
    assert torch.cuda.is_available(), 'Select GPU accelerator (Tesla T4 x 2 recommended) or set ALLOW_CPU_DRYRUN=True for CPU dry-run!'

TARGET_DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'
ROOT = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path.cwd()
KAGGLE_INPUT_ROOT = Path('/kaggle/input') if Path('/kaggle/input').exists() else None
WORK = ROOT / 'omega_v23_rpc_engine'
REPORTS_DIR = WORK / 'v23_rpc_reports'
CACHE_DIR = WORK / 'v23_rpc_verify_cache'
OUT_DIR = WORK / 'rkg002_gpu_dev_out'
for _d in (WORK, REPORTS_DIR, CACHE_DIR, OUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

EXPECTED_ZIP_SHA256 = '{zip_sha}'
PAYLOAD_B64 = '{b64}'

_raw = base64.b64decode(PAYLOAD_B64)
assert hashlib.sha256(_raw).hexdigest() == EXPECTED_ZIP_SHA256, 'Embedded v2.3-RPC bundle SHA-256 mismatch!'
with zipfile.ZipFile(io.BytesIO(_raw)) as _zf:
    assert _zf.testzip() is None
    for _name in _zf.namelist():
        assert Path(_name).name == _name
        (WORK / _name).write_bytes(_zf.read(_name))

INPUT_MANIFEST = json.loads((WORK / 'INPUT_MANIFEST.json').read_text(encoding='utf-8'))
for _name, _meta in INPUT_MANIFEST['files'].items():
    _b = (WORK / _name).read_bytes()
    assert len(_b) == _meta['bytes'] and hashlib.sha256(_b).hexdigest() == _meta['sha256'], f'Integrity failed: {{_name}}'

os.chdir(WORK)
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))
print(f'[OK] Verified {{len(INPUT_MANIFEST["files"])}} v2.3-RPC files in {{WORK}} | mode={{EXECUTION_MODE}} | device={{TARGET_DEVICE}} | bundle={{EXPECTED_ZIP_SHA256[:16]}}...')

def _get_rclone_conf():
    try:
        from kaggle_secrets import UserSecretsClient
        conf_b64 = UserSecretsClient().get_secret('RCLONE_CONF_B64')
    except Exception:
        return None
    if not conf_b64:
        return None
    conf_p = Path('/tmp/rclone_pm_v23rpc.conf')
    conf_p.write_bytes(base64.b64decode(conf_b64))
    os.chmod(conf_p, 0o600)
    if shutil.which('rclone') is None:
        subprocess.run(['apt-get', '-qq', 'update'], check=False)
        subprocess.run(['apt-get', '-qq', 'install', '-y', 'rclone'], check=False)
    return conf_p if shutil.which('rclone') is not None else None

def upload_file_via_rclone(local_path: Path, remote_subdir: str = ''):
    if not UPLOAD_TO_DRIVE:
        print(f'[Drive] UPLOAD_TO_DRIVE=False; manual save available at {{local_path}}')
        return False
    conf_p = _get_rclone_conf()
    if conf_p is None:
        print(f'[Drive] Kaggle Secret RCLONE_CONF_B64 unavailable. Manual save path: {{local_path}}')
        return False
    try:
        dst = DRIVE_REMOTE_DIR + (f'/{{remote_subdir}}' if remote_subdir else '')
        subprocess.run(['rclone', '--config', str(conf_p), 'mkdir', dst], check=True)
        subprocess.run(['rclone', '--config', str(conf_p), 'copy', str(local_path), dst, '--checksum', '-v'], check=True)
        out = subprocess.check_output(['rclone', '--config', str(conf_p), 'lsjson', f'{{dst}}/{{local_path.name}}'], text=True)
        info = json.loads(out)
        assert info and int(info[0]['Size']) == local_path.stat().st_size, 'Drive upload size check failed!'
        print(f'[Drive] VERIFIED UPLOAD: {{local_path.name}} ({{local_path.stat().st_size}} B) -> {{dst}}')
        return True
    finally:
        conf_p.unlink(missing_ok=True)

def download_latest_from_drive(remote_subdir: str, prefix: str, dst_dir: Path):
    if not RESTORE_FROM_DRIVE:
        return None
    conf_p = _get_rclone_conf()
    if conf_p is None:
        return None
    try:
        src_dir = DRIVE_REMOTE_DIR + (f'/{{remote_subdir}}' if remote_subdir else '')
        res = subprocess.run(['rclone', '--config', str(conf_p), 'lsjson', src_dir], capture_output=True, text=True)
        if res.returncode != 0 or not res.stdout.strip():
            return None
        items = [x for x in json.loads(res.stdout) if (not x.get('IsDir')) and x.get('Name', '').startswith(prefix) and x.get('Name', '').endswith('.zip')]
        if not items:
            return None
        items.sort(key=lambda x: x.get('ModTime', ''), reverse=True)
        chosen = items[0]['Name']
        dst_dir.mkdir(parents=True, exist_ok=True)
        local_dst = dst_dir / chosen
        subprocess.run(['rclone', '--config', str(conf_p), 'copy', f'{{src_dir}}/{{chosen}}', str(dst_dir), '--checksum'], check=True)
        if local_dst.exists() and local_dst.stat().st_size == int(items[0]['Size']):
            print(f'[Drive Restore] Pulled {{chosen}} ({{local_dst.stat().st_size}} B)')
            return local_dst
        return None
    finally:
        conf_p.unlink(missing_ok=True)

def package_verify_and_reports_zip():
    items = []
    for tag, d in (('reports', REPORTS_DIR), ('cache', CACHE_DIR)):
        if d.exists():
            for p in sorted(d.glob('*')):
                if p.is_file() and not p.name.endswith('.tmp'):
                    items.append((f'{{tag}}/{{p.name}}', p))
    if not items:
        return None
    rep_zip = ROOT / 'PM_OMEGA_V23_RKG002_VERIFY_AND_REPORTS.zip'
    tmp_zip = rep_zip.with_name(rep_zip.name + '.tmp')
    man = {{'schema': 'omega_v23_rpc_reports_v2', 'bundle_sha256': EXPECTED_ZIP_SHA256, 'files': {{}}}}
    with zipfile.ZipFile(tmp_zip, 'w', zipfile.ZIP_DEFLATED) as zf:
        for arc, p in items:
            b = p.read_bytes()
            man['files'][arc] = {{'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest()}}
            zf.writestr(arc, b)
        zf.writestr('SHA256_MANIFEST_REPORTS.json', json.dumps(man, indent=2).encode('utf-8'))
    os.replace(tmp_zip, rep_zip)
    print(f'[Reports+Cache] Packaged {{len(items)}} files -> {{rep_zip}}')
    return rep_zip

def restore_partial_archive(archive_path: str = ''):
    import infra_v23_next as infra
    cand = Path(archive_path) if archive_path else None
    if cand is None or not cand.exists():
        cands = []
        if RESTORE_FROM_KAGGLE_INPUT and KAGGLE_INPUT_ROOT and KAGGLE_INPUT_ROOT.exists():
            cands.extend(KAGGLE_INPUT_ROOT.rglob('PM_OMEGA_V23_RKG002_*_PARTIAL.zip'))
        if cands:
            cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            cand = cands[0]
    if cand is None or not cand.exists():
        cand = download_latest_from_drive('results', 'PM_OMEGA_V23_RKG002_', WORK / '_drive_restore_tmp')
    if cand is None or not cand.exists():
        print('[Resume] No external PARTIAL ZIP found; continuing from local OUT_DIR if present.')
        return None
    with zipfile.ZipFile(cand) as zf:
        assert zf.testzip() is None, f'Corrupt partial ZIP: {{cand}}'
        man = json.loads(zf.read('SHA256_MANIFEST.json'))
        plan = json.loads(zf.read('run_plan.json'))
        target_dir = OUT_DIR / f"{{plan['mode']}}_{{plan['run_id']}}"
        target_dir.mkdir(parents=True, exist_ok=True)
        restored = 0
        for rel, meta in man['files'].items():
            rp = Path(rel)
            assert not rp.is_absolute() and '..' not in rp.parts, f'Unsafe archive path: {{rel}}'
            b = zf.read(rel)
            assert len(b) == meta['bytes'] and hashlib.sha256(b).hexdigest() == meta['sha256'], f'SHA mismatch: {{rel}}'
            dst = target_dir / rp
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(b)
                restored += 1
    print(f'[Resume] Verified & restored {{restored}} files from {{cand.name}} -> {{target_dir}}')
    return target_dir
"""

    cell1 = """# Cell 1: Cross-Session Resume Restoration (NEVER mixes independent experiments!)
if EXECUTION_MODE == 'RESUME' or bool(RESUME_ARCHIVE_PATH):
    restore_partial_archive(RESUME_ARCHIVE_PATH)
else:
    print(f'[Restore] Mode={EXECUTION_MODE}; using clean run-ID-isolated directory under {OUT_DIR}.')
"""

    cell2 = """# Cell 2: Validation-Cache-Aware 15-Point Mechanical & Phase A Causal Verification + Canary
import hashlib, json, subprocess, sys

def _cache_key():
    gname = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
    obj = {
        'input_manifest': INPUT_MANIFEST['files'],
        'torch': str(torch.__version__),
        'cuda': str(torch.version.cuda),
        'gpu': gname,
        'mode': 'fp32_deterministic_no_tf32',
    }
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode('utf-8')).hexdigest()

if EXECUTION_MODE in ('GPU_DEV', 'VERIFY_ONLY', 'SMOKE', 'RESUME'):
    ck = _cache_key()
    cfile = CACHE_DIR / f'verify_cache_{ck[:16]}.json'
    rep_p = REPORTS_DIR / f'v23_rpc_verify_{TARGET_DEVICE.replace(":", "_")}.json'
    hit = False
    if (not FORCE_REVERIFY) and EXECUTION_MODE != 'VERIFY_ONLY' and cfile.exists() and rep_p.exists():
        cobj = json.loads(cfile.read_text(encoding='utf-8'))
        if cobj.get('cache_key') == ck and cobj.get('verdict') == 'MECHANICAL_PASS' and hashlib.sha256(rep_p.read_bytes()).hexdigest() == cobj.get('report_sha256'):
            hit = True
            print(f'[Verify Cache HIT] Reusing verified 15/15 MECHANICAL_PASS (key={ck[:16]})')

    if not hit:
        print(f'[Verify] Running 15-point Mechanical & Phase A Causal Suite on {TARGET_DEVICE}...', flush=True)
        subprocess.run([sys.executable, 'verify_v23_rpc_mech.py', '--device', TARGET_DEVICE, '--out', str(rep_p)], cwd=WORK, check=True)
        rep = json.loads(rep_p.read_text(encoding='utf-8'))
        assert rep['verdict'] == 'MECHANICAL_PASS', f'Verification FAILED: {rep}'
        cfile.write_text(json.dumps({'cache_key': ck, 'verdict': rep['verdict'], 'elapsed_s': rep['elapsed_seconds'], 'report_sha256': hashlib.sha256(rep_p.read_bytes()).hexdigest()}, indent=2), encoding='utf-8')
        print(f'[Verify] 15/15 MECHANICAL_PASS in {rep["elapsed_seconds"]}s!')
        rz = package_verify_and_reports_zip()
        if rz is not None:
            upload_file_via_rclone(rz, remote_subdir='reports')

    # Always run fast 4-job Canary to confirm end-to-end checkpoint & COMPLETE ZIP pipeline on live hardware
    print('[Canary] Running 4-job end-to-end Canary...', flush=True)
    subprocess.run([
        sys.executable, 'runner_v23_next.py', '--mode', 'canary',
        '--out-dir', str(OUT_DIR / 'canary'), '--device', TARGET_DEVICE,
        '--batch-size', '4', '--heartbeat-sec', str(HEARTBEAT_SEC), '--resume',
    ], cwd=WORK, check=True)
else:
    print(f'[Verify+Canary] Skipped in mode={EXECUTION_MODE}.')
"""

    cell3 = """# Cell 3: Primary Execution — GPU DEV / SMOKE / RESUME (with Automatic Fail-Safe PARTIAL ZIP on Interruption!)
import subprocess, sys

if EXECUTION_MODE == 'VERIFY_ONLY':
    print('[Exec] VERIFY_ONLY mode selected; stopping cleanly before DEV training.')
elif EXECUTION_MODE == 'EXPORT_PARTIAL':
    print('[Exec] EXPORT_PARTIAL mode selected; jumping directly to Cell 4 partial export.')
else:
    run_mode = 'smoke' if EXECUTION_MODE == 'SMOKE' else 'gpu_dev'
    cmd = [
        sys.executable, 'runner_v23_next.py',
        '--mode', run_mode,
        '--out-dir', str(OUT_DIR),
        '--device', 'auto' if torch.cuda.is_available() else 'cpu',
        '--batch-size', str(BATCH_SIZE),
        '--heartbeat-sec', str(HEARTBEAT_SEC),
        '--resume',
    ]
    print(f'[Exec] Launching {run_mode.upper()} (100 focused DEV lifetimes; Confirmation 62001..62012 LOCKED):', ' '.join(cmd), flush=True)
    exec_err = None
    try:
        subprocess.run(cmd, cwd=WORK, check=True)
    except BaseException as exc:
        exec_err = exc
        print(f'[WARNING] Execution interrupted or failed ({type(exc).__name__}: {exc})! Generating fail-safe PARTIAL ZIP...', flush=True)
        subprocess.run([sys.executable, 'runner_v23_next.py', '--mode', run_mode, '--out-dir', str(OUT_DIR), '--device', TARGET_DEVICE, '--batch-size', str(BATCH_SIZE), '--export-partial'], cwd=WORK, check=False)
    if exec_err is not None:
        raise exec_err
"""

    cell4 = """# Cell 4: Strict COMPLETE vs PARTIAL ZIP Verification, /kaggle/working Exposure, Explicit No-ZIP Warning & Drive Backup
import hashlib, json, shutil, subprocess, sys, zipfile
from pathlib import Path

if EXECUTION_MODE == 'EXPORT_PARTIAL':
    subprocess.run([
        sys.executable, 'runner_v23_next.py', '--mode', 'gpu_dev',
        '--out-dir', str(OUT_DIR), '--device', TARGET_DEVICE,
        '--batch-size', str(BATCH_SIZE), '--export-partial',
    ], cwd=WORK, check=True)

rep_zip = package_verify_and_reports_zip()
if rep_zip is not None:
    upload_file_via_rclone(rep_zip, remote_subdir='reports')

found_zips = sorted(OUT_DIR.rglob('PM_OMEGA_V23_RKG002_*.zip'))
if not found_zips:
    print('[EXPLICIT WARNING] NO result or partial ZIP archive was found under', OUT_DIR, '— check previous cell logs!')
else:
    for zpath in found_zips:
        with zipfile.ZipFile(zpath) as zf:
            assert zf.testzip() is None, f'Corrupt ZIP: {zpath}'
            assert 'SHA256_MANIFEST.json' in zf.namelist(), f'Missing SHA256_MANIFEST.json in {zpath}'
            man = json.loads(zf.read('SHA256_MANIFEST.json'))
            for rel, meta in man['files'].items():
                b = zf.read(rel)
                assert len(b) == meta['bytes'] and hashlib.sha256(b).hexdigest() == meta['sha256'], f'SHA mismatch: {rel}'
            zsha = hashlib.sha256(zpath.read_bytes()).hexdigest()
            zclass = man.get('archive_class', 'PARTIAL' if man.get('is_partial') else 'COMPLETE')
            print(
                f'[VERIFIED {zclass}] {zpath.name} | files={len(man["files"])} | '
                f'verified={man.get("n_jobs_verified")}/{man.get("n_jobs_planned")} '
                f'(in_progress={man.get("n_jobs_in_progress", 0)}) | complete={man.get("is_complete")} | sha256={zsha}'
            )
            # Expose directly in /kaggle/working so Kaggle Save Version preserves it!
            mirror = ROOT / zpath.name
            if mirror.resolve() != zpath.resolve():
                shutil.copy2(zpath, mirror)
            print(f'  -> Exposed in working root: {mirror}')
            upload_file_via_rclone(mirror, remote_subdir='results')
"""

    def _code_cell(src: str):
        lines = [line + '\n' for line in src.splitlines()]
        if lines:
            lines[-1] = lines[-1].rstrip('\n')
        return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': lines}

    nb = {
        'cells': [_code_cell(c) for c in (cell0, cell1, cell2, cell3, cell4)],
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': '3.10.0'},
            'accelerator': 'GPU',
        },
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    out_ipynb.write_text(json.dumps(nb, indent=2), encoding='utf-8')
    print(f'Built OMEGA v2.3-RPC Kaggle notebook: {out_ipynb} ({out_ipynb.stat().st_size} B | embedded_zip={len(raw_zip)} B | sha256={zip_sha})')


if __name__ == '__main__':
    root = Path(__file__).resolve().parent.parent
    build_notebook(root, root / 'PM_OMEGA_V23_RKG002_GPU_DEV.ipynb')
