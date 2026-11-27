"""Builds self-contained executable Kaggle T4x2 notebook for ProtoMind-OMEGA v2.2 R6.

Follows Research Constitution Section 10 (code cells only, 0 markdown cells, self-contained
SHA-256 verified bundle, optional rclone Drive upload/restore via Kaggle Secret RCLONE_CONF_B64
with zero hardcoded tokens/secrets).

Supported EXECUTION_MODE switches (Cell 0):
  - 'QUICK_START'          : Setup -> Cross-Session Restore -> Integrity -> Cached/Necessary CUDA Verify
                             -> Dual-GPU Canary -> Smoke -> Full 120-Job GPU DEV -> Verified Export
  - 'RECOVERY_EXPORT'      : Preserve existing R5 (/kaggle/working/omega_v22_r5_batched/) assets + SHA-256 archive + Drive upload
  - 'FULL_VERIFICATION'    : Force complete V1..V24 + Base M1..M12 CUDA verification + Dual-GPU Canary (updates & exports validation cache)
  - 'PERFORMANCE_PROFILE'  : Optional R5 vs R6 CUDA profiler & throughput benchmark (OFF by default in QUICK_START!)
  - 'GPU_DEV'              : Run Full 120-job DEV directly (after Integrity + Cached Verify + Canary)
  - 'RESUME'               : Cross-session restore of validation cache & latest partial ZIP -> Resume interrupted 120-job DEV
  - 'EXPORT_PARTIAL'       : Immediate race-free partial/mid-run results + ALL checkpoint generations + cache ZIP export
"""
from __future__ import annotations
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

PACK_FILES = [
    'envs_omega_v22.py',
    'omega_mc0_v22.py',
    'omega_mc0_v22_r5.py',
    'omega_mc0_v22_r6.py',
    'p17_batched.py',
    'checkpoint_manager.py',
    'scheduler_r6.py',
    'telemetry_r6.py',
    'cuda_canary_r6.py',
    'migrate_r5_to_r6.py',
    'runner_r5.py',
    'runner_r6.py',
    'gate_v22_mech.py',
    'gate_r6_verify.py',
    'profile_and_bench_r6.py',
    'GPU_DEV_CONTRACT.json',
    'R6_OPTIMIZATION_CONTRACT.json',
]


def build_notebook(src_dir: Path, out_ipynb: Path):
    manifest = {'files': {}}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name in PACK_FILES:
            p = src_dir / name
            data = p.read_bytes()
            manifest['files'][name] = {
                'bytes': len(data),
                'sha256': hashlib.sha256(data).hexdigest(),
            }
            zf.writestr(name, data)
        zf.writestr('INPUT_MANIFEST.json', json.dumps(manifest, indent=2).encode('utf-8'))

    raw_zip = buf.getvalue()
    zip_sha = hashlib.sha256(raw_zip).hexdigest()
    b64 = base64.b64encode(raw_zip).decode('ascii')

    cell0 = f"""# Cell 0: ProtoMind-OMEGA v2.2 R6 — Setup, Configuration, SHA-256 Unpack & Cross-Session Restore Helpers
import os, sys, hashlib, base64, io, zipfile, json, subprocess, time, shutil
from datetime import datetime, timezone
from pathlib import Path

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[k] = '1'

# =============================================================================
# EXECUTION MODE SWITCH (Choose ONE):
#   'RECOVERY_EXPORT'     -> Safely archive & preserve existing R5 Kaggle session assets first!
#   'QUICK_START'         -> Setup -> Cross-Session Cache Restore -> Necessary CUDA Verify -> Canary -> Smoke -> Full DEV -> Export
#   'FULL_VERIFICATION'   -> Force full V1..V24 + M1..M12 CUDA verification + Dual-GPU Canary (updates & exports cache!)
#   'PERFORMANCE_PROFILE' -> Run optional R5 vs R6 CUDA profiler & throughput benchmark
#   'GPU_DEV'             -> Run Full 120-job DEV (skips Smoke; uses validation cache if valid)
#   'RESUME'              -> Restore partial ZIP + validation cache from /kaggle/input or Drive -> Resume interrupted DEV
#   'EXPORT_PARTIAL'      -> Export race-free partial results + ALL checkpoint generations + cache immediately
# =============================================================================
EXECUTION_MODE = 'QUICK_START'
BATCH_SIZE = 'auto'                # 'auto' selects B=32 on T4 (15GB), B=16 on 8GB GPU
P17_BATCH_SIZE = 64                # Unified Batched P17 chunk size across (lifetime x mode)
HEARTBEAT_SEC = 30.0               # Guaranteed <=30s live progress heartbeat
RUN_SMOKE_IN_QUICKSTART = True     # Short 4-block isolated smoke before Full DEV
RUN_FULL_IN_QUICKSTART = True      # Set False if you only want Verify + Canary + Smoke first
FORCE_REVERIFY = False             # Set True to bypass R6 validation cache
RESTORE_FROM_KAGGLE_INPUT = True   # Auto-discover previous session cache & partial ZIP under /kaggle/input/
RESTORE_FROM_DRIVE = True          # Pull previous validation cache (and latest partial ZIP in RESUME) via RCLONE_CONF_B64 if missing locally
RESUME_ARCHIVE_PATH = ''           # Optional explicit path to PM_OMEGA_MC0_V22_R6_PARTIAL_*.zip for cross-session resume
UPLOAD_TO_DRIVE = True             # Uses Kaggle Secret RCLONE_CONF_B64 if configured (zero secrets in code!)
DRIVE_REMOTE_DIR = 'gdrive:ProtoMind-Archive/omega_mc0_v22_r6/kaggle_runs'

import torch
print('Python:', sys.version.split()[0], '| PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f'  GPU {{i}}: {{props.name}} ({{props.total_memory / 1024**3:.1f}} GB, SM {{props.major}}.{{props.minor}})')
if EXECUTION_MODE not in ('RECOVERY_EXPORT', 'EXPORT_PARTIAL'):
    assert torch.cuda.is_available(), 'Select GPU accelerator (Tesla T4 x2 recommended)'

ROOT = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path.cwd()
KAGGLE_INPUT_ROOT = Path('/kaggle/input') if Path('/kaggle/input').exists() else None
WORK = ROOT / 'omega_v22_r6_engine'
R5_LEGACY_DIR = ROOT / 'omega_v22_r5_batched'
REPORTS_DIR = WORK / 'r6_reports'
CACHE_DIR = WORK / 'r6_validation_cache'
OUT_DIR = WORK / 'gpu_dev_r6_out'
for d in (WORK, REPORTS_DIR, CACHE_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

EXPECTED_ZIP_SHA256 = '{zip_sha}'
PAYLOAD_B64 = '{b64}'

raw = base64.b64decode(PAYLOAD_B64)
assert hashlib.sha256(raw).hexdigest() == EXPECTED_ZIP_SHA256, 'R6 Bundle SHA-256 mismatch!'
with zipfile.ZipFile(io.BytesIO(raw)) as zf:
    assert zf.testzip() is None
    for name in zf.namelist():
        assert Path(name).name == name
        (WORK / name).write_bytes(zf.read(name))

INPUT_MANIFEST = json.loads((WORK / 'INPUT_MANIFEST.json').read_text(encoding='utf-8'))
for name, meta in INPUT_MANIFEST['files'].items():
    b = (WORK / name).read_bytes()
    assert len(b) == meta['bytes'] and hashlib.sha256(b).hexdigest() == meta['sha256'], f'Integrity failed: {{name}}'

os.chdir(WORK)
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))
print(f'[OK] Verified {{len(INPUT_MANIFEST["files"])}} R6 files in {{WORK}} | mode={{EXECUTION_MODE}} | bundle_sha={{EXPECTED_ZIP_SHA256[:16]}}...')

def _get_rclone_conf_path():
    try:
        from kaggle_secrets import UserSecretsClient
        conf_b64 = UserSecretsClient().get_secret('RCLONE_CONF_B64')
    except Exception:
        return None
    if not conf_b64:
        return None
    conf_p = Path('/tmp/rclone_pm_r6.conf')
    conf_p.write_bytes(base64.b64decode(conf_b64))
    os.chmod(conf_p, 0o600)
    if shutil.which('rclone') is None:
        subprocess.run(['apt-get', '-qq', 'update'], check=False)
        subprocess.run(['apt-get', '-qq', 'install', '-y', 'rclone'], check=False)
    return conf_p if shutil.which('rclone') is not None else None

def upload_file_via_rclone(local_path: Path, remote_subdir: str = ''):
    if not UPLOAD_TO_DRIVE:
        print('[Drive] UPLOAD_TO_DRIVE=False; skipping upload for', local_path.name)
        return False
    conf_p = _get_rclone_conf_path()
    if conf_p is None:
        print(f'[Drive] Kaggle Secret RCLONE_CONF_B64 or rclone unavailable; file preserved locally at {{local_path}}')
        return False
    try:
        dst = DRIVE_REMOTE_DIR + (f'/{{remote_subdir}}' if remote_subdir else '')
        subprocess.run(['rclone', '--config', str(conf_p), 'mkdir', dst], check=True)
        subprocess.run(['rclone', '--config', str(conf_p), 'copy', str(local_path), dst, '--checksum', '-v'], check=True)
        out = subprocess.check_output(['rclone', '--config', str(conf_p), 'lsjson', f'{{dst}}/{{local_path.name}}'], text=True)
        info = json.loads(out)
        assert info and int(info[0]['Size']) == local_path.stat().st_size, 'Drive upload size verification failed!'
        print(f'[Drive] VERIFIED UPLOAD: {{local_path.name}} ({{local_path.stat().st_size}} B) -> {{dst}}')
        return True
    finally:
        conf_p.unlink(missing_ok=True)

def download_latest_from_drive(remote_subdir: str, filename_prefix: str, dst_dir: Path):
    if not RESTORE_FROM_DRIVE:
        return None
    conf_p = _get_rclone_conf_path()
    if conf_p is None:
        return None
    try:
        src_dir = DRIVE_REMOTE_DIR + (f'/{{remote_subdir}}' if remote_subdir else '')
        res = subprocess.run(['rclone', '--config', str(conf_p), 'lsjson', src_dir], capture_output=True, text=True)
        if res.returncode != 0 or not res.stdout.strip():
            return None
        items = [x for x in json.loads(res.stdout) if (not x.get('IsDir')) and x.get('Name', '').startswith(filename_prefix) and x.get('Name', '').endswith('.zip')]
        if not items:
            return None
        items.sort(key=lambda x: x.get('ModTime', ''), reverse=True)
        chosen = items[0]['Name']
        dst_dir.mkdir(parents=True, exist_ok=True)
        local_dst = dst_dir / chosen
        subprocess.run(['rclone', '--config', str(conf_p), 'copy', f'{{src_dir}}/{{chosen}}', str(dst_dir), '--checksum'], check=True)
        if local_dst.exists() and local_dst.stat().st_size == int(items[0]['Size']):
            print(f'[Drive Restore] Pulled {{chosen}} ({{local_dst.stat().st_size}} B) from {{src_dir}}')
            return local_dst
        return None
    finally:
        conf_p.unlink(missing_ok=True)

def package_reports_and_cache_zip():
    \"\"\"Packages BOTH r6_reports/ and r6_validation_cache/ with a SHA-256 manifest so a new Kaggle
    session can restore verified CUDA cache without re-running full verification!\"\"\"
    items = []
    for base_tag, d in (('r6_reports', REPORTS_DIR), ('r6_validation_cache', CACHE_DIR)):
        if d.exists():
            for p in sorted(d.glob('*')):
                if p.is_file() and not p.name.endswith('.tmp'):
                    items.append((f'{{base_tag}}/{{p.name}}', p))
    if not items:
        return None
    rep_zip = ROOT / 'PM_OMEGA_MC0_V22_R6_VERIFY_AND_REPORTS.zip'
    tmp_zip = rep_zip.with_name(rep_zip.name + '.tmp')
    man = {{'schema': 'omega_v22_r6_reports_and_cache_v1', 'bundle_sha256': EXPECTED_ZIP_SHA256, 'files': {{}}}}
    with zipfile.ZipFile(tmp_zip, 'w', zipfile.ZIP_DEFLATED) as zf:
        for arc, p in items:
            b = p.read_bytes()
            man['files'][arc] = {{'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest()}}
            zf.writestr(arc, b)
        zf.writestr('SHA256_MANIFEST_REPORTS.json', json.dumps(man, indent=2).encode('utf-8'))
    os.replace(tmp_zip, rep_zip)
    # Mirror in WORK for convenience
    work_copy = WORK / rep_zip.name
    if work_copy.resolve() != rep_zip.resolve():
        shutil.copy2(rep_zip, work_copy)
    print(f'[Reports+Cache] Packaged {{len(items)}} files -> {{rep_zip}} (sha256={{hashlib.sha256(rep_zip.read_bytes()).hexdigest()[:16]}}...)')
    return rep_zip

def _extract_verified_reports_zip(zpath: Path) -> int:
    restored = 0
    with zipfile.ZipFile(zpath) as zf:
        if zf.testzip() is not None:
            return 0
        man = json.loads(zf.read('SHA256_MANIFEST_REPORTS.json')) if 'SHA256_MANIFEST_REPORTS.json' in zf.namelist() else None
        for name in zf.namelist():
            if name == 'SHA256_MANIFEST_REPORTS.json' or name.endswith('/'):
                continue
            b = zf.read(name)
            if man and name in man.get('files', {{}}):
                m = man['files'][name]
                if len(b) != m['bytes'] or hashlib.sha256(b).hexdigest() != m['sha256']:
                    raise RuntimeError(f'SHA-256 mismatch restoring {{name}} from {{zpath}}')
            if name.startswith('r6_validation_cache/'):
                dst = CACHE_DIR / Path(name).name
            elif name.startswith('r6_reports/'):
                dst = REPORTS_DIR / Path(name).name
            else:
                dst = REPORTS_DIR / Path(name).name
            if not dst.exists():
                dst.write_bytes(b)
                restored += 1
    return restored

def restore_validation_cache_cross_session(extra_search_roots=()):
    \"\"\"Restores previously verified CUDA cache & reports in a NEW Kaggle session from /kaggle/input
    or Google Drive (only accepted later if cache_key matches current bundle + PyTorch + CUDA + GPU!).\"\"\"
    search_roots = [Path(r) for r in extra_search_roots if r and Path(r).exists()]
    if RESTORE_FROM_KAGGLE_INPUT and KAGGLE_INPUT_ROOT and KAGGLE_INPUT_ROOT.exists():
        search_roots.append(KAGGLE_INPUT_ROOT)
    restored = 0
    for sroot in search_roots:
        for zcand in sorted(sroot.rglob('PM_OMEGA_MC0_V22_R6_VERIFY_AND_REPORTS*.zip'), key=lambda p: p.stat().st_mtime, reverse=True):
            restored += _extract_verified_reports_zip(zcand)
            if restored > 0:
                print(f'[Cross-Session Restore] Restored {{restored}} report/cache files from {{zcand}}')
                return restored
        for cfile in sorted(sroot.rglob('verify_cache_*.json')):
            dst = CACHE_DIR / cfile.name
            if not dst.exists():
                shutil.copy2(cfile, dst)
                restored += 1
        for rfile in sorted(sroot.rglob('r6_verify_cuda.json')):
            dst = REPORTS_DIR / rfile.name
            if not dst.exists():
                shutil.copy2(rfile, dst)
                restored += 1
    if restored == 0 and not list(CACHE_DIR.glob('verify_cache_*.json')):
        pulled = download_latest_from_drive('reports', 'PM_OMEGA_MC0_V22_R6_VERIFY_AND_REPORTS', WORK / '_drive_restore_tmp')
        if pulled is not None:
            restored += _extract_verified_reports_zip(pulled)
            print(f'[Cross-Session Restore] Restored {{restored}} report/cache files from Drive ({{pulled.name}})')
    return restored

def restore_partial_run_archive(archive_path: str = '', extra_search_roots=()):
    \"\"\"Restores a SHA-256 verified R6 partial/checkpoint ZIP into the exact runner_r6 output dir
    in a NEW Kaggle session, preserving all retained generations, commit pointers, P17 progress,
    and completed results without overwriting newer local files.\"\"\"
    import runner_r6
    cand = Path(archive_path) if archive_path else None
    if cand is None or not cand.exists():
        search_roots = [Path(r) for r in extra_search_roots if r and Path(r).exists()]
        if RESTORE_FROM_KAGGLE_INPUT and KAGGLE_INPUT_ROOT and KAGGLE_INPUT_ROOT.exists():
            search_roots.append(KAGGLE_INPUT_ROOT)
        cands = []
        for sroot in search_roots:
            cands.extend(sroot.rglob('PM_OMEGA_MC0_V22_R6_PARTIAL_*.zip'))
        if cands:
            cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            cand = cands[0]
    if cand is None or not cand.exists():
        cand = download_latest_from_drive('results', 'PM_OMEGA_MC0_V22_R6_PARTIAL_', WORK / '_drive_restore_tmp')
    if cand is None or not cand.exists():
        print('[Cross-Session Resume] No external partial archive found; using local OUT_DIR if present.')
        return None

    with zipfile.ZipFile(cand) as zf:
        assert zf.testzip() is None, f'Corrupt partial archive: {{cand}}'
        man_names = [n for n in zf.namelist() if n.startswith('SHA256_MANIFEST')]
        assert man_names, f'Missing SHA-256 manifest in {{cand}}'
        man = json.loads(zf.read(man_names[0]))
        assert 'run_plan.json' in zf.namelist(), f'Missing run_plan.json in {{cand}}'
        plan = json.loads(zf.read('run_plan.json'))
        jobs = plan['jobs']
        mode = jobs[0]['mode'] if jobs else 'full'
        b_cap = int(plan['batch_policy']['batch_size_cap'])
        run_id = runner_r6.canonical_hash([j['job_id'] for j in jobs])[:12]
        target_dir = OUT_DIR / mode / f'r6_B{{b_cap}}_{{run_id}}'
        target_dir.mkdir(parents=True, exist_ok=True)
        restored = 0
        for rel, meta in man['files'].items():
            # Prevent path traversal
            rel_p = Path(rel)
            assert not rel_p.is_absolute() and '..' not in rel_p.parts, f'Unsafe archive path: {{rel}}'
            b = zf.read(rel)
            assert len(b) == meta['bytes'] and hashlib.sha256(b).hexdigest() == meta['sha256'], f'SHA mismatch on restore: {{rel}}'
            dst = target_dir / rel_p
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(b)
                restored += 1
    print(f'[Cross-Session Resume] Verified & restored {{restored}} files from {{cand.name}} -> {{target_dir}}')
    return target_dir
"""

    cell1 = """# Cell 1: R5 Session Asset Preservation & Cross-Session State Restoration
# 1) Read-only R5 preservation when EXECUTION_MODE == 'RECOVERY_EXPORT' (or unarchived R5 dir exists).
# 2) Cross-session restoration of R6 validation cache (always) and partial checkpoints (when RESUME / RESUME_ARCHIVE_PATH).
import hashlib, json, zipfile
from datetime import datetime, timezone
from pathlib import Path

def export_r5_recovery_archive(r5_dir: Path, dst_root: Path):
    if not r5_dir.exists():
        print(f'[Recovery] No legacy R5 directory found at {r5_dir}; nothing to archive.')
        return None
    ts = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    rec_zip = dst_root / f'PM_OMEGA_V22_R5_RECOVERY_ARCHIVE_{ts}.zip'
    manifest = {
        'archive_type': 'R5_HISTORICAL_RECOVERY_PRESERVATION',
        'created_utc': ts,
        'source_dir': str(r5_dir),
        'provenance_class': 'R5_HISTORICAL',
        'counts': {'result_json': 0, 'checkpoints': 0, 'verification_reports': 0, 'sources': 0, 'total_files': 0},
        'canary_patch_audit': {},
        'files': {},
    }
    r5_canary = r5_dir / 'cuda_canary.py'
    if r5_canary.exists():
        cb = r5_canary.read_bytes()
        manifest['canary_patch_audit'] = {
            'r5_working_cuda_canary_sha256': hashlib.sha256(cb).hexdigest(),
            'r5_working_cuda_canary_bytes': len(cb),
            'original_r5_manifest_sha256': '22e89b9a57cdee23d32f82c90d53b5f349d47c03abd7cb0b0d08754b34fdbdf0',
            'modified_in_session': hashlib.sha256(cb).hexdigest() != '22e89b9a57cdee23d32f82c90d53b5f349d47c03abd7cb0b0d08754b34fdbdf0',
        }

    all_files = sorted(p for p in r5_dir.rglob('*') if p.is_file() and '__pycache__' not in p.parts and not p.name.endswith('.tmp'))
    with zipfile.ZipFile(rec_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for p in all_files:
            rel = str(p.relative_to(r5_dir)).replace('\\\\', '/')
            zinfo = zipfile.ZipInfo.from_file(p, arcname=rel)
            zinfo.compress_type = zipfile.ZIP_DEFLATED
            h = hashlib.sha256()
            nbytes = 0
            with p.open('rb') as fin, zf.open(zinfo, 'w') as fout:
                for chunk in iter(lambda: fin.read(65536), b''):
                    fout.write(chunk)
                    h.update(chunk)
                    nbytes += len(chunk)
            manifest['files'][rel] = {'bytes': nbytes, 'sha256': h.hexdigest()}
            manifest['counts']['total_files'] += 1
            if p.name == 'result.json':
                manifest['counts']['result_json'] += 1
            elif p.suffix == '.pt':
                manifest['counts']['checkpoints'] += 1
            elif 'verify' in p.name or 'canary' in p.name:
                manifest['counts']['verification_reports'] += 1
            elif p.suffix in ('.py', '.json', '.md'):
                manifest['counts']['sources'] += 1
        zf.writestr('RECOVERY_SHA256_MANIFEST.json', json.dumps(manifest, indent=2).encode('utf-8'))

    zsha = hashlib.sha256(rec_zip.read_bytes()).hexdigest()
    print(f'[Recovery] Created R5 Recovery Archive: {rec_zip} ({rec_zip.stat().st_size / 1024**2:.2f} MB | sha256={zsha})')
    print('[Recovery] Counts:', json.dumps(manifest['counts']))
    upload_file_via_rclone(rec_zip, remote_subdir='r5_recovery_archives')
    return rec_zip

if EXECUTION_MODE == 'RECOVERY_EXPORT' or (R5_LEGACY_DIR.exists() and not list(ROOT.glob('PM_OMEGA_V22_R5_RECOVERY_ARCHIVE_*.zip'))):
    export_r5_recovery_archive(R5_LEGACY_DIR, ROOT)
else:
    print('[Recovery] Skipped (no unarchived R5 legacy directory found, or EXECUTION_MODE != RECOVERY_EXPORT).')

# Cross-session restore: validation cache (for all active modes) & partial checkpoints (for RESUME or explicit archive)
if EXECUTION_MODE in ('QUICK_START', 'GPU_DEV', 'RESUME', 'PERFORMANCE_PROFILE'):
    restore_validation_cache_cross_session()
if EXECUTION_MODE == 'RESUME' or bool(RESUME_ARCHIVE_PATH):
    restore_partial_run_archive(RESUME_ARCHIVE_PATH)
"""

    cell2 = """# Cell 2: Validation-Cache-Aware R6 CUDA Verification (V1..V24 + Base M1..M12) & Dual-GPU CUDA Canaries
import hashlib, json, os, subprocess, sys
from pathlib import Path

def _compute_validation_cache_key() -> str:
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
    key_obj = {
        'input_manifest_files': INPUT_MANIFEST['files'],
        'torch_version': str(torch.__version__),
        'cuda_version': str(torch.version.cuda),
        'gpu_device_name': gpu_name,
        'numerical_mode': 'fp32_deterministic_no_tf32',
        'compiler_mode': 'eager_fused_r6',
    }
    return hashlib.sha256(json.dumps(key_obj, sort_keys=True).encode('utf-8')).hexdigest()

if EXECUTION_MODE in ('QUICK_START', 'FULL_VERIFICATION', 'GPU_DEV', 'RESUME', 'PERFORMANCE_PROFILE'):
    cache_key = _compute_validation_cache_key()
    cache_file = CACHE_DIR / f'verify_cache_{cache_key[:16]}.json'
    rep_path = REPORTS_DIR / 'r6_verify_cuda.json'
    cache_hit = False

    if (not FORCE_REVERIFY) and EXECUTION_MODE != 'FULL_VERIFICATION' and cache_file.exists():
        try:
            cobj = json.loads(cache_file.read_text(encoding='utf-8'))
            if (cobj.get('cache_key') == cache_key
                    and cobj.get('status') == 'ALL_PASS'
                    and rep_path.exists()
                    and hashlib.sha256(rep_path.read_bytes()).hexdigest() == cobj.get('report_sha256')):
                cache_hit = True
                print(f'[Validation Cache HIT] Reusing verified CUDA V1..V24 + M1..M12 PASS (key={cache_key[:16]}, orig_s={cobj.get("total_seconds")})')
        except Exception:
            cache_hit = False

    if not cache_hit:
        print(f'[Verify] Running full R6 CUDA Verification Suite V1..V24 + Base M1..M12 (cache_key={cache_key[:16]})...', flush=True)
        subprocess.run(
            [sys.executable, 'gate_r6_verify.py', '--device', 'cuda:0', '--out', str(rep_path)],
            cwd=WORK, check=True,
        )
        rep_cu = json.loads(rep_path.read_text(encoding='utf-8'))
        assert rep_cu['R6_VERIFICATION_STATUS'] == 'ALL_PASS'
        cache_file.write_text(json.dumps({
            'cache_key': cache_key,
            'status': rep_cu['R6_VERIFICATION_STATUS'],
            'total_seconds': rep_cu['total_seconds'],
            'report_sha256': hashlib.sha256(rep_path.read_bytes()).hexdigest(),
        }, indent=2), encoding='utf-8')
        print(f'[Verify] R6 CUDA VERIFICATION ALL_PASS in {rep_cu["total_seconds"]}s (cached -> {cache_file.name})')
        # Immediately preserve validation cache + verification report BEFORE Smoke/Full DEV!
        rep_zip = package_reports_and_cache_zip()
        if rep_zip is not None:
            upload_file_via_rclone(rep_zip, remote_subdir='reports')

    # Always run fast Dual-GPU CUDA Canaries (~5-10s) to verify live device health & mixed-device contract!
    n_gpus = torch.cuda.device_count()
    visible = [x.strip() for x in os.environ.get('CUDA_VISIBLE_DEVICES', ','.join(map(str, range(n_gpus)))).split(',') if x.strip()]
    procs = []
    try:
        for i, tok in enumerate(visible):
            env = os.environ.copy()
            env['CUDA_VISIBLE_DEVICES'] = tok
            procs.append(subprocess.Popen(
                [sys.executable, 'cuda_canary_r6.py', '--device', 'cuda:0', '--out', str(REPORTS_DIR / f'cuda_canary_r6_gpu{i}.json')],
                cwd=WORK, env=env,
            ))
        rcs = [p.wait() for p in procs]
        assert all(rc == 0 for rc in rcs), f'R6 CUDA canary failed: {rcs}'
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
                p.wait()
    canaries = [json.loads((REPORTS_DIR / f'cuda_canary_r6_gpu{i}.json').read_text(encoding='utf-8')) for i in range(len(visible))]
    assert all(c['status'] == 'PASS' for c in canaries)
    print(f'[Canary] R6 Dual-GPU Canaries ALL PASS ({len(canaries)} GPUs):', [(c['device_name'], c['seconds'], c['single_mixed_device_regression']['status']) for c in canaries])
"""

    cell3 = """# Cell 3: Optional CUDA Profiler & R5 vs R6 Throughput Benchmark (OFF by default in QUICK_START!)
import json, subprocess, sys

if EXECUTION_MODE == 'PERFORMANCE_PROFILE':
    bench_out = REPORTS_DIR / 'r6_bench_cuda.json'
    subprocess.run([
        sys.executable, 'profile_and_bench_r6.py',
        '--device', 'cuda:0',
        '--batch-sizes', '16,32',
        '--blocks', '4',
        '--eval-steps', '64',
        '--out', str(bench_out),
    ], cwd=WORK, check=True)
    rep = json.loads(bench_out.read_text(encoding='utf-8'))
    print('\\n=== R6 vs R5 CUDA PRODUCTION SUMMARY (R6 B=32 vs R5 B=16) ===')
    for row in rep.get('production_R6_B32_vs_R5_B16', []):
        print(f"  {row['workload']:36s} | R5_B16={row['R5_B16_e2e_lt_per_hr']:6.1f} lt/h -> R6_B32={row['R6_B32_e2e_lt_per_hr']:6.1f} lt/h | E2E={row['R6_B32_vs_R5_B16_e2e_speedup']:.2f}x | Train={row['R6_B32_vs_R5_B16_train_speedup']:.2f}x")
else:
    print(f'[Benchmark] Skipped in mode={EXECUTION_MODE} (set EXECUTION_MODE="PERFORMANCE_PROFILE" to run optional CUDA profiler).')
"""

    cell4 = """# Cell 4: Short Isolated R6 Batched Smoke Run (QUICK_START only)
import subprocess, sys

if EXECUTION_MODE == 'QUICK_START' and RUN_SMOKE_IN_QUICKSTART:
    cmd = [
        sys.executable, 'runner_r6.py',
        '--contract', 'GPU_DEV_CONTRACT.json',
        '--out-dir', str(OUT_DIR),
        '--device', 'auto',
        '--batch-size', str(BATCH_SIZE),
        '--p17-batch-size', str(P17_BATCH_SIZE),
        '--heartbeat-sec', str(HEARTBEAT_SEC),
        '--smoke',
        '--resume',
    ]
    print('[Smoke] Running:', ' '.join(cmd), flush=True)
    subprocess.run(cmd, cwd=WORK, check=True)
else:
    print(f'[Smoke] Skipped in mode={EXECUTION_MODE}.')
"""

    cell5 = """# Cell 5: Full 120-Job GPU DEV Execution / Resume (Dual-GPU Dynamic LPT Queue + Real-Time Heartbeat!)
import subprocess, sys

should_run_full = (
    (EXECUTION_MODE == 'QUICK_START' and RUN_FULL_IN_QUICKSTART)
    or EXECUTION_MODE in ('GPU_DEV', 'RESUME')
)
if should_run_full:
    cmd = [
        sys.executable, 'runner_r6.py',
        '--contract', 'GPU_DEV_CONTRACT.json',
        '--out-dir', str(OUT_DIR),
        '--device', 'auto',
        '--batch-size', str(BATCH_SIZE),
        '--p17-batch-size', str(P17_BATCH_SIZE),
        '--heartbeat-sec', str(HEARTBEAT_SEC),
        '--resume',
    ]
    print('[Full DEV] Running:', ' '.join(cmd), flush=True)
    subprocess.run(cmd, cwd=WORK, check=True)
else:
    print(f'[Full DEV] Skipped in mode={EXECUTION_MODE}.')
"""

    cell6 = """# Cell 6: Standalone Partial / Final Results Export, Validation Cache Preservation, SHA-256 Verification & Drive Upload
import hashlib, json, shutil, subprocess, sys, zipfile
from pathlib import Path

if EXECUTION_MODE == 'EXPORT_PARTIAL':
    subprocess.run([
        sys.executable, 'runner_r6.py',
        '--out-dir', str(OUT_DIR),
        '--export-partial',
    ], cwd=WORK, check=True)

# Always package BOTH verification reports AND validation cache for seamless cross-session reuse!
rep_zip = package_reports_and_cache_zip()
if rep_zip is not None:
    upload_file_via_rclone(rep_zip, remote_subdir='reports')

# Verify & upload all R6 result/partial ZIPs (and mirror into ROOT so Kaggle Save Version preserves them!)
for zpath in sorted(OUT_DIR.rglob('*.zip')):
    with zipfile.ZipFile(zpath) as zf:
        assert zf.testzip() is None, f'Corrupt zip: {zpath}'
        man_names = [n for n in zf.namelist() if n.startswith('SHA256_MANIFEST')]
        assert man_names, f'Missing manifest in {zpath}'
        man = json.loads(zf.read(man_names[0]))
        for rel, meta in man['files'].items():
            b = zf.read(rel)
            assert len(b) == meta['bytes'] and hashlib.sha256(b).hexdigest() == meta['sha256'], f'SHA mismatch: {rel}'
        zsha = hashlib.sha256(zpath.read_bytes()).hexdigest()
        print(
            f'[VERIFIED OK] {zpath.name} ({len(man["files"])} files | '
            f'verified={man.get("n_jobs_verified")}/{man.get("n_jobs_planned")} | '
            f'complete={man.get("is_complete")} | partial={man.get("is_partial")} | sha256={zsha[:16]}...)'
        )
        root_mirror = ROOT / zpath.name
        if root_mirror.resolve() != zpath.resolve():
            shutil.copy2(zpath, root_mirror)
        upload_file_via_rclone(zpath, remote_subdir='results')
"""

    cell7 = """# Cell 7: Optional Explicit R5 -> R6 In-Progress Checkpoint Migration Helper (OPT-IN ONLY!)
# Preserves R5_HISTORICAL, R5_TO_R6_MIGRATED, and R6_NATIVE provenance strictly separate.
MIGRATE_R5_TO_R6 = False  # Set True ONLY if you explicitly want to migrate in-progress R5 checkpoints into a separate migrated dir!

if MIGRATE_R5_TO_R6 and R5_LEGACY_DIR.exists():
    import migrate_r5_to_r6 as mig
    import runner_r6
    cands = sorted((R5_LEGACY_DIR / 'gpu_dev_r5_out' / 'full').glob('r5_*'))
    if cands:
        r5_run_dir = cands[-1]
        mig_out_dir = WORK / 'gpu_dev_r6_migrated_from_r5'
        mig_out_dir.mkdir(parents=True, exist_ok=True)
        rt_id = runner_r6.runtime_identity('cuda:0' if torch.cuda.is_available() else 'cpu', 32, 64)
        rep = mig.migrate_r5_run_dir(r5_run_dir, mig_out_dir, rt_id, device='cuda:0' if torch.cuda.is_available() else 'cpu')
        print('[Migration Summary]', json.dumps({
            'n_r5_historical': rep['n_r5_historical_completed'],
            'n_migrated': rep['n_r5_to_r6_migrated_in_progress'],
            'n_skipped': rep['n_skipped'],
        }, indent=2))
    else:
        print('[Migration] No r5_* run folder found under', R5_LEGACY_DIR)
else:
    print('[Migration] Disabled (MIGRATE_R5_TO_R6=False; R6 native runs remain 100% pure R6_NATIVE provenance).')
"""

    def _code_cell(src: str):
        lines = [line + '\n' for line in src.splitlines()]
        if lines:
            lines[-1] = lines[-1].rstrip('\n')
        return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': lines}

    nb = {
        'cells': [_code_cell(c) for c in (cell0, cell1, cell2, cell3, cell4, cell5, cell6, cell7)],
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': '3.10.0'},
            'accelerator': 'GPU',
        },
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    out_ipynb.write_text(json.dumps(nb, indent=2), encoding='utf-8')
    print(f'Built R6 Kaggle notebook: {out_ipynb} ({out_ipynb.stat().st_size} B | embedded zip={len(raw_zip)} B | sha256={zip_sha})')


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    build_notebook(root, root / 'PM_OMEGA_MC0_V22_GPU_DEV_R6.ipynb')
