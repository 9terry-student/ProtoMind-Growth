"""OMEGA v2.4-SKD Provenance, Fail-Closed Hash Binding, Checkpoint & Atomic Export Infrastructure."""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import pathlib
import platform
import zipfile
from typing import Any, Dict, List, Optional

import torch


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def compute_provenance_bundle(src_dir: pathlib.Path, contract_path: pathlib.Path, exp_run_id: str, device: str) -> Dict[str, Any]:
    """Computes exact cryptographic hash binding for source, env, intervention, and contract files."""
    core_p = src_dir / 'omega_v24_skd_core.py'
    envs_p = src_dir / 'envs_v24_skd.py'
    int_p = src_dir / 'skd_interventions_v24.py'
    bundle = {
        'exp_run_id': exp_run_id,
        'core_sha256': sha256_file(core_p) if core_p.exists() else 'MISSING',
        'envs_sha256': sha256_file(envs_p) if envs_p.exists() else 'MISSING',
        'interventions_sha256': sha256_file(int_p) if int_p.exists() else 'MISSING',
        'contract_sha256': sha256_file(contract_path) if contract_path.exists() else 'MISSING',
        'torch_version': str(torch.__version__),
        'python_version': platform.python_version(),
        'device': str(device),
        'cuda_available': bool(torch.cuda.is_available()),
        'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
    }
    combined = hashlib.sha256(
        '|'.join([
            bundle['core_sha256'],
            bundle['envs_sha256'],
            bundle['interventions_sha256'],
            bundle['contract_sha256'],
            bundle['torch_version'],
            bundle['device'],
        ]).encode('utf-8')
    ).hexdigest()
    bundle['combined_provenance_sha256'] = combined
    return bundle


def load_verified_cached_result(
    out_path: pathlib.Path,
    expected_provenance: Dict[str, Any],
    allow_reuse: bool = False,
) -> Optional[Dict[str, Any]]:
    """Fail-closed provenance check: NEVER reuses stale or hash-mismatched JSON results!"""
    if not out_path.exists() or not allow_reuse:
        return None
    try:
        data = json.loads(out_path.read_text(encoding='utf-8'))
    except Exception:
        return None
    prov = data.get('provenance') or {}
    keys = ('core_sha256', 'envs_sha256', 'interventions_sha256', 'contract_sha256', 'torch_version', 'device', 'exp_run_id')
    for k in keys:
        if prov.get(k) != expected_provenance.get(k):
            return None  # Hash mismatch -> refuse reuse!
    return data


def atomic_write_json(path: pathlib.Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, path)


def export_verified_zip(
    source_dir: pathlib.Path,
    out_zip_base: pathlib.Path,
    is_complete: bool,
    expected_job_count: int,
    completed_job_count: int,
) -> pathlib.Path:
    """Strictly distinguishes _COMPLETE.zip vs _PARTIAL.zip and warns loudly if files are missing."""
    suffix = '_COMPLETE.zip' if (is_complete and completed_job_count >= expected_job_count) else '_PARTIAL.zip'
    zip_path = pathlib.Path(str(out_zip_base) + suffix)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    files_added = 0
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(source_dir.rglob('*')):
            if p.is_file() and p != zip_path:
                zf.write(p, arcname=str(p.relative_to(source_dir)))
                files_added += 1
    if files_added == 0 or not zip_path.exists() or zip_path.stat().st_size == 0:
        raise RuntimeError(f'EXPORT_FAILED: ZIP {zip_path} was empty or not created!')
    if not is_complete:
        print(f'[WARNING] Exported PARTIAL archive ({completed_job_count}/{expected_job_count} jobs): {zip_path}')
    return zip_path
