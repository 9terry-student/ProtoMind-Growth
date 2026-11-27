"""OMEGA v2.5-RKI Fail-Closed Provenance, Atomic JSON, and Verified ZIP Exporter."""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import pathlib
import platform
import zipfile
from typing import Any, Dict, Optional

import torch


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def compute_provenance_bundle(src_dir: pathlib.Path, contract_path: pathlib.Path, exp_run_id: str, device: str) -> Dict[str, Any]:
    bundle = {
        'exp_run_id': exp_run_id,
        'core_sha256': sha256_file(src_dir / 'omega_v25_rki_core.py'),
        'envs_sha256': sha256_file(src_dir / 'envs_v25_rki.py'),
        'interventions_sha256': sha256_file(src_dir / 'rki_interventions_v25.py'),
        'contract_sha256': sha256_file(contract_path),
        'torch_version': str(torch.__version__),
        'python_version': platform.python_version(),
        'device': str(device),
        'cuda_available': bool(torch.cuda.is_available()),
        'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
    }
    bundle['combined_provenance_sha256'] = hashlib.sha256(
        '|'.join(bundle[k] for k in ('core_sha256', 'envs_sha256', 'interventions_sha256', 'contract_sha256', 'torch_version', 'device')).encode('utf-8')
    ).hexdigest()
    return bundle


def load_verified_cached_result(out_path: pathlib.Path, expected_prov: Dict[str, Any], allow_reuse: bool = False) -> Optional[Dict[str, Any]]:
    if not out_path.exists() or not allow_reuse:
        return None
    try:
        data = json.loads(out_path.read_text(encoding='utf-8'))
    except Exception:
        return None
    prov = data.get('provenance') or {}
    for k in ('core_sha256', 'envs_sha256', 'interventions_sha256', 'contract_sha256', 'torch_version', 'device', 'exp_run_id'):
        if prov.get(k) != expected_prov.get(k):
            return None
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
    suffix = '_COMPLETE.zip' if (is_complete and completed_job_count >= expected_job_count) else '_PARTIAL.zip'
    zip_path = pathlib.Path(str(out_zip_base) + suffix)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    n_added = 0
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(source_dir.rglob('*')):
            if p.is_file() and p != zip_path:
                zf.write(p, arcname=str(p.relative_to(source_dir)))
                n_added += 1
    if n_added == 0 or not zip_path.exists() or zip_path.stat().st_size == 0:
        raise RuntimeError(f'EXPORT_FAILED: ZIP {zip_path} was empty or missing!')
    return zip_path
