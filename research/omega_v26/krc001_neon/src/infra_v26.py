"""OMEGA v2.6-KRC Fail-Closed Provenance & Atomic Storage Infrastructure (CPU-Centric)."""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import pathlib
import platform
from typing import Any, Dict, Optional

import torch


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for ch in iter(lambda: f.read(65536), b''):
            h.update(ch)
    return h.hexdigest()


def compute_provenance_bundle(src_dir: pathlib.Path, contract_path: pathlib.Path, exp_run_id: str) -> Dict[str, Any]:
    bundle = {
        'exp_run_id': exp_run_id,
        'core_sha256': sha256_file(src_dir / 'omega_v26_krc_core.py'),
        'envs_sha256': sha256_file(src_dir / 'envs_v26_krc.py'),
        'interventions_sha256': sha256_file(src_dir / 'krc_interventions_v26.py'),
        'contract_sha256': sha256_file(contract_path),
        'torch_version': str(torch.__version__),
        'python_version': platform.python_version(),
        'device': 'cpu',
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
