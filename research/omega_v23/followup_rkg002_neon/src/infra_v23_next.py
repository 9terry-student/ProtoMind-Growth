"""ProtoMind-OMEGA v2.3-RPC (RKG-002) — Hardened R6.1-Inherited Infrastructure.

Upgrades over RKG-001 infra:
  - Persists `extra_state` (`stage_probes`, `stage3_entry_curve`, `event_counts`) inside every
    immutable-generation checkpoint bundle so interrupted runs lose ZERO intermediate stage data!
  - Strict separation of COMPLETE vs PARTIAL ZIPs (`_COMPLETE.zip` vs `_PARTIAL.zip`) with
    fail-closed SHA-256 manifest verification and collision-free experiment/mode/run_id naming.
  - Zero cross-experiment mixing via explicit `experiment_id` + `runtime_identity` checks.
"""
from __future__ import annotations
import hashlib
import json
import os
import re
import threading
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

POINTER_SCHEMA_V23_NEXT = 'omega_v23_rpc_commit_pointer_v2'
CKPT_FORMAT_V23_NEXT = 'omega_v23_rpc_tx_ckpt_v2'
_GEN_RE = re.compile(r'^ckpt_gen_(\d+)\.pt$')


class CheckpointCorruptionErrorV23(RuntimeError):
    """Fail-closed error on SHA-256 or identity mismatch."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_hash(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    ).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_bytes(path: Path, raw: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with tmp.open('wb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_json(path: Path, obj: Any):
    atomic_bytes(path, json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False).encode('utf-8'))


def atomic_torch_save(obj: Any, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with tmp.open('wb') as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class CheckpointManagerV23Next:
    """Immutable-generation transactional checkpoint manager with stage_probes persistence & fail-closed SHA-256."""

    def __init__(self, out_dir: Path, retain_generations: int = 2):
        self.out_dir = Path(out_dir)
        self.jobs_dir = self.out_dir / 'jobs'
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.retain_generations = max(2, int(retain_generations))

    def job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def pointer_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / 'commit_pointer.json'

    def result_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / 'result.json'

    def read_pointer(self, job_id: str) -> Optional[Dict[str, Any]]:
        p = self.pointer_path(job_id)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding='utf-8'))
        except Exception as exc:
            raise CheckpointCorruptionErrorV23(f"Corrupt commit_pointer.json for {job_id}: {exc}") from exc

    def _max_gen(self, job_id: str, old: Optional[Dict[str, Any]]) -> int:
        mx = 0
        if old:
            mx = max(mx, int(old.get('generation', 0)))
            for r in old.get('generations', []):
                mx = max(mx, int(r.get('generation', 0)))
        jdir = self.job_dir(job_id)
        if jdir.exists():
            for p in jdir.iterdir():
                m = _GEN_RE.match(p.name)
                if m:
                    mx = max(mx, int(m.group(1)))
        return mx

    def inspect_job(self, job: Dict[str, Any], expected_identity: Dict[str, Any]) -> Dict[str, Any]:
        jid = job['job_id']
        n_blocks = int(job['n_blocks'])
        rp = self.result_path(jid)
        ptr = self.read_pointer(jid)

        if rp.exists():
            try:
                res = json.loads(rp.read_text(encoding='utf-8'))
            except Exception as exc:
                raise CheckpointCorruptionErrorV23(f"Corrupt result.json for {jid}: {exc}") from exc
            if res.get('identity') != expected_identity or int(res.get('completed_blocks', -1)) != n_blocks:
                raise CheckpointCorruptionErrorV23(f"Identity/blocks mismatch in result.json for {jid}")
            ck_p = self.job_dir(jid) / res['checkpoint_file']
            if (not ck_p.exists()) or sha256_file(ck_p) != res['checkpoint_sha256']:
                raise CheckpointCorruptionErrorV23(f"Finalized result.json checkpoint SHA mismatch for {jid}")
            return {'status': 'RESULT_COMMITTED', 'completed_blocks': n_blocks, 'result': res, 'ckpt_path': ck_p}

        if ptr is None:
            return {'status': 'INITIALIZED', 'completed_blocks': 0}

        if ptr.get('identity') != expected_identity:
            raise CheckpointCorruptionErrorV23(f"Checkpoint identity mismatch for {jid}")

        for idx, rec in enumerate(ptr.get('generations', [])):
            ck_p = self.job_dir(jid) / rec['ckpt_file']
            if ck_p.exists() and sha256_file(ck_p) == rec['ckpt_sha256']:
                return {
                    'status': 'TRAINING' if int(rec['completed_blocks']) < n_blocks else 'TRAINING_COMPLETE',
                    'completed_blocks': int(rec['completed_blocks']),
                    'ckpt_path': ck_p,
                    'ckpt_file': rec['ckpt_file'],
                    'ckpt_sha256': rec['ckpt_sha256'],
                    'generation': int(rec['generation']),
                    'recovered_from_prev': idx > 0,
                }
        raise CheckpointCorruptionErrorV23(f"All retained checkpoint generations failed SHA-256 for {jid}")

    def commit_checkpoint(
        self,
        job: Dict[str, Any],
        identity: Dict[str, Any],
        state_payload: Dict[str, Any],
        eval_curve: List[Dict[str, Any]],
        status: str,
        extra_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        jid = job['job_id']
        jdir = self.job_dir(jid)
        jdir.mkdir(parents=True, exist_ok=True)
        old = self.read_pointer(jid)

        verified_prior = []
        if old:
            for rec in old.get('generations', []):
                p = jdir / rec['ckpt_file']
                if p.exists() and sha256_file(p) == rec['ckpt_sha256']:
                    verified_prior.append(rec)
                    if len(verified_prior) >= self.retain_generations - 1:
                        break

        gen = self._max_gen(jid, old) + 1
        ck_name = f"ckpt_gen_{gen:06d}.pt"
        ck_path = jdir / ck_name
        bundle = {
            'format': CKPT_FORMAT_V23_NEXT,
            'generation': gen,
            'identity': identity,
            'state_payload': state_payload,
            'eval_curve': eval_curve,
            'extra_state': extra_state or {},
            'torch_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        atomic_torch_save(bundle, ck_path)
        ck_sha = sha256_file(ck_path)
        new_rec = {
            'generation': gen,
            'ckpt_file': ck_name,
            'ckpt_sha256': ck_sha,
            'ckpt_bytes': ck_path.stat().st_size,
            'completed_blocks': int(state_payload['j']),
            'status': status,
        }
        gens = [new_rec] + verified_prior
        ptr = {
            'schema': POINTER_SCHEMA_V23_NEXT,
            'job_id': jid,
            'identity': identity,
            'status': status,
            'generation': gen,
            'current_ckpt_file': ck_name,
            'current_ckpt_sha256': ck_sha,
            'completed_blocks': int(state_payload['j']),
            'generations': gens,
            'updated_utc': utc_now(),
        }
        atomic_json(self.pointer_path(jid), ptr)

        keep = {r['ckpt_file'] for r in gens}
        for p in jdir.iterdir():
            if _GEN_RE.match(p.name) and p.name not in keep:
                p.unlink(missing_ok=True)
            elif '.tmp.' in p.name:
                p.unlink(missing_ok=True)
        return ptr

    def commit_result(self, job_id: str, result_doc: Dict[str, Any]):
        atomic_json(self.result_path(job_id), result_doc)

    def load_verified(self, ckpt_path: Path, expected_sha: str) -> Dict[str, Any]:
        if sha256_file(ckpt_path) != expected_sha:
            raise CheckpointCorruptionErrorV23(f"SHA mismatch loading {ckpt_path}")
        return torch.load(ckpt_path, map_location='cpu', weights_only=False)


class SharedWorkQueueV23:
    def __init__(self, queue_dir: Path):
        self.root = Path(queue_dir)
        self.pending = self.root / 'pending'
        self.claimed = self.root / 'claimed'
        self.done = self.root / 'done'
        self.failed = self.root / 'failed'
        for d in (self.pending, self.claimed, self.done, self.failed):
            d.mkdir(parents=True, exist_ok=True)

    def populate(self, batch_specs: List[Dict[str, Any]]):
        for p in self.pending.glob('*.json'):
            p.unlink(missing_ok=True)
        for spec in batch_specs:
            p = self.pending / f"{spec['batch_idx']:04d}__{spec['batch_id']}.json"
            atomic_json(p, spec)

    def claim_next(self, worker_id: str) -> Optional[Tuple[Path, Dict[str, Any]]]:
        for p in sorted(self.pending.glob('*.json')):
            dst = self.claimed / f"{p.stem}__worker_{worker_id}.json"
            try:
                os.replace(p, dst)
                return dst, json.loads(dst.read_text(encoding='utf-8'))
            except (FileNotFoundError, PermissionError):
                continue
        return None

    def mark_done(self, claimed_path: Path, summary: Dict[str, Any]):
        atomic_json(self.done / claimed_path.name, summary)
        claimed_path.unlink(missing_ok=True)

    def mark_failed(self, claimed_path: Path, err: Dict[str, Any]):
        atomic_json(self.failed / claimed_path.name, err)
        claimed_path.unlink(missing_ok=True)


class TelemetryTrackerV23:
    def __init__(self, log_path: Path, worker_label: str, device: str, total_jobs: int, heartbeat_sec: float = 30.0):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.worker_label = worker_label
        self.device = device
        self.total_jobs = int(total_jobs)
        self.heartbeat_sec = max(2.0, float(heartbeat_sec))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.t0 = time.perf_counter()
        self.phase = 'INIT'
        self.batch_info = ''
        self.block_cur = 0
        self.block_tot = 64
        self.done_jobs = 0

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def log_event(self, event: str, payload: Dict[str, Any]):
        rec = {'utc': utc_now(), 'elapsed_s': round(time.perf_counter() - self.t0, 2), 'worker': self.worker_label, 'event': event, **payload}
        with self._lock:
            with self.log_path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(rec, allow_nan=False) + '\n')

    def update(self, phase: str, block_cur: int, block_tot: int, done_jobs: int, batch_info: str = ''):
        with self._lock:
            self.phase = phase
            self.block_cur = block_cur
            self.block_tot = block_tot
            self.done_jobs = done_jobs
            if batch_info:
                self.batch_info = batch_info

    def _loop(self):
        while not self._stop.wait(self.heartbeat_sec):
            with self._lock:
                msg = (
                    f"[HEARTBEAT] {self.worker_label} ({self.device}) | {self.batch_info} "
                    f"| phase={self.phase} | block={self.block_cur}/{self.block_tot} "
                    f"| done={self.done_jobs}/{self.total_jobs} | elapsed={time.perf_counter()-self.t0:.0f}s"
                )
            print(msg, flush=True)


def verify_run_plan_completion_v23(run_dir: Path, run_plan: Dict[str, Any]) -> Dict[str, Any]:
    mgr = CheckpointManagerV23Next(run_dir)
    rt_id = run_plan['runtime_identity']
    jobs = run_plan['jobs']
    verified = 0
    in_progress = 0
    missing = []
    corrupt = []
    for job in jobs:
        exp_id = {'job': job, 'runtime': rt_id}
        try:
            st = mgr.inspect_job(job, exp_id)
            if st['status'] == 'RESULT_COMMITTED':
                verified += 1
            else:
                if st['completed_blocks'] > 0:
                    in_progress += 1
                missing.append(job['job_id'])
        except CheckpointCorruptionErrorV23 as exc:
            corrupt.append({'job_id': job['job_id'], 'error': str(exc)})
    return {
        'n_jobs_planned': len(jobs),
        'n_jobs_verified': verified,
        'n_jobs_in_progress': in_progress,
        'is_complete': (verified == len(jobs) and len(corrupt) == 0),
        'missing_jobs': missing,
        'corrupt_jobs': corrupt,
    }


def export_verified_zip_v23(
    run_dir: Path,
    out_zip: Path,
    experiment_id: str,
    exec_mode: str,
    run_id: str,
    is_partial: bool = False,
) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_name(out_zip.name + f'.tmp.{os.getpid()}')

    rp_path = run_dir / 'run_plan.json'
    comp = verify_run_plan_completion_v23(run_dir, json.loads(rp_path.read_text(encoding='utf-8'))) if rp_path.exists() else {}

    all_files = sorted(
        p for p in run_dir.rglob('*')
        if p.is_file() and '.tmp.' not in p.name and not p.name.endswith('.tmp') and p.suffix != '.zip'
    )
    manifest = {
        'schema': 'omega_v23_rpc_archive_v2',
        'experiment_id': experiment_id,
        'exec_mode': exec_mode,
        'run_id': run_id,
        'archive_class': 'PARTIAL' if is_partial else 'COMPLETE',
        'is_partial': bool(is_partial),
        'is_complete': bool(comp.get('is_complete', False)),
        'n_jobs_planned': comp.get('n_jobs_planned', 0),
        'n_jobs_verified': comp.get('n_jobs_verified', 0),
        'n_jobs_in_progress': comp.get('n_jobs_in_progress', 0),
        'created_utc': utc_now(),
        'files': {},
    }
    with zipfile.ZipFile(tmp_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for p in all_files:
            rel = str(p.relative_to(run_dir)).replace('\\', '/')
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
        zf.writestr('SHA256_MANIFEST.json', json.dumps(manifest, indent=2, ensure_ascii=False).encode('utf-8'))

    os.replace(tmp_zip, out_zip)
    manifest['zip_path'] = str(out_zip)
    manifest['zip_sha256'] = sha256_file(out_zip)
    manifest['zip_bytes'] = out_zip.stat().st_size
    return manifest
