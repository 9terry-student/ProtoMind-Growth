"""ProtoMind-OMEGA v2.2 R6 — Per-Lifetime Transactional Checkpoint & State Machine Manager.

Hardened crash-safe design (Immutable Generation Files + Atomic Commit Pointer):
  - Explicit per-lifetime state machine:
      INITIALIZED -> TRAINING -> TRAINING_COMPLETE -> INDEPENDENT_EVAL_COMPLETE
      -> P17_IN_PROGRESS -> P17_COMPLETE -> RESULT_COMMITTED
      (plus FAILED_RECOVERABLE / FAILED_CORRUPT).
  - Immutable generation checkpoint files (`ckpt_gen_000001.pt`, `ckpt_gen_000002.pt`, ...)
    written ONCE via fsync'd temp file + atomic `os.replace`. Never overwritten in place!
  - Single atomic commit pointer (`commit_pointer.json`) updated via fsync'd temp file +
    atomic `os.replace` ONLY AFTER the new immutable checkpoint (and optional generation-bound
    P17 sidecar) are durable on disk.
  - Monotonic non-colliding generation numbering across existing committed + orphan files:
    a crash at ANY write/replace boundary leaves the previously committed generation(s) 100%
    intact, and the next commit after recovery allocates a strictly higher generation number.
  - Verified base-generation chaining: after recovering from a previous generation (`prev`)
    due to post-commit corruption of `current`, the next commit chains its `prev` to the
    verified recovered generation (never to the corrupted file).
  - Strict generation-bound P17 progress (`p17_progress_gen_<NNNNNN>.json`): every P17 mode
    record is bound to `(job_id, generation, ckpt_file, ckpt_sha256)`. On recovery, P17 modes
    are accepted ONLY when they match the exact recovered checkpoint generation and SHA-256.
  - Backward compatible read support for legacy R6.0 (`state_meta.json` + `ckpt_current.pt`
    + `ckpt_prev.pt`) directories.
"""
from __future__ import annotations
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import torch

import omega_mc0_v22_r6 as r6

STATE_INITIALIZED = 'INITIALIZED'
STATE_TRAINING = 'TRAINING'
STATE_TRAINING_COMPLETE = 'TRAINING_COMPLETE'
STATE_INDEPENDENT_EVAL_COMPLETE = 'INDEPENDENT_EVAL_COMPLETE'
STATE_P17_IN_PROGRESS = 'P17_IN_PROGRESS'
STATE_P17_COMPLETE = 'P17_COMPLETE'
STATE_RESULT_COMMITTED = 'RESULT_COMMITTED'
STATE_FAILED_RECOVERABLE = 'FAILED_RECOVERABLE'
STATE_FAILED_CORRUPT = 'FAILED_CORRUPT'

VALID_STATES = {
    STATE_INITIALIZED, STATE_TRAINING, STATE_TRAINING_COMPLETE,
    STATE_INDEPENDENT_EVAL_COMPLETE, STATE_P17_IN_PROGRESS, STATE_P17_COMPLETE,
    STATE_RESULT_COMMITTED, STATE_FAILED_RECOVERABLE, STATE_FAILED_CORRUPT,
}

POINTER_SCHEMA = 'omega_v22_r6_commit_pointer_v2'
P17_PROGRESS_SCHEMA = 'omega_v22_r6_p17_progress_v2'
CKPT_FORMAT = 'omega_v22_r6_tx_ckpt_v1'

_GEN_CKPT_RE = re.compile(r'^ckpt_gen_(\d+)\.pt$')
_GEN_P17_RE = re.compile(r'^p17_progress_gen_(\d+)\.json$')


class CheckpointCorruptionError(RuntimeError):
    """Raised fail-closed when checkpoint files fail SHA-256 or structural integrity verification."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def _fsync_dir_best_effort(dir_path: Path):
    if os.name == 'nt':
        return
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def atomic_bytes(
    path: Path,
    raw: bytes,
    fault_after_tmp: Optional[Callable[[], None]] = None,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with tmp.open('wb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    if fault_after_tmp is not None:
        fault_after_tmp()
    os.replace(tmp, path)
    _fsync_dir_best_effort(path.parent)


def atomic_json(
    path: Path,
    obj: Any,
    fault_after_tmp: Optional[Callable[[], None]] = None,
):
    raw = json.dumps(obj, indent=2, allow_nan=False).encode('utf-8')
    atomic_bytes(path, raw, fault_after_tmp=fault_after_tmp)


def _atomic_torch_save(
    obj: Any,
    path: Path,
    fault_after_tmp: Optional[Callable[[], None]] = None,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with tmp.open('wb') as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    if fault_after_tmp is not None:
        fault_after_tmp()
    os.replace(tmp, path)
    _fsync_dir_best_effort(path.parent)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _fire_fault(fault_hook: Optional[Callable[[str], None]], stage: str):
    if fault_hook is not None:
        fault_hook(stage)


class LifetimeCheckpointManager:
    """Manages per-lifetime immutable-generation transactional checkpoints and fail-closed recovery."""

    def __init__(self, out_dir: Path, retain_generations: int = 2):
        self.out_dir = Path(out_dir)
        self.jobs_dir = self.out_dir / 'jobs'
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.retain_generations = max(2, int(retain_generations))

    def job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def commit_pointer_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / 'commit_pointer.json'

    def legacy_meta_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / 'state_meta.json'

    def meta_path(self, job_id: str) -> Path:
        cp = self.commit_pointer_path(job_id)
        if cp.exists():
            return cp
        lp = self.legacy_meta_path(job_id)
        if lp.exists():
            return lp
        return cp

    def gen_ckpt_filename(self, gen: int) -> str:
        return f'ckpt_gen_{int(gen):06d}.pt'

    def gen_ckpt_path(self, job_id: str, gen: int) -> Path:
        return self.job_dir(job_id) / self.gen_ckpt_filename(gen)

    def gen_p17_filename(self, gen: int) -> str:
        return f'p17_progress_gen_{int(gen):06d}.json'

    def gen_p17_path(self, job_id: str, gen: int) -> Path:
        return self.job_dir(job_id) / self.gen_p17_filename(gen)

    def current_ckpt_path(self, job_id: str) -> Path:
        meta = self.read_meta(job_id)
        if meta and meta.get('current_ckpt_file'):
            return self.job_dir(job_id) / meta['current_ckpt_file']
        return self.job_dir(job_id) / 'ckpt_current.pt'

    def prev_ckpt_path(self, job_id: str) -> Path:
        meta = self.read_meta(job_id)
        if meta and meta.get('prev_ckpt_file'):
            return self.job_dir(job_id) / meta['prev_ckpt_file']
        return self.job_dir(job_id) / 'ckpt_prev.pt'

    def result_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / 'result.json'

    def read_meta(self, job_id: str) -> Optional[Dict[str, Any]]:
        cp = self.commit_pointer_path(job_id)
        mp = cp if cp.exists() else self.legacy_meta_path(job_id)
        if not mp.exists():
            return None
        try:
            return json.loads(mp.read_text(encoding='utf-8'))
        except Exception as exc:
            raise CheckpointCorruptionError(f"Corrupt {mp.name} for {job_id}: {exc}") from exc

    def _write_pointer(
        self,
        job_id: str,
        meta: Dict[str, Any],
        fault_hook: Optional[Callable[[str], None]] = None,
    ):
        assert meta['status'] in VALID_STATES
        meta['schema'] = POINTER_SCHEMA
        meta['updated_utc'] = _utc_now()
        atomic_json(
            self.commit_pointer_path(job_id),
            meta,
            fault_after_tmp=(lambda: _fire_fault(fault_hook, 'after_pointer_tmp_write')) if fault_hook else None,
        )
        _fire_fault(fault_hook, 'after_pointer_replace')

    def _max_on_disk_generation(self, job_id: str, old_meta: Optional[Dict[str, Any]]) -> int:
        mx = 0
        if old_meta:
            mx = max(mx, int(old_meta.get('generation') or 0), int(old_meta.get('prev_generation') or 0))
            for rec in old_meta.get('generations', []):
                mx = max(mx, int(rec.get('generation') or 0))
        jdir = self.job_dir(job_id)
        if jdir.exists():
            for p in jdir.iterdir():
                m1 = _GEN_CKPT_RE.match(p.name)
                if m1:
                    mx = max(mx, int(m1.group(1)))
                m2 = _GEN_P17_RE.match(p.name)
                if m2:
                    mx = max(mx, int(m2.group(1)))
        return mx

    def _generation_records_from_meta(self, job_id: str, meta: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Normalizes v2 `commit_pointer.json` or legacy v1 `state_meta.json` into ordered generation records
        (most recent first)."""
        if isinstance(meta.get('generations'), list) and meta['generations']:
            return list(meta['generations'])
        # Legacy R6.0 fallback
        recs: List[Dict[str, Any]] = []
        if meta.get('current_ckpt_sha256'):
            recs.append({
                'generation': int(meta.get('generation', 1)),
                'ckpt_file': meta.get('current_ckpt_file', 'ckpt_current.pt'),
                'ckpt_sha256': meta['current_ckpt_sha256'],
                'ckpt_bytes': int(meta.get('current_ckpt_bytes', 0)),
                'completed_blocks': int(meta.get('completed_blocks', 0)),
                'status': meta.get('status', STATE_TRAINING),
                'eval_complete': bool(meta.get('eval_complete', False)),
                'provenance_tag': meta.get('provenance_tag', 'R6_NATIVE'),
                'p17_progress_file': None,
            })
        if meta.get('prev_ckpt_sha256'):
            prev_blk = int(meta.get('prev_completed_blocks', 0))
            n_blk = int(meta.get('n_blocks', 0))
            recs.append({
                'generation': int(meta.get('prev_generation', 0)),
                'ckpt_file': meta.get('prev_ckpt_file', 'ckpt_prev.pt'),
                'ckpt_sha256': meta['prev_ckpt_sha256'],
                'ckpt_bytes': 0,
                'completed_blocks': prev_blk,
                'status': STATE_TRAINING if prev_blk < n_blk else STATE_TRAINING_COMPLETE,
                'eval_complete': False,
                'provenance_tag': meta.get('provenance_tag', 'R6_NATIVE'),
                'p17_progress_file': None,
            })
        return recs

    def _verify_record_file(self, job_id: str, rec: Dict[str, Any]) -> Optional[Path]:
        ck_name = rec.get('ckpt_file')
        exp_sha = rec.get('ckpt_sha256')
        if not ck_name or not exp_sha:
            return None
        p = self.job_dir(job_id) / ck_name
        if not p.exists():
            return None
        if sha256_file(p) != exp_sha:
            return None
        return p

    def _load_verified_p17_modes_for_record(
        self,
        job_id: str,
        rec: Dict[str, Any],
        meta: Dict[str, Any],
        n_blocks: int,
    ) -> Tuple[Dict[str, Dict[str, Any]], bool]:
        """Loads P17 progress ONLY if strictly bound to `(job_id, rec['generation'], rec['ckpt_file'], rec['ckpt_sha256'])`.
        Returns `(verified_modes, discarded_stale_modes)`."""
        gen = int(rec['generation'])
        ck_file = rec['ckpt_file']
        ck_sha = rec['ckpt_sha256']
        eval_complete = bool(rec.get('eval_complete', False))
        p17_p = self.gen_p17_path(job_id, gen)

        if p17_p.exists():
            try:
                doc = json.loads(p17_p.read_text(encoding='utf-8'))
            except Exception as exc:
                raise CheckpointCorruptionError(f"Corrupt {p17_p.name} for {job_id}: {exc}") from exc
            if (
                doc.get('schema') != P17_PROGRESS_SCHEMA
                or doc.get('job_id') != job_id
                or int(doc.get('generation', -1)) != gen
                or doc.get('ckpt_file') != ck_file
                or doc.get('ckpt_sha256') != ck_sha
            ):
                raise CheckpointCorruptionError(
                    f"P17 progress generation/SHA binding mismatch in {p17_p.name} for {job_id}: "
                    f"expected (gen={gen}, file={ck_file}, sha={ck_sha[:12]}), "
                    f"got (gen={doc.get('generation')}, file={doc.get('ckpt_file')}, sha={str(doc.get('ckpt_sha256'))[:12]})"
                )
            modes = dict(doc.get('modes') or {})
            if modes and (int(rec['completed_blocks']) < n_blocks or not eval_complete):
                raise CheckpointCorruptionError(
                    f"P17 progress exists for incomplete generation {gen} (completed_blocks={rec['completed_blocks']}/{n_blocks}, eval_complete={eval_complete})"
                )
            return modes, False

        # Legacy inline fallback ONLY when explicitly bound to this exact generation & SHA (or legacy v1 active gen)
        if meta.get('p17_modes'):
            if meta.get('schema') == POINTER_SCHEMA:
                if (
                    meta.get('p17_generation') == gen
                    and meta.get('p17_ckpt_sha256') == ck_sha
                    and int(rec['completed_blocks']) == n_blocks
                    and eval_complete
                ):
                    return dict(meta['p17_modes']), False
                # Belongs to a different generation (e.g., corrupted current gen after prev fallback) -> discard!
                return {}, True
            # Legacy v1 state_meta.json without schema: only allow for active generation when eval_complete
            if (
                int(meta.get('generation', -1)) == gen
                and meta.get('current_ckpt_sha256') == ck_sha
                and int(rec['completed_blocks']) == n_blocks
                and eval_complete
            ):
                return dict(meta['p17_modes']), False
            return {}, True
        return {}, False

    def _cleanup_old_generations(
        self,
        job_id: str,
        keep_records: List[Dict[str, Any]],
        fault_hook: Optional[Callable[[str], None]] = None,
    ):
        jdir = self.job_dir(job_id)
        if not jdir.exists():
            return
        keep_ckpts: Set[str] = {r['ckpt_file'] for r in keep_records if r.get('ckpt_file')}
        keep_p17s: Set[str] = {self.gen_p17_filename(int(r['generation'])) for r in keep_records}
        for p in sorted(jdir.iterdir()):
            if not p.is_file():
                continue
            if _GEN_CKPT_RE.match(p.name) and p.name not in keep_ckpts:
                p.unlink(missing_ok=True)
            elif _GEN_P17_RE.match(p.name) and p.name not in keep_p17s:
                p.unlink(missing_ok=True)
            elif '.tmp.' in p.name or p.name.endswith('.tmp'):
                p.unlink(missing_ok=True)
        _fire_fault(fault_hook, 'after_gc')

    def inspect_job_status(self, job: Dict[str, Any], expected_identity: Dict[str, Any]) -> Dict[str, Any]:
        """Inspects on-disk state for a single lifetime with strict SHA-256 & P17 generation verification.
        Never silently ignores corruption (raises CheckpointCorruptionError)."""
        jid = job['job_id']
        n_blocks = int(job['n_blocks'])
        res_p = self.result_path(jid)
        meta = self.read_meta(jid)

        # 1. Check immutable finalized result.json first
        if res_p.exists():
            try:
                res = json.loads(res_p.read_text(encoding='utf-8'))
            except Exception as exc:
                raise CheckpointCorruptionError(f"Corrupt result.json for {jid}: {exc}") from exc
            if res.get('identity') == expected_identity and int(res.get('completed_blocks', -1)) == n_blocks:
                cand_names: List[str] = []
                if res.get('checkpoint_file'):
                    cand_names.append(res['checkpoint_file'])
                if meta and meta.get('current_ckpt_file'):
                    cand_names.append(meta['current_ckpt_file'])
                cand_names.extend(['ckpt_current.pt', 'ckpt_latest.pt'])
                exp_sha = res.get('checkpoint_sha256')
                for cname in cand_names:
                    ck_p = self.job_dir(jid) / cname
                    if ck_p.exists() and exp_sha and sha256_file(ck_p) == exp_sha:
                        return {
                            'status': STATE_RESULT_COMMITTED,
                            'completed_blocks': n_blocks,
                            'ckpt_path': ck_p,
                            'ckpt_file': ck_p.name,
                            'ckpt_sha256': exp_sha,
                            'generation': int(res.get('checkpoint_generation', meta.get('generation', 0) if meta else 0)),
                            'p17_modes': {},
                            'result': res,
                            'meta': meta,
                        }
                raise CheckpointCorruptionError(f"Finalized result.json checkpoint SHA-256 mismatch for {jid}")
            raise CheckpointCorruptionError(f"Finalized result.json identity mismatch for {jid}; refusing silent overwrite")

        if meta is None:
            return {'status': STATE_INITIALIZED, 'completed_blocks': 0, 'p17_modes': {}, 'meta': None}

        if meta.get('identity') != expected_identity:
            raise CheckpointCorruptionError(f"Checkpoint identity mismatch for {jid}; refusing silent overwrite")

        records = self._generation_records_from_meta(jid, meta)
        for idx, rec in enumerate(records):
            ck_p = self._verify_record_file(jid, rec)
            if ck_p is None:
                continue
            is_prev = idx > 0
            rec_blk = int(rec['completed_blocks'])
            rec_eval_done = bool(rec.get('eval_complete', False))
            p17_modes, discarded_p17 = self._load_verified_p17_modes_for_record(jid, rec, meta, n_blocks)

            if is_prev:
                if rec_blk < n_blocks:
                    eff_status = STATE_TRAINING
                elif p17_modes and rec_eval_done:
                    eff_status = STATE_P17_IN_PROGRESS
                elif rec_eval_done:
                    eff_status = STATE_INDEPENDENT_EVAL_COMPLETE
                else:
                    eff_status = STATE_TRAINING_COMPLETE
            else:
                eff_status = rec.get('status') or meta['status']
                if p17_modes and rec_blk == n_blocks and rec_eval_done and eff_status not in (STATE_P17_COMPLETE, STATE_RESULT_COMMITTED):
                    eff_status = STATE_P17_IN_PROGRESS

            return {
                'status': eff_status,
                'completed_blocks': rec_blk,
                'ckpt_path': ck_p,
                'ckpt_file': rec['ckpt_file'],
                'ckpt_sha256': rec['ckpt_sha256'],
                'generation': int(rec['generation']),
                'eval_complete': rec_eval_done,
                'p17_modes': p17_modes,
                'p17_modes_discarded_due_to_gen_mismatch': discarded_p17,
                'recovered_from_prev': is_prev,
                'meta': meta,
            }

        # All retained generations missing or corrupt -> fail-closed!
        meta['status'] = STATE_FAILED_CORRUPT
        self._write_pointer(jid, meta)
        raise CheckpointCorruptionError(f"Checkpoint SHA-256 verification failed for {jid} (all retained generations invalid)")

    def commit_lifetime_checkpoint(
        self,
        job: Dict[str, Any],
        identity: Dict[str, Any],
        compact_payload: Dict[str, Any],
        eval_curve: List[Dict[str, Any]],
        funnel: Dict[str, Any],
        telemetry: Dict[str, Any],
        status: str,
        p17_modes: Optional[Dict[str, Dict[str, Any]]] = None,
        p17_result: Optional[Dict[str, Any]] = None,
        provenance_tag: str = 'R6_NATIVE',
        fault_hook: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """Atomically commits an immutable generation checkpoint + single atomic commit pointer.

        Crash-safety invariant:
          1. Never modifies any previously committed `ckpt_gen_<K>.pt` file.
          2. Allocates strictly monotonic `gen = max(committed, on_disk_files) + 1`.
          3. Chains `prev` ONLY to the latest SHA-256-VERIFIED prior generation (never a corrupt one).
          4. Writes & fsyncs `ckpt_gen_<gen>.pt` and optional `p17_progress_gen_<gen>.json` FIRST.
          5. Atomically replaces `commit_pointer.json` (single commit point).
          6. Cleans up old/orphan generations strictly AFTER commit pointer replacement.
        """
        jid = job['job_id']
        jdir = self.job_dir(jid)
        jdir.mkdir(parents=True, exist_ok=True)

        old_meta = self.read_meta(jid)
        if old_meta is not None and old_meta.get('status') == STATE_RESULT_COMMITTED:
            raise RuntimeError(f"Refusing to overwrite immutable committed lifetime {jid}")

        # Resolve verified prior generation chain (crucial if recovering from prev after current corruption!)
        verified_prior: List[Dict[str, Any]] = []
        if old_meta is not None:
            for rec in self._generation_records_from_meta(jid, old_meta):
                if self._verify_record_file(jid, rec) is not None:
                    verified_prior.append(rec)
                    if len(verified_prior) >= self.retain_generations - 1:
                        break

        gen = self._max_on_disk_generation(jid, old_meta) + 1
        ckpt_file = self.gen_ckpt_filename(gen)
        ckpt_path = self.gen_ckpt_path(jid, gen)

        bundle = {
            'format': CKPT_FORMAT,
            'generation': gen,
            'provenance_tag': provenance_tag,
            'identity': identity,
            'state_payload': compact_payload,
            'eval_curve': eval_curve,
            'funnel': funnel,
            'telemetry': telemetry,
            'torch_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        _atomic_torch_save(
            bundle,
            ckpt_path,
            fault_after_tmp=(lambda: _fire_fault(fault_hook, 'after_ckpt_tmp_write')) if fault_hook else None,
        )
        _fire_fault(fault_hook, 'after_ckpt_replace')
        cur_sha = sha256_file(ckpt_path)
        cur_bytes = ckpt_path.stat().st_size
        cur_j = int(compact_payload['j'])
        eval_complete = status in (
            STATE_INDEPENDENT_EVAL_COMPLETE,
            STATE_P17_IN_PROGRESS,
            STATE_P17_COMPLETE,
            STATE_RESULT_COMMITTED,
        )

        # Write generation-bound P17 progress sidecar ONLY if explicit modes provided for THIS generation
        p17_file: Optional[str] = None
        bound_p17_modes: Dict[str, Dict[str, Any]] = {}
        if p17_modes:
            bound_p17_modes = dict(p17_modes)
            p17_file = self.gen_p17_filename(gen)
            p17_doc = {
                'schema': P17_PROGRESS_SCHEMA,
                'job_id': jid,
                'generation': gen,
                'ckpt_file': ckpt_file,
                'ckpt_sha256': cur_sha,
                'completed_blocks': cur_j,
                'modes': bound_p17_modes,
                'updated_utc': _utc_now(),
            }
            atomic_json(
                self.gen_p17_path(jid, gen),
                p17_doc,
                fault_after_tmp=(lambda: _fire_fault(fault_hook, 'after_p17_tmp_write')) if fault_hook else None,
            )
            _fire_fault(fault_hook, 'after_p17_replace')

        new_rec = {
            'generation': gen,
            'ckpt_file': ckpt_file,
            'ckpt_sha256': cur_sha,
            'ckpt_bytes': cur_bytes,
            'completed_blocks': cur_j,
            'status': status,
            'eval_complete': eval_complete,
            'provenance_tag': provenance_tag,
            'p17_progress_file': p17_file,
            'committed_utc': _utc_now(),
        }
        retained_records = [new_rec] + verified_prior[: self.retain_generations - 1]
        prev_rec = retained_records[1] if len(retained_records) > 1 else None

        meta = {
            'schema': POINTER_SCHEMA,
            'job_id': jid,
            'engine_id': r6.ENGINE_ID,
            'provenance_tag': provenance_tag,
            'status': status,
            'generation': gen,
            'completed_blocks': cur_j,
            'n_blocks': int(job['n_blocks']),
            'current_ckpt_file': ckpt_file,
            'current_ckpt_sha256': cur_sha,
            'current_ckpt_bytes': cur_bytes,
            'prev_generation': int(prev_rec['generation']) if prev_rec else None,
            'prev_completed_blocks': int(prev_rec['completed_blocks']) if prev_rec else None,
            'prev_ckpt_file': prev_rec['ckpt_file'] if prev_rec else None,
            'prev_ckpt_sha256': prev_rec['ckpt_sha256'] if prev_rec else None,
            'generations': retained_records,
            'identity': identity,
            'p17_generation': gen if bound_p17_modes else None,
            'p17_ckpt_sha256': cur_sha if bound_p17_modes else None,
            'p17_progress_file': p17_file,
            'p17_modes': bound_p17_modes,
            'p17_result': p17_result,
            'eval_complete': eval_complete,
        }
        self._write_pointer(jid, meta, fault_hook=fault_hook)
        self._cleanup_old_generations(jid, retained_records, fault_hook=fault_hook)
        return meta

    def update_p17_mode_progress(
        self,
        job_id: str,
        label: str,
        mode_entry: Dict[str, Any],
        expected_generation: Optional[int] = None,
        expected_ckpt_sha256: Optional[str] = None,
        fault_hook: Optional[Callable[[str], None]] = None,
    ):
        """Persists an individual completed P17 intervention mode atomically, strictly bound to the
        active verified checkpoint generation and SHA-256."""
        meta = self.read_meta(job_id)
        if meta is None:
            raise RuntimeError(f"Cannot update P17 progress for unknown job {job_id}")
        if meta['status'] == STATE_RESULT_COMMITTED:
            return

        records = self._generation_records_from_meta(job_id, meta)
        if not records:
            raise CheckpointCorruptionError(f"No committed checkpoint generation for {job_id}")
        active_rec = records[0]
        gen = int(active_rec['generation'])
        ck_file = active_rec['ckpt_file']
        ck_sha = active_rec['ckpt_sha256']

        if expected_generation is not None and int(expected_generation) != gen:
            raise CheckpointCorruptionError(
                f"P17 mode generation mismatch for {job_id}: active gen={gen}, expected={expected_generation}"
            )
        if expected_ckpt_sha256 is not None and expected_ckpt_sha256 != ck_sha:
            raise CheckpointCorruptionError(
                f"P17 mode checkpoint SHA-256 mismatch for {job_id}: active={ck_sha[:12]}, expected={expected_ckpt_sha256[:12]}"
            )
        if self._verify_record_file(job_id, active_rec) is None:
            raise CheckpointCorruptionError(f"Active checkpoint {ck_file} failed verification before P17 update for {job_id}")

        p17_p = self.gen_p17_path(job_id, gen)
        modes: Dict[str, Dict[str, Any]] = {}
        if p17_p.exists():
            try:
                doc = json.loads(p17_p.read_text(encoding='utf-8'))
            except Exception as exc:
                raise CheckpointCorruptionError(f"Corrupt {p17_p.name} for {job_id}: {exc}") from exc
            if int(doc.get('generation', -1)) != gen or doc.get('ckpt_sha256') != ck_sha:
                raise CheckpointCorruptionError(f"Existing {p17_p.name} does not match active gen {gen}")
            modes = dict(doc.get('modes') or {})
        elif meta.get('p17_generation') == gen and meta.get('p17_ckpt_sha256') == ck_sha:
            modes = dict(meta.get('p17_modes') or {})

        modes[label] = mode_entry
        p17_doc = {
            'schema': P17_PROGRESS_SCHEMA,
            'job_id': job_id,
            'generation': gen,
            'ckpt_file': ck_file,
            'ckpt_sha256': ck_sha,
            'completed_blocks': int(active_rec['completed_blocks']),
            'modes': modes,
            'updated_utc': _utc_now(),
        }
        atomic_json(
            p17_p,
            p17_doc,
            fault_after_tmp=(lambda: _fire_fault(fault_hook, 'after_p17_tmp_write')) if fault_hook else None,
        )
        _fire_fault(fault_hook, 'after_p17_replace')

        active_rec['status'] = STATE_P17_IN_PROGRESS
        active_rec['p17_progress_file'] = p17_p.name
        meta['generations'] = records
        meta['status'] = STATE_P17_IN_PROGRESS
        meta['p17_generation'] = gen
        meta['p17_ckpt_sha256'] = ck_sha
        meta['p17_progress_file'] = p17_p.name
        meta['p17_modes'] = modes
        self._write_pointer(job_id, meta, fault_hook=fault_hook)

    def mark_status(self, job_id: str, status: str, extra: Optional[Dict[str, Any]] = None):
        meta = self.read_meta(job_id)
        if meta is None:
            return
        meta['status'] = status
        if extra:
            meta.update(extra)
        self._write_pointer(job_id, meta)

    def commit_final_result(
        self,
        job_id: str,
        result: Dict[str, Any],
        fault_hook: Optional[Callable[[str], None]] = None,
    ):
        """Atomically writes immutable result.json and transitions commit pointer to RESULT_COMMITTED."""
        res_p = self.result_path(job_id)
        if res_p.exists():
            raise RuntimeError(f"Refusing to overwrite immutable result.json for {job_id}")
        atomic_json(
            res_p,
            result,
            fault_after_tmp=(lambda: _fire_fault(fault_hook, 'after_result_tmp_write')) if fault_hook else None,
        )
        _fire_fault(fault_hook, 'after_result_replace')
        meta = self.read_meta(job_id)
        if meta is not None:
            meta['status'] = STATE_RESULT_COMMITTED
            meta['result_sha256'] = sha256_file(res_p)
            meta['p17_result'] = result.get('p17_interventions')
            if isinstance(meta.get('generations'), list) and meta['generations']:
                meta['generations'][0]['status'] = STATE_RESULT_COMMITTED
            self._write_pointer(job_id, meta, fault_hook=fault_hook)

    def load_verified_checkpoint(self, ckpt_path: Path, expected_sha256: str) -> Dict[str, Any]:
        """Loads a checkpoint to CPU ONLY after confirming exact SHA-256 match."""
        if not ckpt_path.exists():
            raise CheckpointCorruptionError(f"Missing checkpoint file: {ckpt_path}")
        actual_sha = sha256_file(ckpt_path)
        if actual_sha != expected_sha256:
            raise CheckpointCorruptionError(f"SHA-256 mismatch for {ckpt_path}: expected {expected_sha256}, got {actual_sha}")
        try:
            bundle = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        except Exception as exc:
            raise CheckpointCorruptionError(f"Failed to deserialize {ckpt_path}: {exc}") from exc
        if bundle.get('format') != CKPT_FORMAT:
            raise CheckpointCorruptionError(f"Unexpected checkpoint format: {bundle.get('format')}")
        return bundle
