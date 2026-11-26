"""ProtoMind-OMEGA v2.2 R6 — Cost-Aware Batch Packer & Dynamic Multi-GPU Shared Work Queue (Priority 5).

Replaces R5's imbalanced static round-robin (`batches[i::2]`, which gave GPU 0 82 jobs and GPU 1 38 jobs!)
with:
  1. Cost-homogeneous shape bucketing (avoids masking waste from mixing no-struct A2/A3 with full-struct M1..M4).
  2. Resume-progress-aware grouping by `(bucket_key, completed_blocks, resume_stage)` so uneven checkpoints
     NEVER discard already-completed blocks.
  3. Balanced batch splitting (e.g., 36 jobs at B_cap=32 -> [18, 18] instead of [32, 4]) eliminating tiny
     straggler batches and maximizing dual-GPU occupancy.
  4. LPT (Longest-Processing-Time-First) cost ordering + filesystem atomic Shared Work Queue so persistent
     GPU workers pull the next heaviest batch immediately upon completion (zero static idle starvation!).
  5. Full batch-policy provenance recorded in `run_plan.json`.
"""
from __future__ import annotations
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from envs_omega_v22 import ScalarWorld
from omega_mc0_v22 import OmegaConfig


def select_batch_size(device: str, requested: str = 'auto') -> int:
    if requested != 'auto':
        b = int(requested)
        assert b >= 1
        return b
    if not device.startswith('cuda'):
        return 16
    try:
        props = torch.cuda.get_device_properties(torch.device(device))
        vram_gb = props.total_memory / (1024.0 ** 3)
        # Measured on Kaggle T4 (15 GB): B=32 M3 uses ~186 MB VRAM (<1.3% of VRAM) and is ~1.7-2.0x faster than B=16!
        if vram_gb >= 12.0:
            return 32
        if vram_gb >= 6.0:
            return 16
        return 8
    except Exception:
        return 32


def _cost_tier(c: OmegaConfig) -> Tuple[int, float]:
    """Returns (tier_id, relative_per_block_cost_weight) for homogeneous bucketing & LPT scheduling."""
    if (not c.update_eta) or c.fixed_target_only:
        return (0, 1.0)     # A0, A1 (fast, no 2nd-order meta-grad)
    if not c.enable_memory:
        return (1, 3.0)     # A2 (meta-grad, no M_ep)
    if not c.enable_shadow_policy:
        return (2, 4.5)     # A3 (meta-grad + M_ep, no struct/shadow)
    if c.gcmp_mode == 'learned_gcmp':
        return (5, 14.0)    # M6 (heaviest: explicit GCMP + double grads + struct/shadow)
    if c.meta_profile == 'compact_21k':
        return (4, 8.5)     # M5 (compact meta + struct/shadow)
    return (3, 10.5)        # M1..M4 (full 42k + struct/shadow)


def job_bucket_key(job: Dict[str, Any], cur_j: int = 0, resume_stage: str = 'TRAIN',
                   homogeneous_cost_tiers: bool = True) -> Tuple:
    c = OmegaConfig(**job['cfg_kwargs'])
    w_tmp = ScalarWorld(job['family'], int(job['root']))
    tier_id, _ = _cost_tier(c)
    return (
        resume_stage,
        int(cur_j),
        w_tmp.obs_dim, w_tmp.is_discrete,
        tier_id if homogeneous_cost_tiers else 0,
        c.use_multiscale_input, c.n_fourier,
        c.A_len, c.B_len, c.K_inner, c.meta_profile, c.use_bwd, c.gcmp_mode,
        c.fixed_target_only, c.update_eta, c.use_C2_replay, c.use_meta_basis,
        c.use_subroutine_call, c.use_step2_scratchpad, c.use_elastic_gauge,
        c.use_dfev_context, c.M_cap, job['n_blocks'], job['eval_every'],
        job['ckpt_every'], job['eval_episodes'], job['eval_steps'],
    )


def estimate_batch_cost(jobs: List[Dict[str, Any]], cur_j: int = 0, resume_stage: str = 'TRAIN') -> float:
    if not jobs:
        return 0.0
    c0 = OmegaConfig(**jobs[0]['cfg_kwargs'])
    _, tier_w = _cost_tier(c0)
    B = len(jobs)
    n_blocks = int(jobs[0]['n_blocks'])
    rem_blocks = max(0, n_blocks - cur_j)
    # Sublinear batch scaling on GPU: wall time ~ (0.35 + 0.045 * B) * rem_blocks * tier_w
    scale_b = 0.35 + 0.045 * B
    if resume_stage == 'P17_ONLY':
        return round(2.0 * scale_b * tier_w, 3)
    if resume_stage == 'EVAL_AND_P17':
        return round(3.0 * scale_b * tier_w, 3)
    return round((rem_blocks + 3.0) * scale_b * tier_w, 3)


def _balanced_split(items: List[Dict[str, Any]], max_batch_size: int) -> List[List[Dict[str, Any]]]:
    """Splits N items into k=ceil(N/max_batch_size) evenly balanced batches (eliminates tiny stragglers!)."""
    n = len(items)
    if n <= max_batch_size:
        return [items]
    k = math.ceil(n / max_batch_size)
    base = n // k
    rem = n % k
    out: List[List[Dict[str, Any]]] = []
    pos = 0
    for i in range(k):
        sz = base + (1 if i < rem else 0)
        out.append(items[pos:pos + sz])
        pos += sz
    return out


def pack_jobs_cost_aware(
    job_entries: List[Dict[str, Any]],
    max_batch_size: int,
    homogeneous_cost_tiers: bool = True,
) -> List[Dict[str, Any]]:
    """Packs pending job entries `{'job': ..., 'cur_j': int, 'stage': 'TRAIN'|'EVAL_AND_P17'|'P17_ONLY'}`
    into LPT-sorted balanced batches with full cost provenance."""
    buckets: Dict[Tuple, List[Dict[str, Any]]] = {}
    for entry in job_entries:
        key = job_bucket_key(
            entry['job'], cur_j=entry.get('cur_j', 0),
            resume_stage=entry.get('stage', 'TRAIN'),
            homogeneous_cost_tiers=homogeneous_cost_tiers,
        )
        buckets.setdefault(key, []).append(entry)

    batch_specs: List[Dict[str, Any]] = []
    for _, bentries in sorted(buckets.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        cur_j = int(bentries[0].get('cur_j', 0))
        stage = str(bentries[0].get('stage', 'TRAIN'))
        for chunk in _balanced_split(bentries, max_batch_size):
            jobs_c = [e['job'] for e in chunk]
            cost = estimate_batch_cost(jobs_c, cur_j=cur_j, resume_stage=stage)
            batch_specs.append({
                'stage': stage,
                'cur_j': cur_j,
                'batch_size': len(jobs_c),
                'est_cost': cost,
                'arms': sorted(set(j['arm'] for j in jobs_c)),
                'families': sorted(set(j['family'] for j in jobs_c)),
                'jobs': jobs_c,
            })

    # Longest-Processing-Time-First (LPT) ordering minimizes dual-GPU makespan!
    batch_specs.sort(key=lambda b: (-b['est_cost'], -b['batch_size'], b['arms'][0]))
    for idx, spec in enumerate(batch_specs):
        spec['batch_idx'] = idx
        spec['batch_id'] = f"batch_{idx:03d}_B{spec['batch_size']}_{spec['stage']}"
    return batch_specs


class SharedWorkQueue:
    """Crash-safe atomic filesystem work queue for persistent multi-GPU workers (Windows + Linux/Kaggle)."""

    def __init__(self, queue_dir: Path):
        self.root = Path(queue_dir)
        self.pending = self.root / 'pending'
        self.claimed = self.root / 'claimed'
        self.done = self.root / 'done'
        self.failed = self.root / 'failed'
        for d in (self.pending, self.claimed, self.done, self.failed):
            d.mkdir(parents=True, exist_ok=True)

    def populate(self, batch_specs: List[Dict[str, Any]]):
        # Clear stale pending items from any prior plan before writing fresh plan
        for p in self.pending.glob('*.json'):
            p.unlink(missing_ok=True)
        for spec in batch_specs:
            p = self.pending / f"{spec['batch_idx']:04d}__{spec['batch_id']}.json"
            tmp = p.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(spec, indent=2), encoding='utf-8')
            os.replace(tmp, p)

    def claim_next(self, worker_id: str) -> Optional[Tuple[Path, Dict[str, Any]]]:
        """Atomically claims the highest-priority (lowest index = LPT heaviest) pending batch."""
        for p in sorted(self.pending.glob('*.json')):
            dst = self.claimed / f"{p.stem}__worker_{worker_id}.json"
            try:
                os.replace(p, dst)
                spec = json.loads(dst.read_text(encoding='utf-8'))
                return dst, spec
            except FileNotFoundError:
                # Another GPU worker claimed it first — move to next!
                continue
            except PermissionError:
                continue
        return None

    def mark_done(self, claimed_path: Path, summary: Dict[str, Any]):
        dst = self.done / claimed_path.name
        tmp = dst.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(summary, indent=2), encoding='utf-8')
        os.replace(tmp, dst)
        claimed_path.unlink(missing_ok=True)

    def mark_failed(self, claimed_path: Path, error_info: Dict[str, Any]):
        dst = self.failed / claimed_path.name
        tmp = dst.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(error_info, indent=2), encoding='utf-8')
        os.replace(tmp, dst)
        claimed_path.unlink(missing_ok=True)

    def counts(self) -> Dict[str, int]:
        return {
            'pending': len(list(self.pending.glob('*.json'))),
            'claimed': len(list(self.claimed.glob('*.json'))),
            'done': len(list(self.done.glob('*.json'))),
            'failed': len(list(self.failed.glob('*.json'))),
        }
