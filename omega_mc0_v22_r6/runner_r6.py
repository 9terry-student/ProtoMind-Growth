"""ProtoMind-OMEGA v2.2 R6 — Production Multi-GPU Batched Lifetime Runner.

Integrates ALL R6 infrastructure components:
  - `omega_mc0_v22_r6`: Optimized Batched Engine (ring-buffer M_ep, persistent Shadow Pool, fused ops).
  - `p17_batched`: Unified Batched P17 post-hoc engine (zero-disk in-memory fork, resumable per mode).
  - `checkpoint_manager`: Per-lifetime explicit state machine, immutable-generation checkpoints +
    atomic commit pointer, generation-bound P17 progress, SHA-256, fail-closed corruption.
  - `scheduler_r6`: Cost-aware homogeneous bucketing, balanced splitting, LPT dynamic shared work queue across GPUs.
  - `telemetry_r6`: Real-time per-block progress, <=30s heartbeat, persistent JSONL event log, stall warnings.
  - Hardened Export & Completion Gate:
      * Single-pass streaming ZIP + SHA-256 (eliminates TOCTOU race between hashing and zipping).
      * Partial/checkpoint ZIPs preserve ALL retained generations (`commit_pointer.json`, `ckpt_gen_*.pt`,
        `p17_progress_gen_*.json`, plus legacy `state_meta.json`, `ckpt_current.pt`, `ckpt_prev.pt`).
      * Strict `run_plan.json` job-set & identity verification: NEVER declares completion unless
        100% of planned jobs (e.g. 120/120) pass exact job_id + identity + completed_blocks +
        checkpoint SHA-256 verification.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

import omega_mc0_v22_r6 as r6
import p17_batched
from checkpoint_manager import (
    CheckpointCorruptionError,
    LifetimeCheckpointManager,
    STATE_FAILED_RECOVERABLE,
    STATE_INDEPENDENT_EVAL_COMPLETE,
    STATE_INITIALIZED,
    STATE_P17_COMPLETE,
    STATE_P17_IN_PROGRESS,
    STATE_RESULT_COMMITTED,
    STATE_TRAINING,
    STATE_TRAINING_COMPLETE,
    atomic_bytes,
    atomic_json,
    sha256_file,
)
from omega_mc0_v22 import OmegaConfig
from scheduler_r6 import SharedWorkQueue, pack_jobs_cost_aware, select_batch_size
from telemetry_r6 import TelemetryTracker

ENGINE_ID = r6.ENGINE_ID
SOURCE_NAMES = (
    'envs_omega_v22.py',
    'omega_mc0_v22.py',
    'omega_mc0_v22_r6.py',
    'p17_batched.py',
    'checkpoint_manager.py',
    'scheduler_r6.py',
    'telemetry_r6.py',
    'cuda_canary_r6.py',
    'migrate_r5_to_r6.py',
    'runner_r6.py',
)


def canonical_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def source_hashes() -> Dict[str, str]:
    root = Path(__file__).resolve().parent
    return {name: sha256_file(root / name) for name in SOURCE_NAMES if (root / name).is_file()}


def runtime_identity(device: str, batch_size_cap: int, p17_batch_cap: int) -> Dict[str, Any]:
    return {
        'engine_id': ENGINE_ID,
        'batch_size_cap': int(batch_size_cap),
        'p17_batch_cap': int(p17_batch_cap),
        'torch': str(torch.__version__),
        'device_type': torch.device(device).type,
        'cuda_version': torch.version.cuda if device.startswith('cuda') else None,
        'device_name': torch.cuda.get_device_name(device) if device.startswith('cuda') else 'cpu',
        'deterministic_cuda': device.startswith('cuda'),
    }


def _count_completed_jobs(out_dir: Path) -> int:
    jroot = out_dir / 'jobs'
    if not jroot.exists():
        return 0
    return sum(1 for _ in jroot.glob('*/result.json'))


def run_batch_spec(
    batch_spec: Dict[str, Any],
    out_dir: Path,
    device: str,
    rt_id: Dict[str, Any],
    p17_batch_cap: int,
    tracker: TelemetryTracker,
    resume: bool = True,
) -> List[Dict[str, Any]]:
    """Executes one homogeneous batch spec (supporting fresh start, uneven-block resume, and mid-P17 resume)."""
    if device == 'cpu':
        torch.set_num_threads(1)
    elif device.startswith('cuda'):
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    mgr = LifetimeCheckpointManager(out_dir)
    jobs = batch_spec['jobs']
    B = len(jobs)
    j0 = jobs[0]
    n_blocks = int(j0['n_blocks'])
    eval_every = int(j0['eval_every'])
    ckpt_every = int(j0['ckpt_every'])
    eval_episodes = int(j0['eval_episodes'])
    eval_steps = int(j0['eval_steps'])

    # Inspect per-lifetime status (fail-closed on corruption!)
    statuses = [mgr.inspect_job_status(job, {'job': job, 'runtime': rt_id}) for job in jobs]
    if all(s['status'] == STATE_RESULT_COMMITTED for s in statuses):
        return [s['result'] for s in statuses]

    t_batch_start = time.perf_counter()
    eval_curves: List[List[Dict[str, Any]]] = []
    funnels: List[Dict[str, Any]] = []
    telemetries: List[Dict[str, Any]] = []
    provenances: List[str] = []
    existing_p17_modes: Dict[int, Dict[str, Dict[str, Any]]] = {}
    active_generations: List[Optional[int]] = [None] * B
    active_ckpt_files: List[Optional[str]] = [None] * B
    active_ckpt_shas: List[Optional[str]] = [None] * B

    if resume and all(s['status'] != STATE_INITIALIZED for s in statuses):
        # Load verified per-lifetime checkpoints independently and pack!
        payloads = []
        last_rng = None
        last_cuda_rng = None
        for b, (job, st_info) in enumerate(zip(jobs, statuses)):
            meta = st_info['meta']
            ck_p = st_info['ckpt_path']
            exp_sha = st_info['ckpt_sha256']
            bundle = mgr.load_verified_checkpoint(ck_p, exp_sha)
            payloads.append(bundle['state_payload'])
            eval_curves.append(bundle['eval_curve'])
            funnels.append(bundle['funnel'])
            telemetries.append(bundle['telemetry'])
            provenances.append(meta.get('provenance_tag', 'R6_NATIVE') if meta else 'R6_NATIVE')
            active_generations[b] = int(st_info['generation'])
            active_ckpt_files[b] = st_info['ckpt_file']
            active_ckpt_shas[b] = exp_sha
            if st_info.get('p17_modes'):
                existing_p17_modes[b] = dict(st_info['p17_modes'])
            last_rng = bundle.get('torch_rng')
            last_cuda_rng = bundle.get('cuda_rng')
        bst = r6.pack_compact_single_payloads(payloads, device=device, dtype=torch.float32)
        if last_rng is not None:
            torch.set_rng_state(last_rng.cpu())
        if device.startswith('cuda') and last_cuda_rng is not None:
            torch.cuda.set_rng_state_all([x.cpu() for x in last_cuda_rng])
        assert len(set(bst['j'])) == 1, f"Scheduler violated block alignment: {bst['j']}"
    else:
        fams = [j['family'] for j in jobs]
        roots = [int(j['root']) for j in jobs]
        cfgs = [OmegaConfig(**j['cfg_kwargs']) for j in jobs]
        bst = r6.batched_state_init(fams, roots, cfgs=cfgs, device=device, dtype=torch.float32)
        eval_curves = [[] for _ in range(B)]
        funnels = [{
            'spawn_policy_attempts': 0, 'hold_spawns': 0, 'matured_cids': [],
            'promo_eval_cids': [], 'promo_elig_cids': [], 'actual_live_promotions': 0,
            'hold_retirements': 0, 'revise_events': 0,
        } for _ in range(B)]
        telemetries = [{
            'params_start': r6._count_params_single(bst, b),
            'grad_scales': [], 'raw_grads': [], 'eff_grads': [],
            'step_norms': [], 'meta_steps': [], 'alpha_ancs': [],
            'parity_max_A': 0.0, 'parity_max_B': 0.0, 'elapsed_seconds': 0.0,
        } for b in range(B)]
        provenances = ['R6_NATIVE'] * B

    tracker.set_batch(
        batch_idx=batch_spec['batch_idx'], batch_size=B,
        block_cur=bst['j'][0], block_total=n_blocks,
        completed_global=_count_completed_jobs(out_dir),
    )

    # Initial block-0 evaluation (only if starting fresh)
    if bst['j'][0] == 0 and not any(eval_curves):
        tracker.set_phase('EVAL')
        te0 = time.perf_counter()
        ev0_list = r6.evaluate_independent_batched(
            bst, stream=j0['eval_stream'], episodes=eval_episodes,
            eval_steps=eval_steps, compute_slot_knockouts=False,
        )
        tracker.record_eval(time.perf_counter() - te0, block_cur=0)
        for b in range(B):
            eval_curves[b].append({'block': 0, **ev0_list[b]})

    # Main Training Loop (skipped completely if all lifetimes already reached n_blocks!)
    t_seg_start = time.perf_counter()
    while bst['j'][0] < n_blocks:
        tb0 = time.perf_counter()
        rows = r6.omega_block_batched(bst, diagnostics=False)
        blk_dt = time.perf_counter() - tb0
        cur_j = bst['j'][0]

        alpha_vals = torch.sigmoid(bst['eta']['beta_anc'].detach()).squeeze(-1).cpu().tolist()
        for b in range(B):
            r = rows[b]
            tel = telemetries[b]
            tel['parity_max_A'] = max(tel['parity_max_A'], float(r['parity_A']))
            tel['parity_max_B'] = max(tel['parity_max_B'], float(r['parity_B']))
            tel['meta_steps'].append(float(r['meta_step_norm']))
            for ir in r['inner']:
                tel['grad_scales'].append(float(ir['grad_scale_factor']))
                tel['raw_grads'].append(float(ir['raw_grad_norm']))
                tel['eff_grads'].append(float(ir['eff_grad_norm']))
                tel['step_norms'].append(float(ir['theta_step_norm']))
            tel['alpha_ancs'].append(float(alpha_vals[b]))

            fun = funnels[b]
            ev = r['struct_event']
            act = ev.get('action', 'KEEP')
            if act == 'SPAWN':
                fun['spawn_policy_attempts'] += 1
                if ev.get('executed'):
                    fun['hold_spawns'] += 1
            elif act == 'PROMOTE' and ev.get('executed'):
                fun['actual_live_promotions'] += 1
            elif act == 'RETIRE_HOLD' and ev.get('executed'):
                fun['hold_retirements'] += 1
            elif act == 'REVISE' and ev.get('executed'):
                fun['revise_events'] += 1
            for pe in ev.get('promo_evals', []):
                cid = int(ev['retired_creation_id']) if ev.get('retired_slot') == pe['slot_id'] else int(bst['slots'][b][pe['slot_id']].creation_id)
                if pe['matured'] and cid not in fun['matured_cids']:
                    fun['matured_cids'].append(cid)
                if pe['matured'] and cid not in fun['promo_eval_cids']:
                    fun['promo_eval_cids'].append(cid)
                if pe['eligible'] and cid not in fun['promo_elig_cids']:
                    fun['promo_elig_cids'].append(cid)
            for sl in bst['slots'][b]:
                if sl.status == 'HOLD' and sl.mature_blocks >= bst['cfgs'][b].N_mature:
                    if int(sl.creation_id) not in fun['matured_cids']:
                        fun['matured_cids'].append(int(sl.creation_id))

        n_live_sum = sum(r['n_live'] for r in rows)
        n_hold_sum = sum(r['n_hold'] for r in rows)
        n_sh_sum = r6.active_shadow_count(bst)
        mean_bl = sum(r['B_loss'] for r in rows) / B
        tracker.record_block(cur_j, blk_dt, n_live_sum, n_hold_sum, n_sh_sum, mean_bl)

        did_final_eval = False
        if (cur_j % eval_every == 0) or (cur_j == n_blocks):
            tracker.set_phase('EVAL')
            te0 = time.perf_counter()
            ev_list = r6.evaluate_independent_batched(
                bst, stream=j0['eval_stream'], episodes=eval_episodes,
                eval_steps=eval_steps, compute_slot_knockouts=(cur_j == n_blocks),
            )
            tracker.record_eval(time.perf_counter() - te0, block_cur=cur_j)
            for b in range(B):
                eval_curves[b].append({'block': cur_j, **ev_list[b]})
            if cur_j == n_blocks:
                did_final_eval = True

        if (cur_j % ckpt_every == 0) or (cur_j == n_blocks):
            tracker.set_phase('CKPT')
            tc0 = time.perf_counter()
            seg_dt = time.perf_counter() - t_seg_start
            t_seg_start = time.perf_counter()
            new_status = (
                STATE_INDEPENDENT_EVAL_COMPLETE if did_final_eval
                else (STATE_TRAINING_COMPLETE if cur_j == n_blocks else STATE_TRAINING)
            )
            for b, job in enumerate(jobs):
                telemetries[b]['elapsed_seconds'] = float(telemetries[b]['elapsed_seconds']) + seg_dt / B
                payload_b = r6.export_compact_single_payload(bst, b)
                cm_meta = mgr.commit_lifetime_checkpoint(
                    job=job, identity={'job': job, 'runtime': rt_id},
                    compact_payload=payload_b, eval_curve=eval_curves[b],
                    funnel=funnels[b], telemetry=telemetries[b],
                    status=new_status, provenance_tag=provenances[b],
                )
                active_generations[b] = int(cm_meta['generation'])
                active_ckpt_files[b] = cm_meta['current_ckpt_file']
                active_ckpt_shas[b] = cm_meta['current_ckpt_sha256']
            tracker.record_ckpt(time.perf_counter() - tc0, block_cur=cur_j)

    # If resumed from TRAINING_COMPLETE (eval not yet complete at n_blocks), run final eval once!
    need_final_eval = any(
        (not eval_curves[b]) or (int(eval_curves[b][-1].get('block', -1)) != n_blocks) or ('all_live_knockout_nll_delta' not in eval_curves[b][-1])
        for b in range(B)
    )
    if need_final_eval:
        tracker.set_phase('EVAL')
        te0 = time.perf_counter()
        ev_list = r6.evaluate_independent_batched(
            bst, stream=j0['eval_stream'], episodes=eval_episodes,
            eval_steps=eval_steps, compute_slot_knockouts=True,
        )
        tracker.record_eval(time.perf_counter() - te0, block_cur=n_blocks)
        for b, job in enumerate(jobs):
            if eval_curves[b] and int(eval_curves[b][-1].get('block', -1)) == n_blocks:
                eval_curves[b][-1] = {'block': n_blocks, **ev_list[b]}
            else:
                eval_curves[b].append({'block': n_blocks, **ev_list[b]})
            payload_b = r6.export_compact_single_payload(bst, b)
            cm_meta = mgr.commit_lifetime_checkpoint(
                job=job, identity={'job': job, 'runtime': rt_id},
                compact_payload=payload_b, eval_curve=eval_curves[b],
                funnel=funnels[b], telemetry=telemetries[b],
                status=STATE_INDEPENDENT_EVAL_COMPLETE, provenance_tag=provenances[b],
            )
            active_generations[b] = int(cm_meta['generation'])
            active_ckpt_files[b] = cm_meta['current_ckpt_file']
            active_ckpt_shas[b] = cm_meta['current_ckpt_sha256']
            # New checkpoint generation invalidates any prior P17 modes
            existing_p17_modes.pop(b, None)

    # UNIFIED BATCHED P17 POST-HOC INTERVENTION (resumable per mode, generation-bound!)
    tracker.set_phase('P17')
    tp0 = time.perf_counter()

    def _on_mode(b_idx: int, label: str, mode_entry: Dict[str, Any]):
        mgr.update_p17_mode_progress(
            jobs[b_idx]['job_id'],
            label,
            mode_entry,
            expected_generation=active_generations[b_idx],
            expected_ckpt_sha256=active_ckpt_shas[b_idx],
        )

    p17_list = p17_batched.run_p17_posthoc_batched(
        bst,
        n_probe_blocks=int(j0['p17_probe_blocks']),
        stream=int(j0['p17_probe_stream']),
        episodes=eval_episodes,
        eval_steps=eval_steps,
        max_p17_batch_size=p17_batch_cap,
        existing_modes_by_b=existing_p17_modes,
        on_mode_complete=_on_mode,
        on_progress=tracker.record_p17_progress,
    )
    p17_sec = time.perf_counter() - tp0
    tracker.add_p17_time(p17_sec)

    # Finalize immutable result.json for each lifetime
    tracker.set_phase('COMMIT')
    total_batch_sec = time.perf_counter() - t_batch_start
    th_hashes = r6.batched_param_hashes(bst['theta'], B, is_theta=True)
    et_hashes = r6.batched_param_hashes(bst['eta'], B, is_theta=False)

    results_out: List[Dict[str, Any]] = []
    for b, job in enumerate(jobs):
        jid = job['job_id']
        meta = mgr.read_meta(jid)
        ck_sha = active_ckpt_shas[b] or (meta['current_ckpt_sha256'] if meta else sha256_file(mgr.current_ckpt_path(jid)))
        ck_file = active_ckpt_files[b] or (meta.get('current_ckpt_file') if meta else mgr.current_ckpt_path(jid).name)
        ck_gen = active_generations[b] if active_generations[b] is not None else (int(meta.get('generation', 0)) if meta else 0)
        tel = telemetries[b]
        fun = funnels[b]
        slot_summary = [
            {
                'slot_id': s.slot_id, 'status': s.status, 'creation_id': s.creation_id,
                'epistemic_tag': s.epistemic_tag, 'promo_source': s.promo_source,
                'parents': list(s.callable_parents), 'mature_blocks': s.mature_blocks,
                'live_scale': round(float(s.live_scale), 5), 'avpe_wealth': round(float(s.avpe_wealth), 4),
                'n_witnesses': len(s.witnesses),
            }
            for s in bst['slots'][b] if s.status != 'EMPTY'
        ]
        result = {
            'job_id': jid,
            'engine_id': ENGINE_ID,
            'provenance_tag': provenances[b],
            'batch_size_actual': B,
            'identity': {'job': job, 'runtime': rt_id},
            'completed_blocks': bst['j'][b],
            'checkpoint_file': ck_file,
            'checkpoint_generation': ck_gen,
            'checkpoint_sha256': ck_sha,
            'telemetry_inner_steps': len(tel['grad_scales']),
            'arm': job['arm'],
            'family': job['family'],
            'root': int(job['root']),
            'device': device,
            'n_blocks': n_blocks,
            'total_env_steps': int(bst['worlds'][b].clock),
            'wall_seconds_amortized': round(float(tel['elapsed_seconds']) + p17_sec / B, 2),
            'wall_seconds_batch': round(total_batch_sec, 2),
            'p17_batch_seconds': round(p17_sec, 3),
            'wall_seconds': round(float(tel['elapsed_seconds']) + p17_sec / B, 2),
            'params_start': tel['params_start'],
            'params_end': r6._count_params_single(bst, b),
            'flops_end': r6._estimate_flops_single(bst, b),
            'parity_max_A': tel['parity_max_A'],
            'parity_max_B': tel['parity_max_B'],
            'plasticity_telemetry': {
                'raw_grad_mean': round(sum(tel['raw_grads']) / max(1, len(tel['raw_grads'])), 6),
                'eff_grad_mean': round(sum(tel['eff_grads']) / max(1, len(tel['eff_grads'])), 6),
                'grad_scale_factor_mean': round(sum(tel['grad_scales']) / max(1, len(tel['grad_scales'])), 6),
                'grad_scale_factor_min': round(min(tel['grad_scales']), 6) if tel['grad_scales'] else 1.0,
                'theta_step_norm_mean': round(sum(tel['step_norms']) / max(1, len(tel['step_norms'])), 6),
                'meta_step_norm_mean': round(sum(tel['meta_steps']) / max(1, len(tel['meta_steps'])), 6),
                'alpha_anc_start': round(tel['alpha_ancs'][0], 6) if tel['alpha_ancs'] else None,
                'alpha_anc_end': round(tel['alpha_ancs'][-1], 6) if tel['alpha_ancs'] else None,
            },
            'lifecycle_funnel': {
                'spawn_policy_attempts': fun['spawn_policy_attempts'],
                'hold_spawns': fun['hold_spawns'],
                'matured_holds': len(fun['matured_cids']),
                'promo_evaluated_candidates': len(fun['promo_eval_cids']),
                'promo_eligible_candidates': len(fun['promo_elig_cids']),
                'actual_live_promotions': fun['actual_live_promotions'],
                'hold_retirements': fun['hold_retirements'],
                'revise_events': fun['revise_events'],
                'end_n_live': sum(1 for s in bst['slots'][b] if s.status == 'LIVE'),
                'end_n_hold': sum(1 for s in bst['slots'][b] if s.status == 'HOLD'),
            },
            'active_slots': slot_summary,
            'eval_start': eval_curves[b][0],
            'eval_end': eval_curves[b][-1],
            'eval_curve': eval_curves[b],
            'p17_interventions': p17_list[b],
            'final_theta_hash': th_hashes[b],
            'final_eta_hash': et_hashes[b],
        }
        mgr.commit_final_result(jid, result)
        results_out.append(result)

    tracker.update_completed_global(_count_completed_jobs(out_dir))
    tracker.log_event('BATCH_COMPLETE', {
        'batch_id': batch_spec['batch_id'], 'B': B,
        'batch_sec': round(total_batch_sec, 2), 'p17_sec': round(p17_sec, 2),
        'mean_nll': round(sum(r['eval_end']['eval_loss'] for r in results_out) / B, 5),
    })
    return results_out


def build_jobs_from_contract(
    contract: Dict[str, Any],
    smoke: bool = False,
    filter_arms: Optional[List[str]] = None,
    filter_families: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    jobs = []
    arms = contract['arms']
    families = list(contract['families'])
    allowed = families + list(contract.get('extended_families_optional', []))
    if filter_families:
        if not set(filter_families) <= set(allowed):
            raise ValueError('Unknown family filter')
        families = list(dict.fromkeys(filter_families))
    if filter_arms and not set(filter_arms) <= set(arms):
        raise ValueError('Unknown arm filter')
    roots = contract['roots']
    budget = contract['common_experience_budget']
    ev = contract['evaluation_isolation_contract']
    n_blocks = int(budget['n_blocks'])
    eval_every, ckpt_every, eval_episodes, eval_steps = (ev[k] for k in ('eval_every', 'ckpt_every', 'eval_episodes', 'eval_steps'))
    mode = 'smoke' if smoke else 'full'
    if smoke:
        if not filter_families:
            families = families[:2]
        roots = roots[:1]
        n_blocks, eval_every, ckpt_every, eval_episodes, eval_steps = 4, 2, 2, 1, 32

    sources = source_hashes()
    contract_hash = canonical_hash(contract)
    common = {k: budget[k] for k in ('A_len', 'B_len', 'K_inner', 'alpha_inner', 'mu_inner', 'inner_grad_scale_max')}
    for arm_name, arm_cfg in arms.items():
        if filter_arms and arm_name not in filter_arms:
            continue
        cfg_kwargs = dict(arm_cfg, **common)
        OmegaConfig(**cfg_kwargs)
        for fam in families:
            for root in roots:
                job = dict(
                    engine_id=ENGINE_ID, arm=arm_name, family=fam, root=int(root), mode=mode,
                    n_blocks=n_blocks, eval_every=eval_every, ckpt_every=ckpt_every,
                    eval_episodes=eval_episodes, eval_steps=eval_steps, episode_len=budget['episode_len'],
                    eval_stream=ev['D_eval_stream_start'], p17_probe_stream=ev['p17_probe_stream'],
                    p17_probe_blocks=1 if smoke else ev['p17_probe_blocks'], cfg_kwargs=cfg_kwargs,
                    contract_hash=contract_hash, source_hashes=sources,
                )
                job['job_id'] = f"r6__{mode}__{arm_name}__{fam}__r{root}__{canonical_hash(job)[:12]}"
                jobs.append(job)
    return jobs


def verify_run_plan_completion(
    out_dir: Path,
    expected_jobs: Optional[List[Dict[str, Any]]] = None,
    expected_rt_id: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Strictly verifies on-disk results against the exact `run_plan.json` job set & identity.

    A job is counted as verified complete ONLY if:
      - its `job_id` is in `run_plan.json`,
      - `jobs/<job_id>/result.json` exists and parses cleanly,
      - `res['job_id'] == job['job_id']`,
      - `res['identity'] == {'job': job, 'runtime': expected_rt_id}`,
      - `res['completed_blocks'] == job['n_blocks']`,
      - the referenced checkpoint file exists and matches `res['checkpoint_sha256']`.
    """
    plan_path = out_dir / 'run_plan.json'
    plan_obj: Optional[Dict[str, Any]] = None
    if plan_path.exists():
        plan_obj = json.loads(plan_path.read_text(encoding='utf-8'))

    if expected_jobs is None:
        if plan_obj is None:
            return {
                'has_run_plan': False,
                'is_complete': False,
                'n_planned': 0,
                'n_verified': 0,
                'verified_results': [],
                'verified_job_ids': [],
                'missing_job_ids': [],
                'invalid_jobs': {'__run_plan__': 'Missing run_plan.json'},
                'unexpected_result_job_ids': [],
            }
        expected_jobs = list(plan_obj.get('jobs', []))
    if expected_rt_id is None and plan_obj is not None:
        expected_rt_id = plan_obj.get('runtime_identity')

    mgr = LifetimeCheckpointManager(out_dir)
    planned_ids = [j['job_id'] for j in expected_jobs]
    planned_set = set(planned_ids)
    verified_results: List[Dict[str, Any]] = []
    verified_ids: List[str] = []
    missing_ids: List[str] = []
    invalid_jobs: Dict[str, str] = {}

    for job in expected_jobs:
        jid = job['job_id']
        res_p = mgr.result_path(jid)
        if not res_p.exists():
            missing_ids.append(jid)
            continue
        if expected_rt_id is None:
            invalid_jobs[jid] = 'Missing runtime_identity in run_plan.json'
            continue
        try:
            st_info = mgr.inspect_job_status(job, {'job': job, 'runtime': expected_rt_id})
            if st_info['status'] == STATE_RESULT_COMMITTED and st_info.get('result') is not None:
                res = st_info['result']
                if res.get('job_id') != jid:
                    invalid_jobs[jid] = f"job_id mismatch inside result.json: {res.get('job_id')}"
                else:
                    verified_results.append(res)
                    verified_ids.append(jid)
            else:
                invalid_jobs[jid] = f"Expected RESULT_COMMITTED, got {st_info['status']}"
        except CheckpointCorruptionError as exc:
            invalid_jobs[jid] = str(exc)
        except Exception as exc:
            invalid_jobs[jid] = f"Verification error: {exc}"

    unexpected_ids: List[str] = []
    jobs_root = out_dir / 'jobs'
    if jobs_root.exists():
        for rp in sorted(jobs_root.glob('*/result.json')):
            if rp.parent.name not in planned_set:
                unexpected_ids.append(rp.parent.name)

    is_complete = (
        len(expected_jobs) > 0
        and len(planned_set) == len(expected_jobs)
        and len(verified_ids) == len(expected_jobs)
        and len(missing_ids) == 0
        and len(invalid_jobs) == 0
    )
    return {
        'has_run_plan': plan_path.exists(),
        'is_complete': is_complete,
        'n_planned': len(expected_jobs),
        'n_verified': len(verified_ids),
        'verified_results': verified_results,
        'verified_job_ids': sorted(verified_ids),
        'missing_job_ids': sorted(missing_ids),
        'invalid_jobs': invalid_jobs,
        'unexpected_result_job_ids': sorted(unexpected_ids),
    }


def _stream_file_into_zip_with_sha256(
    zf: zipfile.ZipFile,
    src: Path,
    arcname: str,
) -> Optional[Dict[str, Any]]:
    """Streams `src` ONCE directly into `zf` while computing SHA-256 and byte length on the EXACT
    bytes written to the archive — eliminating any TOCTOU race between hashing and zipping."""
    try:
        with src.open('rb') as fin:
            zinfo = zipfile.ZipInfo.from_file(src, arcname=arcname)
            zinfo.compress_type = zipfile.ZIP_DEFLATED
            h = hashlib.sha256()
            nbytes = 0
            with zf.open(zinfo, 'w') as fout:
                while True:
                    chunk = fin.read(65536)
                    if not chunk:
                        break
                    fout.write(chunk)
                    h.update(chunk)
                    nbytes += len(chunk)
        return {'bytes': nbytes, 'sha256': h.hexdigest()}
    except FileNotFoundError:
        return None


def _collect_job_archive_files(jdir: Path, include_checkpoints: bool) -> List[Path]:
    """Collects all committed/recovery files for a single job dir, including ALL retained generations
    (`ckpt_gen_*.pt`, `p17_progress_gen_*.json`, `commit_pointer.json`) and legacy `ckpt_current.pt`
    + `ckpt_prev.pt` + `state_meta.json`, while excluding `.tmp` files."""
    out: List[Path] = []
    if not jdir.is_dir():
        return out
    for name in ('result.json', 'commit_pointer.json', 'state_meta.json'):
        p = jdir / name
        if p.is_file():
            out.append(p)
    if include_checkpoints:
        for p in sorted(jdir.iterdir()):
            if not p.is_file():
                continue
            if '.tmp.' in p.name or p.name.endswith('.tmp'):
                continue
            if (
                p.name in ('ckpt_current.pt', 'ckpt_prev.pt', 'ckpt_latest.pt')
                or (p.name.startswith('ckpt_gen_') and p.name.endswith('.pt'))
                or (p.name.startswith('p17_progress_gen_') and p.name.endswith('.json'))
            ):
                out.append(p)
    return out


def export_results_zip(
    out_dir: Path,
    contract: Optional[Dict[str, Any]] = None,
    partial: bool = False,
    include_checkpoints: bool = True,
    zip_path: Optional[Path] = None,
    expected_jobs: Optional[List[Dict[str, Any]]] = None,
    expected_rt_id: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Exports verified R6 results + all retained checkpoint generations + telemetry logs into a
    race-free SHA-256 verified ZIP archive.

    Guarantees:
      1. Zero TOCTOU race: every file's SHA-256 is computed on the exact byte stream written into the ZIP.
      2. Partial/recovery archives include ALL retained generations (`ckpt_gen_*.pt`, `commit_pointer.json`,
         `p17_progress_gen_*.json`, and legacy `ckpt_current.pt` + `ckpt_prev.pt`).
      3. Strictly verifies completed results against `run_plan.json` job set & identity. If `partial=False`
         is requested without 100% verified completion, exports a clearly marked PARTIAL archive with
         `is_complete=False` instead of claiming final completion.
    """
    comp = verify_run_plan_completion(out_dir, expected_jobs=expected_jobs, expected_rt_id=expected_rt_id)
    results: List[Dict[str, Any]] = comp['verified_results']
    n_planned = comp['n_planned']
    is_complete = comp['is_complete']
    is_partial_actual = bool(partial or (not is_complete))

    by_group: Dict[str, List[Dict[str, Any]]] = {}
    for r in results:
        by_group.setdefault(f"{r['family']}::{r['arm']}", []).append(r)

    summary_rows = {}
    for key, rows in sorted(by_group.items()):
        n = len(rows)
        summary_rows[key] = {
            'n_roots': n,
            'provenance_tags': sorted(set(r.get('provenance_tag', 'R6_NATIVE') for r in rows)),
            'eval_nll_mean': round(sum(r['eval_end']['eval_loss'] for r in rows) / n, 6),
            'obs_mse_mean': round(sum(r['eval_end']['obs_mse'] for r in rows) / n, 6) if all(r['eval_end']['obs_mse'] is not None for r in rows) else None,
            'signed_action_err_mean': round(sum(r['eval_end']['signed_action_err'] for r in rows) / n, 6),
            'improv_vs_zero_mean': round(sum(r['eval_end']['improvement_vs_zero_baseline'] for r in rows) / n, 6),
            'action_jac_mean': round(sum(r['eval_end']['action_jacobian_norm'] for r in rows) / n, 6),
            'action_blocked_delta_mean': round(sum(r['eval_end']['action_blocked_delta'] for r in rows) / n, 6),
            'total_hold_spawns': sum(r['lifecycle_funnel']['hold_spawns'] for r in rows),
            'total_live_promos': sum(r['lifecycle_funnel']['actual_live_promotions'] for r in rows),
            'total_retires': sum(r['lifecycle_funnel']['hold_retirements'] for r in rows),
            'mean_wall_seconds_amortized': round(sum(r['wall_seconds'] for r in rows) / n, 2),
        }

    plan_path = out_dir / 'run_plan.json'
    ts_utc = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    summary = {
        'engine_id': ENGINE_ID,
        'contract_id': (contract or {}).get('contract_id', 'PM-OMEGA-MC0-V22-GPU-DEV-001'),
        'exported_utc': ts_utc,
        'is_partial': is_partial_actual,
        'is_complete': is_complete,
        'n_jobs_planned': n_planned,
        'n_jobs_verified': comp['n_verified'],
        'n_jobs_completed': comp['n_verified'],
        'completion_verification': {
            'has_run_plan': comp['has_run_plan'],
            'is_complete': is_complete,
            'missing_count': len(comp['missing_job_ids']),
            'invalid_count': len(comp['invalid_jobs']),
            'unexpected_result_count': len(comp['unexpected_result_job_ids']),
            'missing_job_ids': comp['missing_job_ids'],
            'invalid_jobs': comp['invalid_jobs'],
            'unexpected_result_job_ids': comp['unexpected_result_job_ids'],
        },
        'torch_version': str(torch.__version__),
        'cuda_available': torch.cuda.is_available(),
        'cuda_device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'job_ids': comp['verified_job_ids'],
        'group_summary': summary_rows,
    }
    sum_name = f'summary_partial_{ts_utc}.json' if is_partial_actual else 'summary_gpu_dev_r6.json'
    sum_path = out_dir / sum_name
    atomic_json(sum_path, summary)

    files_to_pack: List[Path] = [sum_path]
    seen: set = {sum_path.resolve()}

    def _add_file(p: Path):
        if p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                files_to_pack.append(p)

    if plan_path.exists():
        _add_file(plan_path)
    for tlog in sorted(out_dir.glob('telemetry*.jsonl')):
        _add_file(tlog)

    jobs_root = out_dir / 'jobs'
    if is_partial_actual:
        if jobs_root.exists():
            for jdir in sorted(jobs_root.iterdir()):
                for p in _collect_job_archive_files(jdir, include_checkpoints=include_checkpoints):
                    _add_file(p)
    else:
        for r in sorted(results, key=lambda x: x['job_id']):
            jdir = jobs_root / r['job_id']
            for p in _collect_job_archive_files(jdir, include_checkpoints=include_checkpoints):
                _add_file(p)

    man_name = f'SHA256_MANIFEST_PARTIAL_{ts_utc}.json' if is_partial_actual else 'SHA256_MANIFEST.json'
    man_path = out_dir / man_name
    if zip_path is None:
        zname = f'PM_OMEGA_MC0_V22_R6_PARTIAL_{ts_utc}.zip' if is_partial_actual else 'PM_OMEGA_MC0_V22_R6_RESULTS.zip'
        zip_path = out_dir / zname
    tmp_zip = zip_path.with_name(zip_path.name + f'.tmp.{os.getpid()}')

    manifest = {
        'engine_id': ENGINE_ID,
        'exported_utc': ts_utc,
        'is_partial': is_partial_actual,
        'is_complete': is_complete,
        'n_jobs_planned': n_planned,
        'n_jobs_verified': comp['n_verified'],
        'files': {},
    }

    # Single-pass streaming write + SHA-256 calculation (ZERO TOCTOU race!)
    with zipfile.ZipFile(tmp_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files_to_pack:
            rel = str(p.relative_to(out_dir)).replace('\\', '/')
            meta_entry = _stream_file_into_zip_with_sha256(zf, p, arcname=rel)
            if meta_entry is not None:
                manifest['files'][rel] = meta_entry
        man_bytes = json.dumps(manifest, indent=2, allow_nan=False).encode('utf-8')
        zf.writestr(man_name, man_bytes)

    atomic_bytes(man_path, man_bytes)
    os.replace(tmp_zip, zip_path)
    return {
        'zip_path': str(zip_path),
        'zip_sha256': sha256_file(zip_path),
        'manifest_path': str(man_path),
        'summary_path': str(sum_path),
        'is_partial': is_partial_actual,
        'is_complete': is_complete,
        'n_jobs_verified': comp['n_verified'],
        'n_jobs_completed': comp['n_verified'],
        'n_jobs_planned': n_planned,
        'missing_count': len(comp['missing_job_ids']),
        'invalid_count': len(comp['invalid_jobs']),
        'unexpected_result_count': len(comp['unexpected_result_job_ids']),
    }


def _worker_loop(
    queue_dir: Path,
    out_dir: Path,
    device: str,
    worker_id: str,
    rt_id: Dict[str, Any],
    p17_batch_cap: int,
    total_jobs: int,
    total_batches: int,
    resume: bool,
    heartbeat_sec: float,
):
    queue = SharedWorkQueue(queue_dir)
    gpu_tok = os.environ.get('CUDA_VISIBLE_DEVICES', device)
    tracker = TelemetryTracker(
        log_path=out_dir / f'telemetry_worker_{worker_id}.jsonl',
        worker_label=f'GPU {gpu_tok}' if device.startswith('cuda') else f'CPU {worker_id}',
        device=device,
        total_jobs_planned=total_jobs,
        total_batches=total_batches,
        heartbeat_seconds=heartbeat_sec,
    )
    tracker.start()
    try:
        while True:
            claimed = queue.claim_next(worker_id)
            if claimed is None:
                break
            cpath, spec = claimed
            try:
                ts = time.perf_counter()
                res_list = run_batch_spec(spec, out_dir, device, rt_id, p17_batch_cap, tracker, resume=resume)
                dt = time.perf_counter() - ts
                mean_nll = sum(r['eval_end']['eval_loss'] for r in res_list) / len(res_list)
                queue.mark_done(cpath, {
                    'batch_id': spec['batch_id'], 'worker': worker_id, 'seconds': round(dt, 2),
                    'B': len(res_list), 'mean_nll': round(mean_nll, 5),
                })
                print(
                    f"[R6 {tracker.worker_label}] {spec['batch_id']} done in {dt:.2f}s "
                    f"({dt/len(res_list):.2f}s/lt) | mean_NLL={mean_nll:.4f}",
                    flush=True,
                )
            except torch.cuda.OutOfMemoryError as oom:
                tracker.record_exception(oom)
                mgr = LifetimeCheckpointManager(out_dir)
                for j in spec['jobs']:
                    mgr.mark_status(j['job_id'], STATE_FAILED_RECOVERABLE, {'last_error': f'CUDA OOM: {oom}'})
                queue.mark_failed(cpath, {'batch_id': spec['batch_id'], 'worker': worker_id, 'error': f'CUDA OOM: {oom}'})
                raise
            except Exception as exc:
                tracker.record_exception(exc)
                queue.mark_failed(cpath, {'batch_id': spec['batch_id'], 'worker': worker_id, 'error': str(exc)})
                raise
            finally:
                gc.collect()
                if device.startswith('cuda'):
                    torch.cuda.empty_cache()
    finally:
        tracker.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--contract', default=str(Path(__file__).parent / 'GPU_DEV_CONTRACT.json'))
    ap.add_argument('--out-dir', default=str(Path(__file__).parent / 'gpu_dev_r6_out'))
    ap.add_argument('--device', default='auto')
    ap.add_argument('--batch-size', default='auto')
    ap.add_argument('--p17-batch-size', type=int, default=0, help='0 = auto (64 CUDA / 32 CPU)')
    ap.add_argument('--arms', default='')
    ap.add_argument('--families', default='')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--resume', action='store_true', default=True)
    ap.add_argument('--no-resume', dest='resume', action='store_false')
    ap.add_argument('--heartbeat-sec', type=float, default=30.0)
    ap.add_argument('--export-partial', action='store_true')
    ap.add_argument('--no-checkpoints-in-zip', action='store_true')
    # Internal worker args
    ap.add_argument('--worker-queue-dir', default='')
    ap.add_argument('--worker-id', default='0')
    ap.add_argument('--worker-meta-json', default='')
    args = ap.parse_args()

    if args.export_partial:
        out_root = Path(args.out_dir).resolve()
        target = out_root
        if not (target / 'jobs').exists():
            cands = sorted(out_root.rglob('run_plan.json'), key=lambda p: p.stat().st_mtime, reverse=True)
            if cands:
                target = cands[0].parent
        pkg = export_results_zip(target, partial=True, include_checkpoints=(not args.no_checkpoints_in_zip))
        print(json.dumps(pkg, indent=2), flush=True)
        return

    if args.worker_queue_dir:
        wmeta = json.loads(Path(args.worker_meta_json).read_text(encoding='utf-8'))
        _worker_loop(
            queue_dir=Path(args.worker_queue_dir),
            out_dir=Path(wmeta['out_dir']),
            device=args.device,
            worker_id=args.worker_id,
            rt_id=wmeta['runtime_identity'],
            p17_batch_cap=int(wmeta['p17_batch_cap']),
            total_jobs=int(wmeta['total_jobs']),
            total_batches=int(wmeta['total_batches']),
            resume=args.resume,
            heartbeat_sec=args.heartbeat_sec,
        )
        return

    contract = json.loads(Path(args.contract).read_text(encoding='utf-8'))
    f_arms = [x.strip() for x in args.arms.split(',') if x.strip()] or None
    f_fams = [x.strip() for x in args.families.split(',') if x.strip()] or None
    jobs = build_jobs_from_contract(contract, smoke=args.smoke, filter_arms=f_arms, filter_families=f_fams)

    use_cuda = (args.device.startswith('cuda')) or (args.device == 'auto' and torch.cuda.is_available())
    if use_cuda:
        tokens = [x.strip() for x in os.environ.get('CUDA_VISIBLE_DEVICES', ','.join(map(str, range(torch.cuda.device_count())))).split(',') if x.strip()]
        b_cap = select_batch_size('cuda:0', args.batch_size)
        p17_cap = args.p17_batch_size if args.p17_batch_size > 0 else 64
        rt_dev = 'cuda:0'
    else:
        tokens = [None]
        b_cap = select_batch_size('cpu', args.batch_size)
        p17_cap = args.p17_batch_size if args.p17_batch_size > 0 else 32
        rt_dev = 'cpu'

    run_id = canonical_hash([j['job_id'] for j in jobs])[:12]
    out_dir = Path(args.out_dir).resolve() / ('smoke' if args.smoke else 'full') / f'r6_B{b_cap}_{run_id}'
    out_dir.mkdir(parents=True, exist_ok=True)
    rt_id = runtime_identity(rt_dev, b_cap, p17_cap)

    # Inspect per-lifetime status to support uneven-progress & mid-P17 resume cleanly!
    mgr = LifetimeCheckpointManager(out_dir)
    pending_entries: List[Dict[str, Any]] = []
    already_done = 0
    for job in jobs:
        if args.resume:
            st_info = mgr.inspect_job_status(job, {'job': job, 'runtime': rt_id})
            st = st_info['status']
            if st == STATE_RESULT_COMMITTED:
                already_done += 1
                continue
            if st in (STATE_INDEPENDENT_EVAL_COMPLETE, STATE_P17_IN_PROGRESS, STATE_P17_COMPLETE):
                pending_entries.append({'job': job, 'cur_j': int(job['n_blocks']), 'stage': 'P17_ONLY'})
            elif st == STATE_TRAINING_COMPLETE:
                pending_entries.append({'job': job, 'cur_j': int(job['n_blocks']), 'stage': 'EVAL_AND_P17'})
            else:
                pending_entries.append({'job': job, 'cur_j': int(st_info['completed_blocks']), 'stage': 'TRAIN'})
        else:
            pending_entries.append({'job': job, 'cur_j': 0, 'stage': 'TRAIN'})

    batches = pack_jobs_cost_aware(pending_entries, max_batch_size=b_cap, homogeneous_cost_tiers=True)
    atomic_json(out_dir / 'run_plan.json', {
        'engine_id': ENGINE_ID,
        'batch_policy': {'batch_size_cap': b_cap, 'p17_batch_cap': p17_cap, 'homogeneous_cost_tiers': True, 'scheduling': 'LPT_DYNAMIC_SHARED_QUEUE'},
        'runtime_identity': rt_id,
        'n_workers': len(tokens),
        'n_jobs_total': len(jobs),
        'n_jobs_already_done': already_done,
        'n_batches_pending': len(batches),
        'batch_sizes': [b['batch_size'] for b in batches],
        'batch_costs': [b['est_cost'] for b in batches],
        'jobs': jobs,
    })

    print(
        f"[OMEGA-v2.2 R6 Runner] total={len(jobs)} | already_done={already_done} | pending_batches={len(batches)} "
        f"(B_cap={b_cap}, P17_cap={p17_cap}, sizes={[b['batch_size'] for b in batches]}) "
        f"| workers={len(tokens)} ({'CUDA' if use_cuda else 'CPU'}) | smoke={args.smoke}",
        flush=True,
    )

    if not batches:
        pkg = export_results_zip(out_dir, contract=contract, partial=False, expected_jobs=jobs, expected_rt_id=rt_id)
        if not pkg['is_complete'] or pkg['n_jobs_verified'] != len(jobs):
            print(
                f"[OMEGA-v2.2 R6 INCOMPLETE] Verified {pkg['n_jobs_verified']}/{pkg['n_jobs_planned']} "
                f"(missing={pkg['missing_count']}, invalid={pkg['invalid_count']}) -> {pkg['zip_path']}",
                flush=True,
            )
            raise RuntimeError(f"Run plan completion verification failed: {pkg['n_jobs_verified']}/{pkg['n_jobs_planned']}")
        print(f"[OMEGA-v2.2 R6] VERIFIED COMPLETE {pkg['n_jobs_verified']}/{pkg['n_jobs_planned']} JOBS ALREADY DONE -> {pkg['zip_path']}", flush=True)
        return

    queue_dir = out_dir / 'work_queue'
    queue = SharedWorkQueue(queue_dir)
    queue.populate(batches)
    wmeta_path = out_dir / 'worker_meta.json'
    atomic_json(wmeta_path, {
        'out_dir': str(out_dir),
        'runtime_identity': rt_id,
        'p17_batch_cap': p17_cap,
        'total_jobs': len(jobs),
        'total_batches': len(batches),
    })

    t_all = time.perf_counter()
    if len(tokens) == 1:
        _worker_loop(
            queue_dir=queue_dir, out_dir=out_dir, device=rt_dev, worker_id='0',
            rt_id=rt_id, p17_batch_cap=p17_cap, total_jobs=len(jobs), total_batches=len(batches),
            resume=args.resume, heartbeat_sec=args.heartbeat_sec,
        )
    else:
        children = []
        try:
            for i, gpu_tok in enumerate(tokens):
                env = os.environ.copy()
                env.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
                env['CUDA_VISIBLE_DEVICES'] = gpu_tok
                cmd = [
                    sys.executable, str(Path(__file__).resolve()),
                    '--worker-queue-dir', str(queue_dir),
                    '--worker-id', str(i),
                    '--worker-meta-json', str(wmeta_path),
                    '--device', 'cuda:0',
                    '--heartbeat-sec', str(args.heartbeat_sec),
                    '--resume' if args.resume else '--no-resume',
                ]
                children.append(subprocess.Popen(cmd, env=env))
            while any(p.poll() is None for p in children):
                if any(p.poll() not in (None, 0) for p in children):
                    pkg_p = export_results_zip(out_dir, contract=contract, partial=True, expected_jobs=jobs, expected_rt_id=rt_id)
                    raise RuntimeError(f"Worker failed; partial results exported to {pkg_p['zip_path']}")
                time.sleep(0.5)
            if any(p.returncode != 0 for p in children):
                pkg_p = export_results_zip(out_dir, contract=contract, partial=True, expected_jobs=jobs, expected_rt_id=rt_id)
                raise RuntimeError(f"Worker failed; partial results exported to {pkg_p['zip_path']}")
        finally:
            for p in children:
                if p.poll() is None:
                    p.terminate()
            for p in children:
                if p.poll() is None:
                    try:
                        p.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait()

    # Final strict run_plan verification: NEVER print complete unless 100% of planned jobs verify!
    pkg = export_results_zip(out_dir, contract=contract, partial=False, expected_jobs=jobs, expected_rt_id=rt_id)
    if (not pkg['is_complete']) or (pkg['n_jobs_verified'] != len(jobs)):
        print(
            f"[OMEGA-v2.2 R6 INCOMPLETE] Verified {pkg['n_jobs_verified']}/{pkg['n_jobs_planned']} "
            f"(missing={pkg['missing_count']}, invalid={pkg['invalid_count']}, unexpected={pkg['unexpected_result_count']}) "
            f"in {time.perf_counter()-t_all:.1f}s -> {pkg['zip_path']}",
            flush=True,
        )
        raise RuntimeError(
            f"Refusing to mark run complete: verified {pkg['n_jobs_verified']}/{pkg['n_jobs_planned']} "
            f"(missing={pkg['missing_count']}, invalid={pkg['invalid_count']})"
        )
    print(
        f"[OMEGA-v2.2 R6] VERIFIED COMPLETE {pkg['n_jobs_verified']}/{pkg['n_jobs_planned']} JOBS DONE "
        f"in {time.perf_counter()-t_all:.1f}s -> {pkg['zip_path']}",
        flush=True,
    )


if __name__ == '__main__':
    main()
