"""OMEGA-MC-0 v2.2 R5 — Kaggle T4x2 True Batched Lifetime Production Runner.

Architecture (Section 8):
- Exactly ONE persistent Python process per GPU (CUDA_VISIBLE_DEVICES=0, 1 on T4x2).
- True Tensor Batching: groups shape-compatible independent lifetimes into batches of size B
  (default B=16, auto VRAM-aware selection supported) inside omega_mc0_v22_r5.
- Strictly separates Smoke vs Full outputs and R5 engine provenance from R2/R4.
- Atomic checkpointing at every ckpt_every interval + immediate atomic per-job result.json.
- Crash-safe --resume + standalone/mid-run partial ZIP export (--export-partial) with SHA-256 manifest.
"""
from __future__ import annotations
import argparse
import dataclasses
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

import omega_mc0_v22 as om
import omega_mc0_v22_r5 as r5
from omega_mc0_v22 import (
    OmegaConfig, count_parameters_breakdown, estimate_step_flops_proxy,
    evaluate_independent, load_checkpoint as _model_load_checkpoint,
    omega_block, param_hash, save_checkpoint,
)

ENGINE_ID = 'omega_v22_r5_batched_tensor_engine'
SOURCE_NAMES = (
    'envs_omega_v22.py',
    'omega_mc0_v22.py',
    'omega_mc0_v22_r5.py',
    'gate_v22_mech.py',
    'gate_r5_verify.py',
    'runner_r5.py',
    'cuda_canary.py',
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def canonical_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def atomic_json(path: Path, obj: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def source_hashes() -> Dict[str, str]:
    root = Path(__file__).resolve().parent
    return {name: sha256_file(root / name) for name in SOURCE_NAMES if (root / name).is_file()}


def runtime_identity(device: str, batch_size_cap: int) -> Dict[str, Any]:
    return {
        'engine_id': ENGINE_ID,
        'batch_size_cap': int(batch_size_cap),
        'torch': str(torch.__version__),
        'device_type': torch.device(device).type,
        'cuda_version': torch.version.cuda if device.startswith('cuda') else None,
        'device_name': torch.cuda.get_device_name(device) if device.startswith('cuda') else 'cpu',
        'deterministic_cuda': device.startswith('cuda'),
    }


def select_batch_size(device: str, requested: str = 'auto') -> int:
    if requested != 'auto':
        b = int(requested)
        assert b >= 1
        return b
    if not device.startswith('cuda'):
        return 8
    try:
        props = torch.cuda.get_device_properties(torch.device(device))
        vram_gb = props.total_memory / (1024.0 ** 3)
        # T4 has 15-16 GB VRAM; B=16 uses < 1.2 GB peak even with active ops & shadows!
        return 16 if vram_gb >= 8.0 else 8
    except Exception:
        return 16


def _job_bucket_key(job: Dict[str, Any]) -> Tuple:
    c = OmegaConfig(**job['cfg_kwargs'])
    # Determine obs_dim / is_discrete from family without mutating global RNG
    from envs_omega_v22 import ScalarWorld
    w_tmp = ScalarWorld(job['family'], int(job['root']))
    return (
        w_tmp.obs_dim, w_tmp.is_discrete, c.use_multiscale_input, c.n_fourier,
        c.A_len, c.B_len, c.K_inner, c.meta_profile, c.use_bwd, c.gcmp_mode,
        c.fixed_target_only, c.update_eta, c.use_C2_replay, c.use_meta_basis,
        c.use_subroutine_call, c.use_step2_scratchpad, c.use_elastic_gauge,
        c.use_dfev_context, c.M_cap, job['n_blocks'], job['eval_every'],
        job['ckpt_every'], job['eval_episodes'], job['eval_steps'],
    )


def pack_jobs_into_batches(jobs: List[Dict[str, Any]], max_batch_size: int) -> List[List[Dict[str, Any]]]:
    buckets: Dict[Tuple, List[Dict[str, Any]]] = {}
    for j in jobs:
        buckets.setdefault(_job_bucket_key(j), []).append(j)
    batches: List[List[Dict[str, Any]]] = []
    # Sort buckets largest-first so big B=16 batches interleave evenly across T4x2 workers
    for _, bjobs in sorted(buckets.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        for i in range(0, len(bjobs), max_batch_size):
            batches.append(bjobs[i:i + max_batch_size])
    return batches


def run_p17_posthoc_single(state_single: Dict[str, Any], n_probe_blocks: int = 2,
                           stream: int = 801, episodes: int = 2, eval_steps: int = 64) -> Dict[str, Any]:
    """Read-only checkpoint-cloned P17 content-specific intervention audit (paired experience verified)."""
    n_live = sum(1 for s in state_single['slots'] if s.status == 'LIVE')
    out: Dict[str, Any] = {'n_live_at_probe': n_live, 'n_mep_at_probe': len(state_single['M_ep'])}
    if n_live == 0 and len(state_single['M_ep']) == 0:
        out['ran'] = False
        return out

    main_rng = torch.get_rng_state()
    dev = next(iter(state_single['theta'].values())).device
    main_cuda_rng = torch.cuda.get_rng_state_all() if dev.type == 'cuda' else None
    trace_ref = None
    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / 'probe.pt'
        save_checkpoint(state_single, ck)
        modes = [('normal', 'normal', None)]
        if n_live > 0:
            modes.extend([('basis_blocked', 'blocked', None), ('basis_sham', 'sham', None)])
        if len(state_single['M_ep']) > 0:
            modes.append(('meta_mem_blocked', 'normal', 'empty_mem'))

        res = {}
        for label, bmode, mmode in modes:
            st = _model_load_checkpoint(ck, device=dev)
            st['cfg'].enable_shadow_policy = False
            bst = r5.pack_single_states([st], device=dev, dtype=next(iter(st['theta'].values())).dtype)
            b_losses, observed = [], []
            for _ in range(n_probe_blocks):
                ov_m = None
                if mmode == 'empty_mem':
                    dt = bst['dtype']
                    ov_m = (
                        torch.zeros((1, 0, 16), device=dev, dtype=dt),
                        torch.zeros((1, 0), device=dev, dtype=torch.bool),
                        torch.zeros(1, device=dev, dtype=torch.bool),
                    )
                r = r5.omega_block_batched(
                    bst, diagnostics=False, override_basis_mode=bmode,
                    override_meta_slots=ov_m, disable_struct_policy=True,
                )[0]
                b_losses.append(r['B_loss'])
                anc = bst['own_anchors'][0][-1]
                observed.append({
                    'A': {k: anc['A_raw'][k] for k in ('obs_vecs', 'obs_ints', 'acts')},
                    'B': {k: anc['B_raw'][k] for k in ('obs_vecs', 'obs_ints', 'acts')},
                })
            digest = canonical_hash(observed)
            if trace_ref is None:
                trace_ref = digest
            assert digest == trace_ref, 'P17 external experience mismatch'
            ev = r5.evaluate_independent_batched(bst, stream=stream, episodes=episodes, eval_steps=eval_steps)[0]
            res[label] = {
                'external_experience_sha256': digest,
                'mean_probe_B_loss': round(sum(b_losses) / len(b_losses), 6),
                'post_probe_eval_nll': round(ev['eval_loss'], 6),
                'post_probe_signed_action_err': round(ev['signed_action_err'], 6),
                'post_probe_theta_hash': r5.batched_param_hashes(bst['theta'], 1, is_theta=True)[0][:16],
            }
        out['ran'] = True
        out['scope'] = 'ACQUISITION_ONLY_META_BASIS_OR_META_MEMORY; separate from inference knockout'
        out['paired_external_experience_verified'] = True
        out['modes'] = res
        if 'basis_blocked' in res:
            out['delta_nll_blocked_minus_normal'] = round(res['basis_blocked']['post_probe_eval_nll'] - res['normal']['post_probe_eval_nll'], 6)
            out['delta_nll_sham_minus_normal'] = round(res['basis_sham']['post_probe_eval_nll'] - res['normal']['post_probe_eval_nll'], 6)
        if 'meta_mem_blocked' in res:
            out['delta_nll_mem_blocked_minus_normal'] = round(res['meta_mem_blocked']['post_probe_eval_nll'] - res['normal']['post_probe_eval_nll'], 6)

    torch.set_rng_state(main_rng)
    if main_cuda_rng is not None:
        torch.cuda.set_rng_state_all(main_cuda_rng)
    return out


def run_batched_jobs(jobs: List[Dict[str, Any]], out_dir: Path, device: str,
                     batch_size_cap: int, resume: bool = True) -> List[Dict[str, Any]]:
    """Runs a shape-compatible batch of B independent lifetimes on ONE GPU/CPU in lockstep."""
    if device == 'cpu':
        torch.set_num_threads(1)
    elif device.startswith('cuda'):
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    # Filter out already-completed valid jobs when resume=True
    completed_results: Dict[str, Dict[str, Any]] = {}
    pending_jobs: List[Dict[str, Any]] = []
    rt_id = runtime_identity(device, batch_size_cap)
    for job in jobs:
        jid = job['job_id']
        jdir = out_dir / 'jobs' / jid
        res_p = jdir / 'result.json'
        ck_p = jdir / 'ckpt_latest.pt'
        identity = {'job': job, 'runtime': rt_id}
        if resume and res_p.exists():
            cached = json.loads(res_p.read_text(encoding='utf-8'))
            if (cached.get('identity') == identity and cached.get('completed_blocks') == job['n_blocks']
                    and ck_p.exists() and cached.get('checkpoint_sha256') == sha256_file(ck_p)):
                completed_results[jid] = cached
                continue
        pending_jobs.append(job)

    if not pending_jobs:
        return [completed_results[j['job_id']] for j in jobs]

    B = len(pending_jobs)
    t0 = time.perf_counter()
    j0 = pending_jobs[0]
    n_blocks = int(j0['n_blocks'])
    eval_every = int(j0['eval_every'])
    ckpt_every = int(j0['ckpt_every'])
    eval_episodes = int(j0['eval_episodes'])
    eval_steps = int(j0['eval_steps'])

    # Restore from per-job checkpoint if ALL pending jobs have matching ckpt_latest.pt at same block j, else fresh init
    single_loaded = []
    eval_curves: List[List[Dict[str, Any]]] = []
    funnels: List[Dict[str, Any]] = []
    telemetries: List[Dict[str, Any]] = []
    can_resume_all = resume and all((out_dir / 'jobs' / j['job_id'] / 'ckpt_latest.pt').exists() for j in pending_jobs)
    if can_resume_all:
        try:
            for job in pending_jobs:
                ck_p = out_dir / 'jobs' / job['job_id'] / 'ckpt_latest.pt'
                st = _model_load_checkpoint(ck_p, device=device)
                if st.pop('_runner_identity', None) != {'job': job, 'runtime': rt_id}:
                    raise RuntimeError('Identity mismatch')
                eval_curves.append(st.pop('_runner_eval_curve'))
                funnels.append(st.pop('_runner_funnel'))
                telemetries.append(st.pop('_runner_telemetry'))
                st.pop('_runner_cuda_rng', None)
                single_loaded.append(st)
            if len({s['j'] for s in single_loaded}) != 1:
                raise RuntimeError('Uneven block progress across batch')
            bst = r5.pack_single_states(single_loaded, device=device, dtype=torch.float32)
        except Exception:
            can_resume_all = False

    if not can_resume_all:
        fams = [j['family'] for j in pending_jobs]
        roots = [int(j['root']) for j in pending_jobs]
        cfgs = [OmegaConfig(**j['cfg_kwargs']) for j in pending_jobs]
        bst = r5.batched_state_init(fams, roots, cfgs=cfgs, device=device, dtype=torch.float32)
        eval_curves = [[] for _ in range(B)]
        funnels = [{
            'spawn_policy_attempts': 0, 'hold_spawns': 0, 'matured_cids': [],
            'promo_eval_cids': [], 'promo_elig_cids': [], 'actual_live_promotions': 0,
            'hold_retirements': 0, 'revise_events': 0,
        } for _ in range(B)]
        telemetries = [{
            'params_start': r5._count_params_single(bst, b),
            'grad_scales': [], 'raw_grads': [], 'eff_grads': [],
            'step_norms': [], 'meta_steps': [], 'alpha_ancs': [],
            'parity_max_A': 0.0, 'parity_max_B': 0.0, 'elapsed_seconds': 0.0,
        } for b in range(B)]

    if bst['j'][0] == 0:
        ev0_list = r5.evaluate_independent_batched(
            bst, stream=j0['eval_stream'], episodes=eval_episodes,
            eval_steps=eval_steps, compute_slot_knockouts=False,
        )
        for b in range(B):
            eval_curves[b].append({'block': 0, **ev0_list[b]})

    while bst['j'][0] < n_blocks:
        rows = r5.omega_block_batched(bst, diagnostics=False)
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

        if (cur_j % eval_every == 0) or (cur_j == n_blocks):
            ev_list = r5.evaluate_independent_batched(
                bst, stream=j0['eval_stream'], episodes=eval_episodes,
                eval_steps=eval_steps, compute_slot_knockouts=(cur_j == n_blocks),
            )
            for b in range(B):
                eval_curves[b].append({'block': cur_j, **ev_list[b]})

        if (cur_j % ckpt_every == 0) or (cur_j == n_blocks):
            batch_dt = time.perf_counter() - t0
            for b, job in enumerate(pending_jobs):
                jdir = out_dir / 'jobs' / job['job_id']
                jdir.mkdir(parents=True, exist_ok=True)
                ck_p = jdir / 'ckpt_latest.pt'
                st_single = r5.unpack_single_state(bst, b)
                tel_snap = dict(telemetries[b])
                tel_snap['elapsed_seconds'] = telemetries[b]['elapsed_seconds'] + batch_dt / B
                st_single['_runner_eval_curve'] = eval_curves[b]
                st_single['_runner_funnel'] = funnels[b]
                st_single['_runner_identity'] = {'job': job, 'runtime': rt_id}
                st_single['_runner_telemetry'] = tel_snap
                save_checkpoint(st_single, ck_p)

    # Finalize each lifetime immediately with P17 + atomic result.json!
    total_batch_sec = time.perf_counter() - t0
    th_hashes = r5.batched_param_hashes(bst['theta'], B, is_theta=True)
    et_hashes = r5.batched_param_hashes(bst['eta'], B, is_theta=False)

    for b, job in enumerate(pending_jobs):
        jid = job['job_id']
        jdir = out_dir / 'jobs' / jid
        ck_p = jdir / 'ckpt_latest.pt'
        res_p = jdir / 'result.json'
        st_single = r5.unpack_single_state(bst, b)
        p17_probe = run_p17_posthoc_single(
            st_single, n_probe_blocks=job['p17_probe_blocks'],
            stream=job['p17_probe_stream'], episodes=eval_episodes, eval_steps=eval_steps,
        )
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
            'batch_size_actual': B,
            'identity': {'job': job, 'runtime': rt_id},
            'completed_blocks': bst['j'][b],
            'checkpoint_sha256': sha256_file(ck_p),
            'telemetry_inner_steps': len(tel['grad_scales']),
            'arm': job['arm'],
            'family': job['family'],
            'root': int(job['root']),
            'device': device,
            'n_blocks': n_blocks,
            'total_env_steps': int(bst['worlds'][b].clock),
            'wall_seconds_amortized': round(tel['elapsed_seconds'] + total_batch_sec / B, 2),
            'wall_seconds_batch': round(total_batch_sec, 2),
            'wall_seconds': round(tel['elapsed_seconds'] + total_batch_sec / B, 2),
            'params_start': tel['params_start'],
            'params_end': r5._count_params_single(bst, b),
            'flops_end': r5._estimate_flops_single(bst, b),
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
            'p17_interventions': p17_probe,
            'final_theta_hash': th_hashes[b],
            'final_eta_hash': et_hashes[b],
        }
        atomic_json(res_p, result)
        completed_results[jid] = result

    return [completed_results[j['job_id']] for j in jobs]


def build_jobs_from_contract(contract: Dict[str, Any], smoke: bool = False,
                             filter_arms: Optional[List[str]] = None,
                             filter_families: Optional[List[str]] = None) -> List[Dict[str, Any]]:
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
                job['job_id'] = f"r5__{mode}__{arm_name}__{fam}__r{root}__{canonical_hash(job)[:12]}"
                jobs.append(job)
    return jobs


def export_results_zip(out_dir: Path, contract: Optional[Dict[str, Any]] = None,
                       partial: bool = False, include_checkpoints: bool = True,
                       zip_path: Optional[Path] = None) -> Dict[str, Any]:
    """Exports completed (or partial mid-run!) jobs into a verified SHA-256 ZIP archive.
    Safe to invoke at ANY moment — even while workers are running or after interruption!"""
    jobs_root = out_dir / 'jobs'
    results: List[Dict[str, Any]] = []
    if jobs_root.exists():
        for p in sorted(jobs_root.glob('*/result.json')):
            try:
                results.append(json.loads(p.read_text(encoding='utf-8')))
            except Exception:
                continue

    by_group: Dict[str, List[Dict[str, Any]]] = {}
    for r in results:
        by_group.setdefault(f"{r['family']}::{r['arm']}", []).append(r)

    summary_rows = {}
    for key, rows in sorted(by_group.items()):
        n = len(rows)
        summary_rows[key] = {
            'n_roots': n,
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
    n_planned = len(json.loads(plan_path.read_text(encoding='utf-8'))['jobs']) if plan_path.exists() else len(results)
    ts_utc = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    summary = {
        'engine_id': ENGINE_ID,
        'contract_id': (contract or {}).get('contract_id', 'PM-OMEGA-MC0-V22-GPU-DEV-001'),
        'exported_utc': ts_utc,
        'is_partial': bool(partial or len(results) < n_planned),
        'n_jobs_planned': n_planned,
        'n_jobs_completed': len(results),
        'torch_version': str(torch.__version__),
        'cuda_available': torch.cuda.is_available(),
        'cuda_device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'job_ids': sorted(r['job_id'] for r in results),
        'group_summary': summary_rows,
    }
    sum_name = f'summary_partial_{ts_utc}.json' if partial else 'summary_gpu_dev_r5.json'
    sum_path = out_dir / sum_name
    atomic_json(sum_path, summary)

    files_to_pack: List[Path] = [sum_path]
    if plan_path.exists():
        files_to_pack.append(plan_path)
    for r in sorted(results, key=lambda x: x['job_id']):
        jdir = out_dir / 'jobs' / r['job_id']
        files_to_pack.append(jdir / 'result.json')
        if include_checkpoints and (jdir / 'ckpt_latest.pt').exists():
            files_to_pack.append(jdir / 'ckpt_latest.pt')

    # Include any in-progress checkpoints even if result.json isn't finished yet when partial=True
    if partial and include_checkpoints and jobs_root.exists():
        seen = {p.resolve() for p in files_to_pack}
        for ck in sorted(jobs_root.glob('*/ckpt_latest.pt')):
            if ck.resolve() not in seen:
                files_to_pack.append(ck)

    manifest = {'engine_id': ENGINE_ID, 'exported_utc': ts_utc, 'is_partial': summary['is_partial'], 'files': {}}
    for p in files_to_pack:
        rel = str(p.relative_to(out_dir)).replace('\\', '/')
        manifest['files'][rel] = {'bytes': p.stat().st_size, 'sha256': sha256_file(p)}
    man_name = f'SHA256_MANIFEST_PARTIAL_{ts_utc}.json' if partial else 'SHA256_MANIFEST.json'
    man_path = out_dir / man_name
    atomic_json(man_path, manifest)

    if zip_path is None:
        zname = f'PM_OMEGA_MC0_V22_R5_PARTIAL_{ts_utc}.zip' if partial else 'PM_OMEGA_MC0_V22_R5_BATCHED_RESULTS.zip'
        zip_path = out_dir / zname
    tmp_zip = zip_path.with_suffix('.zip.tmp')
    with zipfile.ZipFile(tmp_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files_to_pack + [man_path]:
            zf.write(p, arcname=str(p.relative_to(out_dir)).replace('\\', '/'))
    os.replace(tmp_zip, zip_path)
    return {
        'zip_path': str(zip_path),
        'zip_sha256': sha256_file(zip_path),
        'manifest_path': str(man_path),
        'summary_path': str(sum_path),
        'n_jobs_completed': len(results),
        'n_jobs_planned': n_planned,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--contract', default=str(Path(__file__).parent / 'GPU_DEV_CONTRACT.json'))
    ap.add_argument('--out-dir', default=str(Path(__file__).parent / 'gpu_dev_r5_out'))
    ap.add_argument('--device', default='auto')
    ap.add_argument('--batch-size', default='auto', help='auto or positive integer (target: 16)')
    ap.add_argument('--arms', default='')
    ap.add_argument('--families', default='')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--resume', action='store_true', default=True)
    ap.add_argument('--no-resume', dest='resume', action='store_false')
    ap.add_argument('--worker-plan', default='')
    ap.add_argument('--export-partial', action='store_true', help='Export completed/partial results ZIP immediately and exit')
    ap.add_argument('--no-checkpoints-in-zip', action='store_true')
    args = ap.parse_args()

    # Partial export mode (works anytime, even mid-run!)
    if args.export_partial:
        out_root = Path(args.out_dir).resolve()
        # If out_root contains smoke/full subdirs with jobs/, export the most recent run dir
        target = out_root
        if not (target / 'jobs').exists():
            cands = sorted(out_root.rglob('run_plan.json'), key=lambda p: p.stat().st_mtime, reverse=True)
            if cands:
                target = cands[0].parent
        pkg = export_results_zip(target, partial=True, include_checkpoints=(not args.no_checkpoints_in_zip))
        print(json.dumps(pkg, indent=2), flush=True)
        return

    # Persistent single-GPU worker mode
    if args.worker_plan:
        plan = json.loads(Path(args.worker_plan).read_text(encoding='utf-8'))
        out_dir = Path(plan['out_dir'])
        b_cap = int(plan['batch_size_cap'])
        dev = args.device
        for b_idx, batch_jobs in enumerate(plan['batches'], 1):
            ts = time.perf_counter()
            res_list = run_batched_jobs(batch_jobs, out_dir, device=dev, batch_size_cap=b_cap, resume=args.resume)
            dt = time.perf_counter() - ts
            mean_nll = sum(r['eval_end']['eval_loss'] for r in res_list) / len(res_list)
            print(
                f"[R5 worker gpu={os.environ.get('CUDA_VISIBLE_DEVICES', dev)}] "
                f"batch {b_idx}/{len(plan['batches'])} (B={len(batch_jobs)}) done in {dt:.2f}s "
                f"({dt/len(batch_jobs):.2f}s/lifetime) | mean_NLL={mean_nll:.4f}",
                flush=True,
            )
            gc.collect()
            if dev.startswith('cuda'):
                torch.cuda.empty_cache()
        return

    contract = json.loads(Path(args.contract).read_text(encoding='utf-8'))
    f_arms = [x.strip() for x in args.arms.split(',') if x.strip()] or None
    f_fams = [x.strip() for x in args.families.split(',') if x.strip()] or None
    jobs = build_jobs_from_contract(contract, smoke=args.smoke, filter_arms=f_arms, filter_families=f_fams)

    use_cuda = (args.device.startswith('cuda')) or (args.device == 'auto' and torch.cuda.is_available())
    if use_cuda:
        tokens = [x.strip() for x in os.environ.get('CUDA_VISIBLE_DEVICES', ','.join(map(str, range(torch.cuda.device_count())))).split(',') if x.strip()]
        b_cap = select_batch_size('cuda:0', args.batch_size)
    else:
        tokens = [None]
        b_cap = select_batch_size('cpu', args.batch_size)

    batches = pack_jobs_into_batches(jobs, max_batch_size=b_cap)
    run_id = canonical_hash([j['job_id'] for j in jobs])[:12]
    out_dir = Path(args.out_dir).resolve() / ('smoke' if args.smoke else 'full') / f'r5_B{b_cap}_{run_id}'
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(out_dir / 'run_plan.json', {
        'engine_id': ENGINE_ID, 'batch_size_cap': b_cap, 'n_workers': len(tokens),
        'n_batches': len(batches), 'batch_sizes': [len(b) for b in batches], 'jobs': jobs,
    })

    print(
        f"[OMEGA-v2.2 R5 Batched Runner] jobs={len(jobs)} | batches={len(batches)} (B_cap={b_cap}, sizes={[len(b) for b in batches]}) "
        f"| workers={len(tokens)} ({'CUDA' if use_cuda else 'CPU'}) | smoke={args.smoke}",
        flush=True,
    )
    t_all = time.perf_counter()

    if len(tokens) == 1:
        dev = 'cuda:0' if use_cuda else 'cpu'
        for b_idx, batch_jobs in enumerate(batches, 1):
            ts = time.perf_counter()
            res_list = run_batched_jobs(batch_jobs, out_dir, device=dev, batch_size_cap=b_cap, resume=args.resume)
            dt = time.perf_counter() - ts
            print(f"  batch {b_idx}/{len(batches)} (B={len(batch_jobs)}) done in {dt:.2f}s ({dt/len(batch_jobs):.2f}s/lt)", flush=True)
    else:
        # Exactly 1 persistent Python worker per GPU (round-robin batch assignment)
        children = []
        try:
            for i, gpu_tok in enumerate(tokens):
                w_batches = batches[i::len(tokens)]
                if not w_batches:
                    continue
                pp = out_dir / f'r5_worker_{i}.json'
                atomic_json(pp, {'out_dir': str(out_dir), 'batch_size_cap': b_cap, 'batches': w_batches})
                env = os.environ.copy()
                env.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
                env['CUDA_VISIBLE_DEVICES'] = gpu_tok
                cmd = [
                    sys.executable, str(Path(__file__).resolve()),
                    '--worker-plan', str(pp), '--device', 'cuda:0',
                    '--resume' if args.resume else '--no-resume',
                ]
                children.append(subprocess.Popen(cmd, env=env))
            while any(p.poll() is None for p in children):
                if any(p.poll() not in (None, 0) for p in children):
                    # Export partial results automatically on failure!
                    pkg_p = export_results_zip(out_dir, contract=contract, partial=True)
                    raise RuntimeError(f"Worker failed; partial results exported to {pkg_p['zip_path']}")
                time.sleep(0.5)
            if any(p.returncode != 0 for p in children):
                pkg_p = export_results_zip(out_dir, contract=contract, partial=True)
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

    pkg = export_results_zip(out_dir, contract=contract, partial=False)
    print(f"[OMEGA-v2.2 R5] ALL {pkg['n_jobs_completed']}/{pkg['n_jobs_planned']} JOBS DONE in {time.perf_counter()-t_all:.1f}s -> {pkg['zip_path']}", flush=True)


if __name__ == '__main__':
    main()
