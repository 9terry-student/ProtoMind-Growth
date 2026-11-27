"""ProtoMind-OMEGA v2.3-RPC (RKG-002) — Production CPU & Dual-GPU Runner (Fixed Unequal Resume & Stage Persistence).

Fixes ALL Runner issues identified in Phase A4:
  1. Persists `stage_probes`, `stage3_entry_curve`, and `event_counts` inside EVERY checkpoint generation!
  2. Never discards or re-initializes unequal-progress batches on resume: completed jobs (`RESULT_COMMITTED`) are
     skipped immediately, and remaining jobs are grouped by exact `(arm, obs_dim, is_discrete, n_blocks, completed_blocks)`.
  3. Strict COMPLETE vs PARTIAL ZIP distinction (`_COMPLETE.zip` vs `_PARTIAL.zip`) + automatic fail-safe partial ZIP
     generation inside `try/except/finally` if execution is interrupted or fails!
  4. Guards strictly against Confirmation roots (`62001..62012`) and `novel_coupled_probe_B_confirm` in DEV modes!
"""
from __future__ import annotations
import argparse
import itertools
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

import infra_v23_next as infra
import omega_v23_rpc_core as core
import rkg_interventions_v23_next as rkg
from envs_v23_next import ScalarWorldV23Next

CONFIRM_ROOTS_LOCKED = set(range(62001, 62013))


def exact_paired_wilcoxon(diffs: Sequence[float]) -> Dict[str, Any]:
    nz = [float(x) for x in diffs if abs(float(x)) > 1e-12]
    n_total, n_nz = len(diffs), len(nz)
    if n_nz == 0:
        return {'n_total': n_total, 'n_nonzero': 0, 'n_wins': 0, 'W_plus': 0.0, 'p_one_sided': 1.0, 'p_two_sided': 1.0, 'hodges_lehmann_median': 0.0, 'mean_diff': 0.0}

    abs_sorted = sorted((abs(x), i) for i, x in enumerate(nz))
    ranks = [0.0] * n_nz
    i = 0
    while i < n_nz:
        j = i
        while j + 1 < n_nz and abs(abs_sorted[j + 1][0] - abs_sorted[i][0]) <= 1e-12:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[abs_sorted[k][1]] = avg_r
        i = j + 1

    w_plus = sum(r for x, r in zip(nz, ranks) if x > 0)
    w_tot = sum(ranks)
    w_minus = w_tot - w_plus
    n_wins = sum(1 for x in diffs if x > 1e-12)

    if n_nz <= 18:
        ge_cnt, two_cnt = 0, 0
        w_ext = min(w_plus, w_minus)
        for bits in itertools.product((0, 1), repeat=n_nz):
            wp = sum(r for b, r in zip(bits, ranks) if b == 1)
            if wp >= w_plus - 1e-12:
                ge_cnt += 1
            if min(wp, w_tot - wp) <= w_ext + 1e-12:
                two_cnt += 1
        denom = float(1 << n_nz)
        p_one, p_two = ge_cnt / denom, min(1.0, two_cnt / denom)
    else:
        z = (w_plus - 0.5 * w_tot) / max(1e-12, math.sqrt(sum(r * r for r in ranks) / 4.0))
        p_one = 0.5 * math.erfc(z / math.sqrt(2.0))
        p_two = min(1.0, 2.0 * min(p_one, 1.0 - p_one))

    walsh = sorted(0.5 * (diffs[a] + diffs[b]) for a in range(n_total) for b in range(a, n_total))
    m_idx = len(walsh) // 2
    hl = walsh[m_idx] if len(walsh) % 2 == 1 else 0.5 * (walsh[m_idx - 1] + walsh[m_idx])
    return {
        'n_total': n_total, 'n_nonzero': n_nz, 'n_wins': n_wins,
        'W_plus': round(w_plus, 3), 'W_minus': round(w_minus, 3),
        'p_one_sided': round(p_one, 6), 'p_two_sided': round(p_two, 6),
        'hodges_lehmann_median': round(hl, 6), 'mean_diff': round(sum(diffs) / len(diffs), 6),
    }


def holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running_max = {}, 0.0
    for idx, (k, p) in enumerate(items):
        running_max = max(running_max, min(1.0, (m - idx) * p))
        adj[k] = round(running_max, 6)
    return adj


def runtime_identity_v23_next(device: str, batch_size: int) -> Dict[str, Any]:
    return {
        'engine_id': core.ENGINE_ID_V23_RPC,
        'batch_size_cap': int(batch_size),
        'torch': str(torch.__version__),
        'device_type': torch.device(device).type,
        'cuda_version': torch.version.cuda if device.startswith('cuda') else None,
        'device_name': torch.cuda.get_device_name(device) if device.startswith('cuda') else 'cpu',
        'deterministic_fp32': True,
    }


def build_jobs_for_mode_next(mode: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Builds pre-registered RKG-002 job specs (strictly DEV roots 51001..51004; Confirmation 62001..62012 LOCKED!)."""
    jobs: List[Dict[str, Any]] = []

    def _add(arm: str, fam: str, r: int, nb: int, ev_ev: int, ck_ev: int, run_rkg: bool, run_sp: bool, pb_blks: int):
        assert int(r) not in CONFIRM_ROOTS_LOCKED, f"FORBIDDEN confirmation root {r}"
        spec = {
            'mode': mode, 'arm': arm, 'family': fam, 'root': int(r),
            'n_blocks': int(nb), 'eval_every': int(ev_ev), 'ckpt_every': int(ck_ev),
            'eval_stream': 501, 'eval_episodes': 2, 'eval_steps': 64,
            'run_rkg_probe': bool(run_rkg), 'run_stage_probes': bool(run_sp),
            'probe_family': 'novel_coupled_probe_A', 'probe_blocks': int(pb_blks),
            'probe_stream': 801, 'probe_eval_stream': 851,
        }
        spec['job_id'] = f"v23rpc__{mode}__{arm}__{fam}__r{r}__{infra.canonical_hash(spec)[:10]}"
        jobs.append(spec)

    if mode == 'canary':
        for arm in ('M_Unified_RPC', 'C2_Replay_Only'):
            for fam in ('rkg_3stage_curriculum', 'null'):
                _add(arm, fam, 51001, 8, 4, 4, fam == 'rkg_3stage_curriculum', False, 4)
    elif mode == 'smoke':
        for arm in ('C2_Replay_Only', 'M_Unified_RPC', 'M_Unified_NoKML'):
            for fam in ('rkg_3stage_curriculum', 'coupled_e3', 'null'):
                for r in (51001, 51002):
                    _add(arm, fam, r, 12, 6, 6, fam == 'rkg_3stage_curriculum', False, 4)
    elif mode in ('cpu_dev', 'gpu_dev'):
        dev_roots = (51001, 51002, 51003, 51004)
        ck_ev = 16
        # ExpA: Primary 3-stage curriculum across all 8 comparative arms (32 lifetimes)
        for arm in ('C2_Replay_Only', 'C0_Replay_Monolithic', 'L_Legacy_B3_RKOA', 'L_Legacy_C3_CKP_EBRD',
                    'A_Provisional_Only', 'B_CertDemote_Only', 'M_Unified_RPC', 'M_Unified_NoKML'):
            for r in dev_roots:
                _add(arm, 'rkg_3stage_curriculum', r, 64, 16, ck_ev, True, arm in ('M_Unified_RPC', 'M_Unified_NoKML', 'L_Legacy_B3_RKOA', 'C2_Replay_Only'), 8)
        # ExpB: Stage-3 Cold-Start control (12 lifetimes)
        for arm in ('C2_Replay_Only', 'M_Unified_RPC', 'M_Unified_NoKML'):
            for r in dev_roots:
                _add(arm, 'stage3_coldstart', r, 24, 8, 12, True, False, 8)
        # ExpC: coupled_e3 retention & root 51002 counterexample (20 lifetimes)
        for arm in ('C2_Replay_Only', 'C0_Replay_Monolithic', 'L_Legacy_B3_RKOA', 'M_Unified_RPC', 'M_Unified_NoKML'):
            for r in dev_roots:
                _add(arm, 'coupled_e3', r, 64, 16, ck_ev, False, False, 8)
        # ExpD: Negative & false-knowledge controls (36 lifetimes)
        for fam in ('null', 'nuisance_coupled', 'episode_random'):
            for arm in ('L_Legacy_B3_RKOA', 'A_Provisional_Only', 'M_Unified_RPC'):
                for r in dev_roots:
                    _add(arm, fam, r, 64, 32, 32, False, False, 8)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return f"PM_OMEGA_V23_RKG002_{mode.upper()}", jobs


def pack_resumable_batches_v23_next(
    jobs: List[Dict[str, Any]],
    run_dir: Path,
    rt_id: Dict[str, Any],
    max_batch_size: int,
    resume: bool = True,
) -> Tuple[List[Dict[str, Any]], int]:
    """Fixes unequal-checkpoint resume (Phase A4!): skips RESULT_COMMITTED and groups remaining jobs by completed_blocks!"""
    mgr = infra.CheckpointManagerV23Next(run_dir)
    buckets: Dict[Tuple, List[Dict[str, Any]]] = {}
    skipped_done = 0
    for j in jobs:
        st = mgr.inspect_job(j, {'job': j, 'runtime': rt_id}) if resume else {'status': 'INITIALIZED', 'completed_blocks': 0}
        if st['status'] == 'RESULT_COMMITTED':
            skipped_done += 1
            continue
        w = ScalarWorldV23Next(j['family'], j['root'])
        key = (
            j['arm'], w.obs_dim, w.is_discrete, j['n_blocks'],
            j['run_rkg_probe'], j['run_stage_probes'],
            int(st['completed_blocks']),
        )
        buckets.setdefault(key, []).append(j)

    specs = []
    idx = 0
    for key, jlist in sorted(buckets.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        for s in range(0, len(jlist), max_batch_size):
            chunk = jlist[s:s + max_batch_size]
            specs.append({
                'batch_idx': idx,
                'batch_id': f"batch_{idx:03d}_{chunk[0]['arm']}_blk{key[-1]}_B{len(chunk)}",
                'arm': chunk[0]['arm'],
                'batch_size': len(chunk),
                'resume_completed_blocks': int(key[-1]),
                'jobs': chunk,
            })
            idx += 1
    return specs, skipped_done


def execute_batch_v23_next(
    batch_spec: Dict[str, Any],
    run_dir: Path,
    device: str,
    rt_id: Dict[str, Any],
    tracker: infra.TelemetryTrackerV23,
    resume: bool = True,
) -> List[Dict[str, Any]]:
    if device == 'cpu':
        torch.set_num_threads(1)
    elif device.startswith('cuda'):
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    mgr = infra.CheckpointManagerV23Next(run_dir)
    jobs = batch_spec['jobs']
    B = len(jobs)
    j0 = jobs[0]
    n_blocks = int(j0['n_blocks'])
    eval_every = int(j0['eval_every'])
    ckpt_every = int(j0['ckpt_every'])

    statuses = [mgr.inspect_job(j, {'job': j, 'runtime': rt_id}) for j in jobs]
    if all(s['status'] == 'RESULT_COMMITTED' for s in statuses):
        return [s['result'] for s in statuses]

    t_start = time.perf_counter()
    eval_curves: List[List[Dict[str, Any]]] = [[] for _ in range(B)]
    stage_probes: List[Dict[str, Any]] = [{} for _ in range(B)]
    stage3_curves: List[List[Dict[str, Any]]] = [[] for _ in range(B)]
    event_counts: List[Dict[str, int]] = [{} for _ in range(B)]

    def _eval_fn(bst_cur, comp_ko: bool):
        if j0['family'] == 'rkg_3stage_curriculum':
            return core.evaluate_multistage_curriculum_rpc(bst_cur, stream=j0['eval_stream'], episodes=j0['eval_episodes'], eval_steps=j0['eval_steps'], compute_slot_knockouts=comp_ko)
        return core.evaluate_independent_batched_rpc(bst_cur, stream=j0['eval_stream'], episodes=j0['eval_episodes'], eval_steps=j0['eval_steps'], compute_slot_knockouts=comp_ko)

    if resume and all(s['status'] in ('TRAINING', 'TRAINING_COMPLETE') for s in statuses) and len({s['completed_blocks'] for s in statuses}) == 1:
        payloads = []
        for b, st_info in enumerate(statuses):
            bundle = mgr.load_verified(st_info['ckpt_path'], st_info['ckpt_sha256'])
            payloads.append(bundle['state_payload'])
            eval_curves[b] = bundle['eval_curve']
            ex = bundle.get('extra_state', {})
            stage_probes[b] = ex.get('stage_probes', {})
            stage3_curves[b] = ex.get('stage3_entry_curve', [])
            event_counts[b] = ex.get('event_counts', {})
        bst = core.pack_payloads_rpc(payloads, device=device, dtype=torch.float32)
    else:
        bst = core.batched_state_init_rpc(
            [j['family'] for j in jobs], [j['root'] for j in jobs],
            arm_names=[j['arm'] for j in jobs], device=device, dtype=torch.float32,
        )
        ev0 = _eval_fn(bst, comp_ko=False)
        for b in range(B):
            eval_curves[b].append({'block': 0, **ev0[b]})
            if j0['family'] == 'stage3_coldstart':
                stage3_curves[b].append({'block': 0, 'stage3_rel_block': 0, 'e3_eval_loss': ev0[b]['eval_loss'], 'e3_act_err': ev0[b]['normalized_action_err']})

    tracker.update('TRAIN', bst['j'][0], n_blocks, len(list((run_dir / 'jobs').glob('*/result.json'))), batch_spec['batch_id'])

    while bst['j'][0] < n_blocks:
        rows = core.omega_block_batched_rpc(bst)
        cur_j = int(bst['j'][0])
        for b in range(B):
            for ev in rows[b]['events']:
                act = ev.get('action', 'OTHER')
                event_counts[b][act] = event_counts[b].get(act, 0) + 1
        tracker.update('TRAIN', cur_j, n_blocks, len(list((run_dir / 'jobs').glob('*/result.json'))))

        if j0['family'] == 'rkg_3stage_curriculum' and cur_j in (40, 44, 48, 56, 64):
            ev_s3 = core.evaluate_independent_batched_rpc(bst, eval_family_override='rkg_stage3_eval', stream=j0['eval_stream'] + 20, episodes=j0['eval_episodes'], eval_steps=j0['eval_steps'], compute_slot_knockouts=False)
            for b in range(B):
                stage3_curves[b].append({'block': cur_j, 'stage3_rel_block': cur_j - 40, 'e3_eval_loss': ev_s3[b]['eval_loss'], 'e3_act_err': ev_s3[b]['normalized_action_err']})
        elif j0['family'] == 'stage3_coldstart' and cur_j in (4, 8, 16, 24):
            ev_s3 = core.evaluate_independent_batched_rpc(bst, eval_family_override='rkg_stage3_eval', stream=j0['eval_stream'] + 20, episodes=j0['eval_episodes'], eval_steps=j0['eval_steps'], compute_slot_knockouts=False)
            for b in range(B):
                stage3_curves[b].append({'block': cur_j, 'stage3_rel_block': cur_j, 'e3_eval_loss': ev_s3[b]['eval_loss'], 'e3_act_err': ev_s3[b]['normalized_action_err']})

        if j0['family'] == 'rkg_3stage_curriculum' and j0['run_stage_probes'] and cur_j in (20, 40):
            tracker.update(f'STAGE_PROBE_B{cur_j}', cur_j, n_blocks, len(list((run_dir / 'jobs').glob('*/result.json'))))
            sp_modes = ('Normal', 'Acq_Blocked', 'InfoDestroyed_Sham') if bst['cfgs'][0].enable_operators else ('Normal',)
            sp_res = rkg.run_rkg_interventions_rpc(
                bst, probe_family=j0['probe_family'], n_probe_blocks=j0['probe_blocks'],
                probe_stream=j0['probe_stream'], eval_stream=j0['probe_eval_stream'],
                modes=sp_modes,
            )
            for b in range(B):
                stage_probes[b][f'after_block_{cur_j}'] = sp_res[b]

        if (cur_j % eval_every == 0) or (cur_j == n_blocks):
            tracker.update('EVAL', cur_j, n_blocks, len(list((run_dir / 'jobs').glob('*/result.json'))))
            evs = _eval_fn(bst, comp_ko=(cur_j == n_blocks))
            for b in range(B):
                eval_curves[b].append({'block': cur_j, **evs[b]})

        if (cur_j % ckpt_every == 0) or (cur_j == n_blocks):
            tracker.update('CKPT', cur_j, n_blocks, len(list((run_dir / 'jobs').glob('*/result.json'))))
            for b, job in enumerate(jobs):
                mgr.commit_checkpoint(
                    job=job, identity={'job': job, 'runtime': rt_id},
                    state_payload=core.export_single_payload_rpc(bst, b),
                    eval_curve=eval_curves[b],
                    status='TRAINING_COMPLETE' if cur_j == n_blocks else 'TRAINING',
                    extra_state={
                        'stage_probes': stage_probes[b],
                        'stage3_entry_curve': stage3_curves[b],
                        'event_counts': event_counts[b],
                    },
                )

    rkg_results = [None] * B
    if j0['run_rkg_probe']:
        tracker.update('RKG_INTERVENTIONS', n_blocks, n_blocks, len(list((run_dir / 'jobs').glob('*/result.json'))))
        rkg_results = rkg.run_rkg_interventions_rpc(
            bst, probe_family=j0['probe_family'], n_probe_blocks=j0['probe_blocks'],
            probe_stream=j0['probe_stream'], eval_stream=j0['probe_eval_stream'],
        )

    wall_s = time.perf_counter() - t_start
    final_results = []
    for b, job in enumerate(jobs):
        ptr = mgr.read_pointer(job['job_id'])
        slots_summary = [
            {
                'slot_id': s.slot_id, 'status': s.status, 'creation_id': s.creation_id,
                'birth_rank': s.birth_rank, 'cert_birth_rank': s.cert_birth_rank,
                'birth_block': s.birth_block, 'prov_block': s.prov_block, 'cert_block': s.cert_block,
                'mature_blocks': s.mature_blocks, 'cert_mature_blocks': s.cert_mature_blocks,
                'promo_source': s.promo_source, 'epistemic_tag': s.epistemic_tag,
                'callable_parents': list(s.callable_parents), 'callable_parent_cids': list(s.callable_parent_cids),
                'causal_parents': list(s.causal_parents), 'causal_parent_cids': list(s.causal_parent_cids),
                'eproc_log_wealth': round(s.eproc_log_wealth, 4), 'cred_p': round(s.cred_p, 4),
                'cusum_neg': round(s.cusum_neg, 4),
            }
            for s in bst['slots'][b] if s.status != 'EMPTY'
        ]
        res_doc = {
            'job_id': job['job_id'], 'engine_id': core.ENGINE_ID_V23_RPC,
            'identity': {'job': job, 'runtime': rt_id},
            'arm': job['arm'], 'family': job['family'], 'root': job['root'],
            'completed_blocks': int(bst['j'][b]),
            'checkpoint_file': ptr['current_ckpt_file'], 'checkpoint_generation': ptr['generation'],
            'checkpoint_sha256': ptr['current_ckpt_sha256'],
            'wall_seconds_batch': round(wall_s, 3), 'wall_seconds_amortized': round(wall_s / B, 3),
            'params': core.count_parameters_rpc(bst, b), 'macs': core.estimate_step_macs_rpc(bst, b),
            'total_spawns': int(bst['total_spawns'][b]), 'total_cert_attempts': int(bst['total_cert_attempts'][b]),
            'event_counts': event_counts[b], 'active_slots': slots_summary,
            'meta_plast': vars(bst['meta_plast'][b]),
            'eval_curve': eval_curves[b], 'eval_end': eval_curves[b][-1],
            'stage3_entry_curve': stage3_curves[b], 'stage_probes': stage_probes[b],
            'rkg_interventions': rkg_results[b], 'mep_sha_verified': bool(bst['mep'][b].verify_all_sha()),
        }
        mgr.commit_result(job['job_id'], res_doc)
        final_results.append(res_doc)

    tracker.log_event('BATCH_DONE', {'batch_id': batch_spec['batch_id'], 'B': B, 'wall_s': round(wall_s, 2)})
    return final_results


def worker_loop(args):
    run_dir = Path(args.run_dir)
    run_plan = json.loads((run_dir / 'run_plan.json').read_text(encoding='utf-8'))
    q = infra.SharedWorkQueueV23(run_dir / 'queue')
    tracker = infra.TelemetryTrackerV23(
        run_dir / f"telemetry_worker_{args.worker_id}.jsonl",
        worker_label=f"worker_{args.worker_id}", device=args.device,
        total_jobs=len(run_plan['jobs']), heartbeat_sec=args.heartbeat_sec,
    )
    tracker.start()
    try:
        while True:
            claimed = q.claim_next(args.worker_id)
            if claimed is None:
                break
            cpath, spec = claimed
            try:
                execute_batch_v23_next(spec, run_dir, args.device, run_plan['runtime_identity'], tracker, resume=args.resume)
                q.mark_done(cpath, {'batch_id': spec['batch_id'], 'worker': args.worker_id})
            except Exception as exc:
                q.mark_failed(cpath, {'batch_id': spec['batch_id'], 'error': str(exc)})
                raise
    finally:
        tracker.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=('canary', 'smoke', 'cpu_dev', 'gpu_dev'), default='gpu_dev')
    ap.add_argument('--out-dir', type=str, required=True)
    ap.add_argument('--device', type=str, default='auto')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--heartbeat-sec', type=float, default=30.0)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--export-partial', action='store_true')
    ap.add_argument('--worker', action='store_true')
    ap.add_argument('--worker-id', type=str, default='0')
    ap.add_argument('--run-dir', type=str, default='')
    args = ap.parse_args()

    if args.worker:
        worker_loop(args)
        return

    out_root = Path(args.out_dir)
    if args.device == 'auto':
        dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    else:
        dev = args.device
        n_gpus = torch.cuda.device_count() if dev.startswith('cuda') else 0

    exp_id, jobs = build_jobs_for_mode_next(args.mode)
    run_id = infra.canonical_hash([j['job_id'] for j in jobs])[:10]
    run_dir = out_root / f"{args.mode}_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    rt_id = runtime_identity_v23_next(dev, args.batch_size)
    batches, skipped_done = pack_resumable_batches_v23_next(jobs, run_dir, rt_id, max_batch_size=args.batch_size, resume=args.resume)
    run_plan = {
        'experiment_id': exp_id, 'mode': args.mode, 'run_id': run_id,
        'runtime_identity': rt_id, 'n_jobs': len(jobs),
        'n_skipped_completed': skipped_done, 'n_batches_remaining': len(batches),
        'jobs': jobs, 'created_utc': infra.utc_now(),
    }
    infra.atomic_json(run_dir / 'run_plan.json', run_plan)

    if args.export_partial:
        zpath = out_root / f"{exp_id}_{run_id}_PARTIAL.zip"
        man = infra.export_verified_zip_v23(run_dir, zpath, exp_id, args.mode, run_id, is_partial=True)
        print(json.dumps({k: v for k, v in man.items() if k != 'files'}, indent=2))
        return

    run_error = None
    try:
        if batches:
            q = infra.SharedWorkQueueV23(run_dir / 'queue')
            q.populate(batches)
            if n_gpus >= 2 and dev.startswith('cuda'):
                procs = []
                for gi in range(n_gpus):
                    env = os.environ.copy()
                    env['CUDA_VISIBLE_DEVICES'] = str(gi)
                    procs.append(subprocess.Popen([
                        sys.executable, str(Path(__file__).resolve()),
                        '--worker', '--worker-id', str(gi), '--run-dir', str(run_dir),
                        '--device', 'cuda:0', '--heartbeat-sec', str(args.heartbeat_sec),
                        *(('--resume',) if args.resume else ()),
                    ], env=env))
                rcs = [p.wait() for p in procs]
                if not all(rc == 0 for rc in rcs):
                    raise RuntimeError(f"Dual-GPU worker failed with return codes: {rcs}")
            else:
                wargs = argparse.Namespace(run_dir=str(run_dir), worker_id='0', device=dev, heartbeat_sec=args.heartbeat_sec, resume=args.resume)
                worker_loop(wargs)
    except BaseException as exc:
        run_error = exc
        print(f"[RUNNER WARNING] Interrupted or failed ({type(exc).__name__}: {exc}); exporting fail-safe PARTIAL ZIP!", flush=True)
    finally:
        comp = infra.verify_run_plan_completion_v23(run_dir, run_plan)
        is_part = (not comp['is_complete']) or (run_error is not None)
        suffix = 'PARTIAL' if is_part else 'COMPLETE'
        zpath = out_root / f"{exp_id}_{run_id}_{suffix}.zip"
        man = infra.export_verified_zip_v23(run_dir, zpath, exp_id, args.mode, run_id, is_partial=is_part)
        print(json.dumps({'completion': comp, 'archive': {k: v for k, v in man.items() if k != 'files'}}, indent=2), flush=True)

    if run_error is not None:
        raise run_error
    if not comp['is_complete']:
        sys.exit(2)


if __name__ == '__main__':
    main()
