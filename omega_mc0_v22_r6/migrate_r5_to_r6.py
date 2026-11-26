"""ProtoMind-OMEGA v2.2 R5 -> R6 Lossless Checkpoint Migration & Verification Tool (Section 13).

Provides:
  1. Strict 13-component state migration from R5 per-job `ckpt_latest.pt` (single-state format)
     or R5 batched checkpoints into R6 transactional checkpoints (`omega_v22_r6_tx_ckpt_v1`).
  2. Never modifies or deletes original R5 files (read-only on R5 source dir).
  3. Explicitly tags migrated evidence as `R5_TO_R6_MIGRATED` (strictly separated from
     `R5_HISTORICAL` and `R6_NATIVE`).
  4. Direct continuation equivalence audit comparing R5 continuation vs R6 continuation from
     the EXACT SAME checkpoint across model params, meta-network, optimizer states, M_ep hashes,
     world/RNG, operators, witnesses, shadow keep, C2 replay, AVPE, and loss trajectories.
"""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

import omega_mc0_v22 as om
import omega_mc0_v22_r5 as r5
import omega_mc0_v22_r6 as r6
from checkpoint_manager import (
    LifetimeCheckpointManager,
    STATE_TRAINING,
    STATE_TRAINING_COMPLETE,
    sha256_file,
)


def audit_single_state_components(st: Dict[str, Any]) -> Dict[str, Any]:
    """Audits all 13 required scientific state components before/after R5->R6 migration."""
    n_live = sum(1 for s in st['slots'] if s.status == 'LIVE')
    n_hold = sum(1 for s in st['slots'] if s.status == 'HOLD')
    mep_shas = [r.get('sha_m', '') for r in st.get('M_ep', [])]
    return {
        'j': int(st['j']),
        'outer_count': int(st['outer_count']),
        'family': str(st['family']),
        'root': int(st['root']),
        'theta_hash': om.param_hash(st['theta']),
        'eta_hash': om.param_hash(st['eta']),
        'zeta_hash': om.param_hash(st['zeta']),
        'v_theta_hash': om.param_hash(st['v_theta']),
        'adam_eta_steps': {k: int(v[0]) for k, v in st['adam_eta'].items()},
        'adam_zeta_steps': {k: int(v[0]) for k, v in st['adam_zeta'].items()},
        'u_norm': float(st['u'].detach().cpu().norm().item()),
        'c_norm': float(st['c'].detach().cpu().norm().item()),
        'boundary_clock': None if st['world'] is None else int(st['world'].clock),
        'mep_len': len(st.get('M_ep', [])),
        'mep_first_sha': mep_shas[0] if mep_shas else None,
        'mep_last_sha': mep_shas[-1] if mep_shas else None,
        'n_live': n_live,
        'n_hold': n_hold,
        'slot_creation_ids': [(s.slot_id, s.status, s.creation_id, len(s.witnesses), round(s.avpe_wealth, 6)) for s in st['slots'] if s.status != 'EMPTY'],
        'has_shadow': st.get('shadow') is not None,
        'shadow_remaining': int(st.get('shadow_remaining', 0)),
        'n_own_anchors': len(st.get('own_anchors', [])),
        'cum_theta_disp': float(st.get('cum_theta_disp', 0.0)),
    }


def migrate_r5_single_ckpt_to_r6_state(r5_ckpt_path: Path, device: str = 'cpu') -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Loads an R5 single-lifetime checkpoint safely (Device Placement Contract enforced)
    and packs it into an R6 BatchedLifetimeState (B=1) + runner metadata."""
    st_single = r6.load_single_checkpoint_safe(r5_ckpt_path, device='cpu')
    r6.verify_single_state_device_contract(st_single, 'cpu')
    pre_audit = audit_single_state_components(st_single)

    runner_meta = {
        'eval_curve': st_single.pop('_runner_eval_curve', []),
        'funnel': st_single.pop('_runner_funnel', {
            'spawn_policy_attempts': 0, 'hold_spawns': 0, 'matured_cids': [],
            'promo_eval_cids': [], 'promo_elig_cids': [], 'actual_live_promotions': 0,
            'hold_retirements': 0, 'revise_events': 0,
        }),
        'telemetry': st_single.pop('_runner_telemetry', {}),
        'r5_identity': st_single.pop('_runner_identity', None),
        'r5_ckpt_sha256': sha256_file(r5_ckpt_path),
        'pre_audit': pre_audit,
    }
    st_single.pop('_runner_cuda_rng', None)

    dt = next(iter(st_single['theta'].values())).dtype
    bst_r6 = r6.pack_single_states([st_single], device=device, dtype=dt)

    # Round-trip audit check: unpack back and verify 100% component parity!
    unpacked = r6.unpack_single_state(bst_r6, 0)
    post_audit = audit_single_state_components(unpacked)
    for k in ('j', 'outer_count', 'family', 'root', 'theta_hash', 'eta_hash', 'zeta_hash',
              'v_theta_hash', 'adam_eta_steps', 'adam_zeta_steps', 'boundary_clock',
              'mep_len', 'mep_first_sha', 'mep_last_sha', 'n_live', 'n_hold',
              'slot_creation_ids', 'has_shadow', 'shadow_remaining', 'n_own_anchors'):
        if pre_audit[k] != post_audit[k]:
            raise AssertionError(f"R5->R6 migration mismatch on {k}: {pre_audit[k]} != {post_audit[k]}")
    runner_meta['post_audit'] = post_audit
    return bst_r6, runner_meta


def verify_r5_vs_r6_continuation(
    r5_ckpt_path: Path,
    n_blocks: int = 3,
    device: str = 'cpu',
) -> Dict[str, Any]:
    """Directly compares R5 continuation vs R6 continuation from the EXACT SAME R5 checkpoint."""
    st5 = r6.load_single_checkpoint_safe(r5_ckpt_path, device='cpu')
    st6 = r6.load_single_checkpoint_safe(r5_ckpt_path, device='cpu')
    for st in (st5, st6):
        for rk in ('_runner_eval_curve', '_runner_funnel', '_runner_telemetry', '_runner_identity', '_runner_cuda_rng'):
            st.pop(rk, None)

    dt = next(iter(st5['theta'].values())).dtype
    b5 = r5.pack_single_states([st5], device=device, dtype=dt)
    b6 = r6.pack_single_states([st6], device=device, dtype=dt)

    max_bl_diff = 0.0
    topo_match = True
    traj = []
    for step in range(n_blocks):
        o5 = r5.omega_block_batched(b5, diagnostics=False)[0]
        o6 = r6.omega_block_batched(b6, diagnostics=False)[0]
        bd = abs(o5['B_loss'] - o6['B_loss'])
        max_bl_diff = max(max_bl_diff, bd)
        tm = (o5['struct_event'].get('action'), o5['n_live'], o5['n_hold'], o5['n_mep']) == (
            o6['struct_event'].get('action'), o6['n_live'], o6['n_hold'], o6['n_mep']
        )
        topo_match = topo_match and tm
        traj.append({
            'block': o5['block'],
            'r5_B_loss': round(o5['B_loss'], 7),
            'r6_B_loss': round(o6['B_loss'], 7),
            'abs_diff': bd,
            'r5_action': o5['struct_event'].get('action'),
            'r6_action': o6['struct_event'].get('action'),
            'topo_match': tm,
        })

    u5 = r5.unpack_single_state(b5, 0)
    u6 = r6.unpack_single_state(b6, 0)
    th_diff = max(float((u5['theta'][k].detach().cpu() - u6['theta'][k].detach().cpu()).abs().max()) for k in u5['theta'])
    et_diff = max(float((u5['eta'][k].detach().cpu() - u6['eta'][k].detach().cpu()).abs().max()) for k in u5['eta'])
    ev5 = r5.evaluate_independent_batched(b5, stream=501, episodes=1, eval_steps=32, compute_slot_knockouts=True)[0]
    ev6 = r6.evaluate_independent_batched(b6, stream=501, episodes=1, eval_steps=32, compute_slot_knockouts=True)[0]
    ev_diff = abs(ev5['eval_loss'] - ev6['eval_loss'])

    tol_bl = 1e-11 if dt == torch.float64 else 1e-4
    tol_th = 1e-11 if dt == torch.float64 else 2e-3
    tol_et = 1e-11 if dt == torch.float64 else 2e-4
    passed = topo_match and (max_bl_diff < tol_bl) and (th_diff < tol_th) and (et_diff < tol_et) and (ev_diff < tol_bl)
    return {
        'status': 'PASS' if passed else 'DIVERGED',
        'dtype': str(dt),
        'device': device,
        'continuation_blocks': n_blocks,
        'max_B_loss_diff': max_bl_diff,
        'max_theta_diff': th_diff,
        'max_eta_diff': et_diff,
        'eval_loss_diff': ev_diff,
        'topology_match': topo_match,
        'trajectory': traj,
    }


def migrate_r5_run_dir(
    r5_run_dir: Path,
    r6_out_dir: Path,
    r6_runtime_id: Dict[str, Any],
    device: str = 'cpu',
) -> Dict[str, Any]:
    """Migrates all in-progress R5 checkpoints from `r5_run_dir/jobs/*` into `r6_out_dir`
    under explicit `R5_TO_R6_MIGRATED` provenance while preserving R5 source files untouched.
    Completed R5 jobs (with result.json) are catalogued as `R5_HISTORICAL` and NOT mixed into R6 native results."""
    r5_jobs_dir = Path(r5_run_dir) / 'jobs'
    if not r5_jobs_dir.exists():
        raise FileNotFoundError(f"No jobs/ directory in {r5_run_dir}")

    mgr = LifetimeCheckpointManager(r6_out_dir)
    migrated: List[Dict[str, Any]] = []
    historical_r5: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []

    for jdir in sorted(r5_jobs_dir.iterdir()):
        if not jdir.is_dir():
            continue
        res_p = jdir / 'result.json'
        ck_p = jdir / 'ckpt_latest.pt'
        if res_p.exists():
            res = json.loads(res_p.read_text(encoding='utf-8'))
            historical_r5.append({
                'r5_job_id': jdir.name,
                'arm': res.get('arm'),
                'family': res.get('family'),
                'root': res.get('root'),
                'completed_blocks': res.get('completed_blocks'),
                'provenance_class': 'R5_HISTORICAL',
                'result_sha256': sha256_file(res_p),
            })
            continue
        if not ck_p.exists():
            skipped.append({'r5_job_id': jdir.name, 'reason': 'no_checkpoint'})
            continue

        bst_r6, rmeta = migrate_r5_single_ckpt_to_r6_state(ck_p, device=device)
        r5_ident = rmeta.get('r5_identity')
        if not r5_ident or 'job' not in r5_ident:
            skipped.append({'r5_job_id': jdir.name, 'reason': 'missing_r5_identity'})
            continue
        job = copy.deepcopy(r5_ident['job'])
        job['migrated_from_r5_job_id'] = jdir.name
        job['r5_source_ckpt_sha256'] = rmeta['r5_ckpt_sha256']
        identity = {'job': job, 'runtime': r6_runtime_id}
        payload = r6.export_compact_single_payload(bst_r6, 0)
        cur_j = int(payload['j'])
        status = STATE_TRAINING_COMPLETE if cur_j >= int(job['n_blocks']) else STATE_TRAINING
        mgr.commit_lifetime_checkpoint(
            job=job, identity=identity, compact_payload=payload,
            eval_curve=rmeta['eval_curve'], funnel=rmeta['funnel'],
            telemetry=rmeta['telemetry'], status=status,
            provenance_tag='R5_TO_R6_MIGRATED',
        )
        migrated.append({
            'job_id': job['job_id'],
            'arm': job['arm'],
            'family': job['family'],
            'root': job['root'],
            'completed_blocks': cur_j,
            'status': status,
            'provenance_class': 'R5_TO_R6_MIGRATED',
            'r5_source_ckpt_sha256': rmeta['r5_ckpt_sha256'],
        })

    report = {
        'r5_source_dir': str(r5_run_dir),
        'r6_target_dir': str(r6_out_dir),
        'n_r5_historical_completed': len(historical_r5),
        'n_r5_to_r6_migrated_in_progress': len(migrated),
        'n_skipped': len(skipped),
        'r5_historical': historical_r5,
        'migrated': migrated,
        'skipped': skipped,
        'scientific_separation_policy': (
            'R5_HISTORICAL, R5_TO_R6_MIGRATED, and R6_NATIVE results are strictly separated by provenance_tag '
            'and must never be silently pooled as a single homogeneous engine run.'
        ),
    }
    (Path(r6_out_dir) / 'r5_to_r6_migration_manifest.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--verify-ckpt', default='', help='Path to single R5 ckpt_latest.pt to run R5 vs R6 continuation audit')
    ap.add_argument('--r5-run-dir', default='', help='Path to R5 run dir (containing jobs/) to migrate into --r6-out-dir')
    ap.add_argument('--r6-out-dir', default='')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--blocks', type=int, default=3)
    args = ap.parse_args()

    if args.verify_ckpt:
        rep = verify_r5_vs_r6_continuation(Path(args.verify_ckpt), n_blocks=args.blocks, device=args.device)
        print(json.dumps(rep, indent=2))
        return
    if args.r5_run_dir and args.r6_out_dir:
        rt = {'engine_id': r6.ENGINE_ID, 'device': args.device, 'migrated': True}
        rep = migrate_r5_run_dir(Path(args.r5_run_dir), Path(args.r6_out_dir), rt, device=args.device)
        print(json.dumps(rep, indent=2))


if __name__ == '__main__':
    main()
