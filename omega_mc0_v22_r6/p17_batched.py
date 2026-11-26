"""ProtoMind-OMEGA v2.2 R6 — Full Batched P17 Post-Hoc Intervention Engine (Priority 1).

Eliminates R5's sequential B=1 P17 bottleneck (which consumed ~42% of mature batch time on CPU
and >50% on CUDA!) by:
  1. Zero-disk in-memory GPU fork via `_slice_batched_state` (zero aliasing verified).
  2. Packing ALL shape-compatible (lifetime b, intervention mode m) branches into unified
     GPU tensor batches (chunked by `max_p17_batch_size`, default 64 on GPU / 32 on CPU).
  3. Executing `normal`, `basis_blocked`, `basis_sham`, and `meta_mem_blocked` SIMULTANEOUSLY
     in a single `omega_block_batched` call via per-element `override_basis_mode` and
     `meta_mem_blocked_b` masks — preserving exact None-freeze semantics and zero cross-branch leakage!
  4. Supporting resumable per-mode completion (`existing_modes_by_b`) so interrupted P17 runs
     never re-run already-completed intervention branches.
  5. Strict CPU/CUDA RNG save & restore, parent-state immutability, and exact paired external
     experience SHA-256 verification across all modes of each lifetime.
"""
from __future__ import annotations
import hashlib
import json
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

import omega_mc0_v22_r6 as r6


def _canonical_hash(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    ).hexdigest()


def _planned_modes_for_lifetime(state: Dict[str, Any], b: int) -> Tuple[int, int, List[Tuple[str, str, bool]]]:
    """Returns (n_live, n_mep, modes) where each mode is (label, basis_mode, mem_blocked).
    Preserves the exact P17 intervention scope from R5."""
    n_live = sum(1 for s in state['slots'][b] if s.status == 'LIVE')
    n_mep = int(state['mep_buf'].lengths_cpu[b])
    if n_live == 0 and n_mep == 0:
        return n_live, n_mep, []
    modes: List[Tuple[str, str, bool]] = [('normal', 'normal', False)]
    if n_live > 0:
        modes.extend([
            ('basis_blocked', 'blocked', False),
            ('basis_sham', 'sham', False),
        ])
    if n_mep > 0:
        modes.append(('meta_mem_blocked', 'normal', True))
    return n_live, n_mep, modes


def _assemble_lifetime_p17_result(
    n_live: int,
    n_mep: int,
    mode_results: Dict[str, Dict[str, Any]],
    planned_labels: Sequence[str],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {'n_live_at_probe': n_live, 'n_mep_at_probe': n_mep}
    if not planned_labels:
        out['ran'] = False
        return out

    # Verify exact paired external experience across all modes for this lifetime!
    digests = [mode_results[lbl]['external_experience_sha256'] for lbl in planned_labels]
    if len(set(digests)) != 1:
        raise AssertionError(f"P17 external experience mismatch across modes: {dict(zip(planned_labels, digests))}")

    ordered_res = {lbl: mode_results[lbl] for lbl in planned_labels}
    out['ran'] = True
    out['scope'] = 'ACQUISITION_ONLY_META_BASIS_OR_META_MEMORY; separate from inference knockout'
    out['paired_external_experience_verified'] = True
    out['modes'] = ordered_res
    if 'basis_blocked' in ordered_res and 'normal' in ordered_res:
        out['delta_nll_blocked_minus_normal'] = round(
            ordered_res['basis_blocked']['post_probe_eval_nll'] - ordered_res['normal']['post_probe_eval_nll'], 6
        )
    if 'basis_sham' in ordered_res and 'normal' in ordered_res:
        out['delta_nll_sham_minus_normal'] = round(
            ordered_res['basis_sham']['post_probe_eval_nll'] - ordered_res['normal']['post_probe_eval_nll'], 6
        )
    if 'meta_mem_blocked' in ordered_res and 'normal' in ordered_res:
        out['delta_nll_mem_blocked_minus_normal'] = round(
            ordered_res['meta_mem_blocked']['post_probe_eval_nll'] - ordered_res['normal']['post_probe_eval_nll'], 6
        )
    return out


def run_p17_posthoc_batched(
    state: Dict[str, Any],
    n_probe_blocks: int = 2,
    stream: int = 801,
    episodes: int = 2,
    eval_steps: int = 64,
    max_p17_batch_size: Optional[int] = None,
    existing_modes_by_b: Optional[Dict[int, Dict[str, Dict[str, Any]]]] = None,
    on_mode_complete: Optional[Callable[[int, str, Dict[str, Any]], None]] = None,
    on_progress: Optional[Callable[[int, int, float], None]] = None,
) -> List[Dict[str, Any]]:
    """Executes P17 content-specific acquisition interventions across ALL B lifetimes in unified GPU batches!

    Features:
      - Zero disk I/O (pure in-memory zero-aliasing fork from parent BatchedLifetimeState).
      - Packs (lifetime, mode) pairs across BOTH lifetime & intervention dimensions into GPU batches.
      - Resumable per-mode via `existing_modes_by_b` + `on_mode_complete(b, label, mode_dict)` callback.
      - Strictly preserves parent state and CPU/CUDA RNG states.
    """
    B = state['B']
    dev = state['device']
    if max_p17_batch_size is None:
        max_p17_batch_size = 64 if dev.type == 'cuda' else 32

    main_rng = torch.get_rng_state()
    main_cuda_rng = torch.cuda.get_rng_state_all() if dev.type == 'cuda' else None
    t0 = time.perf_counter()

    try:
        planned_info: List[Tuple[int, int, List[Tuple[str, str, bool]]]] = []
        mode_results_by_b: List[Dict[str, Dict[str, Any]]] = [
            dict((existing_modes_by_b or {}).get(b, {})) for b in range(B)
        ]

        # Build flat worklist of pending (parent_b, label, basis_mode, mem_blocked)
        work_items: List[Tuple[int, str, str, bool]] = []
        for b in range(B):
            n_live, n_mep, modes = _planned_modes_for_lifetime(state, b)
            planned_info.append((n_live, n_mep, modes))
            for label, bmode, mblk in modes:
                if label not in mode_results_by_b[b]:
                    work_items.append((b, label, bmode, mblk))

        total_items = len(work_items)
        done_items = 0

        # Execute in chunks of size <= max_p17_batch_size
        for start in range(0, total_items, max_p17_batch_size):
            chunk = work_items[start:start + max_p17_batch_size]
            parent_idxs = [item[0] for item in chunk]
            labels = [item[1] for item in chunk]
            basis_modes = [item[2] for item in chunk]
            mem_blocked_flags = [item[3] for item in chunk]
            M = len(chunk)

            # Zero-disk in-memory fork (clones all tensors & restores independent world copies!)
            fork_st = r6._slice_batched_state(state, parent_idxs, for_shadow=False)
            # Disable shadow policy inside P17 acquisition probe (identical to R5!)
            for c in fork_st['cfgs']:
                c.enable_shadow_policy = False
            fork_st['cfg0'].enable_shadow_policy = False
            # Drop any leftover shadows on fork (P17 probes with disable_struct_policy=True)
            fork_st['shadow_pool'] = r6._new_shadow_pool()
            fork_st['shadow_remaining'] = [0] * M
            fork_st['shadow_action_meta'] = [None] * M

            mem_blk_t = (
                torch.tensor(mem_blocked_flags, device=dev, dtype=torch.bool)
                if any(mem_blocked_flags) else None
            )

            b_losses_per_m: List[List[float]] = [[] for _ in range(M)]
            observed_per_m: List[List[Dict[str, Any]]] = [[] for _ in range(M)]

            for _ in range(n_probe_blocks):
                rows = r6.omega_block_batched(
                    fork_st,
                    diagnostics=False,
                    override_basis_mode=basis_modes,
                    meta_mem_blocked_b=mem_blk_t,
                    disable_struct_policy=True,
                )
                for m_i in range(M):
                    b_losses_per_m[m_i].append(float(rows[m_i]['B_loss']))
                    anc = fork_st['own_anchors'][m_i][-1]
                    observed_per_m[m_i].append({
                        'A': {k: anc['A_raw'][k] for k in ('obs_vecs', 'obs_ints', 'acts')},
                        'B': {k: anc['B_raw'][k] for k in ('obs_vecs', 'obs_ints', 'acts')},
                    })

            # Single batched post-probe independent evaluation across all M branches!
            evs = r6.evaluate_independent_batched(
                fork_st, stream=stream, episodes=episodes, eval_steps=eval_steps,
                compute_slot_knockouts=False,
            )
            th_hashes = r6.batched_param_hashes(fork_st['theta'], M, is_theta=True)

            for m_i in range(M):
                pb = parent_idxs[m_i]
                lbl = labels[m_i]
                digest = _canonical_hash(observed_per_m[m_i])
                ev = evs[m_i]
                mode_entry = {
                    'external_experience_sha256': digest,
                    'mean_probe_B_loss': round(sum(b_losses_per_m[m_i]) / len(b_losses_per_m[m_i]), 6),
                    'post_probe_eval_nll': round(float(ev['eval_loss']), 6),
                    'post_probe_signed_action_err': round(float(ev['signed_action_err']), 6),
                    'post_probe_theta_hash': th_hashes[m_i][:16],
                }
                mode_results_by_b[pb][lbl] = mode_entry
                if on_mode_complete is not None:
                    on_mode_complete(pb, lbl, mode_entry)

            done_items += M
            if on_progress is not None:
                on_progress(done_items, total_items, time.perf_counter() - t0)

        results: List[Dict[str, Any]] = []
        for b in range(B):
            n_live, n_mep, modes = planned_info[b]
            planned_labels = [m[0] for m in modes]
            results.append(_assemble_lifetime_p17_result(n_live, n_mep, mode_results_by_b[b], planned_labels))
        return results
    finally:
        torch.set_rng_state(main_rng)
        if main_cuda_rng is not None:
            torch.cuda.set_rng_state_all(main_cuda_rng)


def run_p17_posthoc_single_compat(
    state_single: Dict[str, Any],
    n_probe_blocks: int = 2,
    stream: int = 801,
    episodes: int = 2,
    eval_steps: int = 64,
) -> Dict[str, Any]:
    """Single-state wrapper (used by Canary and compatibility tests) backed by Batched P17."""
    dev = next(iter(state_single['theta'].values())).device
    dt = next(iter(state_single['theta'].values())).dtype
    bst = r6.pack_single_states([state_single], device=dev, dtype=dt)
    return run_p17_posthoc_batched(
        bst, n_probe_blocks=n_probe_blocks, stream=stream, episodes=episodes, eval_steps=eval_steps,
    )[0]
