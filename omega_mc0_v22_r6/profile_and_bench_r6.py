"""ProtoMind-OMEGA v2.2 R6 — Comprehensive End-to-End Profiler & R5 vs R6 Benchmark Suite (Section 4 & 16).

Measures profiler-disabled wall time FIRST, and hotloop op/sync/clone/CUDA-kernel telemetry SEPARATELY!
Covers:
  1. Early-state workloads: A0_NLL_Only, M3_JARIC_Multistep, M6_ExplicitGCMP
  2. Mature-state workloads (M_ep=256, 2 LIVE + Witnesses + 2-gen DAG + 1 HOLD + Active Shadow Keep):
     - MATURE_2L1H_SHADOW (hard_sg)
     - MATURE_M6_GCMP_SHADOW (learned_gcmp)
  3. Non-training end-to-end phases:
     - Independent Evaluation (2 ep x 64 steps + slot knockouts)
     - Batched P17 (R6) vs Sequential P17 (R5) on Mature B=16/32
     - Transactional Compact Checkpoint (R6) vs Single Unpack Checkpoint (R5)
     - Simultaneous SPAWN (JARIC filter + perm null + SVD)
  4. Full 64-block End-to-End lifetime batch throughput & estimated 120-job dual-GPU makespan comparison!
"""
from __future__ import annotations
import argparse
import ctypes
import gc
import json
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch.utils._python_dispatch import TorchDispatchMode

import omega_mc0_v22 as r4
import omega_mc0_v22_r5 as r5
import omega_mc0_v22_r6 as r6
import p17_batched
import runner_r5
import runner_r6
import scheduler_r6
from omega_mc0_v22 import OmegaConfig


def _get_rss_mb() -> float:
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except ImportError:
        pass
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong),
                ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t),
            ]
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        h = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.kernel32.K32GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return pmc.PeakWorkingSetSize / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


class _GpuUtilSampler:
    def __init__(self, device: str, interval: float = 0.2):
        self.enabled = device.startswith('cuda')
        self.gpu_idx = int(device.split(':')[1]) if (':' in device) else 0
        self.interval = interval
        self.samples: List[float] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self):
        if not self.enabled:
            return
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ['nvidia-smi', f'--id={self.gpu_idx}', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'],
                    text=True, timeout=1.0,
                ).strip()
                self.samples.append(float(out.splitlines()[0]))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def stop(self) -> Optional[float]:
        if not self.enabled:
            return None
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return (sum(self.samples) / len(self.samples)) if self.samples else None


class HotloopInstrumenter(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.counts = {
            'aten_ops': 0, 'h2d_transfers': 0, 'h2d_bytes': 0,
            'd2h_transfers': 0, 'd2h_bytes': 0, 'sync_events': 0,
            'nonzero_calls': 0, 'index_2d_calls': 0,
            'tensor_cpu_calls': 0, 'tensor_item_calls': 0, 'tensor_clone_calls': 0,
        }

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        self.counts['aten_ops'] += 1
        fname = str(func)
        if 'aten._local_scalar_dense' in fname:
            self.counts['sync_events'] += 1
        elif 'aten.nonzero' in fname:
            self.counts['nonzero_calls'] += 1
            self.counts['sync_events'] += 1
        elif 'aten.index.Tensor' in fname:
            self.counts['index_2d_calls'] += 1
        elif 'aten._to_copy' in fname or 'aten.copy_' in fname:
            src = args[0] if args and torch.is_tensor(args[0]) else None
            dst_dev = kwargs.get('device', None)
            if 'copy_' in fname and len(args) >= 2 and torch.is_tensor(args[0]) and torch.is_tensor(args[1]):
                s_dev, d_dev = args[1].device.type, args[0].device.type
                nbytes = args[1].numel() * args[1].element_size()
                if s_dev == 'cpu' and d_dev == 'cuda':
                    self.counts['h2d_transfers'] += 1; self.counts['h2d_bytes'] += nbytes
                elif s_dev == 'cuda' and d_dev == 'cpu':
                    self.counts['d2h_transfers'] += 1; self.counts['d2h_bytes'] += nbytes; self.counts['sync_events'] += 1
            elif src is not None and dst_dev is not None:
                dst_type = torch.device(dst_dev).type
                nbytes = src.numel() * src.element_size()
                if src.device.type == 'cpu' and dst_type == 'cuda':
                    self.counts['h2d_transfers'] += 1; self.counts['h2d_bytes'] += nbytes
                elif src.device.type == 'cuda' and dst_type == 'cpu':
                    self.counts['d2h_transfers'] += 1; self.counts['d2h_bytes'] += nbytes; self.counts['sync_events'] += 1
        return func(*args, **kwargs)


@contextmanager
def instrument_hotloop():
    inst = HotloopInstrumenter()
    orig_cpu, orig_item, orig_clone = torch.Tensor.cpu, torch.Tensor.item, torch.Tensor.clone

    def _wrap(orig, key):
        def fn(self, *a, **kw):
            inst.counts[key] += 1
            return orig(self, *a, **kw)
        return fn

    torch.Tensor.cpu = _wrap(orig_cpu, 'tensor_cpu_calls')
    torch.Tensor.item = _wrap(orig_item, 'tensor_item_calls')
    torch.Tensor.clone = _wrap(orig_clone, 'tensor_clone_calls')
    try:
        with inst:
            yield inst
    finally:
        torch.Tensor.cpu, torch.Tensor.item, torch.Tensor.clone = orig_cpu, orig_item, orig_clone


def _make_mature_state(mod, B: int, device: str, gcmp_mode: str = 'hard_sg'):
    cfg = OmegaConfig(
        lam_lat=1.0, fixed_target_only=False, enable_memory=True,
        enable_shadow_policy=True, update_eta=True, use_C2_replay=True,
        meta_profile='full_42k', spawn_filter_mode='jaric_multistep',
        init_basis_mode='hybrid_grad_res_basis', promo_rule='bounded_avpe',
        gcmp_mode=gcmp_mode, warmup_blocks=100, N_mature=3, H_struct=8, K_seed=8,
    )
    bst = mod.batched_state_init(['coupled_e1'] * B, [51001 + i for i in range(B)], cfgs=[cfg] * B, device=device, dtype=torch.float32)
    for _ in range(2):
        mod.omega_block_batched(bst, diagnostics=False)

    # Fill M_ep to M_cap=256 (mature saturation!)
    buf = bst['mep_buf']
    cur_L = buf.lengths_cpu[0]
    if 0 < cur_L < buf.M_cap:
        reps = (buf.M_cap + cur_L - 1) // cur_L
        for f in buf._tensor_fields():
            t = getattr(buf, f)
            t.copy_(t[:, :cur_L].repeat((1, reps) + (1,) * (t.ndim - 2))[:, :buf.M_cap])
        buf.commit.fill_(max(0, bst['j'][0] - 1))
        buf.available.fill_(bst['j'][0])
        buf.lengths.fill_(buf.M_cap)
        buf.lengths_cpu = [buf.M_cap] * B
        if hasattr(buf, 'head_cpu'):
            buf.head_cpu = [0] * B
        for b in range(B):
            buf.phases[b] = (buf.phases[b] * reps)[:buf.M_cap]
            buf.vers[b] = (buf.vers[b] * reps)[:buf.M_cap]
            buf.view_ids[b] = (buf.view_ids[b] * reps)[:buf.M_cap]

    sl0s = [mod.spawn_hold_from_mep_batched_one(bst, b, force_spawn=True)[0] for b in range(B)]
    mod.omega_block_batched(bst, diagnostics=False)
    for b in range(B):
        mod.promote_hold_to_live_batched_one(bst, b, sl0s[b], g_final=0.35, promo_source='FORCED_MECHANICAL')
    sl1s = [mod.spawn_hold_from_mep_batched_one(bst, b, force_spawn=True)[0] for b in range(B)]
    mod.omega_block_batched(bst, diagnostics=False)
    for b in range(B):
        mod.promote_hold_to_live_batched_one(bst, b, sl1s[b], g_final=0.25, promo_source='FORCED_MECHANICAL')
        pre = mod._slice_batched_state(bst, [b], for_shadow=True)
        mod.spawn_hold_from_mep_batched_one(bst, b, force_spawn=True)
        mask, _, _ = mod._valid_struct_mask_batched_one(bst, b)
        if mod is r5:
            bst['shadow_states'][b] = pre
        else:
            mod.attach_shadow_single(bst, b, pre)
        bst['shadow_remaining'][b] = 8
        bst['shadow_live_losses'][b] = []
        bst['shadow_keep_losses'][b] = []
        bst['shadow_action_meta'][b] = {
            'summary': mod._epistemic_summary_vec_batched_one(bst, b, bst['logs'][b][-1]['B_loss']).cpu(),
            'action_idx': 1, 'action_name': 'SPAWN', 'mask': mask.cpu(),
        }
    return bst


def _bench_one(engine_tag: str, mod, B: int, workload: str, contract: Dict[str, Any],
               device: str, n_blocks: int, eval_steps: int, run_p17: bool, do_profile: bool) -> Dict[str, Any]:
    sync = (lambda: torch.cuda.synchronize(device)) if device.startswith('cuda') else (lambda: None)
    if device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats(device)
    gc.collect()

    if workload == 'MATURE_2L1H_SHADOW':
        bst = _make_mature_state(mod, B, device, gcmp_mode='hard_sg')
    elif workload == 'MATURE_M6_GCMP_SHADOW':
        bst = _make_mature_state(mod, B, device, gcmp_mode='learned_gcmp')
    else:
        arm, fam = workload.split('::')
        cfg = OmegaConfig(**contract['arms'][arm])
        bst = mod.batched_state_init([fam] * B, [51001 + i for i in range(B)], cfgs=[cfg] * B, device=device, dtype=torch.float32)
        mod.omega_block_batched(bst, diagnostics=False)

    sampler = _GpuUtilSampler(device)
    sampler.start()
    sync()
    t0 = time.perf_counter()
    for _ in range(n_blocks):
        mod.omega_block_batched(bst, diagnostics=False)
    sync()
    train_sec = time.perf_counter() - t0

    te0 = time.perf_counter()
    mod.evaluate_independent_batched(bst, stream=501, episodes=2, eval_steps=eval_steps, compute_slot_knockouts=True)
    sync()
    eval_sec = time.perf_counter() - te0

    with tempfile.TemporaryDirectory() as td:
        tc0 = time.perf_counter()
        if mod is r5:
            for b in range(B):
                st_s = mod.unpack_single_state(bst, b)
                r4.save_checkpoint(st_s, Path(td) / f'ck_{b}.pt')
        else:
            for b in range(B):
                p_b = mod.export_compact_single_payload(bst, b)
                torch.save(p_b, Path(td) / f'ck_{b}.pt')
        sync()
        ckpt_sec = time.perf_counter() - tc0

    p17_sec = 0.0
    p17_note = 'skipped'
    if run_p17:
        tp0 = time.perf_counter()
        if mod is r5:
            # For large B on CPU, measure sample of min(B, 4) and scale cleanly; on CUDA measure all or sample
            n_sample = min(B, 4) if device == 'cpu' else min(B, 8)
            for b in range(n_sample):
                st_s = mod.unpack_single_state(bst, b)
                runner_r5.run_p17_posthoc_single(st_s, n_probe_blocks=2, stream=801, episodes=2, eval_steps=eval_steps)
            sync()
            p17_sec = (time.perf_counter() - tp0) * (B / n_sample)
            p17_note = f'measured_{n_sample}_scaled_to_{B}' if n_sample < B else f'measured_all_{B}'
        else:
            p17_batched.run_p17_posthoc_batched(bst, n_probe_blocks=2, stream=801, episodes=2, eval_steps=eval_steps)
            sync()
            p17_sec = time.perf_counter() - tp0
            p17_note = f'batched_all_{B}'

    gpu_util = sampler.stop()
    vram_peak_mb = (torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if device.startswith('cuda') else 0.0

    # Separate profiler-enabled 1-block telemetry (NEVER included in wall-time timing!)
    inst_counts = None
    cuda_kernels = None
    if do_profile:
        with instrument_hotloop() as inst:
            mod.omega_block_batched(bst, diagnostics=False)
        inst_counts = dict(inst.counts)
        inst_counts['per_lifetime_aten_ops'] = round(inst_counts['aten_ops'] / B, 1)
        inst_counts['per_lifetime_syncs'] = round(inst_counts['sync_events'] / B, 2)
        if device.startswith('cuda'):
            try:
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                    record_shapes=False, profile_memory=False,
                ) as prof:
                    mod.omega_block_batched(bst, diagnostics=False)
                cuda_kernels = sum(e.count for e in prof.key_averages() if e.device_time_total > 0)
            except Exception:
                cuda_kernels = None

    total_blks = B * n_blocks
    bps = total_blks / max(1e-9, train_sec)
    # Full 64-block E2E batch time: 64 train blocks + 5 evals + 4 checkpoints + 1 P17 pass!
    est_train_64 = (64.0 / n_blocks) * train_sec
    est_e2e_64 = est_train_64 + 5.0 * eval_sec + 4.0 * ckpt_sec + p17_sec
    return {
        'engine': f'{engine_tag}_B{B}',
        'family_engine': engine_tag,
        'batch_size': B,
        'workload': workload,
        'device': device,
        'timed_blocks': n_blocks,
        'train_sec_timed': round(train_sec, 4),
        'train_64blk_est_sec': round(est_train_64, 2),
        'eval_1x_sec': round(eval_sec, 4),
        'ckpt_1x_all_B_sec': round(ckpt_sec, 4),
        'p17_all_B_sec': round(p17_sec, 4),
        'p17_measurement_note': p17_note,
        'e2e_64blk_batch_sec': round(est_e2e_64, 2),
        'lifetime_blocks_per_sec': round(bps, 3),
        'e2e_lifetimes_per_hour': round((B * 3600.0) / max(1e-6, est_e2e_64), 2),
        'gpu_util_pct': None if gpu_util is None else round(gpu_util, 1),
        'gpu_vram_peak_mb': round(vram_peak_mb, 2),
        'cpu_ram_peak_mb': round(_get_rss_mb(), 2),
        'cuda_kernel_launches_per_batch_block': cuda_kernels,
        'hotloop_counts_per_batch_block': inst_counts,
    }


def run_benchmark_suite(
    device: str = 'cpu',
    batch_sizes: List[int] = [16, 32],
    n_blocks: int = 2,
    eval_steps: int = 64,
    workloads: Optional[List[str]] = None,
) -> Dict[str, Any]:
    torch.set_num_threads(1)
    if device.startswith('cuda'):
        torch.cuda.set_device(torch.device(device))
        torch.cuda.init()
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        _ = torch.ones(1, device=device)
        torch.cuda.synchronize(device)

    contract = json.loads((Path(__file__).parent / 'GPU_DEV_CONTRACT.json').read_text(encoding='utf-8'))
    if workloads is None:
        workloads = [
            'A0_NLL_Only::cont_hidden',
            'M3_OMEGA_v22_JARIC_Multistep::cont_hidden',
            'MATURE_2L1H_SHADOW',
            'MATURE_M6_GCMP_SHADOW',
        ]

    rows: List[Dict[str, Any]] = []
    comparisons: List[Dict[str, Any]] = []
    for wl in workloads:
        is_mature = wl.startswith('MATURE')
        print(f"\n=== Workload: {wl} ({device}) ===", flush=True)
        for B in batch_sizes:
            do_p = (B == batch_sizes[0])
            r_r5 = _bench_one('R5', r5, B, wl, contract, device, n_blocks, eval_steps, run_p17=is_mature, do_profile=do_p)
            r_r6 = _bench_one('R6', r6, B, wl, contract, device, n_blocks, eval_steps, run_p17=is_mature, do_profile=do_p)
            sp_train = r_r6['lifetime_blocks_per_sec'] / max(1e-9, r_r5['lifetime_blocks_per_sec'])
            sp_e2e = r_r6['e2e_lifetimes_per_hour'] / max(1e-9, r_r5['e2e_lifetimes_per_hour'])
            sp_p17 = (r_r5['p17_all_B_sec'] / max(1e-9, r_r6['p17_all_B_sec'])) if is_mature and r_r6['p17_all_B_sec'] > 0 else None
            sp_ckpt = r_r5['ckpt_1x_all_B_sec'] / max(1e-9, r_r6['ckpt_1x_all_B_sec'])
            r_r6['speedup_vs_R5_sameB_train'] = round(sp_train, 3)
            r_r6['speedup_vs_R5_sameB_e2e'] = round(sp_e2e, 3)
            r_r6['speedup_vs_R5_sameB_p17'] = None if sp_p17 is None else round(sp_p17, 2)
            r_r6['speedup_vs_R5_sameB_ckpt'] = round(sp_ckpt, 2)
            rows.extend([r_r5, r_r6])
            comparisons.append({
                'workload': wl, 'B': B,
                'R5_blk_s': r_r5['lifetime_blocks_per_sec'], 'R6_blk_s': r_r6['lifetime_blocks_per_sec'],
                'train_speedup': round(sp_train, 3),
                'R5_e2e_sec': r_r5['e2e_64blk_batch_sec'], 'R6_e2e_sec': r_r6['e2e_64blk_batch_sec'],
                'e2e_speedup': round(sp_e2e, 3),
                'p17_speedup': None if sp_p17 is None else round(sp_p17, 2),
                'ckpt_speedup': round(sp_ckpt, 2),
            })
            p17_s = f" | P17: {r_r5['p17_all_B_sec']:.2f}s->{r_r6['p17_all_B_sec']:.2f}s ({sp_p17:.1f}x)" if sp_p17 else ""
            print(
                f"  B={B:2d} | train: {r_r5['lifetime_blocks_per_sec']:6.2f}->{r_r6['lifetime_blocks_per_sec']:6.2f} blk/s ({sp_train:.2f}x) "
                f"| E2E(64blk): {r_r5['e2e_64blk_batch_sec']:6.1f}s->{r_r6['e2e_64blk_batch_sec']:6.1f}s ({sp_e2e:.2f}x){p17_s} "
                f"| ckpt: {sp_ckpt:.1f}x | vram={r_r6['gpu_vram_peak_mb']:.1f}MB",
                flush=True,
            )

    # Also compute R5 B=16 vs R6 B=32 cross-batch speedup (actual default production configs!)
    by_key = {(r['workload'], r['family_engine'], r['batch_size']): r for r in rows}
    prod_cmp = []
    for wl in workloads:
        if (wl, 'R5', 16) in by_key and (wl, 'R6', 32) in by_key:
            a, b = by_key[(wl, 'R5', 16)], by_key[(wl, 'R6', 32)]
            prod_cmp.append({
                'workload': wl,
                'R5_B16_e2e_lt_per_hr': a['e2e_lifetimes_per_hour'],
                'R6_B32_e2e_lt_per_hr': b['e2e_lifetimes_per_hour'],
                'R6_B32_vs_R5_B16_e2e_speedup': round(b['e2e_lifetimes_per_hour'] / max(1e-9, a['e2e_lifetimes_per_hour']), 3),
                'R6_B32_vs_R5_B16_train_speedup': round(b['lifetime_blocks_per_sec'] / max(1e-9, a['lifetime_blocks_per_sec']), 3),
            })

    return {
        'engine_id': r6.ENGINE_ID,
        'device': device,
        'device_name': torch.cuda.get_device_name(device) if device.startswith('cuda') else 'cpu',
        'torch_version': str(torch.__version__),
        'batch_sizes': batch_sizes,
        'timed_blocks': n_blocks,
        'eval_steps': eval_steps,
        'comparisons_same_B': comparisons,
        'production_R6_B32_vs_R5_B16': prod_cmp,
        'rows': rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--batch-sizes', default='16,32')
    ap.add_argument('--blocks', type=int, default=2)
    ap.add_argument('--eval-steps', type=int, default=64)
    ap.add_argument('--out', default=str(Path(__file__).parent / 'r6_benchmark_report.json'))
    args = ap.parse_args()
    bs = [int(x.strip()) for x in args.batch_sizes.split(',') if x.strip()]
    rep = run_benchmark_suite(device=args.device, batch_sizes=bs, n_blocks=args.blocks, eval_steps=args.eval_steps)
    Path(args.out).write_text(json.dumps(rep, indent=2, allow_nan=False), encoding='utf-8')
    print(f"\nR6 Benchmark written to {args.out}", flush=True)


if __name__ == '__main__':
    main()
