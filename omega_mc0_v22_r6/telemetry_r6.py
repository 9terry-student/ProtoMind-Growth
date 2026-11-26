"""ProtoMind-OMEGA v2.2 R6 — Real-Time Progress, <=30s Heartbeat & Stall Detection Telemetry (Priority 7).

Design principles:
  - ZERO extra CUDA synchronization in the hot training loop! Reads only CPU-side scalars
    already transferred by `omega_block_batched` or async device queries on heartbeat intervals.
  - Persistent structured JSONL event log (`telemetry_events.jsonl`) for post-hoc audit and crash forensics.
  - Guaranteed <=30s heartbeat output even during long blocks / eval / P17 so researchers can always
    distinguish healthy execution from a real stall.
  - Non-destructive stall detection: logs explicit STALL_WARNING if no block/phase progress occurs
    for `stall_warn_seconds`, NEVER silently deletes or resets slow workloads.
  - Immediate exception + full traceback logging on worker crash.
"""
from __future__ import annotations
import json
import os
import subprocess
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _query_gpu_stats_nonblocking(device: str) -> Tuple[Optional[float], float]:
    if not device.startswith('cuda') or not torch.cuda.is_available():
        return (None, 0.0)
    try:
        idx = torch.device(device).index or 0
        vram_mb = torch.cuda.memory_allocated(idx) / (1024.0 * 1024.0)
    except Exception:
        vram_mb = 0.0
    gpu_util = None
    try:
        vis = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        phys_id = vis.split(',')[0].strip() if vis else str(torch.device(device).index or 0)
        out = subprocess.check_output(
            ['nvidia-smi', f'--id={phys_id}', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'],
            text=True, timeout=0.8, stderr=subprocess.DEVNULL,
        ).strip()
        gpu_util = float(out.splitlines()[0])
    except Exception:
        gpu_util = None
    return (gpu_util, round(vram_mb, 1))


class TelemetryTracker:
    """Thread-safe real-time progress tracker + <=30s heartbeat daemon + persistent JSONL logger."""

    def __init__(
        self,
        log_path: Path,
        worker_label: str,
        device: str,
        total_jobs_planned: int,
        total_batches: int,
        heartbeat_seconds: float = 30.0,
        stall_warn_seconds: float = 300.0,
        print_every_blocks: int = 4,
    ):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.worker_label = worker_label
        self.device = device
        self.total_jobs_planned = int(total_jobs_planned)
        self.total_batches = int(total_batches)
        self.heartbeat_seconds = max(2.0, float(heartbeat_seconds))
        self.stall_warn_seconds = max(30.0, float(stall_warn_seconds))
        self.print_every_blocks = max(1, int(print_every_blocks))

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        now = time.perf_counter()
        self.t_start = now
        self.last_progress_t = now
        self.last_print_t = 0.0
        self.last_ckpt_t: Optional[float] = None
        self.stall_warned = False

        self.phase = 'INIT'
        self.batch_idx = 0
        self.batch_size = 0
        self.block_cur = 0
        self.block_total = 64
        self.completed_lifetimes_global = 0
        self.n_live_sum = 0
        self.n_hold_sum = 0
        self.n_shadow_sum = 0
        self.p17_done = 0
        self.p17_total = 0

        self.phase_seconds: Dict[str, float] = {'TRAIN': 0.0, 'EVAL': 0.0, 'P17': 0.0, 'CKPT': 0.0}
        self._lt_blocks_samples: List[float] = []  # recent lifetime-blocks/s samples for ETA + uncertainty

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def log_event(self, event_type: str, payload: Dict[str, Any]):
        rec = {
            'utc': _utc_now(),
            'elapsed_s': round(time.perf_counter() - self.t_start, 2),
            'worker': self.worker_label,
            'device': self.device,
            'event': event_type,
            **payload,
        }
        line = json.dumps(rec, allow_nan=False) + '\n'
        with self._lock:
            with self.log_path.open('a', encoding='utf-8') as f:
                f.write(line)

    def set_batch(self, batch_idx: int, batch_size: int, block_cur: int, block_total: int, completed_global: int):
        with self._lock:
            self.batch_idx = batch_idx
            self.batch_size = batch_size
            self.block_cur = block_cur
            self.block_total = block_total
            self.completed_lifetimes_global = completed_global
            self.p17_done = 0
            self.p17_total = 0
            self.last_progress_t = time.perf_counter()
            self.stall_warned = False

    def set_phase(self, phase: str):
        with self._lock:
            self.phase = phase
            self.last_progress_t = time.perf_counter()
            self.stall_warned = False

    def record_block(
        self,
        block_cur: int,
        block_sec: float,
        n_live_sum: int,
        n_hold_sum: int,
        n_shadow_sum: int,
        mean_b_loss: float,
    ):
        now = time.perf_counter()
        should_print = False
        with self._lock:
            self.block_cur = block_cur
            self.phase = 'TRAIN'
            self.phase_seconds['TRAIN'] += block_sec
            self.n_live_sum = n_live_sum
            self.n_hold_sum = n_hold_sum
            self.n_shadow_sum = n_shadow_sum
            self.last_progress_t = now
            self.stall_warned = False
            bps = self.batch_size / max(1e-6, block_sec)
            self._lt_blocks_samples.append(bps)
            if len(self._lt_blocks_samples) > 32:
                self._lt_blocks_samples.pop(0)
            if (block_cur % self.print_every_blocks == 0) or (block_cur == self.block_total) or (now - self.last_print_t >= self.heartbeat_seconds):
                should_print = True
                self.last_print_t = now

        self.log_event('BLOCK_DONE', {
            'batch_idx': self.batch_idx, 'B': self.batch_size,
            'block': block_cur, 'n_blocks': self.block_total,
            'block_sec': round(block_sec, 4), 'lt_blocks_per_sec': round(bps, 3),
            'n_live': n_live_sum, 'n_hold': n_hold_sum, 'n_shadow': n_shadow_sum,
            'mean_B_loss': round(mean_b_loss, 6),
        })
        if should_print:
            self._emit_status_line(prefix='PROGRESS')

    def record_eval(self, eval_sec: float, block_cur: int):
        with self._lock:
            self.phase_seconds['EVAL'] += eval_sec
            self.last_progress_t = time.perf_counter()
            self.stall_warned = False
        self.log_event('EVAL_DONE', {'batch_idx': self.batch_idx, 'block': block_cur, 'eval_sec': round(eval_sec, 4)})

    def record_ckpt(self, ckpt_sec: float, block_cur: int):
        now = time.perf_counter()
        with self._lock:
            self.phase_seconds['CKPT'] += ckpt_sec
            self.last_ckpt_t = now
            self.last_progress_t = now
            self.stall_warned = False
        self.log_event('CKPT_DONE', {'batch_idx': self.batch_idx, 'block': block_cur, 'ckpt_sec': round(ckpt_sec, 4)})

    def record_p17_progress(self, done: int, total: int, elapsed_p17_sec: float):
        now = time.perf_counter()
        with self._lock:
            self.phase = 'P17'
            self.p17_done = done
            self.p17_total = total
            self.last_progress_t = now
            self.stall_warned = False
        self.log_event('P17_PROGRESS', {'batch_idx': self.batch_idx, 'done': done, 'total': total, 'elapsed_s': round(elapsed_p17_sec, 3)})
        self._emit_status_line(prefix='P17')

    def add_p17_time(self, p17_sec: float):
        with self._lock:
            self.phase_seconds['P17'] += p17_sec

    def update_completed_global(self, n_done: int):
        with self._lock:
            self.completed_lifetimes_global = n_done

    def record_exception(self, exc: BaseException):
        tb = traceback.format_exc()
        self.log_event('WORKER_ERROR', {'error_type': type(exc).__name__, 'error': str(exc), 'traceback': tb})
        print(f"[{self.worker_label}] ERROR {type(exc).__name__}: {exc}\n{tb}", flush=True)

    def _compute_eta_str(self) -> str:
        if not self._lt_blocks_samples:
            return 'estimating...'
        mean_bps = sum(self._lt_blocks_samples) / len(self._lt_blocks_samples)
        rem_batch_lt_blks = max(0, (self.block_total - self.block_cur) * self.batch_size)
        if mean_bps <= 1e-9:
            return 'N/A'
        eta_s = rem_batch_lt_blks / mean_bps
        if len(self._lt_blocks_samples) >= 3:
            lo = min(self._lt_blocks_samples)
            hi = max(self._lt_blocks_samples)
            unc = 0.5 * abs((rem_batch_lt_blks / max(1e-6, lo)) - (rem_batch_lt_blks / max(1e-6, hi)))
            return f"{eta_s:.0f}s (±{unc:.0f}s) [batch]"
        return f"{eta_s:.0f}s [batch]"

    def _emit_status_line(self, prefix: str = 'HEARTBEAT'):
        gpu_util, vram_mb = _query_gpu_stats_nonblocking(self.device)
        with self._lock:
            now = time.perf_counter()
            bps = (sum(self._lt_blocks_samples) / len(self._lt_blocks_samples)) if self._lt_blocks_samples else 0.0
            eta = self._compute_eta_str()
            ckpt_ago = f"{now - self.last_ckpt_t:.0f}s ago" if self.last_ckpt_t is not None else 'none yet'
            p17_str = f" | P17: {self.p17_done}/{self.p17_total}" if self.p17_total > 0 else ''
            gpu_str = f"{gpu_util:.0f}%" if gpu_util is not None else 'N/A'
            msg = (
                f"[{prefix}] {self.worker_label} | batch {self.batch_idx + 1}/{max(1, self.total_batches)} "
                f"| block {self.block_cur}/{self.block_total} | phase={self.phase}{p17_str} "
                f"| B={self.batch_size} | done={self.completed_lifetimes_global}/{self.total_jobs_planned} "
                f"| LIVE={self.n_live_sum} HOLD={self.n_hold_sum} SH={self.n_shadow_sum} "
                f"| {bps:.2f} lt-blk/s | ETA={eta} "
                f"| T(tr/ev/p17/ck)={self.phase_seconds['TRAIN']:.1f}/{self.phase_seconds['EVAL']:.1f}/"
                f"{self.phase_seconds['P17']:.1f}/{self.phase_seconds['CKPT']:.1f}s "
                f"| GPU={gpu_str} VRAM={vram_mb:.1f}MB | ckpt={ckpt_ago}"
            )
        print(msg, flush=True)

    def _heartbeat_loop(self):
        while not self._stop.wait(self.heartbeat_seconds):
            now = time.perf_counter()
            with self._lock:
                idle_s = now - self.last_progress_t
                since_print = now - self.last_print_t
                need_warn = (idle_s >= self.stall_warn_seconds) and (not self.stall_warned)
                if need_warn:
                    self.stall_warned = True
                if since_print >= self.heartbeat_seconds * 0.9:
                    self.last_print_t = now
                    do_hb = True
                else:
                    do_hb = False
            if need_warn:
                self.log_event('STALL_WARNING', {
                    'idle_seconds': round(idle_s, 1), 'phase': self.phase,
                    'batch_idx': self.batch_idx, 'block': self.block_cur,
                    'policy': 'NON_DESTRUCTIVE_WARN_ONLY',
                })
                print(f"[STALL_WARNING] {self.worker_label} no progress for {idle_s:.0f}s (phase={self.phase}, block={self.block_cur})", flush=True)
            elif do_hb:
                self._emit_status_line(prefix='HEARTBEAT')
