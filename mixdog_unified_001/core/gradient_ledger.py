"""Single-Authority Pre-Commit Lease Ledger for Gradient Execution (P0 / Directive §6).

Strict P0 boundary: core/ MUST NEVER import from eval/ or any external world/evaluator module.

Guarantees enforced across processes, crashes, and restarts:
1. Single execution authority backed by an exclusive OS-level atomic lockfile (`O_CREAT | O_EXCL`).
2. Pre-execution reservation (`RESERVE` fsynced BEFORE unlocking or executing any optimizer step)
   for BOTH step counts and CPU-hour budgets across all concurrent tasks.
3. Covers ALL learning paths identically (smoke runs, cost probes, JEPA arms, GRU/baseline arms).
4. Conservative crash/kill accounting: any `RESERVE` without a matching `COMMIT` or `ABORT`
   stays `OPEN` and charges 100% of its `reserved_steps` and `reserved_cpu_h` against the cap
   permanently (never silently refunded after SIGKILL / forced termination).
5. Fail-closed integrity: every ledger record is SHA-256 hash-chained (`prev_sha256`, `entry_sha256`)
   and verified against `GRADIENT_REGISTRATION.json` (`approval_state == "APPROVED"` and exact caps).
   Any truncation, corruption, tamper, closed path, or unapproved path raises GradientAuthorizationError.
6. Explicit per-step lease guard (`LeaseGuard.consume_step()`) enforcing both per-lease reservation
   limits and live lock state for every optimizer.step() across JEPA and external baselines alike.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
import uuid
from typing import Dict, Iterator, List, Mapping, Optional, Tuple

from .types import GradientAuthorizationError

GENESIS_HASH = "0" * 64
APPROVED_STATES = frozenset({"APPROVED", "APPROVED_DEV_SCOPED_ONLY"})
VALID_RUN_KINDS = frozenset({"SMOKE", "PROBE", "ROOT", "OTHER"})

# Process-wide live lock state (never import by value; always query via is_authority_locked()).
_AUTHORITY_LOCKED: bool = True
_ACTIVE_LEASE: Optional["ActiveLease"] = None


def is_authority_locked() -> bool:
    """Live module-level check of whether gradient execution authority is currently locked."""
    return bool(_AUTHORITY_LOCKED or _ACTIVE_LEASE is None)


def _canonical_json(payload: Mapping[str, object]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PathAuthorization:
    path_id: str
    approval_state: str
    max_total_steps: int
    max_cpu_hours: float
    max_steps_per_model: int
    registration_sha256: str


@dataclass(frozen=True)
class LedgerSummary:
    path_id: str
    committed_steps: int
    open_reserved_steps: int
    aborted_charged_steps: int
    total_charged_steps: int
    committed_cpu_h: float
    open_reserved_cpu_h: float
    aborted_charged_cpu_h: float
    total_charged_cpu_h: float
    open_lease_ids: Tuple[str, ...]
    record_count: int
    tip_sha256: str


class ActiveLease:
    """Live handle for a single pre-reserved gradient execution lease."""

    def __init__(
        self,
        lease_id: str,
        path_id: str,
        reserved_steps: int,
        reserved_cpu_h: float,
        run_kind: str,
        root_seed: Optional[int],
        max_steps_per_model: int = 2000,
        remaining_cpu_cap_h: Optional[float] = None,
    ) -> None:
        self.lease_id = lease_id
        self.path_id = path_id
        self.reserved_steps = int(reserved_steps)
        self.reserved_cpu_h = float(reserved_cpu_h)
        self.remaining_cpu_cap_h = float(reserved_cpu_h if remaining_cpu_cap_h is None else remaining_cpu_cap_h)
        self.run_kind = run_kind
        self.root_seed = root_seed
        self.max_steps_per_model = int(max_steps_per_model)
        self.executed_steps: int = 0
        self.per_model_steps: Dict[str, int] = {}
        self.closed: bool = False
        self._t_cpu0: float = time.process_time()

    @property
    def elapsed_cpu_h(self) -> float:
        return max(0.0, (time.process_time() - self._t_cpu0) / 3600.0)

    def consume_step(self, model_tag: str = "model") -> int:
        """Gate and count one optimizer step across ANY model (JEPA, GRU, tilt, readout)."""
        if self.closed or _AUTHORITY_LOCKED or _ACTIVE_LEASE is not self:
            raise GradientAuthorizationError(
                f"gradient execution denied for {model_tag}: lease {self.lease_id!r} is not active/unlocked"
            )
        if self.executed_steps + 1 > self.reserved_steps:
            raise GradientAuthorizationError(
                f"lease step reservation exceeded for {model_tag}: "
                f"{self.executed_steps + 1} > reserved {self.reserved_steps} (lease={self.lease_id})"
            )
        cur_cpu = self.elapsed_cpu_h
        if cur_cpu > self.reserved_cpu_h + 1e-12 or cur_cpu > self.remaining_cpu_cap_h + 1e-12:
            raise GradientAuthorizationError(
                f"CPU-h cap exceeded mid-lease for {model_tag}: elapsed={cur_cpu:.6f}h > "
                f"reserved={self.reserved_cpu_h:.6f}h / remaining_cap={self.remaining_cpu_cap_h:.6f}h"
            )
        cur_m = self.per_model_steps.get(model_tag, 0)
        if self.max_steps_per_model > 0 and cur_m + 1 > self.max_steps_per_model:
            raise GradientAuthorizationError(
                f"per-model step cap exceeded for {model_tag}: {cur_m + 1} > {self.max_steps_per_model}"
            )
        self.per_model_steps[model_tag] = cur_m + 1
        self.executed_steps += 1
        return self.executed_steps


def require_active_lease(lease: Optional[ActiveLease], path_id: Optional[str] = None) -> ActiveLease:
    if lease is None or lease.closed or _AUTHORITY_LOCKED or _ACTIVE_LEASE is not lease:
        raise GradientAuthorizationError("gradient execution requires an active pre-reserved authority lease")
    if path_id is not None and lease.path_id != path_id:
        raise GradientAuthorizationError(f"lease path mismatch: expected {path_id!r}, got {lease.path_id!r}")
    return lease


class GradientAuthorityLedger:
    """Atomic, hash-chained, pre-commit lease ledger enforcing step & CPU caps across processes."""

    def __init__(
        self,
        ledger_path: Path,
        registration_path: Path,
        lock_timeout_sec: float = 10.0,
        stale_lock_sec: float = 60.0,
    ) -> None:
        self.ledger_path = Path(ledger_path)
        self.registration_path = Path(registration_path)
        self.lock_path = self.ledger_path.with_suffix(self.ledger_path.suffix + ".lock")
        self.anchor_path = self.ledger_path.with_suffix(self.ledger_path.suffix + ".anchor.json")
        self.lock_timeout_sec = float(lock_timeout_sec)
        self.stale_lock_sec = float(stale_lock_sec)

    @contextmanager
    def _exclusive_file_lock(self) -> Iterator[None]:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.lock_timeout_sec
        fd: Optional[int] = None
        while True:
            try:
                fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                payload = f"pid={os.getpid()} ts={datetime.now(timezone.utc).isoformat()}\n"
                os.write(fd, payload.encode("utf-8"))
                os.fsync(fd)
                os.close(fd)
                fd = None
                break
            except FileExistsError:
                # Stale lock check: fail-closed with diagnostic if an orphaned lock exceeds stale_lock_sec
                try:
                    age = time.time() - self.lock_path.stat().st_mtime
                except FileNotFoundError:
                    continue
                if age > self.stale_lock_sec:
                    raise GradientAuthorizationError(
                        f"stale ledger lock detected ({self.lock_path}, age={age:.1f}s > {self.stale_lock_sec}s); "
                        "manual crash inspection required before resuming"
                    )
                if time.monotonic() >= deadline:
                    raise GradientAuthorizationError(
                        f"could not acquire exclusive ledger lock {self.lock_path} within {self.lock_timeout_sec}s"
                    )
                time.sleep(0.01)
            except Exception:
                if fd is not None:
                    os.close(fd)
                raise
        try:
            yield
        finally:
            try:
                os.unlink(self.lock_path)
            except FileNotFoundError:
                pass

    def load_path_authorization(self, path_id: str) -> PathAuthorization:
        if not self.registration_path.exists():
            raise GradientAuthorizationError(f"registration file missing: {self.registration_path}")
        raw = self.registration_path.read_text(encoding="utf-8")
        try:
            doc = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise GradientAuthorizationError(f"corrupted registration JSON: {exc}") from exc
        reg_sha = _sha256_text(raw)
        for entry in doc.get("registered_paths", []):
            if entry.get("path_id") == path_id:
                state = str(entry.get("approval_state", "UNKNOWN"))
                max_steps = int(
                    entry.get(
                        "approved_total_steps_cap",
                        entry.get("max_total_steps", entry.get("proposed_total_steps_cap", 0)),
                    )
                )
                max_cpu = float(
                    entry.get(
                        "approved_cpu_hours_cap",
                        entry.get("proposed_cpu_hours_cap", 0.0),
                    )
                )
                max_per_model = int(
                    entry.get(
                        "approved_step_cap_per_model",
                        entry.get("proposed_step_cap_per_model", 2000),
                    )
                )
                return PathAuthorization(
                    path_id=path_id,
                    approval_state=state,
                    max_total_steps=max_steps,
                    max_cpu_hours=max_cpu,
                    max_steps_per_model=max_per_model,
                    registration_sha256=reg_sha,
                )
        raise GradientAuthorizationError(f"unregistered gradient path: {path_id!r}")

    def _write_anchor_unlocked(self, record_count: int, tip_hash: str) -> None:
        anchor_doc = {"record_count": int(record_count), "tip_sha256": str(tip_hash)}
        tmp = self.anchor_path.with_suffix(".anchor.json.tmp")
        payload = _canonical_json(anchor_doc) + "\n"
        with tmp.open("w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.anchor_path)

    def _read_and_verify_records_unlocked(self) -> Tuple[List[Dict[str, object]], str]:
        anchor_exists = self.anchor_path.exists()
        ledger_exists = self.ledger_path.exists()

        if anchor_exists and not ledger_exists:
            raise GradientAuthorizationError(
                f"ledger file missing/deleted ({self.ledger_path}) while anchor exists ({self.anchor_path})"
            )
        if not ledger_exists:
            return [], GENESIS_HASH

        text = self.ledger_path.read_text(encoding="utf-8")
        records: List[Dict[str, object]] = []
        prev_hash = GENESIS_HASH
        for lineno, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                raise GradientAuthorizationError(
                    f"corrupted ledger {self.ledger_path}:{lineno}: unexpected blank line"
                )
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise GradientAuthorizationError(
                    f"corrupted ledger {self.ledger_path}:{lineno}: invalid JSON ({exc})"
                ) from exc
            if not isinstance(rec, dict):
                raise GradientAuthorizationError(f"corrupted ledger {self.ledger_path}:{lineno}: non-dict entry")
            if rec.get("prev_sha256") != prev_hash:
                raise GradientAuthorizationError(
                    f"ledger hash-chain broken at line {lineno}: expected prev={prev_hash}, got {rec.get('prev_sha256')}"
                )
            claimed_hash = rec.get("entry_sha256")
            body = {k: v for k, v in rec.items() if k != "entry_sha256"}
            expected_hash = _sha256_text(_canonical_json(body))
            if claimed_hash != expected_hash:
                raise GradientAuthorizationError(
                    f"ledger entry tampered at line {lineno}: hash mismatch"
                )
            records.append(rec)
            prev_hash = expected_hash

        if len(records) > 0 and not anchor_exists:
            raise GradientAuthorizationError(
                f"ledger anchor missing ({self.anchor_path}) for non-empty ledger ({len(records)} records)"
            )
        if anchor_exists:
            try:
                anchor = json.loads(self.anchor_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise GradientAuthorizationError(f"corrupted ledger anchor {self.anchor_path}: {exc}") from exc
            anc_count = int(anchor.get("record_count", -1))
            anc_tip = str(anchor.get("tip_sha256", ""))
            if anc_count == len(records) and anc_tip == prev_hash:
                pass
            elif len(records) == anc_count + 1 and (
                (anc_count == 0 and records[0].get("prev_sha256") == GENESIS_HASH)
                or (anc_count > 0 and records[-2].get("entry_sha256") == anc_tip)
            ):
                # Recover cleanly from a crash strictly between fsync(ledger append) and os.replace(anchor).
                # Strictly monotonic forward healing ONLY (never heals backward truncation!).
                self._write_anchor_unlocked(record_count=len(records), tip_hash=prev_hash)
            else:
                raise GradientAuthorizationError(
                    f"ledger truncation/tamper detected: ledger has {len(records)} records (tip={prev_hash[:12]}), "
                    f"anchor expects {anc_count} records (tip={anc_tip[:12]})"
                )
        return records, prev_hash

    def _append_record_unlocked(self, body: Dict[str, object], prev_hash: str, current_count: int) -> Dict[str, object]:
        entry = {
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "pid": os.getpid(),
            **body,
            "prev_sha256": prev_hash,
        }
        entry["entry_sha256"] = _sha256_text(_canonical_json(entry))
        line = _canonical_json(entry) + "\n"
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        self._write_anchor_unlocked(record_count=current_count + 1, tip_hash=str(entry["entry_sha256"]))
        return entry

    def _summarize_unlocked(
        self,
        records: List[Dict[str, object]],
        path_id: str,
        tip_hash: str,
    ) -> LedgerSummary:
        open_leases: Dict[str, Tuple[int, float]] = {}
        committed_steps = 0
        committed_cpu_h = 0.0
        aborted_steps = 0
        aborted_cpu_h = 0.0

        for rec in records:
            if rec.get("path_id") != path_id:
                continue
            ev = str(rec.get("event"))
            lid = str(rec.get("lease_id"))
            if ev == "RESERVE":
                if lid in open_leases:
                    raise GradientAuthorizationError(f"duplicate RESERVE for lease {lid!r}")
                r_steps = int(rec["reserved_steps"])
                r_cpu = float(rec["reserved_cpu_h"])
                if r_steps <= 0 or r_cpu <= 0.0:
                    raise GradientAuthorizationError(f"invalid non-positive reservation in lease {lid!r}")
                open_leases[lid] = (r_steps, r_cpu)
            elif ev == "COMMIT":
                if lid not in open_leases:
                    raise GradientAuthorizationError(f"COMMIT without open RESERVE for lease {lid!r}")
                r_steps, _ = open_leases.pop(lid)
                a_steps = int(rec["actual_steps"])
                a_cpu = float(rec["actual_cpu_h"])
                if a_steps < 0 or a_steps > r_steps or a_cpu < 0.0:
                    raise GradientAuthorizationError(
                        f"invalid COMMIT accounting for lease {lid!r}: actual_steps={a_steps}, reserved={r_steps}"
                    )
                committed_steps += a_steps
                committed_cpu_h += a_cpu
            elif ev in ("ABORT", "CRASHED_CHARGED_FULL"):
                if lid not in open_leases:
                    raise GradientAuthorizationError(f"{ev} without open RESERVE for lease {lid!r}")
                r_steps, r_cpu = open_leases.pop(lid)
                if ev == "CRASHED_CHARGED_FULL":
                    aborted_steps += r_steps
                    aborted_cpu_h += r_cpu
                else:
                    # Conservative accounting: unverified ABORT charges full reserved steps and max(actual_cpu, reserved_cpu)
                    verified = bool(rec.get("verified_step_count", False))
                    raw_cpu = float(rec.get("actual_cpu_h", r_cpu))
                    a_steps = int(rec["actual_steps"]) if verified else r_steps
                    a_cpu = raw_cpu if verified else max(raw_cpu, r_cpu)
                    if a_steps < 0 or a_steps > r_steps or a_cpu < 0.0:
                        raise GradientAuthorizationError(f"invalid ABORT accounting for lease {lid!r}")
                    aborted_steps += a_steps
                    aborted_cpu_h += a_cpu
            else:
                raise GradientAuthorizationError(f"unknown ledger event {ev!r}")

        open_steps = sum(v[0] for v in open_leases.values())
        open_cpu_h = sum(v[1] for v in open_leases.values())
        return LedgerSummary(
            path_id=path_id,
            committed_steps=committed_steps,
            open_reserved_steps=open_steps,
            aborted_charged_steps=aborted_steps,
            total_charged_steps=committed_steps + open_steps + aborted_steps,
            committed_cpu_h=committed_cpu_h,
            open_reserved_cpu_h=open_cpu_h,
            aborted_charged_cpu_h=aborted_cpu_h,
            total_charged_cpu_h=committed_cpu_h + open_cpu_h + aborted_cpu_h,
            open_lease_ids=tuple(sorted(open_leases.keys())),
            record_count=len(records),
            tip_sha256=tip_hash,
        )

    def inspect_summary(self, path_id: str) -> LedgerSummary:
        """Read-only verified ledger summary (fail-closed on corruption)."""
        with self._exclusive_file_lock():
            records, tip = self._read_and_verify_records_unlocked()
            return self._summarize_unlocked(records, path_id, tip)

    def reserve_lease(
        self,
        path_id: str,
        reserved_steps: int,
        reserved_cpu_h: float,
        run_kind: str = "ROOT",
        root_seed: Optional[int] = None,
        lease_id: Optional[str] = None,
    ) -> ActiveLease:
        """Atomically verify approval + caps and persist a pre-commit RESERVE before any training."""
        if run_kind not in VALID_RUN_KINDS:
            raise GradientAuthorizationError(f"invalid run_kind: {run_kind!r}")
        if reserved_steps <= 0 or reserved_cpu_h <= 0.0:
            raise GradientAuthorizationError("reserved_steps and reserved_cpu_h must be strictly positive")

        with self._exclusive_file_lock():
            auth = self.load_path_authorization(path_id)
            if auth.approval_state not in APPROVED_STATES:
                raise GradientAuthorizationError(
                    f"gradient path {path_id!r} is NOT approved for execution (state={auth.approval_state!r})"
                )
            if auth.max_total_steps <= 0 or auth.max_cpu_hours <= 0.0:
                raise GradientAuthorizationError(f"invalid registration caps for {path_id!r}")

            records, tip = self._read_and_verify_records_unlocked()
            # Fail-closed if existing ledger records for this path declare different caps or active/committed ROOT seed
            committed_root_seeds = set()
            open_root_by_lid: Dict[str, Optional[int]] = {}
            for rec in records:
                if rec.get("path_id") != path_id:
                    continue
                ev = rec.get("event")
                if ev == "RESERVE":
                    if int(rec["registered_max_total_steps"]) != auth.max_total_steps:
                        raise GradientAuthorizationError(
                            f"cap mismatch between ledger ({rec['registered_max_total_steps']}) "
                            f"and registration ({auth.max_total_steps}) for {path_id!r}"
                        )
                    if abs(float(rec["registered_max_cpu_h"]) - auth.max_cpu_hours) > 1e-9:
                        raise GradientAuthorizationError(
                            f"CPU cap mismatch between ledger ({rec['registered_max_cpu_h']}) "
                            f"and registration ({auth.max_cpu_hours}) for {path_id!r}"
                        )
                    if "registered_max_steps_per_model" in rec and int(rec["registered_max_steps_per_model"]) != auth.max_steps_per_model:
                        raise GradientAuthorizationError(
                            f"per-model cap mismatch between ledger ({rec['registered_max_steps_per_model']}) "
                            f"and registration ({auth.max_steps_per_model}) for {path_id!r}"
                        )
                    if rec.get("run_kind") == "ROOT" and rec.get("root_seed") is not None:
                        open_root_by_lid[str(rec["lease_id"])] = int(rec["root_seed"])
                elif ev == "COMMIT":
                    lid_c = str(rec["lease_id"])
                    seed_c = open_root_by_lid.pop(lid_c, None)
                    if seed_c is not None:
                        committed_root_seeds.add(seed_c)
                elif ev in ("ABORT", "CRASHED_CHARGED_FULL"):
                    open_root_by_lid.pop(str(rec["lease_id"]), None)

            active_open_root_seeds = {s for s in open_root_by_lid.values() if s is not None}
            if run_kind == "ROOT" and root_seed is not None:
                if int(root_seed) in committed_root_seeds:
                    raise GradientAuthorizationError(
                        f"duplicate ROOT execution forbidden for {path_id!r} seed {root_seed}: already committed in ledger"
                    )
                if int(root_seed) in active_open_root_seeds:
                    raise GradientAuthorizationError(
                        f"concurrent duplicate ROOT execution forbidden for {path_id!r} seed {root_seed}: lease already OPEN"
                    )

            summary = self._summarize_unlocked(records, path_id, tip)
            if summary.total_charged_steps + int(reserved_steps) > auth.max_total_steps:
                raise GradientAuthorizationError(
                    f"step budget exceeded for {path_id!r}: charged={summary.total_charged_steps} "
                    f"(committed={summary.committed_steps}, open_reserved={summary.open_reserved_steps}, "
                    f"aborted={summary.aborted_charged_steps}) + requested={reserved_steps} > cap={auth.max_total_steps}"
                )
            remaining_cpu_cap = auth.max_cpu_hours - summary.total_charged_cpu_h
            if float(reserved_cpu_h) > remaining_cpu_cap + 1e-12:
                raise GradientAuthorizationError(
                    f"CPU-h budget exceeded for {path_id!r}: charged={summary.total_charged_cpu_h:.4f} "
                    f"+ requested={reserved_cpu_h:.4f} > cap={auth.max_cpu_hours:.4f}"
                )

            lid = lease_id or f"{path_id}_{run_kind}_{uuid.uuid4().hex[:12]}"
            self._append_record_unlocked(
                {
                    "event": "RESERVE",
                    "path_id": path_id,
                    "lease_id": lid,
                    "run_kind": run_kind,
                    "root_seed": root_seed,
                    "reserved_steps": int(reserved_steps),
                    "reserved_cpu_h": float(reserved_cpu_h),
                    "registered_max_total_steps": auth.max_total_steps,
                    "registered_max_cpu_h": auth.max_cpu_hours,
                    "registered_max_steps_per_model": auth.max_steps_per_model,
                    "registration_sha256": auth.registration_sha256,
                },
                prev_hash=tip,
                current_count=len(records),
            )
            return ActiveLease(
                lease_id=lid,
                path_id=path_id,
                reserved_steps=int(reserved_steps),
                reserved_cpu_h=float(reserved_cpu_h),
                run_kind=run_kind,
                root_seed=root_seed,
                max_steps_per_model=auth.max_steps_per_model,
                remaining_cpu_cap_h=remaining_cpu_cap,
            )

    def _find_open_lease_unlocked(
        self, records: List[Dict[str, object]], path_id: str, lease_id: str
    ) -> Tuple[int, float]:
        """Validate lease_id is currently OPEN before appending any COMMIT/ABORT/CRASHED record."""
        open_leases: Dict[str, Tuple[int, float]] = {}
        for rec in records:
            if rec.get("path_id") != path_id:
                continue
            ev = str(rec.get("event"))
            lid = str(rec.get("lease_id"))
            if ev == "RESERVE":
                open_leases[lid] = (int(rec["reserved_steps"]), float(rec["reserved_cpu_h"]))
            elif ev in ("COMMIT", "ABORT", "CRASHED_CHARGED_FULL"):
                open_leases.pop(lid, None)
        if lease_id not in open_leases:
            raise GradientAuthorizationError(
                f"cannot close lease {lease_id!r} for {path_id!r}: lease is not currently OPEN (zero records written)"
            )
        return open_leases[lease_id]

    def commit_lease(self, lease: ActiveLease, actual_cpu_h: Optional[float] = None) -> LedgerSummary:
        with self._exclusive_file_lock():
            auth = self.load_path_authorization(lease.path_id)
            records, tip = self._read_and_verify_records_unlocked()
            r_steps, r_cpu = self._find_open_lease_unlocked(records, lease.path_id, lease.lease_id)
            a_steps = int(lease.executed_steps)
            cpu_used = max(float(lease.elapsed_cpu_h if actual_cpu_h is None else actual_cpu_h), 0.0)
            if a_steps < 0 or a_steps > r_steps:
                raise GradientAuthorizationError(
                    f"invalid COMMIT steps for lease {lease.lease_id!r}: actual={a_steps} > reserved={r_steps}"
                )
            summary_before = self._summarize_unlocked(records, lease.path_id, tip)
            other_cpu = summary_before.total_charged_cpu_h - r_cpu
            if other_cpu + cpu_used > auth.max_cpu_hours + 1e-12:
                # Record actual CPU conservatively via ABORT? No — fail closed BEFORE corrupting cap, or charge actual and raise!
                entry = self._append_record_unlocked(
                    {
                        "event": "ABORT",
                        "path_id": lease.path_id,
                        "lease_id": lease.lease_id,
                        "reason": f"COMMIT_CPU_CAP_EXCEEDED: actual={cpu_used:.6f}h + other={other_cpu:.6f}h > cap={auth.max_cpu_hours:.6f}h",
                        "verified_step_count": False,
                        "actual_steps": r_steps,
                        "actual_cpu_h": max(cpu_used, r_cpu),
                    },
                    prev_hash=tip,
                    current_count=len(records),
                )
                lease.closed = True
                raise GradientAuthorizationError(
                    f"CPU-h cap exceeded at COMMIT for {lease.path_id!r}: {other_cpu + cpu_used:.6f}h > cap={auth.max_cpu_hours:.6f}h"
                )
            entry = self._append_record_unlocked(
                {
                    "event": "COMMIT",
                    "path_id": lease.path_id,
                    "lease_id": lease.lease_id,
                    "actual_steps": a_steps,
                    "actual_cpu_h": cpu_used,
                },
                prev_hash=tip,
                current_count=len(records),
            )
            lease.closed = True
            records.append(entry)
            return self._summarize_unlocked(records, lease.path_id, str(entry["entry_sha256"]))

    def abort_lease(
        self,
        lease: ActiveLease,
        reason: str,
        verified_step_count: bool = False,
        actual_cpu_h: Optional[float] = None,
    ) -> LedgerSummary:
        """Close a failed lease conservatively (unverified failures charge 100% steps & max(actual, reserved) CPU)."""
        with self._exclusive_file_lock():
            records, tip = self._read_and_verify_records_unlocked()
            r_steps, r_cpu = self._find_open_lease_unlocked(records, lease.path_id, lease.lease_id)
            cpu_used = max(float(lease.elapsed_cpu_h if actual_cpu_h is None else actual_cpu_h), 0.0)
            a_steps = int(lease.executed_steps) if verified_step_count else r_steps
            if a_steps < 0 or a_steps > r_steps:
                raise GradientAuthorizationError(f"invalid ABORT step count {a_steps} > reserved {r_steps}")
            charged_cpu = cpu_used if verified_step_count else max(cpu_used, r_cpu)
            entry = self._append_record_unlocked(
                {
                    "event": "ABORT",
                    "path_id": lease.path_id,
                    "lease_id": lease.lease_id,
                    "reason": str(reason)[:240],
                    "verified_step_count": bool(verified_step_count),
                    "actual_steps": a_steps,
                    "actual_cpu_h": charged_cpu,
                },
                prev_hash=tip,
                current_count=len(records),
            )
            lease.closed = True
            records.append(entry)
            return self._summarize_unlocked(records, lease.path_id, str(entry["entry_sha256"]))

    def reconcile_crashed_lease(self, path_id: str, lease_id: str, reason: str = "process_killed") -> LedgerSummary:
        """Explicitly mark an orphaned OPEN lease as CRASHED_CHARGED_FULL (validates OPEN before writing!)."""
        with self._exclusive_file_lock():
            records, tip = self._read_and_verify_records_unlocked()
            self._find_open_lease_unlocked(records, path_id, lease_id)
            entry = self._append_record_unlocked(
                {
                    "event": "CRASHED_CHARGED_FULL",
                    "path_id": path_id,
                    "lease_id": lease_id,
                    "reason": str(reason)[:240],
                },
                prev_hash=tip,
                current_count=len(records),
            )
            records.append(entry)
            return self._summarize_unlocked(records, path_id, str(entry["entry_sha256"]))

    @contextmanager
    def execution_lease(
        self,
        path_id: str,
        reserved_steps: int,
        reserved_cpu_h: float,
        run_kind: str = "ROOT",
        root_seed: Optional[int] = None,
    ) -> Iterator[ActiveLease]:
        """Context manager: pre-commits RESERVE, unlocks live authority, and commits/aborts + relocks on exit."""
        global _AUTHORITY_LOCKED, _ACTIVE_LEASE
        if not is_authority_locked():
            raise GradientAuthorizationError("nested gradient authority leases are forbidden")
        lease = self.reserve_lease(
            path_id=path_id,
            reserved_steps=reserved_steps,
            reserved_cpu_h=reserved_cpu_h,
            run_kind=run_kind,
            root_seed=root_seed,
        )
        _ACTIVE_LEASE = lease
        _AUTHORITY_LOCKED = False
        try:
            yield lease
        except BaseException as exc:
            # Conservative abort: charge full reserved budget on unexpected/interrupted failure
            if not lease.closed:
                self.abort_lease(lease, reason=f"{type(exc).__name__}: {exc}", verified_step_count=False)
            raise
        else:
            if not lease.closed:
                self.commit_lease(lease)
        finally:
            lease.closed = True
            _ACTIVE_LEASE = None
            _AUTHORITY_LOCKED = True
