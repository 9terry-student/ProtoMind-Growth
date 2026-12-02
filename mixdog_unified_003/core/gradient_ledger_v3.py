from __future__ import annotations

"""Hardened Process-Immutable Gradient Authority Ledger v3 for UFR-003 (G-MIXDOG-04).

Inherits ALL UFR-001/UFR-002 safety invariants AND resolves all UFR-002 post-audit P3 items:
1. COMMIT records anchor actual artifact hashes (`root_json_sha256`, `checkpoint_sha256`) directly
   inside the cryptographic SHA-256 hash chain!
2. Strict LF (`newline="\\n"`) canonical serialization for ledger, anchor, approval snapshot, and
   helper JSON writers so hashes are OS and git `core.autocrlf` independent.
3. Explicit `archive_approval_snapshot()` saves the exact approved registration JSON text matching
   `registration_sha256` recorded in RESERVE leases.
4. Zero inheritance from G-MIXDOG-01 / G-MIXDOG-02 / G-MIXDOG-03 (strictly `PENDING_USER_APPROVAL`).
"""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
import uuid
from typing import Dict, Iterator, List, Optional, Tuple


class GradientAuthorizationError(RuntimeError):
    """Raised whenever unauthorized, unreserved, corrupted, or over-budget gradient execution is attempted."""


_AUTHORITY_LOCKED: bool = True
_ACTIVE_LEASE: Optional["ActiveLease"] = None


def is_authority_locked() -> bool:
    return bool(_AUTHORITY_LOCKED)


def get_active_lease() -> Optional["ActiveLease"]:
    return _ACTIVE_LEASE


def canonical_json(obj: Dict[str, object]) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def atomic_write_lf_json(path: Path, obj: Dict[str, object]) -> str:
    """Atomically write LF-normalized canonical JSON and return its SHA-256 hex digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    data = payload.encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


GENESIS_HASH = "0" * 64
VALID_RUN_KINDS = ("SMOKE", "ROOT", "RESERVE")
PROTECTED_CONFIRMATION_SEEDS = frozenset({
    63083277394004022,
    7917379207594146228,
    824433268663013618,
    2911887205455775606,
    5054589877160319998,
})


@dataclass(frozen=True)
class PathAuthorization:
    path_id: str
    approval_state: str
    max_total_steps: int
    max_cpu_hours: float
    max_steps_per_model: int
    registration_sha256: str
    protected_seeds_allowed: bool = False
    allowed_root_seeds: Optional[Tuple[int, ...]] = None
    allowed_smoke_seeds: Optional[Tuple[int, ...]] = None


@dataclass(frozen=True)
class LedgerSummary:
    path_id: str
    record_count: int
    committed_steps: int
    aborted_or_crashed_steps: int
    open_reserved_steps: int
    total_charged_steps: int
    committed_cpu_h: float
    aborted_or_crashed_cpu_h: float
    open_reserved_cpu_h: float
    total_charged_cpu_h: float
    external_precompute_cpu_h: float
    external_precompute_wall_sec: float
    open_lease_ids: Tuple[str, ...]
    tip_sha256: str

    @property
    def total_combined_cpu_h(self) -> float:
        return float(self.total_charged_cpu_h + self.external_precompute_cpu_h)


class ActiveLease:
    def __init__(
        self,
        lease_id: str,
        path_id: str,
        reserved_steps: int,
        reserved_cpu_h: float,
        run_kind: str,
        root_seed: Optional[int],
        max_steps_per_model: int,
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
        self.artifact_hashes: Dict[str, str] = {}
        self.closed: bool = False
        self._t_cpu0: float = time.process_time()

    @property
    def elapsed_cpu_h(self) -> float:
        return max(0.0, (time.process_time() - self._t_cpu0) / 3600.0)

    def attach_artifact_hashes(self, hashes: Dict[str, str]) -> None:
        """Attach verified artifact SHA-256 digests to be anchored in the COMMIT ledger entry."""
        if self.closed:
            raise GradientAuthorizationError("cannot attach artifact hashes to closed lease")
        for k, v in hashes.items():
            self.artifact_hashes[str(k)] = str(v)

    def consume_step(self, model_tag: str = "model") -> int:
        if self.closed or _AUTHORITY_LOCKED or _ACTIVE_LEASE is not self:
            raise GradientAuthorizationError(f"gradient execution denied for {model_tag}: lease inactive")
        if self.executed_steps + 1 > self.reserved_steps:
            raise GradientAuthorizationError(
                f"lease step reservation exceeded for {model_tag}: {self.executed_steps + 1} > {self.reserved_steps}"
            )
        cur_cpu = self.elapsed_cpu_h
        if cur_cpu > self.reserved_cpu_h + 1e-12 or cur_cpu > self.remaining_cpu_cap_h + 1e-12:
            raise GradientAuthorizationError(f"CPU-h cap exceeded mid-lease for {model_tag}: {cur_cpu:.6f}h")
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


class GradientAuthorityLedgerV3:
    """Hash-chained pre-commit authority ledger v3 with COMMIT artifact-hash anchoring & LF stability."""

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
                os.write(fd, f"pid={os.getpid()} ts={datetime.now(timezone.utc).isoformat()}\n".encode("utf-8"))
                os.fsync(fd)
                os.close(fd)
                fd = None
                break
            except FileExistsError:
                try:
                    age = time.time() - self.lock_path.stat().st_mtime
                except FileNotFoundError:
                    continue
                if age > self.stale_lock_sec:
                    raise GradientAuthorizationError(f"stale ledger lock detected ({self.lock_path})")
                if time.monotonic() >= deadline:
                    raise GradientAuthorizationError(f"could not acquire exclusive ledger lock {self.lock_path}")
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

    @staticmethod
    def _parse_seed_spec(spec: object) -> Optional[Tuple[int, ...]]:
        if spec is None:
            return None
        if isinstance(spec, int):
            return (int(spec),)
        if isinstance(spec, list):
            return tuple(int(x) for x in spec)
        if isinstance(spec, str) and "-" in spec:
            lo_s, hi_s = spec.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if hi >= lo and (hi - lo) <= 10000:
                return tuple(range(lo, hi + 1))
        raise GradientAuthorizationError(f"invalid seed specification in registration: {spec!r}")

    def _read_normalized_registration_text(self) -> str:
        if not self.registration_path.exists():
            raise GradientAuthorizationError(f"registration file missing: {self.registration_path}")
        return self.registration_path.read_text(encoding="utf-8").replace("\r\n", "\n")

    def archive_approval_snapshot(self, path_id: str, snapshot_dir: Path) -> Tuple[Path, str]:
        """Persist exact LF-normalized approved registration JSON matching RESERVE registration_sha256."""
        raw = self._read_normalized_registration_text()
        auth = self.load_path_authorization(path_id)
        if auth.approval_state != "APPROVED":
            raise GradientAuthorizationError(f"cannot archive approval snapshot when state={auth.approval_state!r}")
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        out = snapshot_dir / f"{path_id}_APPROVED_REGISTRATION_SNAPSHOT_{auth.registration_sha256[:12]}.json"
        data = raw.encode("utf-8")
        tmp = out.with_suffix(".json.tmp")
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out)
        return out, auth.registration_sha256

    def load_path_authorization(self, path_id: str) -> PathAuthorization:
        raw = self._read_normalized_registration_text()
        try:
            doc = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise GradientAuthorizationError(f"corrupted registration JSON: {exc}") from exc
        reg_sha = sha256_text(raw)
        for entry in doc.get("registered_paths", []):
            if entry.get("path_id") == path_id:
                state = str(entry.get("approval_state", "UNKNOWN"))
                if state == "APPROVED":
                    for req_k in ("approved_total_steps_cap", "approved_cpu_hours_cap", "approved_step_cap_per_model"):
                        if req_k not in entry:
                            raise GradientAuthorizationError(
                                f"APPROVED path {path_id!r} missing mandatory cap field {req_k!r}"
                            )
                    max_steps = int(entry["approved_total_steps_cap"])
                    max_cpu = float(entry["approved_cpu_hours_cap"])
                    max_per_model = int(entry["approved_step_cap_per_model"])
                else:
                    max_steps = int(entry.get("proposed_total_steps_cap", 0))
                    max_cpu = float(entry.get("proposed_cpu_hours_cap", 0.0))
                    max_per_model = int(entry.get("proposed_step_cap_per_model", 0))
                prot_allowed = bool(entry.get("protected_seeds_allowed", False))
                allowed_roots = self._parse_seed_spec(entry.get("approved_dev_seeds", entry.get("proposed_dev_seeds")))
                allowed_smokes = self._parse_seed_spec(
                    entry.get("approved_smoke_seed_non_reporting", entry.get("proposed_smoke_seed_non_reporting"))
                )
                return PathAuthorization(
                    path_id=path_id,
                    approval_state=state,
                    max_total_steps=max_steps,
                    max_cpu_hours=max_cpu,
                    max_steps_per_model=max_per_model,
                    registration_sha256=reg_sha,
                    protected_seeds_allowed=prot_allowed,
                    allowed_root_seeds=allowed_roots,
                    allowed_smoke_seeds=allowed_smokes,
                )
        raise GradientAuthorizationError(f"unregistered gradient path: {path_id!r}")

    def _write_anchor_unlocked(self, record_count: int, tip_hash: str) -> None:
        tmp = self.anchor_path.with_suffix(".anchor.json.tmp")
        payload = (canonical_json({"record_count": int(record_count), "tip_sha256": str(tip_hash)}) + "\n").encode("utf-8")
        with tmp.open("wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.anchor_path)

    def _read_and_verify_records_unlocked(self) -> Tuple[List[Dict[str, object]], str]:
        anchor_exists = self.anchor_path.exists()
        ledger_exists = self.ledger_path.exists()
        if not ledger_exists:
            if anchor_exists:
                raise GradientAuthorizationError(f"ledger deletion detected: {self.ledger_path} missing while anchor exists")
            return [], GENESIS_HASH

        raw_lines = self.ledger_path.read_text(encoding="utf-8").splitlines()
        records: List[Dict[str, object]] = []
        prev_hash = GENESIS_HASH
        for idx, line in enumerate(raw_lines, start=1):
            if not line.strip():
                raise GradientAuthorizationError(f"blank/corrupted line at ledger line {idx}")
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise GradientAuthorizationError(f"corrupted JSON at ledger line {idx}: {exc}") from exc
            if rec.get("prev_sha256") != prev_hash:
                raise GradientAuthorizationError(f"ledger hash chain broken at line {idx}")
            stored_hash = rec.get("entry_sha256")
            check_obj = {k: v for k, v in rec.items() if k != "entry_sha256"}
            if sha256_text(canonical_json(check_obj)) != stored_hash:
                raise GradientAuthorizationError(f"ledger entry tamper detected at line {idx}")
            prev_hash = str(stored_hash)
            records.append(rec)

        if records:
            if not anchor_exists:
                raise GradientAuthorizationError(f"ledger anchor missing for non-empty ledger {self.ledger_path}")
            try:
                anchor = json.loads(self.anchor_path.read_text(encoding="utf-8"))
                a_cnt = int(anchor["record_count"])
                a_tip = str(anchor["tip_sha256"])
            except Exception as exc:
                raise GradientAuthorizationError(f"corrupted ledger anchor: {exc}") from exc
            if len(records) == a_cnt and prev_hash == a_tip:
                pass
            elif len(records) == a_cnt + 1 and str(records[-1].get("prev_sha256")) == a_tip:
                self._write_anchor_unlocked(record_count=len(records), tip_hash=prev_hash)
            else:
                raise GradientAuthorizationError(
                    f"ledger truncation/tamper detected: ledger has {len(records)} vs anchor {a_cnt}"
                )
        return records, prev_hash

    def _append_record_unlocked(self, body: Dict[str, object], prev_hash: str, current_count: int) -> Dict[str, object]:
        entry = {
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "pid": os.getpid(),
            "prev_sha256": prev_hash,
            **body,
        }
        entry_hash = sha256_text(canonical_json(entry))
        entry["entry_sha256"] = entry_hash
        line = (canonical_json(entry) + "\n").encode("utf-8")
        with self.ledger_path.open("ab") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        self._write_anchor_unlocked(record_count=current_count + 1, tip_hash=entry_hash)
        return entry

    def _summarize_unlocked(self, records: List[Dict[str, object]], path_id: str, tip: str) -> LedgerSummary:
        open_leases: Dict[str, Tuple[int, float]] = {}
        committed_steps = 0
        aborted_steps = 0
        committed_cpu = 0.0
        aborted_cpu = 0.0
        ext_cpu = 0.0
        ext_wall = 0.0
        for rec in records:
            if rec.get("path_id") != path_id:
                continue
            ev = str(rec.get("event"))
            if ev == "EXTERNAL_PRECOMPUTE":
                ext_cpu += float(rec.get("cpu_h", 0.0))
                ext_wall += float(rec.get("wall_sec", 0.0))
            elif ev == "RESERVE":
                open_leases[str(rec["lease_id"])] = (int(rec["reserved_steps"]), float(rec["reserved_cpu_h"]))
            elif ev == "COMMIT":
                lid = str(rec["lease_id"])
                open_leases.pop(lid, None)
                committed_steps += int(rec["actual_steps"])
                committed_cpu += float(rec["actual_cpu_h"])
            elif ev in ("ABORT", "CRASHED_CHARGED_FULL"):
                lid = str(rec["lease_id"])
                open_leases.pop(lid, None)
                aborted_steps += int(rec["actual_steps"])
                aborted_cpu += float(rec["actual_cpu_h"])

        open_steps = sum(v[0] for v in open_leases.values())
        open_cpu = sum(v[1] for v in open_leases.values())
        return LedgerSummary(
            path_id=path_id,
            record_count=len(records),
            committed_steps=committed_steps,
            aborted_or_crashed_steps=aborted_steps,
            open_reserved_steps=open_steps,
            total_charged_steps=committed_steps + aborted_steps + open_steps,
            committed_cpu_h=committed_cpu,
            aborted_or_crashed_cpu_h=aborted_cpu,
            open_reserved_cpu_h=open_cpu,
            total_charged_cpu_h=committed_cpu + aborted_cpu + open_cpu,
            external_precompute_cpu_h=ext_cpu,
            external_precompute_wall_sec=ext_wall,
            open_lease_ids=tuple(sorted(open_leases.keys())),
            tip_sha256=tip,
        )

    def inspect_summary(self, path_id: str) -> LedgerSummary:
        with self._exclusive_file_lock():
            records, tip = self._read_and_verify_records_unlocked()
            return self._summarize_unlocked(records, path_id, tip)

    def committed_roots(self, path_id: str) -> Dict[int, Dict[str, object]]:
        """Return committed ROOT seeds with actual_steps, per_model_steps, and anchored artifact_hashes."""
        with self._exclusive_file_lock():
            records, _ = self._read_and_verify_records_unlocked()
            reserve_seed: Dict[str, int] = {}
            out: Dict[int, Dict[str, object]] = {}
            for rec in records:
                if rec.get("path_id") != path_id:
                    continue
                ev = str(rec.get("event"))
                if ev == "RESERVE" and rec.get("run_kind") == "ROOT" and rec.get("root_seed") is not None:
                    reserve_seed[str(rec["lease_id"])] = int(rec["root_seed"])
                elif ev == "COMMIT":
                    lid = str(rec["lease_id"])
                    if lid in reserve_seed:
                        out[reserve_seed[lid]] = {
                            "lease_id": lid,
                            "actual_steps": int(rec["actual_steps"]),
                            "per_model_steps": dict(rec.get("per_model_steps", {})),
                            "artifact_hashes": dict(rec.get("artifact_hashes", {})),
                        }
            return out

    def record_external_precompute(
        self,
        path_id: str,
        stage: str,
        cpu_h: float,
        wall_sec: float,
        details: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        if cpu_h < 0.0 or wall_sec < 0.0:
            raise GradientAuthorizationError("external precompute cpu_h and wall_sec must be >= 0")
        with self._exclusive_file_lock():
            auth = self.load_path_authorization(path_id)
            records, tip = self._read_and_verify_records_unlocked()
            summary = self._summarize_unlocked(records, path_id, tip)
            if auth.max_cpu_hours > 0.0 and summary.total_combined_cpu_h + float(cpu_h) > auth.max_cpu_hours + 1e-9:
                raise GradientAuthorizationError(
                    f"combined CPU cap exceeded by EXTERNAL_PRECOMPUTE ({stage}): "
                    f"{summary.total_combined_cpu_h:.6f} + {cpu_h:.6f} > {auth.max_cpu_hours:.6f}"
                )
            return self._append_record_unlocked(
                {
                    "event": "EXTERNAL_PRECOMPUTE",
                    "path_id": path_id,
                    "stage": str(stage),
                    "cpu_h": float(cpu_h),
                    "wall_sec": float(wall_sec),
                    "details": details or {},
                },
                prev_hash=tip,
                current_count=len(records),
            )

    def reserve_lease(
        self,
        path_id: str,
        reserved_steps: int,
        reserved_cpu_h: float,
        run_kind: str = "ROOT",
        root_seed: Optional[int] = None,
    ) -> ActiveLease:
        if reserved_steps <= 0 or reserved_cpu_h <= 0.0:
            raise GradientAuthorizationError("reserved_steps and reserved_cpu_h must be > 0")
        if run_kind not in VALID_RUN_KINDS:
            raise GradientAuthorizationError(f"invalid run_kind {run_kind!r}; expected one of {VALID_RUN_KINDS}")
        with self._exclusive_file_lock():
            auth = self.load_path_authorization(path_id)
            if auth.approval_state != "APPROVED":
                raise GradientAuthorizationError(
                    f"gradient path {path_id!r} denied: approval_state={auth.approval_state!r} != 'APPROVED'"
                )
            if root_seed is not None:
                seed_int = int(root_seed)
                if (not auth.protected_seeds_allowed) and (seed_int in PROTECTED_CONFIRMATION_SEEDS):
                    raise GradientAuthorizationError(
                        f"protected confirmation seed {seed_int} is strictly prohibited for {path_id!r}"
                    )
                if run_kind == "ROOT" and auth.allowed_root_seeds is not None and seed_int not in auth.allowed_root_seeds:
                    raise GradientAuthorizationError(
                        f"ROOT seed {seed_int} outside registered allowed_root_seeds for {path_id!r}"
                    )
                if run_kind == "SMOKE" and auth.allowed_smoke_seeds is not None and seed_int not in auth.allowed_smoke_seeds:
                    raise GradientAuthorizationError(
                        f"SMOKE seed {seed_int} outside registered allowed_smoke_seeds for {path_id!r}"
                    )
            records, tip = self._read_and_verify_records_unlocked()
            for rec in records:
                if rec.get("path_id") == path_id and rec.get("event") == "RESERVE":
                    if int(rec.get("registered_max_total_steps", auth.max_total_steps)) != auth.max_total_steps:
                        raise GradientAuthorizationError("registration step cap mismatch vs historical ledger")
                    if abs(float(rec.get("registered_max_cpu_h", auth.max_cpu_hours)) - auth.max_cpu_hours) > 1e-9:
                        raise GradientAuthorizationError("registration CPU cap mismatch vs historical ledger")
                    if int(rec.get("registered_max_steps_per_model", auth.max_steps_per_model)) != auth.max_steps_per_model:
                        raise GradientAuthorizationError("registration per-model step cap mismatch vs historical ledger")

            if run_kind == "ROOT" and root_seed is not None:
                seed_by_lease = {
                    str(r["lease_id"]): int(r["root_seed"])
                    for r in records
                    if r.get("path_id") == path_id and r.get("event") == "RESERVE" and r.get("run_kind") == "ROOT" and r.get("root_seed") is not None
                }
                closed_events = {
                    str(r["lease_id"]): str(r.get("event"))
                    for r in records
                    if r.get("path_id") == path_id and r.get("event") in ("COMMIT", "ABORT", "CRASHED_CHARGED_FULL")
                }
                for lid, sd in seed_by_lease.items():
                    if sd != int(root_seed):
                        continue
                    ev = closed_events.get(lid)
                    if ev == "COMMIT":
                        raise GradientAuthorizationError(f"duplicate ROOT seed {root_seed} already committed ({lid})")
                    if ev is None:
                        raise GradientAuthorizationError(f"duplicate ROOT seed {root_seed} has OPEN lease ({lid})")

            summary = self._summarize_unlocked(records, path_id, tip)
            if summary.total_charged_steps + reserved_steps > auth.max_total_steps:
                raise GradientAuthorizationError(
                    f"step cap exceeded: {summary.total_charged_steps} + {reserved_steps} > {auth.max_total_steps}"
                )
            if summary.total_combined_cpu_h + reserved_cpu_h > auth.max_cpu_hours + 1e-9:
                raise GradientAuthorizationError(
                    f"combined CPU cap exceeded: {summary.total_combined_cpu_h:.4f} + {reserved_cpu_h:.4f} > {auth.max_cpu_hours:.4f}"
                )

            lease_id = f"{path_id}_{run_kind}_{uuid.uuid4().hex[:12]}"
            self._append_record_unlocked(
                {
                    "event": "RESERVE",
                    "lease_id": lease_id,
                    "path_id": path_id,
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
            rem_cpu = max(0.0, auth.max_cpu_hours - summary.total_combined_cpu_h)
            return ActiveLease(
                lease_id=lease_id,
                path_id=path_id,
                reserved_steps=reserved_steps,
                reserved_cpu_h=reserved_cpu_h,
                run_kind=run_kind,
                root_seed=root_seed,
                max_steps_per_model=auth.max_steps_per_model,
                remaining_cpu_cap_h=rem_cpu,
            )

    def _validate_open_lease_unlocked(
        self, records: List[Dict[str, object]], path_id: str, lease_id: str
    ) -> Tuple[int, float]:
        reserved: Optional[Tuple[int, float]] = None
        for rec in records:
            if rec.get("path_id") == path_id and rec.get("lease_id") == lease_id:
                ev = str(rec.get("event"))
                if ev == "RESERVE":
                    reserved = (int(rec["reserved_steps"]), float(rec["reserved_cpu_h"]))
                elif ev in ("COMMIT", "ABORT", "CRASHED_CHARGED_FULL"):
                    raise GradientAuthorizationError(f"lease {lease_id!r} is already closed ({ev})")
        if reserved is None:
            raise GradientAuthorizationError(f"unknown lease_id {lease_id!r}")
        return reserved

    def commit_lease(self, lease: ActiveLease) -> LedgerSummary:
        if lease.closed:
            raise GradientAuthorizationError(f"lease {lease.lease_id!r} already closed")
        actual_cpu = lease.elapsed_cpu_h
        with self._exclusive_file_lock():
            auth = self.load_path_authorization(lease.path_id)
            records, tip = self._read_and_verify_records_unlocked()
            r_steps, r_cpu = self._validate_open_lease_unlocked(records, lease.path_id, lease.lease_id)
            if lease.executed_steps < 0 or lease.executed_steps > r_steps:
                raise GradientAuthorizationError("commit executed_steps out of bounds")
            if actual_cpu > r_cpu + 1e-9:
                raise GradientAuthorizationError(f"commit CPU {actual_cpu:.6f}h > reserved {r_cpu:.6f}h")
            pre = self._summarize_unlocked(records, lease.path_id, tip)
            if (pre.total_combined_cpu_h - r_cpu) + actual_cpu > auth.max_cpu_hours + 1e-9:
                raise GradientAuthorizationError("commit exceeds combined path CPU cap")
            entry = self._append_record_unlocked(
                {
                    "event": "COMMIT",
                    "lease_id": lease.lease_id,
                    "path_id": lease.path_id,
                    "actual_steps": int(lease.executed_steps),
                    "actual_cpu_h": float(actual_cpu),
                    "per_model_steps": dict(lease.per_model_steps),
                    "artifact_hashes": dict(lease.artifact_hashes),
                },
                prev_hash=tip,
                current_count=len(records),
            )
            lease.closed = True
            return self._summarize_unlocked(records + [entry], lease.path_id, str(entry["entry_sha256"]))

    def abort_lease(self, lease: ActiveLease, reason: str, verified_step_count: bool = False) -> LedgerSummary:
        if lease.closed:
            raise GradientAuthorizationError(f"lease {lease.lease_id!r} already closed")
        actual_cpu = lease.elapsed_cpu_h
        with self._exclusive_file_lock():
            records, tip = self._read_and_verify_records_unlocked()
            r_steps, r_cpu = self._validate_open_lease_unlocked(records, lease.path_id, lease.lease_id)
            charged_steps = int(lease.executed_steps) if verified_step_count else r_steps
            charged_cpu = float(actual_cpu) if verified_step_count else max(float(actual_cpu), r_cpu)
            entry = self._append_record_unlocked(
                {
                    "event": "ABORT",
                    "lease_id": lease.lease_id,
                    "path_id": lease.path_id,
                    "actual_steps": charged_steps,
                    "actual_cpu_h": charged_cpu,
                    "verified_step_count": bool(verified_step_count),
                    "reason": str(reason)[:300],
                },
                prev_hash=tip,
                current_count=len(records),
            )
            lease.closed = True
            return self._summarize_unlocked(records + [entry], lease.path_id, str(entry["entry_sha256"]))

    def reconcile_crashed_lease(self, path_id: str, lease_id: str, reason: str = "manual_crash_reconcile") -> LedgerSummary:
        with self._exclusive_file_lock():
            records, tip = self._read_and_verify_records_unlocked()
            r_steps, r_cpu = self._validate_open_lease_unlocked(records, path_id, lease_id)
            entry = self._append_record_unlocked(
                {
                    "event": "CRASHED_CHARGED_FULL",
                    "lease_id": lease_id,
                    "path_id": path_id,
                    "actual_steps": r_steps,
                    "actual_cpu_h": r_cpu,
                    "reason": str(reason)[:300],
                },
                prev_hash=tip,
                current_count=len(records),
            )
            return self._summarize_unlocked(records + [entry], path_id, str(entry["entry_sha256"]))

    @contextmanager
    def execution_lease(
        self,
        path_id: str,
        reserved_steps: int,
        reserved_cpu_h: float,
        run_kind: str = "ROOT",
        root_seed: Optional[int] = None,
    ) -> Iterator[ActiveLease]:
        global _AUTHORITY_LOCKED, _ACTIVE_LEASE
        if not _AUTHORITY_LOCKED or _ACTIVE_LEASE is not None:
            raise GradientAuthorizationError("nested or concurrent in-process gradient leases are prohibited")
        lease = self.reserve_lease(path_id, reserved_steps, reserved_cpu_h, run_kind=run_kind, root_seed=root_seed)
        _ACTIVE_LEASE = lease
        _AUTHORITY_LOCKED = False
        try:
            yield lease
        except BaseException as exc:
            _AUTHORITY_LOCKED = True
            _ACTIVE_LEASE = None
            if not lease.closed:
                self.abort_lease(lease, reason=f"{type(exc).__name__}: {exc}", verified_step_count=False)
            raise
        else:
            _AUTHORITY_LOCKED = True
            _ACTIVE_LEASE = None
            if not lease.closed:
                self.commit_lease(lease)
