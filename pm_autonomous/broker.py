"""Platform-independent Resource Broker supporting 30:70 ContraMamba:ProtoMind fairness,
idle borrowing, reservation floors, dead-owner child-process checks, remote duplicate prevention,
and strict separation of OBSERVED vs SIMULATED telemetry.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sqlite3
import time
import uuid
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .adapters.base import PlatformAdapter, ProcessInfo
from .core import canonical, once_write_json

DEFAULT_WEIGHTS: Dict[str, float] = {"mechanism": 30.0, "prototype": 70.0}


def choose_project_share(
    usage: Dict[str, Optional[float]],
    demand: Dict[str, Optional[bool]],
    *,
    weights: Optional[Dict[str, float]] = None,
    reserved: Optional[Dict[str, float]] = None,
    idle_borrowing: bool = True,
    window_capacity: Optional[float] = None,
) -> Tuple[Optional[str], str]:
    """Choose next eligible consumer under weighted fairness + idle borrowing.

    Rules:
    - Unknown usage or demand (`None`) NEVER coerces to `0`. Fails closed with `(None, 'UNKNOWN_TELEMETRY')`.
    - Active demanding consumers are ordered by `usage[k] / weights[k]` (30:70 default).
    - If one consumer has `demand == False` and `idle_borrowing=True`, the other demanding consumer
      may borrow the idle share.
    """
    w = weights or DEFAULT_WEIGHTS
    if any(usage.get(k) is None or demand.get(k) is None for k in w):
        return None, "UNKNOWN_TELEMETRY"

    eligible = [k for k in w if demand[k]]
    if not eligible:
        return None, "NO_ACTIVE_DEMAND"

    res = reserved or {}
    if len(eligible) == 1:
        sole = eligible[0]
        if idle_borrowing:
            return sole, "IDLE_BORROWED" if any(not demand[k] for k in w if k != sole) else "SOLE_ELIGIBLE"
        total_cap = float(window_capacity) if window_capacity is not None else sum(w.values())
        other_res = sum(float(res.get(k, 0.0)) for k in w if k != sole)
        max_allowed = total_cap - other_res
        if float(usage[sole]) >= max_allowed:  # type: ignore[arg-type]
            return None, "RESERVED_CAPACITY_HELD"
        return sole, "WITHIN_NON_BORROWED_CAP"

    chosen = min(eligible, key=lambda k: float(usage[k]) / float(w[k]))  # type: ignore[arg-type]
    return chosen, "WEIGHTED_FAIR_30_70"


@dataclass(frozen=True)
class BrokerDecision:
    allowed: bool
    reason: str
    lease_id: Optional[str] = None
    share_policy: Optional[str] = None


class ResourceBroker:
    """SQLite-backed mutual-exclusion lease & weighted accounting broker."""

    def __init__(self, db_path: str | Path, adapter: PlatformAdapter, *, custody=False) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.adapter = adapter
        self.db = sqlite3.connect(self.db_path, timeout=0.25 if custody else 30, isolation_level=None)
        if custody and self.db.execute("PRAGMA journal_mode=PERSIST").fetchone() != ("persist",):
            self.db.close()
            raise RuntimeError("INTEGRITY_FAILURE: protected broker journal mode")
        self._init_schema(custody=custody)

    def _init_schema(self, *, custody=False) -> None:
        self.db.executescript(
            ("" if custody else "PRAGMA journal_mode=WAL;") + """
            PRAGMA synchronous=FULL;
            CREATE TABLE IF NOT EXISTS leases(
                id TEXT PRIMARY KEY,
                resource TEXT NOT NULL,
                project TEXT NOT NULL,
                agent_id TEXT NOT NULL,
                state TEXT NOT NULL,
                created REAL NOT NULL,
                expiry REAL NOT NULL,
                unit TEXT NOT NULL,
                estimate REAL NOT NULL,
                actual REAL,
                telemetry_mode TEXT NOT NULL,
                owner_meta TEXT NOT NULL,
                observation TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS lease_events(
                seq INTEGER PRIMARY KEY,
                ts REAL NOT NULL,
                event TEXT NOT NULL,
                telemetry_mode TEXT NOT NULL,
                payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS reservations(
                resource TEXT NOT NULL,
                project TEXT NOT NULL,
                reserved_units REAL NOT NULL,
                PRIMARY KEY(resource, project)
            );
            CREATE TABLE IF NOT EXISTS remote_intents(
                intent_key TEXT PRIMARY KEY,
                resource TEXT NOT NULL,
                agent_id TEXT NOT NULL,
                kernel_ref TEXT NOT NULL,
                status TEXT NOT NULL,
                created REAL NOT NULL,
                payload TEXT NOT NULL
            );
            """
        )

    @classmethod
    def readonly(cls, path: Path):
        broker = cls.__new__(cls)
        broker.db = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True, isolation_level=None)
        return broker

    def close(self) -> None:
        self.db.close()

    def set_reservation(self, resource: str, project: str, reserved_units: float) -> None:
        self.db.execute(
            "INSERT INTO reservations(resource, project, reserved_units) VALUES(?,?,?) "
            "ON CONFLICT(resource, project) DO UPDATE SET reserved_units=excluded.reserved_units",
            (resource, project, float(reserved_units)),
        )

    def get_reservations(self, resource: str) -> Dict[str, float]:
        return {
            proj: float(units)
            for proj, units in self.db.execute(
                "SELECT project, reserved_units FROM reservations WHERE resource=?",
                (resource,),
            )
        }

    def observed_usage_by_project(
        self, resource: str, *, telemetry_mode: str = "OBSERVED"
    ) -> Dict[str, float]:
        """Sum recorded consumption strictly separated by OBSERVED vs SIMULATED mode."""
        out: Dict[str, float] = {"mechanism": 0.0, "prototype": 0.0}
        rows = self.db.execute(
            "SELECT project, COALESCE(SUM(COALESCE(actual, estimate)), 0.0) "
            "FROM leases WHERE resource=? AND telemetry_mode=? AND state IN ('ACTIVE','RELEASED','RECOVERED_RELEASED') "
            "GROUP BY project",
            (resource, telemetry_mode),
        ).fetchall()
        for proj, total in rows:
            out[proj] = float(total)
        return out

    def acquire(
        self,
        *,
        resource: str,
        observation: Dict[str, Any],
        estimate: float,
        project: str = "prototype",
        agent_id: str = "antigravity",
        ttl: float = 900.0,
        telemetry_mode: str = "OBSERVED",
        pid: Optional[int] = None,
        snapshot: Optional[Dict[int, ProcessInfo]] = None,
        mechanism_demand: Optional[bool] = None,
        mechanism_observed_usage: Optional[float] = None,
        idle_borrowing: bool = True,
    ) -> str:
        if telemetry_mode not in ("OBSERVED", "SIMULATED"):
            raise ValueError(f"Invalid telemetry_mode: {telemetry_mode}")
        if observation.get("available") is not True:
            raise RuntimeError(f"WAIT_RESOURCE:{resource}:unavailable")

        proc_map = self.adapter.process_snapshot() if snapshot is None else snapshot
        owner_pid = os.getpid() if pid is None else pid
        owner = proc_map.get(owner_pid)
        if owner is None:
            raise RuntimeError("WAIT_RESOURCE:owner identity unavailable")

        unit = "seconds" if resource == "cpu" else "estimated_request"
        owner_meta = {"pid": owner.pid, "ppid": owner.ppid, "born": owner.born}

        self.db.execute("BEGIN IMMEDIATE")
        try:
            now = time.time()
            active = self.db.execute(
                "SELECT id, agent_id, expiry FROM leases WHERE resource=? AND state='ACTIVE'",
                (resource,),
            ).fetchall()
            if active:
                raise RuntimeError(f"WAIT_RESOURCE:active lease:{active[0][0]}")

            # Check weighted 30:70 + idle-borrowing policy when mechanism telemetry is known.
            share_policy = "PM_OBSERVATIONAL_NO_CM_TELEMETRY"
            if mechanism_demand is not None and mechanism_observed_usage is not None:
                pm_usage = self.observed_usage_by_project(resource, telemetry_mode=telemetry_mode).get(
                    "prototype", 0.0
                )
                usage_map: Dict[str, Optional[float]] = {
                    "mechanism": mechanism_observed_usage,
                    "prototype": pm_usage,
                }
                demand_map: Dict[str, Optional[bool]] = {
                    "mechanism": mechanism_demand,
                    "prototype": True,
                }
                chosen, reason = choose_project_share(
                    usage_map,
                    demand_map,
                    reserved=self.get_reservations(resource),
                    idle_borrowing=idle_borrowing,
                )
                share_policy = reason
                if chosen != project:
                    raise RuntimeError(f"WAIT_RESOURCE:fair_share_yield:{chosen}:{reason}")

            lid = uuid.uuid4().hex
            self.db.execute(
                "INSERT INTO leases(id, resource, project, agent_id, state, created, expiry, unit, "
                "estimate, actual, telemetry_mode, owner_meta, observation) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    lid,
                    resource,
                    project,
                    agent_id,
                    "ACTIVE",
                    now,
                    now + ttl,
                    unit,
                    float(estimate),
                    None,
                    telemetry_mode,
                    canonical(owner_meta),
                    canonical({**observation, "share_policy": share_policy}),
                ),
            )
            self.db.execute(
                "INSERT INTO lease_events(ts, event, telemetry_mode, payload) VALUES(?,?,?,?)",
                (
                    now,
                    "ACQUIRE",
                    telemetry_mode,
                    canonical(
                        {
                            "id": lid,
                            "resource": resource,
                            "project": project,
                            "agent_id": agent_id,
                            "owner": owner_meta,
                            "share_policy": share_policy,
                        }
                    ),
                ),
            )
            self.db.execute("COMMIT")
            return lid
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def release(self, lease_id: str, *, actual: Optional[float] = None, telemetry_mode: Optional[str] = None) -> None:
        self.db.execute("BEGIN IMMEDIATE")
        try:
            row = self.db.execute("SELECT state, telemetry_mode FROM leases WHERE id=?", (lease_id,)).fetchone()
            if row is None or row[0] != "ACTIVE":
                self.db.execute("COMMIT")
                return
            mode = telemetry_mode or row[1]
            self.db.execute(
                "UPDATE leases SET state='RELEASED', actual=? WHERE id=? AND state='ACTIVE'",
                (actual, lease_id),
            )
            self.db.execute(
                "INSERT INTO lease_events(ts, event, telemetry_mode, payload) VALUES(?,?,?,?)",
                (time.time(), "RELEASE", mode, canonical({"id": lease_id, "actual": actual})),
            )
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def recover(self, snapshot: Optional[Dict[int, ProcessInfo]] = None, *,
                lease_id: str | None = None, charge_estimate: bool = False) -> List[str]:
        """Recover leases ONLY if owner process AND all of its descendant processes are gone."""
        import json

        proc_map = self.adapter.process_snapshot() if snapshot is None else snapshot
        recovered: List[str] = []
        rows = self.db.execute(
            "SELECT id, owner_meta, telemetry_mode FROM leases WHERE state='ACTIVE' AND (? IS NULL OR id=?)",
            (lease_id, lease_id),
        ).fetchall()
        for lid, meta_raw, mode in rows:
            owner = json.loads(meta_raw)
            pid = int(owner["pid"])
            current = proc_map.get(pid)
            if current and current.born == owner.get("born"):
                continue

            # Check descendant tree: never recover if a child worker is still running.
            descendants = {pid}
            while True:
                found = {p.pid for p in proc_map.values() if p.ppid in descendants}
                if found.issubset(descendants):
                    break
                descendants.update(found)
            if descendants - {pid}:
                continue

            now = time.time()
            self.db.execute("BEGIN IMMEDIATE")
            try:
                updated = self.db.execute(
                    "UPDATE leases SET state='RECOVERED_RELEASED', actual=CASE WHEN ? THEN estimate ELSE actual END "
                    "WHERE id=? AND state='ACTIVE'",
                    (charge_estimate, lid),
                )
                if not updated.rowcount:
                    self.db.execute("COMMIT")
                    continue
                self.db.execute(
                    "INSERT INTO lease_events(ts, event, telemetry_mode, payload) VALUES(?,?,?,?)",
                    (
                        now,
                        "RECOVER_DEAD_OWNER_NO_CHILDREN",
                        mode,
                        canonical({"id": lid, "owner": owner, "observed_at": now}),
                    ),
                )
                self.db.execute("COMMIT")
                recovered.append(lid)
            except BaseException:
                self.db.execute("ROLLBACK")
                raise
        return recovered

    def register_remote_intent(
        self,
        *,
        intent_key: str,
        resource: str,
        agent_id: str,
        kernel_ref: str,
        payload: Dict[str, Any],
        intent_file: Optional[Path] = None,
    ) -> None:
        """Prevent duplicate remote Kaggle/cloud job submission across crashes and agents."""
        self.db.execute("BEGIN IMMEDIATE")
        try:
            existing = self.db.execute(
                "SELECT status, kernel_ref FROM remote_intents WHERE intent_key=?",
                (intent_key,),
            ).fetchone()
            if existing is not None:
                raise RuntimeError(
                    f"DUPLICATE_REMOTE_INTENT:{intent_key}:status={existing[0]}:kernel={existing[1]}"
                )
            if intent_file is not None:
                once_write_json(
                    intent_file,
                    {
                        "intent_key": intent_key,
                        "resource": resource,
                        "agent_id": agent_id,
                        "kernel_ref": kernel_ref,
                        "payload": payload,
                    },
                )
            self.db.execute(
                "INSERT INTO remote_intents(intent_key, resource, agent_id, kernel_ref, status, created, payload) "
                "VALUES(?,?,?,?,?,?,?)",
                (intent_key, resource, agent_id, kernel_ref, "INTENT_REGISTERED", time.time(), canonical(payload)),
            )
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
