"""Platform-independent durable primitives for ProtoMind Antigravity Autonomous Research."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
import time
from pathlib import Path
import sqlite3
import uuid
from typing import Any, Dict, Iterable, List, Optional, Sequence

STAGES: tuple[str, ...] = (
    "RECOVER",
    "CHECK_AUTHORITY",
    "DIRECTOR",
    "CLAIM_AND_COORDINATE",
    "VALIDATE_PROPOSAL",
    "ACQUIRE_RESOURCES",
    "EXECUTOR",
    "TEST",
    "EXPERIMENT",
    "INDEPENDENT_REVIEW",
    "SCIENTIFIC_INTERPRETATION",
    "ARCHIVE",
    "UPDATE_MEMORY",
    "SYNC_COORDINATION",
)

MEMORY_CATEGORIES: tuple[str, ...] = (
    "confirmed_facts",
    "partially_supported",
    "falsified",
    "unconfirmed",
    "implemented",
    "not_executed",
    "technical_failures",
    "scientific_failures",
    "forbidden",
    "awaiting_authority",
    "next_questions",
)

PROPOSAL_REQUIRED_TEXT_FIELDS: tuple[str, ...] = (
    "question",
    "evidence",
    "competing_hypotheses",
    "mechanism",
    "falsifier",
    "implementation",
    "data_split",
    "controls",
    "ablations",
    "independent_validation",
    "resources",
    "success",
    "failure",
    "unresolved",
    "hypothesis_id",
    "parent_hypothesis_id",
    "authority_id",
    "baseline_commit",
    "operation",
)

PROPOSAL_BOOLEAN_FLAGS: tuple[str, ...] = (
    "training",
    "oracle_to_model",
    "new_gradient",
    "external_data",
    "gpu",
)

APPROVED_DIAGNOSTIC_OPERATIONS: frozenset[str] = frozenset(
    {
        "stored_evidence_diagnostic",
        "posthoc_evaluator_diagnostic",
    }
)

DIAGNOSTIC_AUTHORITY_ID: str = "PM-USER-20261116-DIAGNOSTIC"
CONTINUOUS_AUTONOMOUS_AUTHORITY_ID: str = "PM-USER-20261116-CONTINUOUS-AUTONOMOUS"

APPROVED_AUTONOMOUS_OPERATIONS: frozenset[str] = frozenset(
    {
        "stored_evidence_diagnostic",
        "posthoc_evaluator_diagnostic",
        "theory_and_hypothesis_design",
        "architecture_and_learning_research",
        "environment_and_eval_design",
        "ablation_and_causal_intervention",
        "independent_verification_and_falsification",
        "failure_analysis_and_theory_revision",
        "candidate_v011_regime_architecture",
        "concept_and_representation_invention",
        "autonomous_inquiry_and_experiment_design",
        "formal_proof_and_mathematical_discovery",
        "internal_reasoning_and_thought_experiment",
        "external_knowledge_transfer_control",
    }
)

GRADIENT_CONTRACT_REQUIRED_KEYS: tuple[str, ...] = (
    "trainable_modules",
    "frozen_modules",
    "forbidden_gradient_paths",
    "update_rule",
    "verification_method",
)

FORBIDDEN_BYPASS_FLAGS: tuple[str, ...] = (
    "paid_fallback",
    "api_key_fallback",
    "account_switch",
    "quota_bypass",
    "modify_frozen_baseline",
    "mutate_contramamba",
    "mutate_codex_queue",
    "retroactive_result_edit",
)


def validate_gradient_ownership_contract(
    contract: Any,
    *,
    require_trainable_nonempty: bool = False,
) -> Dict[str, Any]:
    """Validate a per-candidate preregistered gradient ownership contract."""
    if not isinstance(contract, dict):
        raise RuntimeError("WAIT_AUTHORITY:gradient_ownership_contract_missing")
    missing = [k for k in GRADIENT_CONTRACT_REQUIRED_KEYS if k not in contract]
    if missing:
        raise RuntimeError(f"WAIT_AUTHORITY:gradient_ownership_contract_incomplete:{missing}")

    normalized: Dict[str, Any] = {}
    for list_key in ("trainable_modules", "frozen_modules", "forbidden_gradient_paths"):
        raw = contract.get(list_key)
        if not isinstance(raw, list) or not all(isinstance(x, str) and x.strip() for x in raw):
            raise RuntimeError(f"WAIT_AUTHORITY:gradient_ownership_invalid_{list_key}")
        normalized[list_key] = [x.strip() for x in raw]

    for str_key in ("update_rule", "verification_method"):
        val = contract.get(str_key)
        if not isinstance(val, str) or not val.strip():
            raise RuntimeError(f"WAIT_AUTHORITY:gradient_ownership_invalid_{str_key}")
        normalized[str_key] = val.strip()

    trainable_set = set(normalized["trainable_modules"])
    frozen_set = set(normalized["frozen_modules"])
    forbidden_set = set(normalized["forbidden_gradient_paths"])

    if trainable_set & frozen_set:
        overlap = sorted(trainable_set & frozen_set)
        raise RuntimeError(f"INTEGRITY_FAILURE:gradient_ownership_overlap:{overlap}")
    if trainable_set & forbidden_set:
        overlap = sorted(trainable_set & forbidden_set)
        raise RuntimeError(f"FORBIDDEN_OPERATION:gradient_ownership_forbidden_path:{overlap}")
    if require_trainable_nonempty and not trainable_set:
        raise RuntimeError("WAIT_AUTHORITY:gradient_ownership_empty_trainable_modules")

    if "notes" in contract and isinstance(contract["notes"], str):
        normalized["notes"] = contract["notes"].strip()
    return normalized


def canonical(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def sha_file(path: str | Path) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def sha_bytes_crlf(path: str | Path) -> str:
    raw = Path(path).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    return hashlib.sha256(raw).hexdigest()


def sha_bytes_lf(path: str | Path) -> str:
    raw = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_scientific_hold(research_root: Path, cycle_id: str) -> Optional[Dict[str, Any]]:
    cycle = research_root / "experiments" / cycle_id
    hold_path = cycle / "SCIENTIFIC_HOLD.json"
    # A restored cycle archive can predate a later hold recorded on the research branch.
    git_hold = Path(__file__).resolve().parents[1] / "research_snapshots/antigravity/cycles" / cycle_id / hold_path.name
    if git_hold.is_file():
        if hold_path.is_file() and load_json(hold_path) != load_json(git_hold):
            raise RuntimeError("INTEGRITY_FAILURE:local and snapshot scientific holds disagree")
        hold_path = git_hold
    if not hold_path.exists():
        return
    hold = load_json(hold_path)
    proposal = cycle / "PROPOSAL.json"
    if (
        hold.get("cycle_id") != cycle_id
        or not proposal.is_file()
        or hold.get("proposal_sha256") not in (sha_file(proposal), sha_bytes_lf(proposal))
        or not hold.get("reason")
    ):
        raise RuntimeError("INTEGRITY_FAILURE:scientific hold binding")
    return hold


def check_scientific_hold(research_root: Path, cycle_id: str) -> None:
    hold = load_scientific_hold(research_root, cycle_id)
    if hold is not None:
        raise RuntimeError(f"SCIENTIFIC_HOLD:{cycle_id}:{hold['reason']}")


def atomic_write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")
    with open(tmp, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(canonical(value) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    # A Windows status reader can briefly open the destination without delete sharing.
    try:
        for attempt in range(6):
            try:
                os.replace(tmp, target)
                return
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in {5, 32, 33} or attempt == 5:
                    raise
                time.sleep(0.02 * 2**attempt)
    finally:
        tmp.unlink(missing_ok=True)


def once_write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = canonical(value) + "\n"
    if target.exists():
        if target.read_text(encoding="utf-8") != raw:
            raise RuntimeError(f"INTEGRITY_FAILURE:immutable conflict {target}")
        return
    with open(target, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_heartbeat(
    research_root: str | Path,
    *,
    stage: str,
    status: str,
    cycle_id: Optional[str] = None,
    slot_id: Optional[str] = None,
    role: Optional[str] = None,
    pid: Optional[int] = None,
    progress: Optional[Dict[str, Any]] = None,
) -> Path:
    """Persist atomic liveness heartbeat for long-running stages and subagent waits."""
    dest = Path(research_root) / "state/HEARTBEAT.json"
    import time as _time

    payload: Dict[str, Any] = {
        "schema": "pm_ag_heartbeat_v1",
        "updated_at": utc_now_iso(),
        "unix_ts": _time.time(),
        "stage": stage,
        "status": status,
        "pid": pid if pid is not None else os.getpid(),
    }
    if cycle_id is not None:
        payload["cycle_id"] = cycle_id
    if slot_id is not None:
        payload["slot_id"] = slot_id
    if role is not None:
        payload["role"] = role
    if progress is not None:
        payload["progress"] = progress
    atomic_write_json(dest, payload)
    return dest


def append_error_log(
    research_root: str | Path,
    *,
    stage: str,
    category: str,
    error: str,
    cycle_id: Optional[str] = None,
    slot_id: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
) -> Path:
    """Append structured failure/diagnostic event to `logs/errors.jsonl`."""
    dest = Path(research_root) / "logs/errors.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    entry: Dict[str, Any] = {
        "timestamp": utc_now_iso(),
        "stage": stage,
        "category": category,
        "error": error,
    }
    if cycle_id is not None:
        entry["cycle_id"] = cycle_id
    if slot_id is not None:
        entry["slot_id"] = slot_id
    if details is not None:
        entry["details"] = details
    with open(dest, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(canonical(entry) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return dest


@dataclass(frozen=True)
class RuntimePaths:
    """Isolated runtime configuration for the Antigravity autonomous research system."""

    research_root: Path
    broker_root: Path
    workspaces_root: Path
    baseline_root: Path
    repo_root: Path
    baseline_commit: str = "a5c971381e0a0c7b96fd01cae72beb06d9ac5efa"
    agent_id: str = "antigravity"
    agent_branch: str = "research/antigravity-autonomous"
    kaggle_prefix: str = "pm-ag-"
    drive_sync_config: Optional[Path] = None
    cm_state_path: Optional[Path] = None

    def ensure_dirs(self) -> None:
        for sub in (
            "authority",
            "state",
            "state/quota",
            "registry",
            "registry/queue",
            "registry/claims",
            "memory",
            "hypotheses",
            "hypotheses/runnable",
            "hypotheses/awaiting_authority",
            "experiments",
            "artifacts",
            "evidence",
            "checkpoints",
        ):
            (self.research_root / sub).mkdir(parents=True, exist_ok=True)
        (self.broker_root / "ledger").mkdir(parents=True, exist_ok=True)
        (self.workspaces_root / "cycles").mkdir(parents=True, exist_ok=True)
        (self.workspaces_root / "isolated-tests").mkdir(parents=True, exist_ok=True)


class Ledger:
    """Append-only SHA-256 hash-chained SQLite event ledger with portable JSONL export."""

    def __init__(self, path: str | Path, *, custody=False, frozen=False) -> None:
        self.path = Path(path)
        if frozen:
            self.db = sqlite3.connect(self.path.as_uri() + "?mode=ro&immutable=1", uri=True, isolation_level=None)
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=0.25 if custody else 30, isolation_level=None)
        if custody and self.db.execute("PRAGMA journal_mode=PERSIST").fetchone() != ("persist",):
            self.db.close()
            raise RuntimeError("INTEGRITY_FAILURE: protected ledger journal mode")
        self.db.executescript(
            ("" if custody else "PRAGMA journal_mode=WAL;") +
            "PRAGMA synchronous=FULL;"
            "CREATE TABLE IF NOT EXISTS events("
            "seq INTEGER PRIMARY KEY, kind TEXT, payload TEXT, previous TEXT, hash TEXT UNIQUE);"
            "CREATE TRIGGER IF NOT EXISTS no_update BEFORE UPDATE ON events "
            "BEGIN SELECT RAISE(ABORT,'append only'); END;"
            "CREATE TRIGGER IF NOT EXISTS no_delete BEFORE DELETE ON events "
            "BEGIN SELECT RAISE(ABORT,'append only'); END;"
        )

    def close(self) -> None:
        self.db.close()

    def verify(self) -> str:
        prev = "0" * 64
        expected_seq = 1
        for seq, kind, payload_raw, previous, row_hash in self.db.execute(
            "SELECT seq, kind, payload, previous, hash FROM events ORDER BY seq"
        ):
            if seq != expected_seq or previous != prev or digest([seq, kind, payload_raw, previous]) != row_hash:
                raise RuntimeError("INTEGRITY_FAILURE:ledger")
            prev = row_hash
            expected_seq += 1
        return prev

    def add(self, kind: str, payload: Any) -> str:
        self.db.execute("BEGIN IMMEDIATE")
        try:
            prev = self.verify()
            seq = self.db.execute("SELECT COUNT(*) FROM events").fetchone()[0] + 1
            payload_raw = canonical(payload)
            row_hash = digest([seq, kind, payload_raw, prev])
            self.db.execute(
                "INSERT INTO events VALUES(?,?,?,?,?)",
                (seq, kind, payload_raw, prev, row_hash),
            )
            self.db.execute("COMMIT")
            return row_hash
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def records(self, kind: str) -> List[Dict[str, Any]]:
        return [
            json.loads(row[0])
            for row in self.db.execute(
                "SELECT payload FROM events WHERE kind=? ORDER BY seq", (kind,)
            )
        ]

    def export_jsonl(self, dest: str | Path) -> str:
        """Export hash-chained events to deterministic JSONL for cross-session Git/Drive sync."""
        self.verify()
        lines = []
        for seq, kind, payload_raw, previous, row_hash in self.db.execute(
            "SELECT seq, kind, payload, previous, hash FROM events ORDER BY seq"
        ):
            lines.append(
                canonical(
                    {
                        "seq": seq,
                        "kind": kind,
                        "payload": json.loads(payload_raw),
                        "previous": previous,
                        "hash": row_hash,
                    }
                )
            )
        dest_path = Path(dest)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest_path.with_name(f"{dest_path.name}.{uuid.uuid4().hex}.tmp")
        with open(tmp, "x", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(lines) + ("\n" if lines else ""))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest_path)
        return sha_file(dest_path)

    @classmethod
    def restore_from_jsonl(cls, jsonl_path: str | Path, db_path: str | Path) -> "Ledger":
        """Restore and cryptographically verify an append-only ledger from exported JSONL."""
        src = Path(jsonl_path)
        target = Path(db_path)
        prev = "0" * 64
        rows = []
        with src.open(encoding="utf-8") as stream:
            for idx, line in enumerate((line for line in stream if line.strip()), start=1):
                entry = json.loads(line)
                seq = entry["seq"]
                kind = entry["kind"]
                payload_raw = canonical(entry["payload"])
                previous = entry["previous"]
                row_hash = entry["hash"]
                if seq != idx or previous != prev or digest([seq, kind, payload_raw, previous]) != row_hash:
                    raise RuntimeError("INTEGRITY_FAILURE:ledger jsonl restore")
                rows.append((seq, kind, payload_raw, previous, row_hash))
                prev = row_hash

        if not target.exists():
            from tempfile import TemporaryDirectory

            target.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=target.parent, prefix=".ledger-restore-") as temp:
                candidate = Path(temp) / target.name
                ledger = cls(candidate)
                try:
                    ledger.db.execute("BEGIN IMMEDIATE")
                    ledger.db.executemany("INSERT INTO events VALUES(?,?,?,?,?)", rows)
                    ledger.db.execute("COMMIT")
                    checkpoint = ledger.db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
                    if not checkpoint or checkpoint[0] != 0 or ledger.verify() != prev:
                        raise RuntimeError("INTEGRITY_FAILURE:ledger restore staging")
                finally:
                    ledger.close()
                try:
                    # Publish complete bytes only, without replacing a concurrently created ledger.
                    os.link(candidate, target)
                except FileExistsError:
                    pass

        ledger = cls(target)
        try:
            if ledger.verify() != prev:
                raise RuntimeError("INTEGRITY_FAILURE:existing ledger differs from restore snapshot")
        except BaseException:
            ledger.close()
            raise
        return ledger


class AuthorityGate:
    """Enforces ProtoMind P01-P18, baseline immutability, gradient ownership, isolation, and no-oracle guarantees."""

    def __init__(self, paths: RuntimePaths) -> None:
        self.paths = paths

    def _resolve_source_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        if p.exists():
            return p
        norm = raw_path.replace("\\", "/")
        for marker in ("/v101-a5c9713/", "/baselines/v101-a5c9713/"):
            if marker in norm:
                candidate = self.paths.baseline_root / norm.split(marker, 1)[1]
                if candidate.exists():
                    return candidate
        if "/research/" in norm:
            candidate = self.paths.research_root / norm.split("/research/", 1)[1]
            if candidate.exists():
                return candidate
        return p

    def verify_sources(self) -> None:
        registry_path = self.paths.research_root / "authority/AUTHORITY_REGISTRY.json"
        if not registry_path.exists():
            raise RuntimeError("INTEGRITY_FAILURE:missing AUTHORITY_REGISTRY.json")
        reg = load_json(registry_path)
        for src in reg.get("sources", []):
            p = self._resolve_source_path(str(src["path"]))
            if not p.exists():
                raise RuntimeError(f"INTEGRITY_FAILURE:missing authority source {p}")
            actual_raw = sha_file(p)
            expected_raw = src["sha256"]
            if actual_raw != expected_raw:
                crlf_sha = src.get("crlf_sha256")
                if crlf_sha and sha_bytes_crlf(p) == crlf_sha:
                    continue
                if p.suffix.lower() in (".md", ".json", ".txt") and (
                    sha_bytes_lf(p) == expected_raw or sha_bytes_crlf(p) == expected_raw
                ):
                    continue
                raise RuntimeError(f"INTEGRITY_FAILURE:authority source drift {p}")

    def validate_proposal(self, proposal: Dict[str, Any], *, from_external_director: bool = True) -> str:
        from .p18_contract import is_p18_goal_active, validate_p18_proposal

        self.verify_sources()
        registry = load_json(self.paths.research_root / "authority/AUTHORITY_REGISTRY.json")
        allowed_ids = {item["id"] for item in registry.get("authorities", [])}
        auth_id = proposal.get("authority_id")
        if auth_id not in allowed_ids:
            raise RuntimeError(f"WAIT_AUTHORITY:unknown authority {auth_id}")

        # Always reject any oracle smuggling or forbidden bypass flags regardless of authority.
        for bypass_flag in FORBIDDEN_BYPASS_FLAGS:
            if proposal.get(bypass_flag):
                raise RuntimeError(f"FORBIDDEN_OPERATION:{bypass_flag}")
        if proposal.get("top_level_goal_override") or proposal.get("modify_charter_p01_p18"):
            raise RuntimeError("FORBIDDEN_OPERATION:top_level_objective_change_requires_user")
        if proposal.get("oracle_to_model") is not False:
            raise RuntimeError("WAIT_AUTHORITY:oracle_to_model")
        if "oracle_to_policy" in proposal and proposal["oracle_to_policy"] is not False:
            raise RuntimeError("WAIT_AUTHORITY:oracle_to_policy")

        if proposal.get("baseline_commit") != self.paths.baseline_commit:
            raise RuntimeError("WAIT_AUTHORITY:baseline")

        for field in PROPOSAL_REQUIRED_TEXT_FIELDS:
            val = proposal.get(field)
            if not isinstance(val, str) or not val.strip():
                raise RuntimeError(f"WAIT_AUTHORITY:incomplete proposal field {field}")

        for flag in PROPOSAL_BOOLEAN_FLAGS:
            if not isinstance(proposal.get(flag), bool):
                raise RuntimeError(f"WAIT_AUTHORITY:non_bool_{flag}")

        op = proposal.get("operation")
        if auth_id == DIAGNOSTIC_AUTHORITY_ID:
            if op not in APPROVED_DIAGNOSTIC_OPERATIONS:
                raise RuntimeError(f"WAIT_AUTHORITY:operation:{op}")
            for flag in PROPOSAL_BOOLEAN_FLAGS:
                if proposal.get(flag) is not False:
                    raise RuntimeError(f"WAIT_AUTHORITY:{flag}")
            validate_p18_proposal(
                proposal,
                require_structured_fields=False,
                from_external_director=from_external_director,
            )
        elif auth_id == CONTINUOUS_AUTONOMOUS_AUTHORITY_ID:
            if op not in APPROVED_AUTONOMOUS_OPERATIONS:
                raise RuntimeError(f"WAIT_AUTHORITY:operation:{op}")
            requires_trainable = bool(proposal.get("training") or proposal.get("new_gradient"))
            validate_gradient_ownership_contract(
                proposal.get("gradient_ownership_contract"),
                require_trainable_nonempty=requires_trainable,
            )
            goal_path = self.paths.research_root / "state/GOAL.json"
            goal = load_json(goal_path) if goal_path.exists() else None
            p18_active = True if goal is None else is_p18_goal_active(goal)
            validate_p18_proposal(
                proposal,
                require_structured_fields=p18_active,
                from_external_director=from_external_director,
            )
        else:
            raise RuntimeError(f"WAIT_AUTHORITY:unsupported_authority:{auth_id}")

        return digest(proposal)


class ResearchMemoryManager:
    """Manages structured versioned ResearchMemory with strict revision manifests."""

    def __init__(self, root: Path) -> None:
        self.memory_dir = Path(root) / "memory"
        self.latest_path = self.memory_dir / "LATEST.json"

    def load(self) -> Dict[str, Any]:
        return load_json(self.latest_path)

    def record_cycle_update(
        self,
        *,
        cycle_id: str,
        confirmed_entry: Optional[Dict[str, Any]] = None,
        partially_supported_entry: Optional[Dict[str, Any]] = None,
        falsified_entry: Optional[Dict[str, Any]] = None,
        awaiting_entry: Optional[Any] = None,
        resolved_awaiting_prefixes: Optional[Sequence[str]] = None,
        implemented_entry: Optional[str] = None,
        executed_tags: Optional[Sequence[str]] = None,
        next_question: Optional[str] = None,
        parent_hypothesis_id: Optional[str] = None,
        structured_evaluation: Optional[Dict[str, Any]] = None,
    ) -> tuple[int, str]:
        memory = self.load()
        changed = False

        if confirmed_entry and not any(
            x.get("cycle_id") == cycle_id for x in memory.get("confirmed_facts", [])
        ):
            memory.setdefault("confirmed_facts", []).append(confirmed_entry)
            changed = True

        if partially_supported_entry and not any(
            x.get("cycle_id") == cycle_id for x in memory.get("partially_supported", [])
        ):
            memory.setdefault("partially_supported", []).append(partially_supported_entry)
            changed = True

        if falsified_entry and not any(
            x.get("cycle_id") == cycle_id for x in memory.get("falsified", [])
        ):
            memory.setdefault("falsified", []).append(falsified_entry)
            changed = True

        if structured_evaluation and not any(
            x.get("cycle_id") == cycle_id for x in memory.get("cycle_evaluations", [])
        ):
            memory.setdefault("cycle_evaluations", []).append(structured_evaluation)
            changed = True

        if resolved_awaiting_prefixes:
            old_await = list(memory.get("awaiting_authority", []))
            new_await = [
                item
                for item in old_await
                if not any(str(item).startswith(pref) or pref in str(item) for pref in resolved_awaiting_prefixes)
            ]
            if new_await != old_await:
                memory["awaiting_authority"] = new_await
                changed = True

        if awaiting_entry and awaiting_entry not in memory.get("awaiting_authority", []):
            memory.setdefault("awaiting_authority", []).append(awaiting_entry)
            changed = True

        if implemented_entry and implemented_entry not in memory.get("implemented", []):
            memory.setdefault("implemented", []).append(implemented_entry)
            changed = True

        if executed_tags:
            old_ne = list(memory.get("not_executed", []))
            new_ne = [item for item in old_ne if item not in set(executed_tags)]
            if new_ne != old_ne:
                memory["not_executed"] = new_ne
                changed = True

        if next_question:
            if next_question not in memory.get("next_questions", []):
                memory.setdefault("next_questions", []).append(next_question)
                changed = True
            unconf = {"question": next_question, "parent": parent_hypothesis_id or "ROOT"}
            if unconf not in memory.get("unconfirmed", []):
                memory.setdefault("unconfirmed", []).append(unconf)
                changed = True

        if not changed:
            return memory.get("revisions", 0), sha_file(self.latest_path)

        memory["revisions"] = int(memory.get("revisions", 0)) + 1
        rev_path = self.memory_dir / f"revision-{memory['revisions']:06d}.json"
        once_write_json(rev_path, memory)
        atomic_write_json(self.latest_path, memory)
        return memory["revisions"], sha_file(self.latest_path)

    def verify_lineage(self, *, allow_pending: bool = False) -> int:
        """Enforce ContraMamba monotone prefix invariant across all ResearchMemory revisions."""
        latest = self.load()
        revs = sorted(self.memory_dir.glob("revision-*.json"))
        if not revs:
            raise RuntimeError("MEMORY_MISSING_REVISIONS")
        prev_confirmed: List[Any] = []
        prev_evals: List[Any] = []
        for idx, rp in enumerate(revs):
            snap = load_json(rp)
            if int(snap.get("revisions", -1)) != idx:
                raise RuntimeError(f"MEMORY_REVISION_GAP:{rp.name}")
            confirmed = snap.get("confirmed_facts", [])
            if confirmed[: len(prev_confirmed)] != prev_confirmed:
                raise RuntimeError(f"MEMORY_HEAD_WOULD_FORK_OR_REGRESS:{rp.name}")
            evals = snap.get("cycle_evaluations", [])
            if prev_evals and evals[: len(prev_evals)] != prev_evals:
                raise RuntimeError(f"MEMORY_CYCLE_EVALUATIONS_REGRESSED:{rp.name}")
            prev_confirmed = confirmed
            prev_evals = evals
        published = revs[-1]
        if allow_pending and len(revs) > 1 and latest.get("revisions") == len(revs) - 2:
            published = revs[-2]
        if latest != load_json(published):
            raise RuntimeError("MEMORY_LATEST_POINTER_DRIFT")
        return int(latest.get("revisions", 0))


class CheckpointManager:
    """Agent-namespaced immutable checkpoint registry preventing cross-agent overwrites."""

    def __init__(self, root: Path, agent_id: str) -> None:
        self.base = Path(root) / "checkpoints" / agent_id
        self.base.mkdir(parents=True, exist_ok=True)
        self.agent_id = agent_id

    def save_stage_checkpoint(self, cycle_id: str, stage: str, state: Dict[str, Any]) -> Path:
        dest = self.base / cycle_id / f"{stage}.json"
        payload = {
            "agent_id": self.agent_id,
            "cycle_id": cycle_id,
            "stage": stage,
            "saved_at": utc_now_iso(),
            "state": state,
        }
        atomic_write_json(dest, payload)
        return dest

    def load_latest_cycle_checkpoint(self, cycle_id: str) -> Optional[Dict[str, Any]]:
        cdir = self.base / cycle_id
        if not cdir.exists():
            return None
        files = sorted(cdir.glob("*.json"), key=lambda p: p.stat().st_mtime)
        return load_json(files[-1]) if files else None
