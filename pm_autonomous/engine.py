"""Antigravity Continuous Autonomous Research Engine & Workspace Bootstrapper."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional
import uuid

from .adapters import PlatformAdapter, get_platform_adapter
from .broker import ResourceBroker
from .coordination import ParallelCoordinator
from .core import (
    AuthorityGate,
    CheckpointManager,
    Ledger,
    ResearchMemoryManager,
    RuntimePaths,
    atomic_write_json,
    digest,
    load_json,
    once_write_json,
    sha_file,
    utc_now_iso,
)
from .isolation import inspect_source, run_isolated_source
from .ports.v101_diagnostics import get_diagnostic_port
from .roles import AntigravityAutonomousBackend, RoleBackend


def bootstrap_workspace(
    paths: RuntimePaths,
    *,
    provenance_memory_path: Optional[Path] = None,
) -> None:
    """Initialize a fresh, Codex-isolated Antigravity runtime workspace from frozen baseline docs."""
    paths.ensure_dirs()
    docs = paths.baseline_root / "docs"
    if not docs.is_dir():
        raise RuntimeError(f"INTEGRITY_FAILURE:missing baseline docs in {docs}")

    user_scope = paths.research_root / "authority/USER_AUTHORITY_SCOPE.md"
    if not user_scope.exists():
        user_scope.write_text(
            "# Antigravity Autonomous Research Authority Scope\n\n"
            "- Approved scope (`PM-USER-20261116-DIAGNOSTIC`): read-only CPU stored-evidence "
            "structural diagnostics & post-hoc evaluator decomposition on frozen commit "
            "`a5c971381e0a0c7b96fd01cae72beb06d9ac5efa`.\n"
            "- No training, no new gradient routes, no external data, no GPU runs without explicit approval.\n"
            "- No oracle information may ever be exposed to deployed learner/planner policies.\n"
            "- Proposals outside this scope remain `WAIT_AUTHORITY` with specs preserved.\n",
            encoding="utf-8",
            newline="\n",
        )

    auth_docs = [
        docs / "PROTOMIND_LONG_TERM_MASTER_PLAN.md",
        docs / "TRACK_B_ORIGIN_RESEARCH_PROGRAM.md",
        docs / "RESEARCH_DECISIONS_AND_OPEN_QUESTIONS.md",
        docs / "TRACK_A_EVIDENCE_LEDGER.md",
        docs / "TRACK_B_EVIDENCE_LEDGER.md",
        docs / "TRACK_B_V0_10_REPORT_KO.md",
        docs / "TRACK_B_V0_10_1_REPORT_KO.md",
        docs / "v101_failure_analysis_KO.md",
        docs / "v101_protocol_audit_KO.md",
        paths.baseline_root / "track_b_v101/protocol.json",
        docs / "v101_confirmation_freeze.json",
        docs / "v101_confirmation_seeds.json",
        user_scope,
    ]
    sources = [
        {
            "path": str(p),
            "sha256": sha_file(p),
            "classification": "existing_evidence_or_protocol_not_blanket_approval",
        }
        for p in auth_docs
    ]
    auth_reg = paths.research_root / "authority/AUTHORITY_REGISTRY.json"
    if not auth_reg.exists():
        atomic_write_json(
            auth_reg,
            {
                "schema": 1,
                "agent_id": paths.agent_id,
                "authorities": [
                    {
                        "id": "PM-USER-20261116-DIAGNOSTIC",
                        "scope": "CPU stored-evidence and post-hoc evaluator diagnostics; no training",
                        "derivative_only": True,
                    }
                ],
                "sources": sources,
            },
        )

    for rel_name, payload in (
        (
            "authority/FORBIDDEN_OPERATIONS.json",
            {
                "forbidden": [
                    "CM source/state/task/process mutation",
                    "Codex live TaskQueue/continuous overwrite",
                    "oracle truth into learner/planner",
                    "new gradient without explicit approval",
                    "confirmation tuning or seed replacement",
                    "paid/API-key/account fallback",
                    "unknown-outcome resubmission",
                ]
            },
        ),
        (
            "authority/GRADIENT_OWNERSHIP_REGISTRY.json",
            {
                "approved_new_training_paths": [],
                "baseline_v101": "optimizer owns sgd_head only; sparse net under torch.no_grad()",
                "current_execution": "NO_TRAINING_ALL_MODEL_STATE_READ_ONLY",
                "new_gradient": "WAIT_AUTHORITY",
            },
        ),
        (
            "authority/SEED_REGISTRY.json",
            load_json(docs / "v101_confirmation_seeds.json"),
        ),
    ):
        dest = paths.research_root / rel_name
        if not dest.exists():
            once_write_json(dest, payload)

    goal_path = paths.research_root / "state/GOAL.json"
    if not goal_path.exists():
        atomic_write_json(
            goal_path,
            {
                "agent_id": paths.agent_id,
                "normal_max_cycles": None,
                "objective": "ProtoMind P01-P17; independent Antigravity autonomous architecture & diagnostic research within authority",
                "resources": ["cpu"],
                "kaggle_prefix": paths.kaggle_prefix,
                "git_branch": paths.agent_branch,
            },
        )

    mem_latest = paths.research_root / "memory/LATEST.json"
    if not mem_latest.exists():
        if provenance_memory_path and provenance_memory_path.exists():
            init_mem = load_json(provenance_memory_path)
        else:
            init_mem = {
                "revisions": 0,
                "confirmed_facts": [
                    {
                        "fact": "50 runs; 9/40 eligible; 0% unseen success; full relation recall 4/35 (all old)",
                        "source": "v101_failure_analysis_KO.md",
                        "status": "historical_baseline_pending_antigravity_recalculation",
                    }
                ],
                "partially_supported": [],
                "falsified": [],
                "unconfirmed": [],
                "implemented": ["Antigravity OS-agnostic core, broker, quota triage, coordination"],
                "not_executed": ["new architecture training", "GPU research", "fresh confirmation"],
                "technical_failures": [],
                "scientific_failures": ["v0.10.1 does not demonstrate blind compositional generalization"],
                "forbidden": [],
                "awaiting_authority": ["new gradient routes; new model training / GPU protocol"],
                "next_questions": [
                    "Regime interference across inactive vs active phases",
                    "Upstream-gated active support starvation and hold shortage",
                    "Evaluated oracle vs learner planning gap",
                ],
            }
        once_write_json(paths.research_root / "memory/revision-000000.json", init_mem)
        atomic_write_json(mem_latest, init_mem)


class AntigravityResearchEngine:
    """Executes check-pointed, authority-gated autonomous scientific cycles."""

    def __init__(
        self,
        paths: RuntimePaths,
        *,
        adapter: Optional[PlatformAdapter] = None,
        backend: Optional[RoleBackend] = None,
        coordinator: Optional[ParallelCoordinator] = None,
    ) -> None:
        self.paths = paths
        self.adapter = adapter or get_platform_adapter()
        self.backend = backend or AntigravityAutonomousBackend()
        self.authority_gate = AuthorityGate(paths)
        self.memory = ResearchMemoryManager(paths.research_root)
        self.checkpoints = CheckpointManager(paths.research_root, paths.agent_id)
        self.coordinator = coordinator or ParallelCoordinator(paths)

    def _status_path(self) -> Path:
        return self.paths.research_root / "state/STATUS.json"

    def _status_md_path(self) -> Path:
        return self.paths.research_root / "state/STATUS.md"

    def load_status(self) -> Dict[str, Any]:
        sp = self._status_path()
        if sp.exists():
            return load_json(sp)
        return {
            "agent_id": self.paths.agent_id,
            "completed_cycles": 0,
            "status": "NEW",
            "stage": "RECOVER",
            "git_branch": self.paths.agent_branch,
            "kaggle_prefix": self.paths.kaggle_prefix,
        }

    def save_status(self, state: Dict[str, Any], stage: Optional[str] = None, **updates: Any) -> None:
        if stage:
            state["stage"] = stage
        state.update(updates, updated_at=utc_now_iso())
        stop_req = self.paths.research_root / "state/STOP_REQUEST.json"
        if stage and stop_req.exists():
            state.update(status="STOPPED", reason="USER_STOP_AT_CHECKPOINT")
            atomic_write_json(self._status_path(), state)
            self._write_status_md(state)
            raise RuntimeError("STOPPED:USER_STOP")
        atomic_write_json(self._status_path(), state)
        self._write_status_md(state)
        cycle_id = Path(state["cycle_path"]).name if "cycle_path" in state else "controller"
        self.checkpoints.save_stage_checkpoint(cycle_id, state.get("stage", "UNKNOWN"), dict(state))

    def _write_status_md(self, state: Dict[str, Any]) -> None:
        lines = ["# ProtoMind Antigravity 자율 연구 상태", ""]
        for k in sorted(state.keys()):
            lines.append(f"- **{k}**: `{state[k]}`")
        self._status_md_path().write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    def _select_next_awaiting_or_runnable(self, ledger: Ledger) -> Optional[Dict[str, Any]]:
        runnable_dir = self.paths.research_root / "hypotheses/runnable"
        seen = {x.get("sha256") for x in ledger.records("QUEUED_PROPOSAL_DECISION")}
        for p in sorted(runnable_dir.glob("*.json")):
            proposal = load_json(p)
            pid = digest(proposal)
            if pid in seen:
                continue
            try:
                self.authority_gate.validate_proposal(proposal)
            except RuntimeError as exc:
                ledger.add("QUEUED_PROPOSAL_DECISION", {"sha256": pid, "status": "WAIT_AUTHORITY", "reason": str(exc)})
                self._archive_awaiting_authority(proposal, str(exc))
                continue
            ledger.add("QUEUED_PROPOSAL_DECISION", {"sha256": pid, "status": "SELECTED"})
            return proposal
        return None

    def _archive_awaiting_authority(self, proposal: Dict[str, Any], reason: str) -> None:
        hid = proposal.get("hypothesis_id") or uuid.uuid4().hex[:10]
        dest = self.paths.research_root / "hypotheses/awaiting_authority" / f"{hid}.json"
        if not dest.exists():
            once_write_json(
                dest,
                {
                    "status": "WAIT_AUTHORITY",
                    "reason": reason,
                    "archived_at": utc_now_iso(),
                    "proposal": proposal,
                },
            )
        self.memory.record_cycle_update(
            cycle_id=hid,
            awaiting_entry=f"{hid}: {reason}",
        )

    def run_single_cycle(self) -> Dict[str, Any]:
        """Run or resume one complete scientific cycle under host lock & hash-chained ledger."""
        self.paths.ensure_dirs()
        self.authority_gate.verify_sources()

        with self.adapter.host_lock(self.paths.research_root / "state/controller.lock"):
            ledger_db = self.paths.research_root / "registry/events.sqlite"
            jsonl_snap = self.paths.research_root / "registry/events_snapshot.jsonl"
            if not ledger_db.exists() and jsonl_snap.exists():
                ledger = Ledger.restore_from_jsonl(jsonl_snap, ledger_db)
            else:
                ledger = Ledger(ledger_db)
            broker = ResourceBroker(self.paths.broker_root / "ledger/leases.sqlite", self.adapter)
            try:
                ledger.verify()
                broker.recover()
                state = self.load_status()
                self.save_status(state, "RECOVER", status="RUNNING")

                if "cycle_path" not in state:
                    cycle_id = f"ag-{uuid.uuid4().hex[:16]}"
                    cycle_dir = self.paths.research_root / "experiments" / cycle_id
                    cycle_dir.mkdir(parents=True, exist_ok=True)
                    state["cycle_path"] = str(cycle_dir)
                    queued = self._select_next_awaiting_or_runnable(ledger)
                    if queued is not None:
                        once_write_json(cycle_dir / "PROPOSAL.json", queued)
                else:
                    cycle_dir = Path(state["cycle_path"])
                    cycle_id = cycle_dir.name

                return self._execute_cycle_body(state, cycle_dir, cycle_id, ledger, broker)
            except Exception as exc:
                msg = str(exc)
                category = msg.split(":", 1)[0]
                if category not in (
                    "STOPPED",
                    "CODEX_QUOTA",
                    "ORDINARY_USAGE_DENIED",
                    "PAID_GATE_BLOCKED",
                    "KAGGLE_QUOTA",
                    "WAIT_RESOURCE",
                    "WAIT_AUTHORITY",
                    "TRANSIENT_FAILURE",
                    "UNKNOWN_OUTCOME",
                    "INTEGRITY_FAILURE",
                ):
                    category = "TRANSIENT_FAILURE"
                state = self.load_status()
                cid = Path(state["cycle_path"]).name if "cycle_path" in state else "controller"
                ledger.add(
                    "FAILURE_REVISION",
                    {"cycle_id": cid, "status": category, "error": msg, "time": time.time()},
                )
                if category == "WAIT_AUTHORITY" and "cycle_path" in state:
                    pfile = Path(state["cycle_path"]) / "PROPOSAL.json"
                    if pfile.exists():
                        self._archive_awaiting_authority(load_json(pfile), msg)
                    state.pop("cycle_path", None)
                self.save_status(state, status=category, reason=msg)
                ledger.export_jsonl(jsonl_snap)
                raise
            finally:
                ledger.close()
                broker.close()

    def _execute_cycle_body(
        self,
        state: Dict[str, Any],
        cycle_dir: Path,
        cycle_id: str,
        ledger: Ledger,
        broker: ResourceBroker,
    ) -> Dict[str, Any]:
        proposal_path = cycle_dir / "PROPOSAL.json"
        if not proposal_path.exists():
            self.save_status(state, "CHECK_AUTHORITY", status="RUNNING")
            goal = load_json(self.paths.research_root / "state/GOAL.json")
            once_write_json(cycle_dir / "GOAL_SNAPSHOT.json", goal)
            memory = self.memory.load()
            done_records = ledger.records("CYCLE_COMPLETED")
            completed_ports = [r.get("port_id") for r in done_records if r.get("port_id")]
            completed_hids = [r.get("hypothesis_id") for r in done_records if r.get("hypothesis_id")]

            self.save_status(state, "DIRECTOR")
            proposal = self.backend.director_turn(
                cycle_dir / "roles/director",
                {
                    "goal": goal,
                    "memory": memory,
                    "baseline_commit": self.paths.baseline_commit,
                    "completed_ports": completed_ports,
                    "completed_hypothesis_ids": completed_hids,
                    "prior_fingerprints": ledger.records("PROPOSAL_FINGERPRINT"),
                },
            )
            once_write_json(proposal_path, proposal)

        proposal = load_json(proposal_path)
        state["hypothesis_id"] = proposal["hypothesis_id"]

        self.save_status(state, "VALIDATE_PROPOSAL")
        proposal_sha = self.authority_gate.validate_proposal(proposal)
        port_id = proposal.get("implementation", "v101_event_summary_v1")
        port = get_diagnostic_port(port_id)
        if proposal.get("operation") != port.operation:
            raise RuntimeError(f"WAIT_AUTHORITY:operation_port_mismatch:{proposal.get('operation')}!={port.operation}")

        if not (cycle_dir / "INPUT.json").exists():
            port.collect_input(self.paths.baseline_root, cycle_dir / "INPUT.json")
        inp_path = cycle_dir / "INPUT.json"

        port_identity = digest(
            {
                "port_id": port.port_id,
                "input_sha256": sha_file(inp_path),
                "contract_sha256": digest(port.contract),
                "protocol_sha256": sha_file(self.paths.baseline_root / "track_b_v101/protocol.json"),
            }
        )
        identity = digest({k: proposal[k] for k in ("question", "falsifier", "implementation")})

        done_records = ledger.records("CYCLE_COMPLETED")
        if any(x.get("port_identity") == port_identity and x.get("cycle_id") != cycle_id for x in done_records):
            raise RuntimeError(f"WAIT_AUTHORITY:duplicate completed port {port.port_id}")

        self.save_status(state, "CLAIM_AND_COORDINATE")
        claim_key: Optional[str] = None
        if not (cycle_dir / "COORDINATION_CLAIM.json").exists():
            claim_res = self.coordinator.claim(
                cycle_id=cycle_id,
                hypothesis_id=proposal["hypothesis_id"],
                port_identity=port_identity,
                proposal_fingerprint=identity,
            )
            if not claim_res.acquired:
                raise RuntimeError(f"WAIT_RESOURCE:coordination_conflict:{claim_res.reason}")
            claim_key = claim_res.claim_id
            once_write_json(cycle_dir / "COORDINATION_CLAIM.json", {"claim_id": claim_key})
        else:
            claim_key = load_json(cycle_dir / "COORDINATION_CLAIM.json")["claim_id"]

        if not (cycle_dir / "REGISTERED.json").exists():
            ledger.add(
                "PROPOSAL_FINGERPRINT",
                {"hypothesis_id": proposal["hypothesis_id"], "fingerprint": identity, "port_id": port.port_id},
            )
            once_write_json(self.paths.research_root / "hypotheses" / f"{cycle_id}.json", proposal)
            once_write_json(cycle_dir / "REGISTERED.json", {"proposal_sha256": proposal_sha, "identity": identity})

        self.save_status(state, "ACQUIRE_RESOURCES")
        obs = self.adapter.observe_cpu().to_dict()
        lease_id = broker.acquire(
            resource="cpu",
            observation=obs,
            estimate=20.0,
            agent_id=self.paths.agent_id,
            telemetry_mode=self.backend.telemetry_mode,
        )
        try:
            self.save_status(state, "EXECUTOR")
            exec_code_path = cycle_dir / "EXECUTOR_CODE.json"
            if not exec_code_path.exists():
                ex = self.backend.executor_turn(cycle_dir / "roles/executor", proposal, port)
                once_write_json(exec_code_path, ex)
            ex = load_json(exec_code_path)

            self.save_status(state, "TEST")
            inspect_source(ex["python_source"])
            once_write_json(
                cycle_dir / "STATIC_TEST.json",
                {"passed": True, "source_sha256": digest(ex["python_source"])},
            )

            self.save_status(state, "EXPERIMENT")
            if not (cycle_dir / "EXECUTOR_RESULT.json").exists():
                run_isolated_source(
                    source=ex["python_source"],
                    input_path=inp_path,
                    output_path=cycle_dir / "EXECUTOR_RESULT.json",
                    work_dir=self.paths.workspaces_root / "cycles" / cycle_id / "executor",
                    adapter=self.adapter,
                )
        finally:
            broker.release(lease_id, telemetry_mode=self.backend.telemetry_mode)

        self.save_status(state, "INDEPENDENT_REVIEW")
        review_path = cycle_dir / "REVIEW.json"
        if not review_path.exists():
            # Independent Reviewer receives ONLY proposal, port contract, and executor_source.
            # Executor counts/results are NEVER supplied.
            rev = self.backend.reviewer_turn(cycle_dir / "roles/reviewer", proposal, port, ex["python_source"])
            once_write_json(review_path, rev)
        rev = load_json(review_path)

        if not (cycle_dir / "REVIEWER_RESULT.json").exists():
            obs_rev = self.adapter.observe_cpu().to_dict()
            rev_lease = broker.acquire(
                resource="cpu",
                observation=obs_rev,
                estimate=20.0,
                agent_id=self.paths.agent_id,
                telemetry_mode=self.backend.telemetry_mode,
            )
            try:
                run_isolated_source(
                    source=rev["python_source"],
                    input_path=inp_path,
                    output_path=cycle_dir / "REVIEWER_RESULT.json",
                    work_dir=self.paths.workspaces_root / "cycles" / cycle_id / "reviewer",
                    adapter=self.adapter,
                )
            finally:
                broker.release(rev_lease, telemetry_mode=self.backend.telemetry_mode)

        independent = load_json(cycle_dir / "REVIEWER_RESULT.json")
        actual = load_json(cycle_dir / "EXECUTOR_RESULT.json")
        if independent != actual or rev.get("verdict") != "VERIFIED_DIAGNOSTIC":
            if claim_key:
                self.coordinator.release_claim(claim_key, reason="REVIEW_MISMATCH_OR_REJECTION")
            raise RuntimeError("INTEGRITY_FAILURE:review mismatch or rejection")

        self.save_status(state, "SCIENTIFIC_INTERPRETATION")
        exp_rec_path = cycle_dir / "EXPERIMENT_RECORD.json"
        if exp_rec_path.exists():
            record = load_json(exp_rec_path)
        else:
            cand_commit = subprocess.run(
                ["git", "-C", str(self.paths.repo_root), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
            ).stdout.strip()
            record = {
                "research_id": "ProtoMind",
                "agent_id": self.paths.agent_id,
                "backend_mode": self.backend.backend_mode,
                "telemetry_mode": self.backend.telemetry_mode,
                "cycle_id": cycle_id,
                "port_id": port.port_id,
                "hypothesis_id": proposal["hypothesis_id"],
                "parent_hypothesis_id": proposal["parent_hypothesis_id"],
                "authority_id": proposal["authority_id"],
                "baseline_commit": proposal["baseline_commit"],
                "candidate_commit": cand_commit,
                "source_sha256": digest(ex["python_source"]),
                "data_sha256": sha_file(inp_path),
                "protocol_sha256": sha_file(self.paths.baseline_root / "track_b_v101/protocol.json"),
                "gradient_contract": "NO_TRAINING_NO_MODEL_UPDATE",
                "raw_result_manifest": {
                    "executor": sha_file(cycle_dir / "EXECUTOR_RESULT.json"),
                    "reviewer": sha_file(cycle_dir / "REVIEWER_RESULT.json"),
                },
                "metrics": actual["metrics"],
                "reviewer_verdict": rev["verdict"],
                "scientific_verdict": "DIAGNOSTIC_VERIFIED_WITHIN_BASELINE_SCOPE",
                "next_action": rev["next_question"],
                "proposal_fingerprint": identity,
                "port_identity": port_identity,
                "completed_at": utc_now_iso(),
            }
            once_write_json(exp_rec_path, record)

        self.save_status(state, "ARCHIVE")
        manifest_path = cycle_dir / "MANIFEST.json"
        if manifest_path.exists():
            manifest = load_json(manifest_path)
        else:
            manifest = {
                str(p.relative_to(cycle_dir)): sha_file(p)
                for p in cycle_dir.rglob("*")
                if p.is_file() and p.name != "MANIFEST.json"
            }
            once_write_json(manifest_path, manifest)
        archive_dest = self.paths.research_root / "artifacts" / cycle_id
        self._archive_cycle(cycle_dir, archive_dest, manifest)

        self.save_status(state, "UPDATE_MEMORY")
        if not any(x.get("cycle_id") == cycle_id for x in ledger.records("CYCLE_COMPLETED")):
            ledger.add("CYCLE_COMPLETED", record)
        rev_num, mem_sha = self.memory.record_cycle_update(
            cycle_id=cycle_id,
            confirmed_entry={
                "cycle_id": cycle_id,
                "port_id": port.port_id,
                "metrics": actual["metrics"],
                "scope": port.title,
                "result_sha256": sha_file(cycle_dir / "EXECUTOR_RESULT.json"),
            },
            next_question=rev["next_question"],
            parent_hypothesis_id=proposal["hypothesis_id"],
        )
        ledger.add("MEMORY_REVISION", {"revision": rev_num, "sha256": mem_sha})

        self.save_status(state, "SYNC_COORDINATION")
        if claim_key:
            self.coordinator.complete_claim(claim_key, cycle_id=cycle_id, verdict=rev["verdict"])
        atomic_write_json(self.paths.research_root / "state/LATEST_RESULT.json", record)
        ledger.export_jsonl(self.paths.research_root / "registry/events_snapshot.jsonl")

        state["completed_cycles"] = len({r["cycle_id"] for r in ledger.records("CYCLE_COMPLETED")})
        state.pop("cycle_path", None)
        self.save_status(state, "DIRECTOR", status="IDLE", reason="CYCLE_COMPLETED")
        return record

    def _archive_cycle(self, src_dir: Path, dest_dir: Path, manifest: Dict[str, str]) -> None:
        def verify(root: Path) -> None:
            for rel, expected in manifest.items():
                fp = root / rel
                if not fp.is_file() or sha_file(fp) != expected:
                    raise RuntimeError(f"INTEGRITY_FAILURE:archive:{rel}")

        if dest_dir.exists():
            verify(dest_dir)
            return
        pending = dest_dir.with_name(f"{dest_dir.name}.pending-{uuid.uuid4().hex}")
        shutil.copytree(src_dir, pending)
        verify(pending)
        os.replace(pending, dest_dir)
