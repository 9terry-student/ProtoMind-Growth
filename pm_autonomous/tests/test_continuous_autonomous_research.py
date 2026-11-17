"""Tests for continuous autonomous research authority, gradient contracts, blind env firewall, and re-adjudication."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pm_autonomous.adapters import get_platform_adapter
from pm_autonomous.supervisor import default_runtime_paths
from pm_autonomous.blind_env import (
    FROZEN_V101_CONFIRMATION_SEEDS,
    BlindEnvSession,
    assert_seeds_disjoint_from_frozen,
    generate_disjoint_dev_seeds,
)
from pm_autonomous.core import (
    CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
    DIAGNOSTIC_AUTHORITY_ID,
    AuthorityGate,
    Ledger,
    ResearchMemoryManager,
    RuntimePaths,
    once_write_json,
)
from pm_autonomous.broker import ResourceBroker
from pm_autonomous.engine import AntigravityResearchEngine, bootstrap_workspace, upgrade_workspace_authority
from pm_autonomous.providers.continuous_kaggle import ContinuousKaggleController, GPUFailure
from pm_autonomous.providers.kaggle_adapter import PMKaggleAdapter, UnavailableKaggleTransport
from pm_autonomous.research_runner import inspect_research_source, verify_gradient_ownership_audit
from pm_autonomous.roles import RoleBackend


BASELINE = default_runtime_paths().baseline_root
REPO = Path(__file__).resolve().parents[2]


def _paths(tmp_path: Path) -> RuntimePaths:
    return RuntimePaths(
        research_root=tmp_path / "research",
        broker_root=tmp_path / "broker",
        workspaces_root=tmp_path / "workspaces",
        baseline_root=BASELINE,
        repo_root=REPO,
    )


def _auto_proposal(baseline_commit: str, **overrides) -> dict:
    base = {
        "question": "Does tail-surprise regime segmentation + active boundary probe recover compositional tasks?",
        "evidence": "Cycle 4 falsified trimmed CUSUM (F1=0.0).",
        "competing_hypotheses": "H1 vs H2",
        "mechanism": "Upper-tail slice anomaly detection + active boundary exploration + per-regime buffer.",
        "falsifier": "Unseen eligible task success <= baseline or non-old recall <= 0.14.",
        "implementation": "v011_tail_regime_test_v1",
        "data_split": "Fresh disjoint >=10^12 dev seeds vs untouched frozen confirmation seeds.",
        "controls": "v101 baseline",
        "ablations": "no_probe vs full",
        "independent_validation": "P6 Reviewer verifies zero oracle leakage & gradient ownership.",
        "resources": "cpu",
        "success": "non_old_recall > 0.5 and eligible_success_rate > 0.25",
        "failure": "No improvement over v101 baseline.",
        "unresolved": "Pending run",
        "hypothesis_id": "H-AUTO-TEST-1",
        "parent_hypothesis_id": "ROOT",
        "authority_id": CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
        "baseline_commit": baseline_commit,
        "operation": "architecture_and_learning_research",
        "training": True,
        "oracle_to_model": False,
        "oracle_to_policy": False,
        "new_gradient": True,
        "external_data": False,
        "gpu": False,
        "gradient_ownership_contract": {
            "trainable_modules": ["sgd_head", "regime_gate"],
            "frozen_modules": ["v09_sparse_backbone"],
            "forbidden_gradient_paths": ["oracle_truth", "v09_sparse_backbone"],
            "update_rule": "adam_on_sgd_head_and_regime_gate",
            "verification_method": "Compare pre/post SHA-256 and max_abs_delta on frozen & trainable modules.",
        },
    }
    base.update(overrides)
    return base


def test_continuous_authority_allows_research_and_blocks_leakage_and_bypass(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    bootstrap_workspace(paths)
    gate = AuthorityGate(paths)

    valid = _auto_proposal(paths.baseline_commit)
    assert len(gate.validate_proposal(valid)) == 64

    # Diagnostic authority must still block training/new_gradient/gpu
    diag_bad = {**valid, "authority_id": DIAGNOSTIC_AUTHORITY_ID, "operation": "stored_evidence_diagnostic"}
    with pytest.raises(RuntimeError, match="WAIT_AUTHORITY:training"):
        gate.validate_proposal(diag_bad)

    # Always block oracle leakage
    with pytest.raises(RuntimeError, match="WAIT_AUTHORITY:oracle_to_model"):
        gate.validate_proposal({**valid, "oracle_to_model": True})
    with pytest.raises(RuntimeError, match="WAIT_AUTHORITY:oracle_to_policy"):
        gate.validate_proposal({**valid, "oracle_to_policy": True})

    # Always block bypass / mutation flags
    for flag in ("paid_fallback", "api_key_fallback", "account_switch", "quota_bypass", "modify_frozen_baseline", "mutate_contramamba"):
        with pytest.raises(RuntimeError, match=f"FORBIDDEN_OPERATION:{flag}"):
            gate.validate_proposal({**valid, flag: True})

    # Require valid disjoint gradient_ownership_contract
    no_grad = dict(valid)
    no_grad.pop("gradient_ownership_contract")
    with pytest.raises(RuntimeError, match="WAIT_AUTHORITY:gradient_ownership_contract_missing"):
        gate.validate_proposal(no_grad)

    overlap_grad = _auto_proposal(
        paths.baseline_commit,
        gradient_ownership_contract={
            "trainable_modules": ["v09_sparse_backbone"],
            "frozen_modules": ["v09_sparse_backbone"],
            "forbidden_gradient_paths": ["oracle_truth"],
            "update_rule": "adam",
            "verification_method": "sha256",
        },
    )
    with pytest.raises(RuntimeError, match="INTEGRITY_FAILURE:gradient_ownership_overlap"):
        gate.validate_proposal(overlap_grad)


def test_kaggle_gpu_authorization_respects_authority_scope_and_fail_closed(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    bootstrap_workspace(paths)
    broker = ResourceBroker(paths.broker_root / "ledger/leases.sqlite", get_platform_adapter())
    adapter = PMKaggleAdapter(
        paths=paths,
        manifest={"kernel_ref": "pm-antigravity/pm-ag-gpu-test"},
        transport=UnavailableKaggleTransport(),
    )
    script = tmp_path / "dummy.py"
    script.write_text("def run(a, b, c):\n    return {}\n", encoding="utf-8")

    # Continuous autonomous GPU proposal passes authority check and fails closed cleanly on UnavailableKaggleTransport
    gpu_prop = _auto_proposal(paths.baseline_commit, gpu=True)
    with pytest.raises(RuntimeError, match="KAGGLE_UNAVAILABLE"):
        adapter.submit(run_id="r-gpu", script_path=script, proposal=gpu_prop, broker=broker)

    # Diagnostic authority remains blocked at authority layer before transport
    diag_prop = _auto_proposal(paths.baseline_commit, authority_id=DIAGNOSTIC_AUTHORITY_ID, operation="stored_evidence_diagnostic", gpu=True)
    with pytest.raises(RuntimeError, match="WAIT_AUTHORITY:training"):
        adapter.submit(run_id="r-diag", script_path=script, proposal=diag_prop, broker=broker)

    # ContinuousKaggleController also gates diagnostic GPU while allowing autonomous GPU up to transport backoff
    ctrl = ContinuousKaggleController(paths, transport=UnavailableKaggleTransport())
    with pytest.raises(GPUFailure, match="GPU_READ_BACKOFF"):
        ctrl.step(
            cycle_dir=tmp_path / "gpu_cycle",
            proposal=gpu_prop,
            executor_source="def run(a, b, c):\n    return {}\n",
            reviewer_source="def run(a, b, c):\n    return {}\n",
        )
    broker.close()


def test_blind_env_firewall_and_disjoint_dev_seeds(tmp_path: Path) -> None:
    frozen_one = next(iter(FROZEN_V101_CONFIRMATION_SEEDS))
    with pytest.raises(RuntimeError, match="FORBIDDEN_OPERATION:confirmation_seed_reuse_detected"):
        assert_seeds_disjoint_from_frozen([frozen_one])
    with pytest.raises(RuntimeError, match="FORBIDDEN_OPERATION:BlindEnvSession_refuses_frozen_confirmation_seed"):
        BlindEnvSession(frozen_one, BASELINE)

    reg = tmp_path / "DEV_SEED_REGISTRY.json"
    seeds = generate_disjoint_dev_seeds(3, registry_path=reg, purpose="test_batch")
    assert len(seeds) == 3
    assert all(s >= 10**12 and s not in FROZEN_V101_CONFIRMATION_SEEDS for s in seeds)

    sess = BlindEnvSession(seeds[0], BASELINE, schedule=(("old", 1), ("A", 1)), episode_length=4)
    ep = sess.collect_episode()
    assert ep.x0.shape == (6,)
    assert ep.actions.shape == (4,)
    assert ep.outcomes.shape == (4, 6)
    assert not hasattr(sess, "spec") and not hasattr(sess, "phase") and not hasattr(sess, "relations")

    from pm_autonomous.blind_env import evaluate_blind_learner
    import numpy as np

    sess_heldout = BlindEnvSession(seeds[0], BASELINE, schedule=(("old", 1), ("A", 1)), episode_length=4, episode_seed_offset=500000)
    ep_heldout = sess_heldout.collect_episode()
    assert ep_heldout.outcomes.shape == (4, 6)
    assert not np.allclose(ep.x0, ep_heldout.x0)

    seen_horizons: list[int] = []

    def _predict_zero(x: np.ndarray, a: np.ndarray, source: np.ndarray):
        return np.zeros((len(a), 6), dtype=np.float32), np.asarray(a, dtype=np.int64)

    def _rollout_record(history: np.ndarray, seq: np.ndarray, source: int):
        seen_horizons.append(int(seq.shape[1]))
        return np.zeros((len(seq), 6), dtype=np.float32)

    evaluate_blind_learner(
        seed=seeds[0],
        baseline_root=BASELINE,
        predict_batch_fn=_predict_zero,
        rollout_seq_fn=_rollout_record,
        discovered_specs={},
        discovered_slots=[],
    )
    assert {1, 2, 3, 4, 5}.issubset(set(seen_horizons))


def test_gradient_ownership_audit_detects_frozen_mutation() -> None:
    contract = {
        "trainable_modules": ["sgd_head"],
        "frozen_modules": ["v09_sparse_backbone"],
        "forbidden_gradient_paths": ["oracle_truth"],
        "update_rule": "adam",
        "verification_method": "sha256",
    }
    good_audit = {
        "contract_satisfied": True,
        "modules": {
            "sgd_head": {"role": "trainable", "pre_sha256": "aaa", "post_sha256": "bbb", "max_abs_delta": 0.12, "updated": True},
            "v09_sparse_backbone": {"role": "frozen", "pre_sha256": "ccc", "post_sha256": "ccc", "max_abs_delta": 0.0, "updated": False},
        },
    }
    res = verify_gradient_ownership_audit(contract, good_audit, training=True, new_gradient=True)
    assert res["verified"] is True

    bad_audit = {
        "contract_satisfied": True,
        "modules": {
            "sgd_head": {"role": "trainable", "pre_sha256": "aaa", "post_sha256": "bbb", "max_abs_delta": 0.12, "updated": True},
            "v09_sparse_backbone": {"role": "frozen", "pre_sha256": "ccc", "post_sha256": "ddd", "max_abs_delta": 0.01, "updated": True},
        },
    }
    with pytest.raises(RuntimeError, match="INTEGRITY_FAILURE:frozen_module_mutated"):
        verify_gradient_ownership_audit(contract, bad_audit, training=True, new_gradient=True)


def test_upgrade_authority_and_readjudicate_wait_authority(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    bootstrap_workspace(paths)
    # Seed an awaiting_authority file like H-V011-REGIME-CHANGEPOINT-ARCH
    archived = {
        "status": "WAIT_AUTHORITY",
        "reason": "WAIT_AUTHORITY:operation:candidate_v011_regime_architecture",
        "archived_at": "2026-11-16T14:55:42+00:00",
        "proposal": _auto_proposal(
            paths.baseline_commit,
            hypothesis_id="H-V011-REGIME-CHANGEPOINT-ARCH",
            authority_id=DIAGNOSTIC_AUTHORITY_ID,
            operation="candidate_v011_regime_architecture",
        ),
    }
    archived_path = paths.research_root / "hypotheses/awaiting_authority/H-V011-REGIME-CHANGEPOINT-ARCH.json"
    once_write_json(archived_path, archived)
    ResearchMemoryManager(paths.research_root).record_cycle_update(
        cycle_id="park-v011",
        awaiting_entry="H-V011-REGIME-CHANGEPOINT-ARCH: WAIT_AUTHORITY",
    )

    upgrade_workspace_authority(paths)
    goal = json.loads((paths.research_root / "state/GOAL.json").read_text(encoding="utf-8"))
    assert goal["normal_max_cycles"] is None
    assert goal["max_versions"] is None
    assert goal["fixed_final_architecture"] is None
    assert goal["authority_id"] == CONTINUOUS_AUTONOMOUS_AUTHORITY_ID

    engine = AntigravityResearchEngine(paths, adapter=get_platform_adapter())
    decisions = engine.re_adjudicate_awaiting_authority()
    assert len(decisions) == 1
    assert decisions[0]["decision"] == "ELIGIBLE_PROMOTED"
    assert decisions[0]["promoted_hypothesis_id"] == "H-V011-REGIME-CHANGEPOINT-ARCH-V1"
    # Original archive untouched
    assert archived_path.exists()
    assert (paths.research_root / "hypotheses/runnable/H-V011-REGIME-CHANGEPOINT-ARCH-V1.json").exists()

    mem = ResearchMemoryManager(paths.research_root).load()
    assert not any(str(x).startswith("H-V011-REGIME-CHANGEPOINT-ARCH:") for x in mem["awaiting_authority"])

    ledger = Ledger(paths.research_root / "registry/events.sqlite")
    try:
        assert len(ledger.records("WAIT_AUTHORITY_REEVALUATED")) == 1
    finally:
        ledger.close()


class _ResearchMockBackend(RoleBackend):
    backend_mode = "test_research_mock"
    execution_provenance = "TEST_RESEARCH_MOCK"
    telemetry_mode = "SIMULATED"
    uses_slot_ledger = False

    def __init__(self, baseline_commit: str) -> None:
        self.baseline_commit = baseline_commit
        self.reviewer_saw_implementation_hint = False

    def director_turn(self, job_dir, context):
        return _auto_proposal(self.baseline_commit, dev_seed_count=2)

    def executor_turn(self, job_dir, proposal, port, *, input_schema_summary=None, repair_error=None):
        src = '''
import hashlib, json, pathlib, sys
import numpy as np
raw = pathlib.Path(sys.argv[1]).read_bytes()
actual_sha = hashlib.sha256(raw).hexdigest()
assert actual_sha == sys.argv[2]
data = json.loads(raw.decode("utf-8"))
art_dir = pathlib.Path(sys.argv[3])
ckpt = np.array([float(len(data["dev_seeds"])), 0.25], dtype=np.float32)
ckpt_p = art_dir / "head_ckpt.npy"
np.save(ckpt_p, ckpt)
ckpt_sha = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()
out = {
    "input_sha256": actual_sha,
    "metrics": {"mean_seed_count": float(len(data["dev_seeds"])), "eligible_success_rate": 0.5},
    "ablations": {"full_vs_baseline": 0.5},
    "gradient_ownership_audit": {
        "contract_satisfied": True,
        "modules": {
            "sgd_head": {"role": "trainable", "pre_sha256": "111", "post_sha256": "222", "max_abs_delta": 0.25, "updated": True},
            "regime_gate": {"role": "trainable", "pre_sha256": "333", "post_sha256": "444", "max_abs_delta": 0.1, "updated": True},
            "v09_sparse_backbone": {"role": "frozen", "pre_sha256": "999", "post_sha256": "999", "max_abs_delta": 0.0, "updated": False},
        },
    },
    "checkpoint_manifest": {"head_ckpt": ckpt_sha},
    "raw_artifacts": {"head_ckpt": str(ckpt_p)},
}
print(json.dumps(out))
'''
        inspect_research_source(src)
        return {"summary": "Ran mock research experiment", "python_source": src}

    def reviewer_turn(self, job_dir, proposal, port, executor_source, *, input_schema_summary=None, repair_error=None):
        if "implementation_request" in proposal:
            self.reviewer_saw_implementation_hint = True
        src = '''
import hashlib, json, pathlib, sys
raw = pathlib.Path(sys.argv[1]).read_bytes()
actual_sha = hashlib.sha256(raw).hexdigest()
data = json.loads(raw.decode("utf-8"))
out = {
    "input_sha256": actual_sha,
    "metrics": {"mean_seed_count": float(len(data["dev_seeds"])), "eligible_success_rate": 0.5},
    "gradient_ownership_audit": {
        "contract_satisfied": True,
        "modules": {
            "sgd_head": {"role": "trainable", "pre_sha256": "111", "post_sha256": "222", "max_abs_delta": 0.25, "updated": True},
            "regime_gate": {"role": "trainable", "pre_sha256": "333", "post_sha256": "444", "max_abs_delta": 0.1, "updated": True},
            "v09_sparse_backbone": {"role": "frozen", "pre_sha256": "999", "post_sha256": "999", "max_abs_delta": 0.0, "updated": False},
        },
    },
}
print(json.dumps(out))
'''
        return {
            "verdict": "VERIFIED_RESEARCH",
            "findings": ["Frozen backbone sha unchanged", "Disjoint >=10^12 dev seeds used"],
            "limitations": ["Synthetic unit test mock"],
            "python_source": src,
            "next_question": "Test follow-up hypothesis",
        }

    def critic_turn(self, job_dir, *, proposal, metrics, reviewer_feedback, posthoc_evaluation=None):
        return {
            "assessment": "PARTIALLY_SUPPORTED",
            "interpretation": "Verified continuous research cycle mechanics end-to-end.",
            "counterexamples": "None in unit test.",
            "theory_update": "Keep per-candidate gradient ownership audit active.",
            "next_experiment": "Run real multi-seed H-V011-REGIME-CHANGEPOINT-ARCH-V1.",
            "limitations": "Mock backend test.",
        }


def test_continuous_research_cycle_end_to_end(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    bootstrap_workspace(paths)
    backend = _ResearchMockBackend(paths.baseline_commit)
    engine = AntigravityResearchEngine(paths, adapter=get_platform_adapter(), backend=backend)

    rec = engine.run_single_cycle()
    assert rec["authority_id"] == CONTINUOUS_AUTONOMOUS_AUTHORITY_ID
    assert rec["reviewer_verdict"] == "VERIFIED_RESEARCH"
    assert rec["gradient_ownership_audit"]["executor_audit"]["verified"] is True
    assert not backend.reviewer_saw_implementation_hint

    grad_reg = json.loads((paths.research_root / "authority/GRADIENT_OWNERSHIP_REGISTRY.json").read_text(encoding="utf-8"))
    assert len(grad_reg["registered_contracts"]) == 1
    assert grad_reg["registered_contracts"][0]["hypothesis_id"] == "H-AUTO-TEST-1"

    mem = ResearchMemoryManager(paths.research_root)
    assert mem.verify_lineage() == 1


def test_memory_provenance_and_snapshot_sha256_mirror(tmp_path: Path) -> None:
    from pm_autonomous.drive_sync import build_memory_provenance, sync_research_snapshot_to_repo

    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    paths = RuntimePaths(
        research_root=tmp_path / "research",
        broker_root=tmp_path / "broker",
        workspaces_root=tmp_path / "workspaces",
        baseline_root=BASELINE,
        repo_root=repo_root,
    )
    bootstrap_workspace(paths)
    mem = ResearchMemoryManager(paths.research_root)
    # Create rev 1 (historical cycle id) and rev 6+ style live entry
    mem.record_cycle_update(
        cycle_id="ag-e3615165f9b14785",
        confirmed_entry={"cycle_id": "ag-e3615165f9b14785", "port_id": "v101_event_summary_v1"},
    )
    mem.record_cycle_update(
        cycle_id="ag-live-cycle-5",
        confirmed_entry={"cycle_id": "ag-live-cycle-5", "hypothesis_id": "H-LIVE-5"},
    )
    prov = build_memory_provenance(paths.research_root)
    by_rev = {e["revision"]: e["provenance_class"] for e in prov["revisions"]}
    assert by_rev[0] == "RECONSTRUCTED_HISTORICAL_DURING_VM_RECOVERY"
    assert by_rev[1] == "RECONSTRUCTED_HISTORICAL_DURING_VM_RECOVERY"
    assert by_rev[2] == "LIVE_VM_ORIGINAL"

    git_res = sync_research_snapshot_to_repo(paths, stage_label="TEST_SNAPSHOT", commit_and_push=False)
    assert git_res["all_sha256_verified"] is True
    assert (repo_root / "research_snapshots/antigravity/SNAPSHOT_SHA256_MANIFEST.json").is_file()
    assert (repo_root / "research_snapshots/antigravity/memory/MEMORY_PROVENANCE.json").is_file()

