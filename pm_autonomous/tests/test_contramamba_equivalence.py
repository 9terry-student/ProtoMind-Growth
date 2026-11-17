"""ContraMamba-equivalence, distributed CAS lock, subagent slot, Kaggle recovery, and cold-start restore tests."""

from __future__ import annotations

from datetime import timedelta
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import pytest

from pm_autonomous.coordination import (
    InMemoryRefCasTransport,
    ParallelCoordinator,
)
from pm_autonomous.core import (
    Ledger,
    ResearchMemoryManager,
    RuntimePaths,
    atomic_write_json,
    once_write_json,
)
from pm_autonomous.engine import AntigravityResearchEngine, bootstrap_workspace
from pm_autonomous.isolation import equivalent
from pm_autonomous.ports.v101_diagnostics import (
    collect_unlabeled_trace_input,
    evaluate_unlabeled_changepoints_posthoc,
)
from pm_autonomous.providers.continuous_kaggle import (
    ContinuousKaggleController,
    GPUFailure,
    gpu_code_check,
    park_gpu,
    pending_gpu_due,
)
from pm_autonomous.providers.kaggle_adapter import SimulatedKaggleTransport
from pm_autonomous.restore import restore_workspace_from_snapshot, save_recovery_pointer
from pm_autonomous.roles import AntigravitySubagentBackend
from pm_autonomous.slots import (
    AwaitingAgentTurn,
    RoleSlotLedger,
    classify_slot_failure_v2,
    code_prompt,
    submit_slot_response_file,
)


def _make_paths(tmp_path: Path, baseline: Path) -> RuntimePaths:
    return RuntimePaths(
        research_root=tmp_path / "ag/research",
        broker_root=tmp_path / "ag/broker",
        workspaces_root=tmp_path / "ag/workspaces",
        baseline_root=baseline,
        repo_root=baseline,
    )


def _baseline_root() -> Path:
    from pm_autonomous.supervisor import default_runtime_paths
    return default_runtime_paths().baseline_root


def test_uuid_slots_non_reuse_and_tamper_rejection(tmp_path: Path) -> None:
    mgr = RoleSlotLedger(tmp_path)
    req = {"prompt": "analyze X", "source": {"cycle_id": "c1"}, "output_schema": {"required": ["summary", "python_source"]}}
    s1 = mgr.allocate(cycle_id="c1", role="executor", request=req, provenance={"mode": "test"})
    s2 = mgr.allocate(cycle_id="c1", role="executor", request=req, provenance={"mode": "test"})
    assert s1.name != s2.name

    mgr.claim_intent(s1, execution_mode="TEST")
    with pytest.raises(RuntimeError, match="SLOT_ALREADY_CONSUMED"):
        mgr.claim_intent(s1, execution_mode="TEST")

    cap = mgr.commit_result(
        s1,
        response={"summary": "ok", "python_source": "print(1)"},
        execution_provenance="LIVE_ANTIGRAVITY_AI_SUBAGENT",
        subagent_conversation_id="conv-123",
    )
    assert cap["subagent_conversation_id"] == "conv-123"
    assert mgr.load_verified_result(s1)["response"]["summary"] == "ok"

    # Tamper detection on sealed REQUEST.json
    req_file = s1 / "REQUEST.json"
    req_file.chmod(0o644)
    req_file.write_text('{"tampered":true}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="INTEGRITY_FAILURE:slot REQUEST tamper"):
        mgr.verify_slot_binding(s1)


def test_failure_v2_reclassification_vs_turn_completed_guard(tmp_path: Path) -> None:
    s1 = tmp_path / "slot1"
    s1.mkdir()
    once_write_json(s1 / "FAILURE.json", {"category": "UNKNOWN", "confirmed_failure": True, "message": "exit 1"})
    (s1 / "events.jsonl").write_text(
        json.dumps({"type": "turn.failed", "error": {"message": "You have hit your usage limit"}}) + "\n",
        encoding="utf-8",
    )
    v2 = classify_slot_failure_v2(s1)
    assert v2["category"] == "CODEX_QUOTA"
    assert (s1 / "FAILURE_CLASSIFICATION_V2.json").exists()

    # Never reclassify if turn.completed is present in events.jsonl
    s2 = tmp_path / "slot2"
    s2.mkdir()
    once_write_json(s2 / "FAILURE.json", {"category": "UNKNOWN", "confirmed_failure": True, "message": "ambiguous"})
    (s2 / "events.jsonl").write_text(
        json.dumps({"type": "turn.completed"})
        + "\n"
        + json.dumps({"type": "turn.failed", "error": {"message": "usage limit"}})
        + "\n",
        encoding="utf-8",
    )
    unchanged = classify_slot_failure_v2(s2)
    assert unchanged["category"] == "UNKNOWN"


@pytest.mark.parametrize(
    "a,b,expected",
    [
        ({"x": [1, 2.0]}, {"x": [1.0, 2]}, True),
        ({"x": 1.0}, {"x": 1.0 + 1e-11}, True),
        ({"x": 1.0}, {"x": 1.001}, False),
        ({"x": float("nan")}, {"x": float("nan")}, False),
        ({"x": 1}, {"y": 1}, False),
        ({"x": True}, {"x": 1}, False),
        ({"x": "1.0"}, {"x": "1.00"}, False),
    ],
)
def test_recursive_equivalent_matches_contramamba(a, b, expected) -> None:
    assert equivalent(a, b) is expected


def test_reviewer_p6_prompt_never_receives_implementation_request() -> None:
    proposal = {
        "hypothesis_id": "H-TEST",
        "question": "scientific specification",
        "competing_hypotheses": "H1 vs H2",
        "falsifier": "exact falsifier",
        "data_split": "disjoint split",
        "controls": "control",
        "output_contract": "exact numeric outputs",
        "implementation_request": "SECRET_EXECUTOR_IMPLEMENTATION_HINT",
    }
    p6_prompt = code_prompt(proposal, {}, "reviewer")
    ex_prompt = code_prompt(proposal, {}, "executor")
    assert "SECRET_EXECUTOR_IMPLEMENTATION_HINT" not in p6_prompt
    assert "scientific specification" in p6_prompt
    assert "SECRET_EXECUTOR_IMPLEMENTATION_HINT" in ex_prompt


def test_continuous_kaggle_preflight_backoff_non_resubmit_and_park_gpu(tmp_path: Path) -> None:
    paths = _make_paths(tmp_path, _baseline_root())
    bootstrap_workspace(paths)
    ctrl = ContinuousKaggleController(paths, transport=SimulatedKaggleTransport(), approved_gpu_operations=frozenset({"approved_gpu"}))

    # Preflight math (RESOURCE_BUSY vs QUOTA vs PAID_EXPANSION)
    with pytest.raises(GPUFailure, match="QUOTA"):
        ctrl.preflight_quota(
            SimpleNamespace(
                total_time_allowed=timedelta(seconds=108000),
                minimum_time_allowed=timedelta(seconds=108000),
                time_used=timedelta(seconds=108000),
                time_reserved=timedelta(seconds=0),
                is_pay_to_scale_enabled=False,
            )
        )
    with pytest.raises(GPUFailure, match="RESOURCE_BUSY"):
        ctrl.preflight_quota(
            SimpleNamespace(
                total_time_allowed=timedelta(seconds=108000),
                minimum_time_allowed=timedelta(seconds=108000),
                time_used=timedelta(seconds=0),
                time_reserved=timedelta(seconds=50),
                is_pay_to_scale_enabled=False,
            )
        )
    with pytest.raises(GPUFailure, match="PAID_EXPANSION"):
        ctrl.preflight_quota(SimpleNamespace(is_pay_to_scale_enabled=True))

    # AST GPU check
    with pytest.raises(GPUFailure, match="GPU_IMPORT_DENIED"):
        gpu_code_check("import requests\ndef run(m, r, n): pass\n")
    with pytest.raises(GPUFailure, match="GPU_ATTRIBUTE_DENIED"):
        gpu_code_check("def run(m, r, n):\n    m.backward()\n")

    # Submission unknown never resends and enforces read backoff
    cycle_dir = tmp_path / "cycle-gpu"
    cycle_dir.mkdir()
    class FlakyTransport(SimulatedKaggleTransport):
        def __init__(self) -> None:
            super().__init__()
            self.push_calls = 0
            self.status_calls = 0
        def push(self, manifest, script_path):
            self.push_calls += 1
            raise TimeoutError("unknown network timeout after submit")
        def status(self, manifest):
            self.status_calls += 1
            raise ConnectionError("remote read 503")

    flaky = FlakyTransport()
    ctrl_flaky = ContinuousKaggleController(
        paths,
        transport=flaky,
        approved_gpu_operations=frozenset({"posthoc_evaluator_diagnostic"}),
    )
    prop = {
        "question": "q", "evidence": "e", "competing_hypotheses": "c", "mechanism": "m",
        "falsifier": "f", "implementation": "i", "data_split": "d", "controls": "ct",
        "ablations": "a", "independent_validation": "iv", "resources": "gpu",
        "success": "s", "failure": "fl", "unresolved": "u",
        "hypothesis_id": "H-GPU-TEST", "parent_hypothesis_id": "ROOT",
        "authority_id": "PM-USER-20261116-DIAGNOSTIC", "baseline_commit": paths.baseline_commit,
        "operation": "posthoc_evaluator_diagnostic",
        "training": False, "oracle_to_model": False, "new_gradient": False, "external_data": False, "gpu": False,
    }
    valid_gpu = "def run(model, result, native_check):\n    result['observations'] = {'x': 1}\n"
    for _ in range(3):
        with pytest.raises(GPUFailure, match="GPU_READ_BACKOFF"):
            ctrl_flaky.step(cycle_dir=cycle_dir, proposal=prop, executor_source=valid_gpu, reviewer_source=valid_gpu)
    assert flaky.push_calls == 1
    assert flaky.status_calls == 1

    # park_gpu & pending_gpu_due allow CPU fallback while GPU waits
    st = {"memory": {"seq": 1}, "current_cycle": str(cycle_dir)}
    park_gpu(st, cycle_dir, {"category": "GPU_READ_BACKOFF", "details": {"next_retry_at": 0}}, now=100.0)
    assert st["gpu_disabled"] == "PENDING_GPU"
    assert pending_gpu_due(st, now=200.0) is None  # memory seq hasn't advanced yet
    st["memory"]["seq"] = 2
    assert pending_gpu_due(st, now=200.0) is not None


def test_distributed_cas_lock_concurrent_race_contention(tmp_path: Path) -> None:
    transport = InMemoryRefCasTransport()
    baseline = _baseline_root()
    n_hosts = 8
    barrier = threading.Barrier(n_hosts)
    results = []
    lock = threading.Lock()

    def worker(idx: int) -> None:
        p = RuntimePaths(
            research_root=tmp_path / f"host_{idx}/research",
            broker_root=tmp_path / f"host_{idx}/broker",
            workspaces_root=tmp_path / f"host_{idx}/workspaces",
            baseline_root=baseline,
            repo_root=baseline,
            agent_id=f"ag-host-{idx}",
        )
        coord = ParallelCoordinator(p, distributed_transport=transport)
        barrier.wait()
        res = coord.claim(
            cycle_id=f"c-{idx}",
            hypothesis_id="H-RACE",
            port_identity="port-abc",
            proposal_fingerprint="fp-1",
            ttl_seconds=600.0,
        )
        with lock:
            results.append((idx, res))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_hosts)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    winners = [r for _, r in results if r.acquired]
    losers = [r for _, r in results if not r.acquired]
    assert len(winners) == 1
    assert winners[0].lock_scope == "DISTRIBUTED_GITHUB_REF_CAS"
    assert len(losers) == n_hosts - 1


def test_subagent_slot_resumption_bounded_repair_and_restore(tmp_path: Path) -> None:
    baseline = _baseline_root()
    paths = _make_paths(tmp_path, baseline)
    bootstrap_workspace(paths)

    backend = AntigravitySubagentBackend(paths.research_root)
    engine = AntigravityResearchEngine(paths, backend=backend)

    # 1. Cycle starts -> pauses at DIRECTOR slot
    with pytest.raises(AwaitingAgentTurn) as dir_wait:
        engine.run_single_cycle()
    assert dir_wait.value.role == "director"
    director_slot = dir_wait.value.slot_dir

    submit_slot_response_file(
        director_slot,
        {
            "question": "Count stored confirmation summary cleanly via live subagent slot",
            "evidence": "Baseline logs saved",
            "competing_hypotheses": "H1 vs H2",
            "mechanism": "Gate logs reflect spec rejection",
            "falsifier": "approved >= 15",
            "implementation": "v101_event_summary_v1",
            "data_split": "frozen ep<=112",
            "controls": "all 50 runs vs 5 growth runs",
            "ablations": "none",
            "independent_validation": "independent pure Python recomputation",
            "resources": "cpu=1",
            "success": "exact match",
            "failure": "mismatch",
            "unresolved": "regime mixing next",
            "hypothesis_id": "H-SUBAGENT-SLOT-01",
            "parent_hypothesis_id": "ROOT",
            "authority_id": "PM-USER-20261116-DIAGNOSTIC",
            "baseline_commit": paths.baseline_commit,
            "operation": "stored_evidence_diagnostic",
            "training": False,
            "oracle_to_model": False,
            "new_gradient": False,
            "external_data": False,
            "gpu": False,
        },
        subagent_conversation_id="live-director-conv-01",
    )

    # 2. Resume -> pauses at EXECUTOR slot
    with pytest.raises(AwaitingAgentTurn) as exec_wait:
        engine.run_single_cycle()
    assert exec_wait.value.role == "executor"

    # Submit intentionally buggy executor code to test bounded single-shot repair slot!
    submit_slot_response_file(
        exec_wait.value.slot_dir,
        {"summary": "buggy v1", "python_source": "raise RuntimeError('intentional bug')"},
        subagent_conversation_id="live-exec-conv-01",
    )

    # 3. Resume -> hits runtime error -> spawns immutable `executor` repair slot!
    with pytest.raises(AwaitingAgentTurn) as repair_wait:
        engine.run_single_cycle()
    assert repair_wait.value.role == "executor"
    assert repair_wait.value.slot_dir != exec_wait.value.slot_dir

    from pm_autonomous.roles import _EXECUTOR_SOURCES, _REVIEWER_SOURCES
    submit_slot_response_file(
        repair_wait.value.slot_dir,
        {"summary": "repaired v2", "python_source": _EXECUTOR_SOURCES["v101_event_summary_v1"]},
        subagent_conversation_id="live-exec-repair-conv-02",
    )

    # 4. Resume -> pauses at REVIEWER slot
    with pytest.raises(AwaitingAgentTurn) as rev_wait:
        engine.run_single_cycle()
    assert rev_wait.value.role == "reviewer"
    assert "blindworld" not in (rev_wait.value.slot_dir / "PROMPT.md").read_text(encoding="utf-8").lower()
    submit_slot_response_file(
        rev_wait.value.slot_dir,
        {
            "verdict": "VERIFIED_DIAGNOSTIC",
            "findings": "AST and isolation verified cleanly.",
            "limitations": "Post-hoc frozen summary only.",
            "python_source": _REVIEWER_SOURCES["v101_event_summary_v1"],
            "next_question": "Inspect unlabeled changepoints",
        },
        subagent_conversation_id="live-rev-conv-01",
    )

    # 5. Resume -> pauses at CRITIC slot
    with pytest.raises(AwaitingAgentTurn) as critic_wait:
        engine.run_single_cycle()
    assert critic_wait.value.role == "critic"
    submit_slot_response_file(
        critic_wait.value.slot_dir,
        {
            "assessment": "SATISFIED",
            "interpretation": "Confirmed missing_spec=1433 out of 1544 gate events.",
            "counterexamples": [],
            "theory_update": "Gate pre-spec rejection dominates growth failures.",
            "next_experiment": "Test unlabeled changepoint detectability",
            "limitations": ["Post-hoc diagnostic only"],
        },
        subagent_conversation_id="live-critic-conv-01",
    )

    # 6. Final resume completes full cycle cleanly!
    rec = engine.run_single_cycle()
    assert rec["execution_provenance"] == "LIVE_ANTIGRAVITY_AI_SUBAGENT"
    assert rec["critic_assessment"] == "SATISFIED"
    assert rec["metrics"]["missing_spec"] == 1433

    # 7. Cold-start pointer + delete events.sqlite + restore & verify!
    ptr = save_recovery_pointer(paths, pointer_path=tmp_path / "pointer.json")
    assert ptr.exists()
    db_path = paths.research_root / "registry/events.sqlite"
    db_path.unlink()
    restored = restore_workspace_from_snapshot(paths)
    assert restored["restored"] is True
    assert restored["completed_cycles_restored"] == 1
    assert restored["memory_revisions_verified"] == 1

    # 8. Memory monotone regression detection
    mem_mgr = ResearchMemoryManager(paths.research_root)
    assert mem_mgr.verify_lineage() == 1
    rev1 = paths.research_root / "memory/revision-000001.json"
    bad = json.loads(rev1.read_text(encoding="utf-8"))
    bad["confirmed_facts"] = []
    rev1.write_text(json.dumps(bad) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="MEMORY_HEAD_WOULD_FORK_OR_REGRESS"):
        mem_mgr.verify_lineage()


def test_unlabeled_trace_port_contains_zero_oracle_labels(tmp_path: Path) -> None:
    dest = tmp_path / "unlabeled.json"
    collect_unlabeled_trace_input(_baseline_root(), dest)
    raw = dest.read_text(encoding="utf-8")
    doc = json.loads(raw)
    assert doc["oracle_fields_present"] is False
    assert len(doc["runs"]) == 5
    assert len(doc["runs"][0]["episodes"]) == 144
    # Strictly verify NO oracle spec/phase keywords appear in serialized payload
    for forbidden in ("true_th", "true_c", "in_active_phase", "blindworld", "actually_approved"):
        assert forbidden not in raw

    score = evaluate_unlabeled_changepoints_posthoc(
        [[17, 49, 81, 113, 129]] * 5,
        tolerance=3,
    )
    assert score["precision"] == 1.0
    assert score["recall"] == 1.0
    assert score["mean_signed_lag_matched"] == 1.0


def test_isolation_supports_pure_python_classes_and_falsified_memory(tmp_path: Path) -> None:
    from pm_autonomous.adapters import get_platform_adapter
    from pm_autonomous.isolation import run_isolated_source
    from pm_autonomous.core import sha_file
    from pm_autonomous.supervisor import run_continuous_loop

    inp = tmp_path / "inp.json"
    inp.write_text('{"v": 7}\n', encoding="utf-8")
    out = tmp_path / "out.json"
    sha = sha_file(inp)
    cls_source = (
        "import hashlib, json, sys\n"
        "class Box:\n"
        "    def __init__(self, n):\n"
        "        self.n = n\n"
        "    def mul(self, k):\n"
        "        return self.n * k\n"
        "raw = open(sys.argv[1], 'rb').read()\n"
        "h = hashlib.sha256(raw).hexdigest()\n"
        "d = json.loads(raw.decode('utf-8'))\n"
        "print(json.dumps({'input_sha256': h, 'metrics': {'ans': Box(d['v']).mul(3)}}))\n"
    )
    res = run_isolated_source(
        source=cls_source,
        input_path=inp,
        output_path=out,
        work_dir=tmp_path / "cls_work",
        adapter=get_platform_adapter(),
    )
    assert res["input_sha256"] == sha
    assert res["metrics"]["ans"] == 21

    # Verify supervisor bounds TRANSIENT_FAILURE instead of infinite spin when max_transient_failures=1
    paths = RuntimePaths(
        research_root=tmp_path / "ws/research",
        broker_root=tmp_path / "ws/broker",
        workspaces_root=tmp_path / "ws/workspaces",
        baseline_root=_baseline_root(),
        repo_root=Path(__file__).resolve().parents[2],
    )
    bootstrap_workspace(paths)

    class _FailingEngine:
        def __init__(self, p: RuntimePaths) -> None:
            self.paths = p

        def run_single_cycle(self) -> dict:
            raise RuntimeError("TRANSIENT_FAILURE:simulated_boom")

    loop_res = run_continuous_loop(
        _FailingEngine(paths),  # type: ignore[arg-type]
        max_cycles=1,
        poll_interval_seconds=0.0,
        transient_backoff_seconds=0.0,
        max_transient_failures=1,
    )
    assert loop_res["status"] == "TRANSIENT_FAILURE"
    assert loop_res["completed_this_run"] == 0

    mem = ResearchMemoryManager(paths.research_root)
    mem.record_cycle_update(
        cycle_id="c-falsif-1",
        confirmed_entry={"cycle_id": "c-falsif-1", "metrics": {"f1": 0.0}},
        falsified_entry={"cycle_id": "c-falsif-1", "assessment": "FALSIFIED", "summary": "F1=0"},
        next_question="Test upper-tail divergence",
        parent_hypothesis_id="H-V011-CHANGEPOINT-PREREQ",
    )
    assert mem.verify_lineage() == 1
    assert len(mem.load()["falsified"]) == 1

