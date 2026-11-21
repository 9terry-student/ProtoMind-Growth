"""Comprehensive black-box, fault-injection, isolation, and custody audit tests for planner_ops."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

from planner_ops.admin_setup.verify_install_boundary import verify_install_boundary
from planner_ops.codex_courier import (
    DISABLED_CODEX_FEATURES,
    MAX_STREAM_BYTES,
    build_codex_command,
    parse_completed_codex_events,
    role_output_schema,
)
from planner_ops.custody import AuditChain, load_verified_planner_history
from planner_ops.exporter import export_basis_to_inbox
from planner_ops.orchestrator import (
    PlannerOpsLayout,
    acquire_wake_lock,
    invoke_isolated_planner,
    request_stop,
    run_wake,
)
from planner_ops.runtime_pins import (
    EXPECTED_PLANNER_PY_SHA256,
    EXPECTED_RUN_SH_SHA256,
    PACKAGE_ROOT,
    RUNTIME_DIR,
    atomic_write_json,
    sha256_bytes,
    verify_codex_pin,
    verify_planner_runtime_pins,
)
from planner_ops.usage_gate import UsageLedger, UsageLimits, inspect_provider_limits
from planner_ops.windows_job import JobLimits, finish_bounded_job, run_bounded_job, start_bounded_job


def _sample_basis() -> dict:
    return {
        "revision": 23,
        "memory_sha256": "a" * 64,
        "research": {
            "objective": "Explain the measured discrepancy without running unauthorized experiments.",
            "protected_status": {"e0": "SCIENTIFIC_HOLD", "cycle_15": "PROTECTED"},
            "evidence": {
                "E1": {"source": "Verified public summary", "summary": "Five events in sample A, zero in B."},
                "E2": {"source": "Verified secondary summary", "summary": "Stratum variance differs by 2x."},
            },
            "historical_questions": ["Does the old proposal repeat its own falsifier?"],
        },
    }


def _candidate(question: str, *, analysis: bool = False, priority: int = 4) -> dict:
    c = {
        "kind": "EXISTING_RESULT_ANALYSIS" if analysis else "PLAN_ONLY",
        "plan": {
            "question": question,
            "expected_effect": "A exceeds B across aligned strata",
            "competing_explanation": "Sampling geometry differs across strata",
            "falsification": "A does not exceed B once geometry is matched",
            "controls": "Hold geometry and sample budget constant",
            "independent_variable": "Stratum alignment",
            "outcome_metrics": "Paired incidence difference",
            "sample_unit": "Independent seed pair",
            "leakage_guard": "Keep scoring labels isolated before analysis",
            "stop_condition": "Stop at fixed paired budget",
            "negative_learning": "Rule out uniform stratum effect",
        },
        "refs": ["E1"],
        "scores": {"information_gain": priority, "verification": 4, "novelty": 3, "cost": 0},
        "novelty_basis": "Distinguishes geometry confound from genuine stratum effect.",
        "analysis": None,
    }
    if analysis:
        c["analysis"] = {
            "observation": "Five events in A and zero in B in E1.",
            "inference": "Stratum imbalance may explain part of the gap.",
            "limitation": "No paired interventional measurement exists yet.",
        }
    return c


def _make_stub_executor(scripted_answers: list[dict], *, tokens: tuple[int, int] = (1200, 300), stop_on_call: Path | None = None):
    """Deterministic local role executor that writes authentic sealed role records (no network)."""
    call_counter = {"n": 0}

    def _exec(request, *, config, usage_ledger, usage_limits, day_utc=None):
        task = request["task"]
        run_dir = config.records_dir / task["id"]
        answer_path = run_dir / "answer.json"
        obs_path = run_dir / "observation.json"
        if answer_path.exists():
            # Replay cached verified answer (0 new calls)
            answer_raw = answer_path.read_bytes()
            obs_raw = obs_path.read_bytes()
            obs = json.loads(obs_raw)
            if obs["answer_sha256"] != sha256_bytes(answer_raw):
                raise RuntimeError("TAMPER_DETECTED: cached answer mismatch")
            events_raw = (run_dir / "events.jsonl").read_bytes()
            if obs["events_sha256"] != sha256_bytes(events_raw):
                raise RuntimeError("TAMPER_DETECTED: cached events mismatch")
            return json.loads(answer_raw), obs, False

        if run_dir.exists():
            raise RuntimeError("INCOMPLETE_ROLE_ATTEMPT: prior attempt missing completed answer")

        if any(p.exists() or p.is_symlink() for p in config.stop_paths):
            raise RuntimeError("STOPPED: stop active before stub role call")

        idx = call_counter["n"]
        call_counter["n"] += 1
        answer_obj = scripted_answers[idx]
        if stop_on_call is not None:
            stop_on_call.write_text("STOP\n", encoding="utf-8")

        run_dir.mkdir(parents=True, exist_ok=False)
        prompt_path = run_dir / "prompt.json"
        events_path = run_dir / "events.jsonl"
        job_path = run_dir / "job.json"

        prompt_path.write_bytes(request["prompt"].encode("utf-8"))
        usage = {
            "input_tokens": tokens[0],
            "cached_input_tokens": 0,
            "output_tokens": tokens[1],
            "reasoning_output_tokens": 20,
        }
        events_lines = [
            json.dumps({"type": "thread.started", "thread_id": f"stub-thread-{idx}"}),
            json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": json.dumps(answer_obj)}}),
            json.dumps({"type": "turn.completed", "usage": usage}),
        ]
        events_path.write_text("\n".join(events_lines) + "\n", encoding="utf-8")
        job_receipt = {
            "reason": "COMPLETED",
            "returncode": 0,
            "active_processes": 0,
            "wall_seconds": 0.1,
            "cpu_seconds": 0.01,
            "peak_committed_bytes": 1024 * 1024,
        }
        atomic_write_json(job_path, job_receipt)
        usage_ledger.record_call(
            task_id=task["id"],
            role=task["role"],
            status="COMPLETED",
            usage=usage,
            job_receipt=job_receipt,
            day_utc=day_utc,
        )
        usage_ledger.check_observed_call_tokens(usage, usage_limits)

        response = {"task_id": task["id"], "request_sha256": task["request_sha256"], "answer": answer_obj}
        atomic_write_json(answer_path, response)
        obs = {
            "task_id": task["id"],
            "role": task["role"],
            "thread_id": f"stub-thread-{idx}",
            "request_sha256": task["request_sha256"],
            "usage": usage,
            "job_reason": "COMPLETED",
            "prompt_sha256": sha256_bytes(prompt_path.read_bytes()),
            "events_sha256": sha256_bytes(events_path.read_bytes()),
            "job_sha256": sha256_bytes(job_path.read_bytes()),
            "answer_sha256": sha256_bytes(answer_path.read_bytes()),
        }
        atomic_write_json(obs_path, obs)
        return response, obs, True

    return _exec, call_counter


class PlannerOpsAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="pm-planner-test-")
        self.addCleanup(self._tmp.cleanup)
        self.tmp_root = Path(self._tmp.name)
        self.ops_root = self.tmp_root / "planner_root"
        self.ext_cp = self.tmp_root / "external_custody" / "planner_checkpoint.json"
        self.layout = PlannerOpsLayout.from_root(self.ops_root, external_checkpoint_path=self.ext_cp)
        self.layout.ensure_dirs(create_inbox=True)
        atomic_write_json(self.layout.inbox_dir / "basis.json", _sample_basis())

    def test_01_zero_pm_autonomous_or_b107d3f_imports(self) -> None:
        for py_file in sorted(PACKAGE_ROOT.rglob("*.py")):
            if py_file.name == "audit_planner.py":
                continue
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(alias.name.startswith("pm_autonomous"), f"Forbidden import in {py_file}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    self.assertFalse(mod.startswith("pm_autonomous"), f"Forbidden import in {py_file}")

    def test_02_runtime_pins_and_code_swap_rejected(self) -> None:
        pins = verify_planner_runtime_pins(RUNTIME_DIR)
        self.assertEqual(pins["planner_py_sha256"], EXPECTED_PLANNER_PY_SHA256)
        self.assertEqual(pins["run_sh_sha256"], EXPECTED_RUN_SH_SHA256)

        # Tamper planner.py -> must fail closed before dispatch
        bad_rt = self.tmp_root / "tampered_runtime"
        shutil.copytree(RUNTIME_DIR, bad_rt)
        (bad_rt / "planner.py").write_bytes((bad_rt / "planner.py").read_bytes() + b"\n# tampered\n")
        with self.assertRaisesRegex(RuntimeError, "RUNTIME_PIN_MISMATCH"):
            verify_planner_runtime_pins(bad_rt)

        # Tamper run.sh -> must fail closed
        bad_rt2 = self.tmp_root / "tampered_runtime2"
        shutil.copytree(RUNTIME_DIR, bad_rt2)
        (bad_rt2 / "run.sh").write_bytes((bad_rt2 / "run.sh").read_bytes() + b"\n# tampered\n")
        with self.assertRaisesRegex(RuntimeError, "RUNTIME_PIN_MISMATCH"):
            verify_planner_runtime_pins(bad_rt2)

        # Tamper codex.exe -> must fail closed
        fake_codex = self.tmp_root / "fake_codex.exe"
        fake_codex.write_bytes(b"MZ-fake-binary")
        with self.assertRaisesRegex(RuntimeError, "CODEX_PIN_MISMATCH"):
            verify_codex_pin(fake_codex)

    def test_03_path_boundaries_block_official_roots_and_hardlinks(self) -> None:
        for forbidden in (
            Path(r"C:\pm-ag-workspace\research"),
            Path(r"C:\pm-ag-workspace\research\sub"),
            Path(r"C:\pm-ag-workspace\ProtoMind-Growth-worktree"),
            Path(r"C:\pm-autonomous-research"),
            Path(r"C:\pm-e0-development"),
            RUNTIME_DIR,
        ):
            bad_layout = PlannerOpsLayout.from_root(forbidden)
            with self.assertRaisesRegex(RuntimeError, "PATH_BOUNDARY"):
                bad_layout.validate_boundaries()

        # Overlapping inbox/state rejected
        overlap = PlannerOpsLayout(
            root_dir=self.ops_root,
            inbox_dir=self.ops_root / "same",
            staging_inbox_dir=self.ops_root / "staging2",
            state_dir=self.ops_root / "same",
            audit_dir=self.ops_root / "audit2",
            records_dir=self.ops_root / "rec2",
        )
        with self.assertRaisesRegex(RuntimeError, "PATH_BOUNDARY"):
            overlap.validate_boundaries()

        # Hardlinked audit_chain rejected
        chain = AuditChain(self.layout.audit_chain_path)
        chain.append("INIT", {"ok": True})
        os.link(self.layout.audit_chain_path, self.tmp_root / "hardlink_audit.jsonl")
        with self.assertRaisesRegex(RuntimeError, "UNSAFE_FILE"):
            AuditChain(self.layout.audit_chain_path)

    def test_04_exporter_readonly_and_official_immutability(self) -> None:
        official_root = Path(r"C:\pm-ag-workspace\research")
        tracked = [
            official_root / "memory" / "LATEST.json",
            official_root / "state" / "STATUS.json",
            official_root / "state" / "GOAL.json",
        ]
        before = {p: sha256_bytes(p.read_bytes()) for p in tracked}
        out = export_basis_to_inbox(self.layout.inbox_dir, include_archive_summary=False)
        self.assertEqual(out["revision"], 23)
        self.assertEqual(out["memory_sha256"], "7cae685f0980e6ac9ecacc895554b9271b61c7073bf043c3478e9ddbc92799bb")
        after = {p: sha256_bytes(p.read_bytes()) for p in tracked}
        self.assertEqual(before, after)

    def test_05_windows_job_native_limits_and_stop_tree_kill(self) -> None:
        if os.name != "nt":
            self.skipTest("Windows Job tests run on Windows")
        work = self.tmp_root / "job_faults"
        work.mkdir()
        stop_file = work / "STOP"

        # 5a. WALL_LIMIT
        r_wall = run_bounded_job(
            [sys.executable, "-I", "-S", "-B", "-c", "import time; time.sleep(30)"],
            work,
            JobLimits(cpu_seconds=None, wall_seconds=0.6, memory_bytes=128 * 1024**2),
            (stop_file,),
        )
        self.assertEqual(r_wall["reason"], "WALL_LIMIT")
        self.assertEqual(r_wall["active_processes"], 0)

        # 5b. CPU_LIMIT
        r_cpu = run_bounded_job(
            [sys.executable, "-I", "-S", "-B", "-c", "x=0\nwhile True:\n x+=1"],
            work,
            JobLimits(cpu_seconds=0.35, wall_seconds=5.0, memory_bytes=128 * 1024**2),
            (stop_file,),
        )
        self.assertEqual(r_cpu["reason"], "CPU_LIMIT")
        self.assertEqual(r_cpu["active_processes"], 0)

        # 5c. MEMORY_LIMIT
        r_mem = run_bounded_job(
            [sys.executable, "-I", "-S", "-B", "-c", "b = bytearray(120 * 1024 * 1024)\nimport time; time.sleep(5)"],
            work,
            JobLimits(cpu_seconds=None, wall_seconds=5.0, memory_bytes=48 * 1024**2),
            (stop_file,),
        )
        self.assertIn(r_mem["reason"], {"MEMORY_LIMIT", "WORKER_FAILED"})
        self.assertEqual(r_mem["active_processes"], 0)

        # 5d. STREAM_LIMIT
        out_f = work / "flood.out"
        err_f = work / "flood.err"
        in_f = work / "empty.in"
        in_f.write_bytes(b"")
        with in_f.open("rb") as si, out_f.open("wb") as so, err_f.open("wb") as se:
            r_stream = run_bounded_job(
                [sys.executable, "-I", "-S", "-B", "-c", "import sys, time\nfor _ in range(500):\n sys.stdout.write('A'*4096); sys.stdout.flush(); time.sleep(0.01)"],
                work,
                JobLimits(cpu_seconds=None, wall_seconds=5.0, memory_bytes=128 * 1024**2, max_stream_bytes=32_768),
                (stop_file,),
                streams=(si, so, se),
                stream_paths=(out_f, err_f),
            )
        self.assertEqual(r_stream["reason"], "STREAM_LIMIT")
        self.assertEqual(r_stream["active_processes"], 0)

        # 5e. DESCENDANTS_AFTER_PARENT_EXIT
        child_script = work / "spawn_orphan.py"
        child_script.write_text(
            "import subprocess, sys\n"
            "subprocess.Popen([sys.executable, '-I', '-S', '-B', '-c', 'import time; time.sleep(30)'])\n",
            encoding="utf-8",
        )
        r_desc = run_bounded_job(
            [sys.executable, "-I", "-S", "-B", str(child_script)],
            work,
            JobLimits(cpu_seconds=None, wall_seconds=5.0, memory_bytes=128 * 1024**2),
            (stop_file,),
        )
        self.assertEqual(r_desc["reason"], "DESCENDANTS_AFTER_PARENT_EXIT")
        self.assertGreaterEqual(r_desc["processes"], 2)
        self.assertEqual(r_desc["active_processes"], 0)

        # 5f. Mid-flight STOP kills 3-process tree cleanly
        tree_script = work / "tree.py"
        tree_script.write_text(
            "import os, subprocess, sys, time\n"
            "lvl = int(sys.argv[1])\n"
            "print(f'pid:{os.getpid()}', flush=True)\n"
            "if lvl > 0:\n"
            "    subprocess.Popen([sys.executable, '-I', '-S', '-B', __file__, str(lvl - 1)])\n"
            "else:\n"
            "    print('grandchild-ready', flush=True)\n"
            "time.sleep(30)\n",
            encoding="utf-8",
        )
        t_in, t_out, t_err = work / "t.in", work / "t.out", work / "t.err"
        t_in.write_bytes(b"")
        with t_in.open("rb") as si, t_out.open("wb") as so, t_err.open("wb") as se:
            sup = start_bounded_job(
                [sys.executable, "-I", "-S", "-B", str(tree_script), "2"],
                work,
                JobLimits(cpu_seconds=None, wall_seconds=10.0, memory_bytes=192 * 1024**2),
                (stop_file,),
                streams=(si, so, se),
                stream_paths=(t_out, t_err),
            )
            deadline = time.monotonic() + 5.0
            while b"grandchild-ready" not in t_out.read_bytes() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertIn(b"grandchild-ready", t_out.read_bytes())
            stop_file.write_text("STOP\n", encoding="utf-8")
            r_stop = finish_bounded_job(sup, timeout=5.0)
        self.assertEqual(r_stop["reason"], "STOPPED")
        self.assertGreaterEqual(r_stop["processes"], 3)
        self.assertEqual(r_stop["active_processes"], 0)

    def test_06_stop_vs_role_call_race_conditions(self) -> None:
        # 6a. STOP created right after role call completes, BEFORE submit -> blocked!
        director_ans = {
            "candidates": [_candidate("Q1: Does geometry drive gap?"), _candidate("Q2: Does time lag drive gap?", priority=2)],
            "no_new_information": None,
        }
        exec_fn, counter = _make_stub_executor([director_ans], stop_on_call=self.layout.state_dir / "STOP")
        res = run_wake(self.layout, usage_limits=UsageLimits(max_calls_per_wake=2), role_executor=exec_fn)
        self.assertEqual(res["status"], "STOPPED")
        self.assertEqual(counter["n"], 1)
        # History must contain ONLY the DISPATCH (no RESPONSE submitted after STOP!)
        events = load_verified_planner_history(self.layout.state_dir)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["body"]["stage"], "DISPATCH")

        # 6b. Subsequent wake while STOP exists -> 0 calls, STOPPED
        res2 = run_wake(self.layout, usage_limits=UsageLimits(max_calls_per_wake=2), role_executor=exec_fn)
        self.assertEqual(res2["status"], "STOPPED")
        self.assertEqual(counter["n"], 1)

        # 6c. Cooperative request_stop creates both markers cleanly
        layout2 = PlannerOpsLayout.from_root(self.tmp_root / "stop_coop")
        layout2.ensure_dirs(create_inbox=True)
        atomic_write_json(layout2.inbox_dir / "basis.json", _sample_basis())
        s_out = request_stop(layout2)
        self.assertEqual(s_out["status"], "STOPPED")
        self.assertTrue((layout2.state_dir / "STOP").exists())
        self.assertTrue((layout2.audit_dir / "STOP").exists())

    def test_07_anti_completion_and_invalid_proposals_rejected(self) -> None:
        director_ans = {
            "candidates": [
                _candidate("Does the old proposal repeat its own falsifier?", priority=4),  # historical duplicate
                _candidate("Can two strata differ under matched geometry?", analysis=True, priority=4),
                _candidate("Does sample ordering induce bias?", analysis=False, priority=3),
            ],
            "no_new_information": None,
        }
        # Reviewer flags blocking issue on candidate 1 -> MUST become WRONG_INFERENCE even with SUPPORTED_ANALYSIS
        rev1 = {
            "decision": "SUPPORTED_ANALYSIS",
            "findings": "Contradiction between inference and E1 counts.",
            "next_question": "Resolve E1 count mismatch.",
            "blocking_issues": ["Inference contradicts E1 recorded zero in B."],
        }
        rev2 = {
            "decision": "DESIGN_ONLY",
            "findings": "Well-formed falsifiable design; awaits execution authority.",
            "next_question": "Check secondary stratum variance.",
            "blocking_issues": [],
        }
        exec_fn, counter = _make_stub_executor([director_ans, rev1, rev2])
        res = run_wake(self.layout, usage_limits=UsageLimits(max_calls_per_wake=4), role_executor=exec_fn)
        self.assertFalse(res["execution_authorized"])
        self.assertEqual(res["artifact_type"], "RESEARCH_DESIGN_PROPOSAL")
        self.assertEqual(res["status"], "NO_NEW_INFORMATION")
        self.assertEqual(counter["n"], 3)

        submits = [s["submit"]["status"] for s in res["steps"] if "submit" in s]
        self.assertEqual(submits, ["NEW_HYPOTHESIS", "WRONG_INFERENCE", "WAIT_EXECUTION_AUTHORITY"])

        # Subsequent wake must NOT regenerate duplicates or invoke Codex
        hist_before = (self.layout.state_dir / "history.json").read_bytes()
        res_steady = run_wake(self.layout, usage_limits=UsageLimits(max_calls_per_wake=2), role_executor=exec_fn)
        self.assertEqual(res_steady["status"], "NO_NEW_INFORMATION")
        self.assertEqual(res_steady["calls_dispatched_this_wake"], 0)
        self.assertEqual(counter["n"], 3)
        self.assertEqual((self.layout.state_dir / "history.json").read_bytes(), hist_before)

    def test_08_interruption_recovery_cached_replay_and_pending_alternatives(self) -> None:
        director_ans = {
            "candidates": [
                _candidate("Candidate Alpha: geometry confound?", priority=4),
                _candidate("Candidate Beta: timing confound?", priority=3),
                _candidate("Candidate Gamma: variance confound?", priority=1),
            ],
            "no_new_information": None,
        }
        rev_a = {"decision": "DESIGN_ONLY", "findings": "Sound A", "next_question": "Check B", "blocking_issues": []}
        rev_b = {"decision": "DUPLICATE", "findings": "Semantic dup of A", "next_question": "Check C", "blocking_issues": []}
        rev_c = {"decision": "DESIGN_ONLY", "findings": "Sound C", "next_question": "Done", "blocking_issues": []}
        exec_fn, counter = _make_stub_executor([director_ans, rev_a, rev_b, rev_c])

        # Wake 1: 1 call -> Director only -> 3 remaining
        w1 = run_wake(self.layout, usage_limits=UsageLimits(max_calls_per_wake=1), role_executor=exec_fn)
        self.assertEqual(w1["planner_status"]["remaining"], 3)
        self.assertEqual(counter["n"], 1)

        # Wake 2: 1 call -> Reviewer for Alpha -> 2 remaining
        w2 = run_wake(self.layout, usage_limits=UsageLimits(max_calls_per_wake=1), role_executor=exec_fn)
        self.assertEqual(w2["planner_status"]["remaining"], 2)
        self.assertEqual(counter["n"], 2)

        # Simulate crash AFTER tick & completed role record for Beta, BEFORE submit!
        tick_out = invoke_isolated_planner(self.layout, "tick")
        req_out = invoke_isolated_planner(self.layout, "request")
        ledger = UsageLedger(self.layout.usage_ledger_path)
        from planner_ops.codex_courier import CourierConfig
        cfg = CourierConfig(records_dir=self.layout.records_dir, stop_paths=self.layout.stop_paths)
        exec_fn(req_out, config=cfg, usage_ledger=ledger, usage_limits=UsageLimits())
        self.assertEqual(counter["n"], 3)
        # Update checkpoint to match current ledger/history so custody stays consistent before Wake 3
        from planner_ops.custody import write_external_checkpoint
        write_external_checkpoint(
            state_dir=self.layout.state_dir,
            audit_chain=AuditChain(self.layout.audit_chain_path),
            usage_ledger=ledger,
            external_checkpoint_path=self.ext_cp,
            runtime_pins=verify_planner_runtime_pins(),
        )

        # Wake 3 (max_calls_per_wake=1): replays cached Beta (0 new calls!) AND reviews Gamma (1 new call!)
        w3 = run_wake(self.layout, usage_limits=UsageLimits(max_calls_per_wake=1), role_executor=exec_fn)
        self.assertEqual(counter["n"], 4)
        self.assertEqual(w3["calls_dispatched_this_wake"], 1)
        self.assertEqual(w3["planner_status"]["remaining"], 0)
        self.assertFalse(w3["steps"][0]["invoked_new_call"])
        self.assertEqual(w3["steps"][0]["submit"]["status"], "DUPLICATE")
        self.assertTrue(w3["steps"][1]["invoked_new_call"])
        self.assertEqual(w3["steps"][1]["submit"]["status"], "WAIT_EXECUTION_AUTHORITY")

    def test_09_incomplete_crashed_attempt_never_blindly_retried(self) -> None:
        from planner_ops.custody import write_external_checkpoint

        tick_out = invoke_isolated_planner(self.layout, "tick")
        task_id = tick_out["task"]["id"]
        write_external_checkpoint(
            state_dir=self.layout.state_dir,
            audit_chain=AuditChain(self.layout.audit_chain_path),
            usage_ledger=UsageLedger(self.layout.usage_ledger_path),
            external_checkpoint_path=self.ext_cp,
            runtime_pins=verify_planner_runtime_pins(),
        )
        # Create an incomplete attempt dir (crashed mid-flight, no job.json / answer.json)
        (self.layout.records_dir / task_id).mkdir(parents=True)
        exec_fn, counter = _make_stub_executor([])
        with self.assertRaisesRegex(RuntimeError, "INCOMPLETE_ROLE_ATTEMPT"):
            run_wake(self.layout, usage_limits=UsageLimits(max_calls_per_wake=1), role_executor=exec_fn)
        self.assertEqual(counter["n"], 0)

    def test_10_usage_gate_normal_wait_and_provider_honesty(self) -> None:
        provider = inspect_provider_limits()
        self.assertFalse(provider["local_gate_guarantees_provider_spend_cap"])

        director_ans = {
            "candidates": [_candidate("Budget test A?"), _candidate("Budget test B?", priority=2)],
            "no_new_information": None,
        }
        rev_a = {"decision": "DESIGN_ONLY", "findings": "OK", "next_question": "Next", "blocking_issues": []}
        exec_fn, counter = _make_stub_executor([director_ans, rev_a], tokens=(1500, 400))

        # Day 1: max_calls_per_day=1 -> Director runs
        limits = UsageLimits(max_calls_per_wake=2, max_calls_per_day=1, max_total_calls=10, max_total_tokens_per_day=100_000)
        w1 = run_wake(self.layout, usage_limits=limits, role_executor=exec_fn, day_utc="2026-11-21")
        self.assertEqual(counter["n"], 1)
        self.assertEqual(w1["status"], "USAGE_LIMIT_WAIT")
        hist_after_w1 = (self.layout.state_dir / "history.json").read_bytes()

        # Second wake on same day -> USAGE_LIMIT_WAIT, 0 calls, history.json UNCHANGED!
        w2 = run_wake(self.layout, usage_limits=limits, role_executor=exec_fn, day_utc="2026-11-21")
        self.assertEqual(w2["status"], "USAGE_LIMIT_WAIT")
        self.assertEqual(w2["calls_dispatched_this_wake"], 0)
        self.assertEqual(counter["n"], 1)
        self.assertEqual((self.layout.state_dir / "history.json").read_bytes(), hist_after_w1)

        # Next day -> cleanly resumes and reviews candidate A!
        w3 = run_wake(self.layout, usage_limits=limits, role_executor=exec_fn, day_utc="2026-11-22")
        self.assertEqual(counter["n"], 2)
        self.assertEqual(w3["steps"][0]["submit"]["status"], "WAIT_EXECUTION_AUTHORITY")

        # Token observation gate test: single-call output limit exceeded -> rejected
        layout_tok = PlannerOpsLayout.from_root(self.tmp_root / "tok_limit")
        layout_tok.ensure_dirs(create_inbox=True)
        atomic_write_json(layout_tok.inbox_dir / "basis.json", _sample_basis())
        big_exec, _ = _make_stub_executor([director_ans], tokens=(5000, 12000))
        with self.assertRaisesRegex(RuntimeError, "OBSERVED_TOKEN_BUDGET_EXCEEDED"):
            run_wake(layout_tok, usage_limits=UsageLimits(max_output_tokens_per_call=9000), role_executor=big_exec)

    def test_11_tamper_detection_and_external_checkpoint_rollback(self) -> None:
        director_ans = {
            "candidates": [_candidate("Tamper test A?"), _candidate("Tamper test B?", priority=2)],
            "no_new_information": None,
        }
        exec_fn, _ = _make_stub_executor([director_ans])
        w1 = run_wake(self.layout, usage_limits=UsageLimits(max_calls_per_wake=1), role_executor=exec_fn)
        self.assertTrue(self.ext_cp.is_file())
        task_id = w1["steps"][0]["tick"]["task"]["id"]

        # 11a. Tamper raw events.jsonl -> TAMPER_DETECTED
        events_file = self.layout.records_dir / task_id / "events.jsonl"
        orig_events = events_file.read_bytes()
        events_file.write_bytes(orig_events + b" \n")
        with self.assertRaisesRegex(RuntimeError, "TAMPER_DETECTED"):
            run_wake(self.layout, usage_limits=UsageLimits(max_calls_per_wake=1), role_executor=exec_fn)
        events_file.write_bytes(orig_events)

        # 11b. Tamper usage_ledger.json -> TAMPER_DETECTED
        orig_usage = self.layout.usage_ledger_path.read_bytes()
        tampered_usage = orig_usage.replace(b'"input_tokens": 1200', b'"input_tokens": 1')
        self.layout.usage_ledger_path.write_bytes(tampered_usage)
        with self.assertRaisesRegex(RuntimeError, "TAMPER_DETECTED"):
            run_wake(self.layout, usage_limits=UsageLimits(max_calls_per_wake=1), role_executor=exec_fn)
        self.layout.usage_ledger_path.write_bytes(orig_usage)

        # 11c. Tamper audit_chain.jsonl -> TAMPER_DETECTED
        orig_audit = self.layout.audit_chain_path.read_bytes()
        self.layout.audit_chain_path.write_bytes(orig_audit.replace(b"NEW_HYPOTHESIS", b"FAKE_STATUS___"))
        with self.assertRaisesRegex(RuntimeError, "TAMPER_DETECTED"):
            run_wake(self.layout, usage_limits=UsageLimits(max_calls_per_wake=1), role_executor=exec_fn)
        self.layout.audit_chain_path.write_bytes(orig_audit)

        # 11d. Local history deleted/rolled back against external checkpoint -> CUSTODY_MISMATCH
        hist_file = self.layout.state_dir / "history.json"
        orig_hist = hist_file.read_bytes()
        hist_file.unlink()
        with self.assertRaisesRegex(RuntimeError, "CUSTODY_MISMATCH"):
            run_wake(self.layout, usage_limits=UsageLimits(max_calls_per_wake=1), role_executor=exec_fn)
        hist_file.write_bytes(orig_hist)

    def test_12_concurrent_wake_lock_returns_lock_busy(self) -> None:
        with acquire_wake_lock(self.layout.lock_path) as acquired:
            self.assertTrue(acquired)
            res = run_wake(self.layout, usage_limits=UsageLimits(max_calls_per_wake=1))
            self.assertEqual(res["status"], "LOCK_BUSY")
            self.assertFalse(res["execution_authorized"])

    def test_13_codex_courier_narrow_command_and_forbidden_tool_items(self) -> None:
        cmd = build_codex_command(Path("C:/fake/codex.exe"), self.tmp_root, self.tmp_root / "s.json")
        joined = " ".join(cmd)
        for feat in DISABLED_CODEX_FEATURES:
            self.assertIn(f"--disable {feat}", joined)
        self.assertIn("--sandbox read-only", joined)
        self.assertIn("--ephemeral", joined)
        self.assertIn("--ignore-user-config", joined)
        self.assertIn("--ignore-rules", joined)
        self.assertIn('web_search="disabled"', joined)

        # Verify schemas have additionalProperties=False
        for role in ("director", "reviewer"):
            sc = role_output_schema(role)
            self.assertFalse(sc["additionalProperties"])

        # Reject tool call item in Codex JSONL
        bad_ev = self.tmp_root / "bad_events.jsonl"
        bad_ev.write_text(
            json.dumps({"type": "thread.started", "thread_id": "t1"}) + "\n"
            + json.dumps({"type": "item.completed", "item": {"type": "command_execution", "command": "whoami"}}) + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(RuntimeError, "FORBIDDEN_CODEX_ITEM"):
            parse_completed_codex_events(bad_ev)

        # Map provider 429 rate limit & ChatGPT "usage limit" (even on rc=1) to PROVIDER_QUOTA_WAIT
        quota_ev = self.tmp_root / "quota_events.jsonl"
        quota_ev.write_text(
            json.dumps({"type": "error", "message": "HTTP 429 rate_limit exceeded"}) + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(RuntimeError, "PROVIDER_QUOTA_WAIT"):
            parse_completed_codex_events(quota_ev)

        from planner_ops.codex_courier import _accept_and_seal_record
        q_run = self.layout.records_dir / "quota-task-1"
        q_run.mkdir(parents=True)
        (q_run / "prompt.json").write_text("{}", encoding="utf-8")
        (q_run / "stderr.log").write_text("", encoding="utf-8")
        (q_run / "events.jsonl").write_text(
            json.dumps({"type": "thread.started", "thread_id": "t-q"}) + "\n"
            + json.dumps({"type": "turn.failed", "error": {"message": "You've hit your usage limit. Try again later."}}) + "\n",
            encoding="utf-8",
        )
        q_job = {"reason": "DESCENDANTS_AFTER_PARENT_EXIT", "returncode": 1, "active_processes": 0, "wall_seconds": 1.2, "cpu_seconds": 0.2, "peak_committed_bytes": 1024}
        atomic_write_json(q_run / "job.json", q_job)
        q_ledger = UsageLedger(self.layout.usage_ledger_path)
        with self.assertRaisesRegex(RuntimeError, "PROVIDER_QUOTA_WAIT"):
            _accept_and_seal_record(
                run_dir=q_run,
                task={"id": "quota-task-1", "role": "reviewer", "request_sha256": "0" * 64},
                job_receipt=q_job,
                stop_paths=self.layout.stop_paths,
                usage_limits=UsageLimits(),
                usage_ledger=q_ledger,
                record_usage=True,
            )
        # Verify quota attempt was archived (evidence preserved, task slot unblocked for post-reset wake)
        self.assertFalse(q_run.exists())
        archived = list((self.layout.records_dir / "_provider_quota_attempts").glob("quota-task-1-*"))
        self.assertEqual(len(archived), 1)
        self.assertEqual(q_ledger.entries[-1]["body"]["status"], "PROVIDER_QUOTA_WAIT")
        # Provider quota wait must NOT burn productive calls_today
        self.assertEqual(q_ledger.summary()["calls_today"], 0)
        self.assertEqual(q_ledger.summary()["provider_quota_waits_today"], 1)

    def test_14_hidden_vbs_launcher_and_install_boundary_verifier(self) -> None:
        if os.name == "nt":
            vbs = PACKAGE_ROOT / "launcher" / "run_planner_hidden.vbs"
            proc = subprocess.run(
                [
                    "wscript.exe", "//B", "//Nologo", str(vbs),
                    "-PlannerRoot", str(self.ops_root),
                    "-ExternalCheckpoint", str(self.ext_cp),
                    "-Action", "status",
                ],
                capture_output=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            logs = list((self.ops_root / "logs").glob("*.log"))
            self.assertTrue(logs, "Hidden VBS launcher must write to Planner logs directory")
            log_text = logs[0].read_text(encoding="utf-8")
            self.assertIn('"status":"READY"', log_text)
            self.assertIn('"execution_authorized":false', log_text)

        boundary = verify_install_boundary()
        self.assertIn(boundary["verdict"], {"PASS", "NEEDS_ADMIN_INSTALL"})
        self.assertEqual(boundary["checks"]["official_scheduler_non_collision"]["status"], "PASS")
        self.assertFalse(boundary["checks"]["provider_usage_limit_transparency"]["provider_limits"]["local_gate_guarantees_provider_spend_cap"])

    def test_15_readonly_inbox_and_reconcile_only_checkpoint_mode(self) -> None:
        from planner_ops.custody import main as custody_main

        director_ans = {
            "candidates": [_candidate("ACL split A?"), _candidate("ACL split B?", priority=2)],
            "no_new_information": None,
        }
        exec_fn, _ = _make_stub_executor([director_ans])
        # Run wake in reconcile-only mode (simulating ProtoMindPlanner read-only checkpoint + read-only inbox)
        inbox_before = sorted(p.name for p in self.layout.inbox_dir.iterdir())
        res = run_wake(
            self.layout,
            usage_limits=UsageLimits(max_calls_per_wake=1),
            checkpoint_mode="reconcile-only",
            role_executor=exec_fn,
        )
        self.assertEqual(res["checkpoint_mode"], "reconcile-only")
        self.assertIsNone(res["external_checkpoint"])
        self.assertFalse(self.ext_cp.exists())
        # inbox_dir MUST remain untouched (answer.json written only into staging-inbox/)
        self.assertEqual(sorted(p.name for p in self.layout.inbox_dir.iterdir()), inbox_before)
        self.assertTrue((self.layout.staging_inbox_dir / "answer.json").is_file())

        # Separate ProtoMindEvidence CLI writes the external checkpoint cleanly
        rc = custody_main(["--planner-root", str(self.ops_root), "--checkpoint", str(self.ext_cp), "--action", "write-checkpoint"])
        self.assertEqual(rc, 0)
        self.assertTrue(self.ext_cp.is_file())
        rc2 = custody_main(["--planner-root", str(self.ops_root), "--checkpoint", str(self.ext_cp), "--action", "verify"])
        self.assertEqual(rc2, 0)

    def test_16_concurrent_request_stop_preserves_audit_chain_no_clobber(self) -> None:
        director_ans = {
            "candidates": [_candidate("Race A?"), _candidate("Race B?", priority=2)],
            "no_new_information": None,
        }
        base_exec, _ = _make_stub_executor([director_ans])

        def _exec_with_concurrent_stop(request, *, config, usage_ledger, usage_limits, day_utc=None):
            # Simulate operator calling request_stop() while run_wake() is mid-flight!
            request_stop(self.layout)
            return base_exec(
                request, config=config, usage_ledger=usage_ledger, usage_limits=usage_limits, day_utc=day_utc,
            )

        res = run_wake(
            self.layout,
            usage_limits=UsageLimits(max_calls_per_wake=1),
            role_executor=_exec_with_concurrent_stop,
        )
        self.assertEqual(res["status"], "STOPPED")
        chain = AuditChain(self.layout.audit_chain_path)
        etypes = [e["body"]["event_type"] for e in chain.entries]
        # BOTH STOP_REQUESTED (from request_stop) and ROLE_STOPPED + WAKE_COMPLETED (from run_wake) must survive!
        self.assertIn("STOP_REQUESTED", etypes)
        self.assertIn("ROLE_STOPPED", etypes)
        self.assertIn("WAKE_COMPLETED", etypes)

    def test_17_custody_blocks_deleted_observation_rewritten_events_and_deleted_checkpoint(self) -> None:
        director_ans = {
            "candidates": [_candidate("Custody A?"), _candidate("Custody B?", priority=2)],
            "no_new_information": None,
        }
        exec_fn, _ = _make_stub_executor([director_ans])
        w1 = run_wake(self.layout, usage_limits=UsageLimits(max_calls_per_wake=1), role_executor=exec_fn)
        task_id = w1["steps"][0]["tick"]["task"]["id"]
        task_dir = self.layout.records_dir / task_id
        obs_path = task_dir / "observation.json"
        events_path = task_dir / "events.jsonl"
        orig_obs = obs_path.read_bytes()
        orig_events = events_path.read_bytes()

        # 17a. Deleting observation.json on a submitted task MUST fail closed!
        obs_path.unlink()
        with self.assertRaisesRegex(RuntimeError, "TAMPER_DETECTED"):
            run_wake(self.layout, usage_limits=UsageLimits(max_calls_per_wake=1), role_executor=exec_fn)
        obs_path.write_bytes(orig_obs)

        # 17b. Rewriting events.jsonl AND recomputing observation.json MUST fail closed against audit_chain!
        events_path.write_bytes(orig_events + b"\n")
        forged_obs = json.loads(orig_obs)
        forged_obs["events_sha256"] = sha256_bytes(events_path.read_bytes())
        atomic_write_json(obs_path, forged_obs)
        with self.assertRaisesRegex(RuntimeError, "TAMPER_DETECTED"):
            run_wake(self.layout, usage_limits=UsageLimits(max_calls_per_wake=1), role_executor=exec_fn)
        events_path.write_bytes(orig_events)
        obs_path.write_bytes(orig_obs)

        # 17c. Deleting external checkpoint while local state is non-empty MUST fail closed!
        orig_cp = self.ext_cp.read_bytes()
        self.ext_cp.unlink()
        with self.assertRaisesRegex(RuntimeError, "CUSTODY_MISMATCH"):
            run_wake(self.layout, usage_limits=UsageLimits(max_calls_per_wake=1), role_executor=exec_fn)
        self.ext_cp.write_bytes(orig_cp)

    def test_18_rc0_quota_archive_torn_seal_malformed_json_and_zero_wake_cap(self) -> None:
        from planner_ops.codex_courier import CourierConfig, _accept_and_seal_record, execute_codex_role

        # 18a. max_calls_per_wake=0 -> USAGE_LIMIT_WAIT + audit event
        w0 = run_wake(self.layout, usage_limits=UsageLimits(max_calls_per_wake=0))
        self.assertEqual(w0["status"], "USAGE_LIMIT_WAIT")
        chain0 = AuditChain(self.layout.audit_chain_path)
        self.assertIn("USAGE_LIMIT_WAIT", [e["body"]["event_type"] for e in chain0.entries])

        # 18b. rc==0 PROVIDER_QUOTA_WAIT archives run_dir so future wakes never wedge
        q_run = self.layout.records_dir / "rc0-quota-task"
        q_run.mkdir(parents=True)
        (q_run / "prompt.json").write_text("{}", encoding="utf-8")
        (q_run / "stderr.log").write_text("", encoding="utf-8")
        (q_run / "events.jsonl").write_text(
            json.dumps({"type": "thread.started", "thread_id": "t0"}) + "\n"
            + json.dumps({"type": "turn.failed", "error": {"message": "You've hit your usage limit"}}) + "\n",
            encoding="utf-8",
        )
        q_job = {"reason": "COMPLETED", "returncode": 0, "active_processes": 0, "wall_seconds": 0.5, "cpu_seconds": 0.1, "peak_committed_bytes": 1024}
        atomic_write_json(q_run / "job.json", q_job)
        ledger = UsageLedger(self.layout.usage_ledger_path)
        with self.assertRaisesRegex(RuntimeError, "PROVIDER_QUOTA_WAIT"):
            _accept_and_seal_record(
                run_dir=q_run,
                task={"id": "rc0-quota-task", "role": "director", "request_sha256": "1" * 64},
                job_receipt=q_job,
                stop_paths=self.layout.stop_paths,
                usage_limits=UsageLimits(),
                usage_ledger=ledger,
                record_usage=True,
            )
        self.assertFalse(q_run.exists())

        # 18c. Malformed JSON in events.jsonl still records the executed call in usage_ledger!
        bad_run = self.layout.records_dir / "malformed-task"
        bad_run.mkdir(parents=True)
        (bad_run / "prompt.json").write_text("{}", encoding="utf-8")
        (bad_run / "stderr.log").write_text("", encoding="utf-8")
        (bad_run / "events.jsonl").write_text("{not-valid-json\n", encoding="utf-8")
        atomic_write_json(bad_run / "job.json", q_job)
        before_entries = len(ledger.entries)
        with self.assertRaisesRegex(RuntimeError, "MALFORMED_CODEX_EVENTS"):
            _accept_and_seal_record(
                run_dir=bad_run,
                task={"id": "malformed-task", "role": "director", "request_sha256": "2" * 64},
                job_receipt=q_job,
                stop_paths=self.layout.stop_paths,
                usage_limits=UsageLimits(),
                usage_ledger=ledger,
                record_usage=True,
            )
        self.assertEqual(len(ledger.entries), before_entries + 1)
        self.assertTrue(ledger.entries[-1]["body"]["status"].startswith("ERROR:MALFORMED_CODEX_EVENTS"))

        # 18d. Torn-seal recovery (answer.json present, observation.json missing, job.json+events.jsonl intact)
        # succeeds with 0 new calls even when daily call limit is full!
        layout_torn = PlannerOpsLayout.from_root(self.tmp_root / "torn_seal")
        layout_torn.ensure_dirs(create_inbox=True)
        atomic_write_json(layout_torn.inbox_dir / "basis.json", _sample_basis())
        tick_out = invoke_isolated_planner(layout_torn, "tick")
        req_out = invoke_isolated_planner(layout_torn, "request")
        t_dir = layout_torn.records_dir / req_out["task"]["id"]
        t_dir.mkdir(parents=True)
        (t_dir / "prompt.json").write_bytes(req_out["prompt"].encode("utf-8"))
        (t_dir / "stderr.log").write_bytes(b"")
        ans_obj = {"candidates": [_candidate("Torn A?"), _candidate("Torn B?", priority=2)], "no_new_information": None}
        (t_dir / "events.jsonl").write_text(
            json.dumps({"type": "thread.started", "thread_id": "t-torn"}) + "\n"
            + json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": json.dumps(ans_obj)}}) + "\n"
            + json.dumps({"type": "turn.completed", "usage": {"input_tokens": 500, "output_tokens": 100}}) + "\n",
            encoding="utf-8",
        )
        atomic_write_json(t_dir / "job.json", q_job)
        # Write answer.json WITHOUT observation.json to simulate crash mid-seal!
        atomic_write_json(t_dir / "answer.json", {"task_id": req_out["task"]["id"], "request_sha256": req_out["task"]["request_sha256"], "answer": ans_obj})
        # Run wake with max_calls_per_day=0 (daily budget exhausted) -> MUST still seal & submit with 0 new calls!
        res_torn = run_wake(
            layout_torn,
            usage_limits=UsageLimits(max_calls_per_wake=1, max_calls_per_day=0),
            role_executor=execute_codex_role,
        )
        self.assertEqual(res_torn["calls_dispatched_this_wake"], 0)
        self.assertEqual(res_torn["steps"][0]["submit"]["status"], "NEW_HYPOTHESIS")
        self.assertTrue((t_dir / "observation.json").is_file())

    def test_19_prelaunch_stop_cleans_unused_run_dir(self) -> None:
        from planner_ops.codex_courier import CourierConfig, execute_codex_role

        tick_out = invoke_isolated_planner(self.layout, "tick")
        req_out = invoke_isolated_planner(self.layout, "request")
        (self.layout.audit_dir / "STOP").write_text("STOP\n", encoding="utf-8")
        cfg = CourierConfig(records_dir=self.layout.records_dir, stop_paths=self.layout.stop_paths)
        with self.assertRaisesRegex(RuntimeError, "STOPPED:"):
            execute_codex_role(req_out, config=cfg, usage_ledger=UsageLedger(self.layout.usage_ledger_path), usage_limits=UsageLimits())
        # Verify NO orphaned run_dir was left behind!
        self.assertFalse((self.layout.records_dir / req_out["task"]["id"]).exists())

    def test_20_verify_runtime_dependencies_exact_pins_and_fail_closed(self) -> None:
        from planner_ops.admin_setup.verify_runtime_dependencies import verify_all_runtime_dependencies

        # Current host pins (non-machine-wide) must match 100%
        res_host = verify_all_runtime_dependencies(require_machine_wide_paths=False)
        self.assertEqual(res_host["verdict"], "PASS", res_host)
        self.assertEqual(res_host["wsl_environment"]["status"], "PASS")
        self.assertTrue(all(v["match"] for v in res_host["wsl_environment"]["binaries"].values()))
        self.assertTrue(all(v["match"] for v in res_host["wsl_environment"]["packages"].values()))

        # Machine-wide check must fail closed while admin install has not run (no pin bypass)
        res_mw = verify_all_runtime_dependencies(require_machine_wide_paths=True)
        self.assertEqual(res_mw["verdict"], "FAIL")

        # Tampered binary must return PIN_MISMATCH (never bypassed)
        fake_codex = self.tmp_root / "tampered_codex.exe"
        fake_codex.write_bytes(b"tampered-bytes")
        res_bad = verify_all_runtime_dependencies(codex_path=fake_codex, require_machine_wide_paths=False)
        self.assertEqual(res_bad["verdict"], "FAIL")
        self.assertEqual(res_bad["windows_binaries"]["codex"]["status"], "PIN_MISMATCH")

    def test_21_evidence_hidden_vbs_checkpoint_writer_and_reconcile_only_cycle(self) -> None:
        if os.name != "nt":
            self.skipTest("Windows VBS launcher test")
        ev_vbs = PACKAGE_ROOT / "launcher" / "run_evidence_checkpoint_hidden.vbs"
        ev_logs = self.tmp_root / "evidence_logs"

        # 1. Genesis checkpoint written by Evidence launcher
        p1 = subprocess.run(
            [
                "wscript.exe", "//B", "//Nologo", str(ev_vbs),
                "-PlannerRoot", str(self.ops_root),
                "-CheckpointPath", str(self.ext_cp),
                "-EvidenceLogDir", str(ev_logs),
                "-Action", "write-checkpoint",
            ],
            capture_output=True, timeout=30, check=False,
        )
        self.assertEqual(p1.returncode, 0, p1.stderr)
        self.assertTrue(self.ext_cp.is_file())
        cp_genesis = json.loads(self.ext_cp.read_bytes())
        self.assertEqual(cp_genesis["history_events"], 0)

        # 2. Planner wake in reconcile-only mode reads genesis checkpoint and NEVER writes it
        director_ans = {
            "candidates": [_candidate("Evidence cycle A?"), _candidate("Evidence cycle B?", priority=2)],
            "no_new_information": None,
        }
        exec_fn, _ = _make_stub_executor([director_ans])
        cp_bytes_before = self.ext_cp.read_bytes()
        w1 = run_wake(
            self.layout,
            usage_limits=UsageLimits(max_calls_per_wake=1),
            checkpoint_mode="reconcile-only",
            role_executor=exec_fn,
        )
        self.assertEqual(w1["history_events"], 2)
        self.assertEqual(self.ext_cp.read_bytes(), cp_bytes_before)

        # 3. Evidence launcher advances checkpoint monotonically after wake
        p2 = subprocess.run(
            [
                "wscript.exe", "//B", "//Nologo", str(ev_vbs),
                "-PlannerRoot", str(self.ops_root),
                "-CheckpointPath", str(self.ext_cp),
                "-EvidenceLogDir", str(ev_logs),
                "-Action", "write-checkpoint",
            ],
            capture_output=True, timeout=30, check=False,
        )
        self.assertEqual(p2.returncode, 0, p2.stderr)
        cp_after = json.loads(self.ext_cp.read_bytes())
        self.assertEqual(cp_after["history_events"], 2)
        self.assertGreater(cp_after["audit_events"], cp_genesis["audit_events"])

    def test_22_powershell_admin_scripts_parse_and_security_invariants(self) -> None:
        from xml.etree import ElementTree

        ps_files = sorted(
            list((PACKAGE_ROOT / "admin_setup").glob("*.ps1"))
            + list((PACKAGE_ROOT / "launcher").glob("*.ps1"))
        )
        self.assertGreaterEqual(len(ps_files), 7)

        if os.name == "nt":
            ps_list = json.dumps([str(p) for p in ps_files])
            check_cmd = (
                f"$files = '{ps_list}' | ConvertFrom-Json; "
                "$errs = @(); "
                "foreach ($f in $files) { "
                "  $tok = $null; $perr = $null; "
                "  [void][System.Management.Automation.Language.Parser]::ParseFile($f, [ref]$tok, [ref]$perr); "
                "  if ($perr.Count -gt 0) { $errs += \"$f`: $($perr[0].Message)\" } "
                "} "
                "if ($errs.Count -gt 0) { $errs -join \"`n\"; exit 1 } else { 'PARSE_OK' }"
            )
            proc = subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", check_cmd],
                capture_output=True, text=True, timeout=20, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("PARSE_OK", proc.stdout)

        # Mutating admin scripts MUST require Administrator and support -WhatIf
        for name in ("backup_before_install.ps1", "install_planner_account_and_acls.ps1", "rollback_planner_install.ps1"):
            text = (PACKAGE_ROOT / "admin_setup" / name).read_text(encoding="utf-8")
            self.assertIn("#Requires -RunAsAdministrator", text, name)
            self.assertIn("SupportsShouldProcess", text, name)

        # Installer MUST NOT generate random plaintext passwords or echo passwords
        installer = (PACKAGE_ROOT / "admin_setup" / "install_planner_account_and_acls.ps1").read_text(encoding="utf-8")
        self.assertNotIn("RandomNumberGenerator", installer)
        self.assertNotIn("AsPlainText", installer)
        self.assertIn("-AsSecureString", installer)
        self.assertIn("Disable-ScheduledTask", installer)
        self.assertNotIn("Unregister-ScheduledTask -TaskName \"ProtoMind Codex", installer)

        # Both Task XML templates must parse cleanly and default to Enabled=false
        ns = {"t": "http://schemas.microsoft.com/windows/2004/02/mit/task"}
        p_xml = ElementTree.fromstring((PACKAGE_ROOT / "admin_setup" / "ProtoMind_Planner_Task.xml").read_text(encoding="utf-8"))
        e_xml = ElementTree.fromstring((PACKAGE_ROOT / "admin_setup" / "ProtoMind_Evidence_Task.xml").read_text(encoding="utf-8"))
        self.assertEqual(p_xml.findtext(".//t:Settings/t:Enabled", namespaces=ns), "false")
        self.assertEqual(e_xml.findtext(".//t:Settings/t:Enabled", namespaces=ns), "false")
        self.assertEqual(p_xml.findtext(".//t:Principals/t:Principal/t:UserId", namespaces=ns), "ProtoMindPlanner")
        self.assertEqual(e_xml.findtext(".//t:Principals/t:Principal/t:UserId", namespaces=ns), "ProtoMindEvidence")
        self.assertIn("-CheckpointMode reconcile-only", p_xml.findtext(".//t:Actions/t:Exec/t:Arguments", namespaces=ns))
        self.assertIn("-Action write-checkpoint", e_xml.findtext(".//t:Actions/t:Exec/t:Arguments", namespaces=ns))
        # Staggered start boundaries (00:00 vs 00:10)
        self.assertIn("T00:00:00", p_xml.findtext(".//t:Triggers/t:TimeTrigger/t:StartBoundary", namespaces=ns))
        self.assertIn("T00:10:00", e_xml.findtext(".//t:Triggers/t:TimeTrigger/t:StartBoundary", namespaces=ns))

    def test_23_install_boundary_ace_parser_hardening_and_stage_flags(self) -> None:
        from planner_ops.admin_setup.verify_install_boundary import _has_principal_ace

        sample = [
            r"C:\ProgramData\ProtoMindPlanner\inbox BUILTIN\Administrators:(OI)(CI)(F)",
            r"                                        HOME\ProtoMindPlanner:(OI)(CI)(R)",
            r"                                        HOME\Home1:(OI)(CI)(M)",
        ]
        self.assertTrue(_has_principal_ace(sample, "ProtoMindPlanner", "(r)"))
        self.assertFalse(_has_principal_ace(sample, "ProtoMindPlanner", "(m)"))
        self.assertFalse(_has_principal_ace(sample, "ProtoMindPlanner", "(w)"))
        self.assertFalse(_has_principal_ace(sample, "ProtoMindPlanner", "(f)"))
        # Ensure prefix collision ("Planner" must not match "ProtoMindPlanner")
        self.assertFalse(_has_principal_ace(sample, "Planner", "(r)"))

        boundary = verify_install_boundary()
        self.assertEqual(boundary["lifecycle_stage"], "READY_FOR_ADMIN_APPROVAL")
        self.assertTrue(boundary["stage_flags"]["READY_FOR_ADMIN_APPROVAL"])
        self.assertFalse(boundary["stage_flags"]["INSTALLATION_VERIFIED"])
        self.assertFalse(boundary["stage_flags"]["PRODUCTION_ACTIVE"])

    def test_24_post_install_acceptance_honestly_holds_before_admin_install(self) -> None:
        from planner_ops.admin_setup.post_install_acceptance import evaluate_post_install

        # Must cleanly fail Gate 4 without TypeError AND reject pre-install Home1 receipts on Gates 5 & 6
        fake_stop = self.tmp_root / "home1_stop.json"
        fake_usage = self.tmp_root / "home1_usage.json"
        atomic_write_json(fake_stop, {
            "codex_pin": {"codex_path": r"C:\Program Files\WindowsApps\OpenAI.Codex\codex.exe"},
            "receipt": {"reason": "STOPPED", "active_processes": 0},
        })
        atomic_write_json(fake_usage, {
            "status": "USAGE_LIMIT_WAIT",
            "calls_dispatched_this_wake": 0,
            "runtime_pins": {"runtime_dir": r"C:\pm-planner-ops-repo\planner_ops\runtime"},
        })
        res = evaluate_post_install(stop_receipt_path=fake_stop, usage_wait_receipt_path=fake_usage)
        self.assertEqual(res["verdict"], "HOLD")
        self.assertFalse(res["authorize_task_activation"])
        self.assertTrue(res["stage_flags"]["READY_FOR_ADMIN_APPROVAL"])
        self.assertFalse(res["stage_flags"]["INSTALLATION_VERIFIED"])
        self.assertFalse(res["stage_flags"]["PRODUCTION_ACTIVE"])
        self.assertEqual(res["gates"]["4_live_codex_and_external_checkpoint"]["status"], "FAIL")
        self.assertNotIn("error", res["gates"]["4_live_codex_and_external_checkpoint"])
        self.assertEqual(res["gates"]["5_stop_cancellation"]["status"], "FAIL")
        self.assertFalse(res["gates"]["5_stop_cancellation"]["codex_path_matches_installed"])
        self.assertEqual(res["gates"]["6_usage_limit_wait"]["status"], "FAIL")
        self.assertFalse(res["gates"]["6_usage_limit_wait"]["runtime_dir_matches_installed"])
        self.assertEqual(res["gates"]["7_official_immutability"]["status"], "PASS")


if __name__ == "__main__":
    unittest.main(verbosity=2)
