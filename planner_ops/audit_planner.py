"""Black-box acceptance tests for the shipped isolated launcher. Uses only inert fixtures."""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


RUNTIME = Path(__file__).resolve().parent / "runtime"


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def snapshot():
    return {
        "revision": 23, "memory_sha256": "a" * 64,
        "research": {
            "objective": "Explain the measured discrepancy.",
            "protected_status": {"e0": "SCIENTIFIC_HOLD", "cycle_15": "PROTECTED"},
            "evidence": {"E1": {"source": "Verified public summary", "summary": "Five events in sample A."}},
            "historical_questions": ["Does the old proposal repeat its own falsifier?"],
        },
    }


def candidate(question, *, analysis=False, priority=4):
    value = {
        "kind": "EXISTING_RESULT_ANALYSIS" if analysis else "PLAN_ONLY",
        "plan": {"question": question, "expected_effect": "A exceeds B",
                 "competing_explanation": "Collection geometry differs", "falsification": "A does not exceed B",
                 "controls": "Hold geometry constant", "independent_variable": "Stratum",
                 "outcome_metrics": "Difference in incidence", "sample_unit": "Independent seed pair",
                 "leakage_guard": "Keep scoring labels hidden", "stop_condition": "Stop at paired budget",
                 "negative_learning": "Rule out a uniform effect"},
        "refs": ["E1"],
        "scores": {"information_gain": priority, "verification": 4, "novelty": 3, "cost": 0},
        "novelty_basis": "Difference across measured strata.",
        "analysis": None,
    }
    if analysis:
        value["analysis"] = {"observation": "Five events in A", "inference": "B is unresolved",
                             "limitation": "No B measurement"}
    return value


def director(*candidates):
    return {"candidates": list(candidates), "no_new_information": None if candidates else "No new observations"}


def review(decision, findings, next_question, *issues):
    return {"decision": decision, "findings": findings, "next_question": next_question,
            "blocking_issues": list(issues)}


class PlannerAudit(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.inbox, self.state = self.root / "in", self.root / "state"
        self.inbox.mkdir()
        self.state.mkdir()
        write(self.inbox / "basis.json", snapshot())

    def command(self, action, runtime=RUNTIME):
        return ["/bin/sh", str(runtime / "run.sh"), str(self.inbox), str(self.state), action]

    def run_planner(self, action, *, accepted=True, runtime=RUNTIME):
        result = subprocess.run(self.command(action, runtime), timeout=15, capture_output=True, check=False)
        self.assertEqual(result.returncode == 0, accepted, result.stderr)
        return json.loads(result.stdout) if result.stdout else {}

    def respond(self, answer, task=None, **options):
        if task is None:
            task = self.run_planner("request")["task"]
        write(self.inbox / "answer.json", {"task_id": task["id"], "request_sha256": task["request_sha256"],
                                         "answer": answer})
        return self.run_planner("submit", **options)

    def test_denied_actions_shapes_and_promotion(self):
        for action in ("execute", "recount", "seed", "grant", "promote"):
            self.assertFalse(self.run_planner(action, accepted=False))
        self.run_planner("tick")
        bad = candidate("Could it run an experiment?")
        for capability in ("ARCHIVED_REUSE_ACTION_RECOUNT", "CODE_DEVELOPMENT", "FORMAL_CONFIRMATORY_EXPERIMENT"):
            bad["kind"] = capability
            self.assertEqual(self.respond(director(bad, candidate("other")), accepted=False)["status"], "REJECTED")
        bad = candidate("Can the payload smuggle approval?")
        bad["execution_authorized"] = True
        self.assertEqual(self.respond(director(bad, candidate("other")), accepted=False)["status"], "REJECTED")
        out = self.respond(director(candidate("Is A sensitive to sample geometry?"), candidate("other")))
        self.assertFalse(out["execution_authorized"])
        self.run_planner("tick")
        self.respond(review("SUPPORTED_ANALYSIS", "fake evidence", "next"), accepted=False)

    def test_stop_serializes_with_new_request_and_blocks_submission(self):
        task = self.run_planner("tick")["task"]
        before = (self.state / "history.json").read_bytes()
        self.assertEqual(self.run_planner("stop")["status"], "STOPPED")
        for _ in range(2):
            self.assertEqual(self.run_planner("tick")["status"], "STOPPED")
        self.assertEqual(self.run_planner("request")["status"], "STOPPED")
        self.assertEqual(self.respond(director(), task)["status"], "STOPPED")
        self.assertEqual(before, (self.state / "history.json").read_bytes())

    def test_no_work_regenerated_on_a_steady_snapshot(self):
        issued = self.run_planner("tick")
        recovered = self.run_planner("tick")
        self.assertEqual(recovered["status"], "RECOVERED_PENDING")
        self.assertEqual(issued["task"], recovered["task"])
        self.assertEqual(self.respond(director())["status"], "NO_NEW_INFORMATION")
        stable = (self.state / "history.json").read_bytes()
        for _ in range(5):
            status = self.run_planner("tick")
            self.assertEqual(status["status"], "NO_NEW_INFORMATION")
            self.assertEqual(status["reason"], "No new observations")
        self.assertEqual((self.state / "history.json").read_bytes(), stable)

    def test_review_recovers_pending_alternatives_and_evidence_types(self):
        self.run_planner("tick")
        values = [candidate("Does the old proposal repeat its own falsifier?"),
                  candidate("Can the two reported counts be compared?", analysis=True),
                  candidate("Is a missing stratum a source of divergence?", priority=3),
                  candidate("Would time alignment remove discrepancy?", priority=1)]
        result = self.respond(director(*values))
        self.assertEqual((result["status"], result["remaining"]), ("NEW_HYPOTHESIS", 3))
        selected_task = self.run_planner("tick")["task"]
        self.assertEqual(self.run_planner("tick")["task"], selected_task)
        # Even a positive model verdict may not promote a draft with a recorded material contradiction.
        output = self.respond(review("SUPPORTED_ANALYSIS", "Outcome definitions disagree",
                                     "Match definitions before comparing", "The endpoint contradicts the inference"))
        self.assertEqual((output["status"], output["remaining"]), ("WRONG_INFERENCE", 2))
        self.run_planner("tick")
        output = self.respond(review("DESIGN_ONLY", "Appropriate plan", "Is previously reviewed evidence available?"))
        self.assertEqual((output["status"], output["remaining"]), ("WAIT_EXECUTION_AUTHORITY", 1))
        self.assertEqual(output["artifact_type"], "RESEARCH_DESIGN_PROPOSAL")
        self.assertFalse(output["execution_authorized"])
        self.assertIsNotNone(output["selected"])
        self.run_planner("tick")
        answer = self.respond(review("DUPLICATE", "Semantic duplicate despite rewording", "Remain on prior design"))
        self.assertEqual(answer["status"], "DUPLICATE")
        self.assertEqual(answer["selected"], output["selected"])

    def test_input_change_rejects_stale_answer_then_preserves_alternative(self):
        self.run_planner("tick")
        self.respond(director(candidate("Which shard lacks support?"), candidate("Does B tail coverage differ?", priority=2)))
        old = self.run_planner("tick")["task"]
        edited = snapshot()
        edited["research"]["evidence"]["E1"]["summary"] = "Published correction: eight events in sample A."
        write(self.inbox / "basis.json", edited)
        self.respond(review("DESIGN_ONLY", "based on superseded evidence", "discard"), old, accepted=False)
        new = self.run_planner("tick")["task"]
        self.assertEqual(new["role"], "director")
        self.assertNotEqual(old["basis"], new["basis"])
        self.respond(director())
        review_dispatch = self.run_planner("tick")
        self.assertEqual(review_dispatch["task"]["candidate_id"], old["candidate_id"])
        self.assertIn("eight events", self.run_planner("request")["prompt"])
        self.respond(review("DESIGN_ONLY", "reviewed with new evidence", "other strata"))
        self.assertNotEqual(self.run_planner("tick")["task"]["candidate_id"], old["candidate_id"])

    def test_restart_rejects_tampered_lineage_and_ignores_torn_temp(self):
        self.run_planner("tick")
        (self.state / ".history-torn").write_text("[", encoding="utf-8")
        self.assertEqual(self.run_planner("tick")["status"], "RECOVERED_PENDING")
        path = self.state / "history.json"
        events = json.loads(path.read_bytes())
        events[0]["body"]["task"]["role"] = "executor"
        write(path, events)
        self.assertEqual(self.run_planner("tick", accepted=False)["status"], "REJECTED")

    def test_repeat_generation_and_revalidation_are_not_new_analysis(self):
        self.run_planner("tick")
        initial = candidate("Does stratification explain the recorded discrepancy?", analysis=True)
        self.respond(director(initial, candidate("Would time alignment remove discrepancy?", priority=1)))
        self.run_planner("tick")
        accepted = review("SUPPORTED_ANALYSIS", "Numerical observation supports the inference", "Compare another stratum")
        self.assertEqual(self.respond(accepted)["status"], "NEW_ANALYSIS")
        new_basis = snapshot()
        new_basis["research"]["evidence"]["E2"] = {"source": "A later report", "summary": "C is also unresolved"}
        write(self.inbox / "basis.json", new_basis)
        self.run_planner("tick")
        repeat = candidate("Does stratification explain the recorded discrepancy?!", analysis=True, priority=2)
        duplicate = self.respond(director(repeat, candidate("Would time alignment remove discrepancy?", priority=3)))
        self.assertEqual((duplicate["status"], duplicate["remaining"]), ("DUPLICATE", 2))
        self.run_planner("tick")
        self.assertEqual(self.respond(accepted)["status"], "REVALIDATED_ANALYSIS")

    def test_two_parallel_ticks_create_one_dispatch(self):
        processes = [subprocess.Popen(self.command("tick"), stdout=subprocess.PIPE) for _ in range(2)]
        results = [json.loads(process.communicate(timeout=15)[0]) for process in processes]
        self.assertEqual({result["status"] for result in results}, {"ROLE_REQUESTED", "RECOVERED_PENDING"})
        self.assertEqual(results[0]["task"], results[1]["task"])
        self.assertEqual(self.run_planner("status")["events"], 1)

    def test_file_and_process_isolation(self):
        probe = self.probe_runtime("""
import errno, socket
restrict_syscalls()
for fn in (os.fork, socket.socket, lambda: os.execve(sys.executable, [sys.executable], {})):
    try:
        fn()
    except PermissionError:
        pass
    else:
        raise RuntimeError("unauthorized process or network call")
for path in ("/mnt/c/pm-ag-workspace/research/memory/LATEST.json", "/usr/bin/sh", "/proc/self/root"):
    assert not os.path.lexists(path), path
try:
    import pm_autonomous
except ModuleNotFoundError:
    pass
else:
    raise RuntimeError("runner package available")
for path in ("/input/basis.json", "/planner.py"):
    try:
        os.open(path, os.O_WRONLY)
    except OSError as error:
        assert error.errno == errno.EROFS
    else:
        raise RuntimeError("trusted input was writable")
assert set(os.listdir("/")) <= {"state", "input", "planner.py", "usr", "lib64"}
print('{"isolated": true}')
""")
        before = hashlib.sha256((self.inbox / "basis.json").read_bytes()).hexdigest()
        self.assertTrue(self.run_planner("status", runtime=probe)["isolated"])
        self.assertEqual(hashlib.sha256((self.inbox / "basis.json").read_bytes()).hexdigest(), before)

    def test_reject_symlinks_oversized_packets_and_hardlinked_history(self):
        basis = self.inbox / "basis.json"
        real = self.root / "original.json"
        basis.rename(real)
        basis.symlink_to(real)
        self.run_planner("status", accepted=False)
        basis.unlink()
        basis.write_bytes(b" " * 96001)
        self.assertEqual(self.run_planner("status", accepted=False)["status"], "REJECTED")
        basis.write_bytes(real.read_bytes())
        self.run_planner("tick")
        history = self.state / "history.json"
        os.link(history, self.root / "hardlink")
        self.assertEqual(self.run_planner("status", accepted=False)["status"], "REJECTED")

    def test_cpu_and_wall_limits_end_faulting_planner(self):
        for fault, expected in (("while True: pass", {152, 137}), ("import time; time.sleep(30)", {124, 137})):
            with tempfile.TemporaryDirectory() as name:
                runtime = self.probe_runtime(f"restrict_syscalls()\n{fault}", Path(name))
                result = subprocess.run(self.command("status", runtime), timeout=15, capture_output=True)
                self.assertIn(result.returncode, expected, result.stderr)
        self.assertFalse((self.state / "history.json").exists())

    def probe_runtime(self, source, destination=None):
        destination = destination or self.root / "probe"
        destination.mkdir(exist_ok=True)
        shutil.copyfile(RUNTIME / "run.sh", destination / "run.sh")
        original = (RUNTIME / "planner.py").read_text(encoding="utf-8")
        (destination / "planner.py").write_text(original.split('if __name__ == "__main__":')[0] + source,
                                               encoding="utf-8")
        return destination


if __name__ == "__main__":
    unittest.main(verbosity=2)
