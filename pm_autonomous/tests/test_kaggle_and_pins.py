"""Tests for Defects #2 and #3 (decoupled KaggleAdapter + stable contract pinning + sdk_portable syntax)."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import pytest

from pm_autonomous.adapters import LinuxAdapter
from pm_autonomous.broker import ResourceBroker
from pm_autonomous.core import RuntimePaths
from pm_autonomous.engine import bootstrap_workspace
from pm_autonomous.providers import PMKaggleAdapter, SimulatedKaggleTransport, verify_contract_pins


def _make_paths(tmp_path: Path) -> RuntimePaths:
    from pm_autonomous.supervisor import default_runtime_paths
    d = default_runtime_paths()
    return RuntimePaths(
        research_root=tmp_path / "research",
        broker_root=tmp_path / "broker",
        workspaces_root=tmp_path / "workspaces",
        baseline_root=d.baseline_root,
        repo_root=Path(__file__).resolve().parents[2],
    )


def test_kaggle_adapter_decoupled_from_cm_and_gates_unapproved_submit(tmp_path: Path) -> None:
    paths = _make_paths(tmp_path)
    bootstrap_workspace(paths)
    broker = ResourceBroker(paths.broker_root / "ledger/leases.sqlite", LinuxAdapter())

    # Rejects Codex namespace for Antigravity
    with pytest.raises(RuntimeError, match="FORBIDDEN_OPERATION:antigravity must use namespace pm-ag-"):
        PMKaggleAdapter(paths=paths, manifest={"kernel_ref": "user/pm-codex-job"})

    sim = SimulatedKaggleTransport()
    ka = PMKaggleAdapter(paths=paths, manifest={"kernel_ref": "user/pm-ag-v011-exp"}, transport=sim)
    proposal = {
        "question": "q", "evidence": "e", "competing_hypotheses": "c", "mechanism": "m",
        "falsifier": "f", "implementation": "i", "data_split": "d", "controls": "ctrl",
        "ablations": "a", "independent_validation": "iv", "resources": "gpu",
        "success": "s", "failure": "fail", "unresolved": "u",
        "hypothesis_id": "H-GPU", "parent_hypothesis_id": "ROOT",
        "authority_id": "PM-USER-20261116-DIAGNOSTIC",
        "baseline_commit": paths.baseline_commit,
        "operation": "stored_evidence_diagnostic",
        "training": False, "oracle_to_model": False, "new_gradient": False,
        "external_data": False, "gpu": False,
    }
    with pytest.raises(RuntimeError, match="WAIT_AUTHORITY:No approved PM GPU"):
        ka.submit(run_id="r1", script_path=tmp_path / "train.py", proposal=proposal, broker=broker)
    assert sim.pushed == []
    broker.close()


def test_contract_pin_ignores_unrelated_cm_test_files_and_detects_real_drift(tmp_path: Path) -> None:
    pm_file = tmp_path / "pm/sdk_portable.mjs"
    cm_dir = tmp_path / "cm"
    pm_file.parent.mkdir(parents=True)
    cm_dir.mkdir(parents=True)
    pm_file.write_text("// pm\n", encoding="utf-8")
    cm_contract = cm_dir / "runtime_policy.mjs"
    cm_contract.write_text("// contract\n", encoding="utf-8")
    cm_unrelated_test = cm_dir / "test_cm_extra.mjs"
    cm_unrelated_test.write_text("// test v1\n", encoding="utf-8")

    pin_file = tmp_path / "PINS.json"
    res1 = verify_contract_pins(pin_file, pm_files=[pm_file], contract_files=[cm_contract], create_if_missing=True)
    assert res1.ok

    # Changing unrelated CM file MUST NOT trigger PIN_DRIFT (Defect #3 fixed)
    cm_unrelated_test.write_text("// test v2\n", encoding="utf-8")
    res2 = verify_contract_pins(pin_file, pm_files=[pm_file], contract_files=[cm_contract])
    assert res2.ok

    # Changing declared contract file MUST trigger drift
    cm_contract.write_text("// modified contract\n", encoding="utf-8")
    res3 = verify_contract_pins(pin_file, pm_files=[pm_file], contract_files=[cm_contract])
    assert not res3.ok and cm_contract.resolve().as_posix() in res3.drifted


def test_sdk_portable_mjs_syntax_valid() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    sdk_path = Path(__file__).resolve().parents[2] / "pm_autonomous/providers/sdk_portable.mjs"
    proc = subprocess.run([node, "--check", str(sdk_path)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr



def test_remote_cpu_missing_credentials_never_submits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pm_autonomous.providers import kaggle_adapter as kaggle

    def cli(args, **kwargs):
        assert args[2] == "list"
        raise kaggle._cpu_provider_error("401 Client Error: synthetic credential path")

    monkeypatch.setattr(kaggle, "_cpu_cli", cli)
    inp = tmp_path / "INPUT.json"
    inp.write_text('{"dev_seeds":[1]}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="^WAIT_CREDENTIALS:Kaggle authentication unavailable$"):
        kaggle.run_kaggle_cpu_source(
            source="pass", input_path=inp, output_path=tmp_path / "RESULT.json",
            work_dir=tmp_path / "work", artifacts_dir=tmp_path / "artifacts",
            require_torch=False, core_source=None, harness_source="pass",
            compute_budget_seconds=30,
        )
    assert not (tmp_path / "work/_remote_kaggle/SUBMIT_INTENT.json").exists()


def test_remote_kaggle_uses_private_cpu_and_never_resubmits_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    import pm_autonomous.providers.kaggle_adapter as kaggle

    monkeypatch.delenv("PM_REMOTE_SUBMISSION_APPROVAL", raising=False)
    monkeypatch.delenv("PM_KAGGLE_CPU_FREE_VERIFIED_UNTIL", raising=False)
    monkeypatch.setattr(kaggle.KaggleCliCpuTransport, "authenticated_owner", lambda self: "exampleuser")
    events = []
    def fake_push(self, manifest, script_path):
        events.append(("push", manifest["kernel_ref"]))
        meta = json.loads((script_path.parent / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert meta["enable_gpu"] is meta["enable_tpu"] is False
        assert meta["enable_internet"] is False
        assert meta["is_private"] is True
        return {"accepted": True, "kernel_ref": manifest["kernel_ref"]}

    def fake_status(self, manifest):
        events.append(("status", manifest["kernel_ref"]))
        return {"state": "RUNNING", "kernel_ref": manifest["kernel_ref"]}

    monkeypatch.setattr(kaggle.KaggleCliCpuTransport, "push", fake_push)
    monkeypatch.setattr(kaggle.KaggleCliCpuTransport, "status", fake_status)
    inp = tmp_path / "INPUT.json"
    inp.write_text('{"dev_seeds":[1]}', encoding="utf-8")
    kwargs = dict(
        source="pass", input_path=inp, output_path=tmp_path / "RESULT.json",
        work_dir=tmp_path / "work", artifacts_dir=tmp_path / "artifacts",
        require_torch=False, core_source=None, harness_source="pass",
        compute_budget_seconds=30,
    )
    for _ in range(2):
        with pytest.raises(RuntimeError, match="WAIT_RESOURCE:REMOTE_CPU_PENDING"):
            kaggle.run_kaggle_cpu_source(**kwargs)
    assert len([event for event in events if event[0] == "push"]) == 1
    assert len([event for event in events if event[0] == "status"]) == 2
    # An interrupted submission cannot be submitted again when status is unknown.
    def unknown_status(self, manifest):
        raise RuntimeError("REMOTE_UNKNOWN_OUTCOME:provider unavailable")
    monkeypatch.setattr(kaggle.KaggleCliCpuTransport, "status", unknown_status)
    with pytest.raises(RuntimeError, match="REMOTE_UNKNOWN_OUTCOME"):
        kaggle.run_kaggle_cpu_source(**kwargs)
    assert len([event for event in events if event[0] == "push"]) == 1


def test_cloudrun_no_unverified_free_quota_cannot_execute_locally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pm_autonomous.research_runner import run_research_source
    monkeypatch.setenv("PM_CONTINUOUS_CPU_BACKEND", "cloudrun")
    inp = tmp_path / "INPUT.json"
    inp.write_text('{"dev_seeds":[1]}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="WAIT_RESOURCE:CLOUDRUN_BUDGET"):
        run_research_source(
            source="pass", input_path=inp, output_path=tmp_path / "RESULT.json",
            work_dir=tmp_path / "work", artifacts_dir=tmp_path / "artifacts",
            repo_root=tmp_path, baseline_root=tmp_path, adapter=LinuxAdapter(),
            continuous_contract=True, remote_compute_budget_seconds=30,
        )
    assert not (tmp_path / "work/experiment_script.py").exists()


def test_cpu_cli_contract_pins_version_and_uses_no_accelerator(tmp_path, monkeypatch):
    import json
    from pm_autonomous.providers import kaggle_adapter as kaggle

    ref = "owner/pm-ag-cpu-test"
    manifest = {"kernel_ref": ref}
    cli_calls = []

    def cli(args, **kwargs):
        cli_calls.append(args)
        if args[2] == "status":
            return f'{ref}/1 has status "KernelWorkerStatus.RUNNING"\nFailure message: "complete"\n'
        if args[2] == "push":
            return f"Kernel version 1 successfully pushed.  Please check progress at https://www.kaggle.com/code/{ref}"
        return ""

    monkeypatch.setattr(kaggle, "_cpu_cli", cli)
    metadata = {
        "id": ref, "enable_gpu": False, "enable_tpu": False, "enable_internet": False, "is_private": True,
        "code_file": "kernel.py", "language": "python", "kernel_type": "script",
    }
    (tmp_path / "kernel-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    transport = kaggle.KaggleCliCpuTransport()
    transport.push(manifest, tmp_path / "kernel.py")
    assert transport.status(manifest)["state"] == "RUNNING"
    (tmp_path / "pm_remote_result.json").write_text("{}", encoding="utf-8")
    transport.download(manifest, tmp_path, ["pm_remote_result.json"])
    assert "--accelerator" not in cli_calls[0]
    assert cli_calls[1][-1] == cli_calls[2][3] == f"{ref}/1"
    (tmp_path / "kernel-metadata.json").write_text(json.dumps({**metadata, "enable_tpu": True}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="FORBIDDEN_OPERATION"):
        transport.push(manifest, tmp_path / "kernel.py")
    assert len(cli_calls) == 3
    (tmp_path / "kernel-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    monkeypatch.setattr(kaggle, "_cpu_cli", lambda *args, **kw:
                        f"Kernel version 2 successfully pushed.  Please check progress at https://www.kaggle.com/code/{ref}")
    with pytest.raises(RuntimeError, match="REMOTE_UNKNOWN_OUTCOME:Kaggle did not confirm the expected version 1"):
        transport.push(manifest, tmp_path / "kernel.py")


def test_kaggle_cpu_linked_owner_without_a_quota_or_approval(monkeypatch):
    from pm_autonomous.providers import kaggle_adapter as kaggle

    def cli(args, **kwargs):
        assert args == ["kaggle", "kernels", "list", "--mine", "--page-size", "1", "--format", "json"]
        return '[{"ref":"exampleuser/existing"}]'

    monkeypatch.delenv("PM_KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("PM_REMOTE_SUBMISSION_APPROVAL", raising=False)
    monkeypatch.setattr(kaggle, "_cpu_cli", cli)
    assert kaggle.KaggleCliCpuTransport().authenticated_owner() == "exampleuser"
    monkeypatch.setenv("PM_KAGGLE_USERNAME", "differentowner")
    with pytest.raises(RuntimeError, match="WAIT_CREDENTIALS:configured Kaggle owner differs"):
        kaggle.KaggleCliCpuTransport().authenticated_owner()

    error = kaggle._cpu_provider_error("429 Client Error: secret response")
    assert str(error) == "WAIT_RESOURCE:Kaggle CPU request limited"


def test_kaggle_cpu_rate_limited_reads_back_off(tmp_path):
    from pm_autonomous.providers.continuous_kaggle import ContinuousKaggleController, GPUFailure

    reads = []

    def throttled():
        reads.append(True)
        raise RuntimeError("WAIT_RESOURCE:Kaggle CPU request limited")

    for now in (100, 159):
        with pytest.raises(GPUFailure) as failure:
            ContinuousKaggleController.read_provider(tmp_path, "status", throttled,
                                                      now=now, namespace="CPU", redact=True)
        assert failure.value.evidence["cause"] == "RATE_LIMIT"
        assert failure.value.evidence["next_retry_at"] == 160
    assert len(reads) == 1


def test_remote_stop_before_dispatch_can_resume_without_duplicate(tmp_path, monkeypatch):
    from pm_autonomous.providers import kaggle_adapter as kaggle

    inp = tmp_path / "INPUT.json"
    inp.write_text("{}", encoding="utf-8")
    stop = tmp_path / "STOP_REQUEST.json"
    work = tmp_path / "work"
    pushes = []
    monkeypatch.setattr(kaggle.KaggleCliCpuTransport, "authenticated_owner", lambda self: "exampleuser")
    original_write = kaggle.once_write_json

    def write(path, value):
        original_write(path, value)
        if path.name == "PACKAGE.json" and not pushes and not getattr(write, "stopped", False):
            stop.touch()
            write.stopped = True

    def push(self, manifest, path):
        pushes.append(manifest["kernel_ref"])
        return {"accepted": True, "kernel_ref": manifest["kernel_ref"]}

    monkeypatch.setattr(kaggle, "once_write_json", write)
    monkeypatch.setattr(kaggle.KaggleCliCpuTransport, "push", push)
    monkeypatch.setattr(kaggle.KaggleCliCpuTransport, "status",
                        lambda self, m: {"state": "RUNNING", "kernel_ref": m["kernel_ref"]})

    def tick():
        return kaggle.run_kaggle_cpu_source(
            source="pass", input_path=inp, output_path=tmp_path / "RESULT.json",
            work_dir=work, artifacts_dir=tmp_path / "artifacts", require_torch=False,
            core_source=None, harness_source="pass", compute_budget_seconds=30, stop_path=stop,
        )

    with pytest.raises(RuntimeError, match="STOPPED"):
        tick()
    assert not pushes and not (work / "_remote_kaggle/SUBMIT_INTENT.json").exists()
    stop.unlink()
    for _ in range(2):
        with pytest.raises(RuntimeError, match="WAIT_RESOURCE:REMOTE_CPU_PENDING"):
            tick()
    assert len(pushes) == 1


@pytest.mark.parametrize(("detail", "collecting", "category"), [
    ("TRANSIENT_FAILURE:RESEARCH_CODE: PermissionError: RESEARCH_READ_OUTSIDE_SANDBOX", False, "sandbox_access"),
    ("ENVIRONMENT_MISMATCH:research_python_dependencies_unavailable: torch", False, "dependency_startup"),
    ("ENVIRONMENT_MISMATCH:single-thread check", False, "environment"),
    ("TRANSIENT_FAILURE:RESEARCH_TOTAL_WALL_CEILING:combined budget exhausted", False, "time_budget"),
    ("TRANSIENT_FAILURE:RESEARCH_RESOURCE_LIMIT:rss_exceeded", False, "memory_limit"),
    ("TRANSIENT_FAILURE:RESEARCH_INVALID_JSON:invalid", False, "result_json"),
    ("TRANSIENT_FAILURE:RESEARCH_CODE: NameError: invalid name", False, "source_runtime"),
    ("FileNotFoundError", True, "receipt"),
])
def test_failure_diagnostic_is_bounded_allowlisted_and_bound(detail, collecting, category):
    import base64
    import json
    from hashlib import sha256
    from pm_autonomous.providers.kaggle_adapter import _verify_cpu_result
    from pm_autonomous.research_runner import make_remote_cpu_diagnostic

    packet = {
        "input_sha256": "1" * 64, "source_sha256": "2" * 64, "harness_sha256": "3" * 64,
        "runtime_b64": base64.b64encode(b"runtime").decode(), "job_sha256": "4" * 64,
    }
    secret = r"C:\Users\secret\experiment token=private-data"
    evidence = detail + " " + secret
    diagnostic = make_remote_cpu_diagnostic(RuntimeError(evidence), packet, collecting=collecting)
    assert diagnostic["category"] == category
    assert diagnostic["evidence_sha256"] == sha256(evidence.encode()).hexdigest()
    assert secret not in json.dumps(diagnostic) and len(json.dumps(diagnostic).encode()) <= 2048
    failure = {"schema": "pm_remote_cpu_result_v2", "job_sha256": packet["job_sha256"],
               "failure": "REMOTE_WORKER_DID_NOT_VERIFY"}
    with pytest.raises(RuntimeError, match="^WAIT_RESOURCE:remote worker ended without verified evidence$"):
        _verify_cpu_result(failure, packet)
    with pytest.raises(RuntimeError, match=r"WAIT_RESOURCE:remote worker ended without verified evidence \(" + category + r"\)"):
        _verify_cpu_result({**failure, "diagnostic": diagnostic}, packet)
    for bad in ({"runtime_sha256": "f" * 64}, {"message": "X" * 4096}, {"source_sha256": "f" * 64},
                {"stage": "mismatched"}, {"message": secret}, {"unexpected": True}):
        with pytest.raises(RuntimeError, match="INTEGRITY_FAILURE"):
            _verify_cpu_result({**failure, "diagnostic": {**diagnostic, **bad}}, packet)
