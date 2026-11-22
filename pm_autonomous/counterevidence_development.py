"""Frozen development-only run gate for the separately preregistered assay."""

import argparse
from hashlib import sha256
from pathlib import Path
import sqlite3
import subprocess

from .adapters import get_platform_adapter
from .blind_env import generate_disjoint_dev_seeds
from .codex_orchestrator import ENVELOPE, _decode_response, read_turn
from .core import load_json, once_write_json, sha_file, utc_now_iso
from .counterevidence_scoring import assess
from .research_runner import CPU_THREAD_ENV, RESEARCH_HARNESS_CODE, run_research_source


CONTRACT = "PM-CPU-CORE-COUNTEREVIDENCE-POLICIES-001"
DESIGN_SHA = "0fe7964f067acf486053b264766f86164c562b6d79ebf956b7201b39c17a54e7"
REVIEW_SHA = "a6ce7a9e10debaed0031c1fcdf092c736e0cb98d1d8740f9795d494230f3321c"
CORE_SHA = "3d3973c5af803d81823cc7b4a80b389f176150ab217f911d97ccd96b1aa23438"
CPU_SECONDS, RSS_MIB = 120, 512
SOURCE_FILES = ("counterevidence_assay.py", "counterevidence_scoring.py", "counterevidence_development.py")
DEPENDENCIES = {
    "dependency_seed_manager.py": "blind_env.py",
    "dependency_runner.py": "research_runner.py",
    "dependency_windows.py": "adapters/windows.py",
    "dependency_base.py": "adapters/base.py",
    "dependency_core.py": "core.py",
    "dependency_p18_contract.py": "p18_contract.py",
}
DEV_ROOT = Path("C:/pm-ag-workspace/workspaces/cpu-counterevidence-proof-20261122")
OPERATING = Path("C:/pm-ag-workspace/research")


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], timeout=20)


def source_hash(source):
    return sha256(source).hexdigest()


def verify_frozen(directory, repo):
    manifest = load_json(directory / "EXECUTION_MANIFEST.json")
    expected_files = {"DESIGN.md", "DESIGN_REVIEW.json", "DESIGN_REGISTRATION.json", "FROZEN_CORE.py",
                      "PREFLIGHT_RECEIPT.json", "UNIT_TESTS.txt", *SOURCE_FILES, *DEPENDENCIES}
    if (manifest.get("contract_id") != CONTRACT or set(manifest["files"]) != expected_files
            or manifest.get("limits") != {"max_wall_seconds": CPU_SECONDS, "max_rss_mib": RSS_MIB}
            or any(sha_file(directory / name) != digest for name, digest in manifest["files"].items())):
        raise RuntimeError("INTEGRITY_FAILURE:frozen implementation manifest")
    for name, source_path in {**{name: name for name in SOURCE_FILES}, **DEPENDENCIES}.items():
        if sha_file(directory / name) != source_hash(git(repo, "show", f"{manifest['commit']}:pm_autonomous/{source_path}")):
            raise RuntimeError("INTEGRITY_FAILURE:frozen source differs from implementation commit")
        if sha_file(directory / name) != source_hash((Path(__file__).parent / source_path).read_text(encoding="utf-8").encode()):
            raise RuntimeError("INTEGRITY_FAILURE:execution checkout differs from reviewed source")
    verified = {"DESIGN.md": DESIGN_SHA, "DESIGN_REVIEW.json": REVIEW_SHA, "FROZEN_CORE.py": CORE_SHA}
    if any(manifest["files"][name] != digest for name, digest in verified.items()):
        raise RuntimeError("INTEGRITY_FAILURE:original preregistration custody mismatch")
    return manifest


def verify_approval(directory):
    role = directory / "execution-review"
    response = load_json(role / "RESULT.json")
    submitted = list(role.glob("attempt-*/DISPATCH.json"))
    completed = submitted[0].parent if len(submitted) == 1 else None
    manifest_sha = sha_file(directory / "EXECUTION_MANIFEST.json")
    if (response.get("verdict") != "APPROVE_EXECUTION" or response.get("manifest_sha256") != manifest_sha
            or not completed or load_json(submitted[0])["role"] != "critic"
            or load_json(completed / "PROCESS_EXIT.json")["returncode"] != 0
            or load_json(completed / "COMPLETION.json")["events_sha256"] != sha_file(completed / "events.jsonl")
            or load_json(submitted[0])["prompt_sha256"] != sha_file(completed / "prompt.txt")
            or manifest_sha not in (completed / "prompt.txt").read_text(encoding="utf-8")):
        raise RuntimeError("WAIT_EXECUTION_APPROVAL:unbound or non-approving independent review")
    thread, answer, usages, status = read_turn(completed / "events.jsonl")
    receipt = load_json(completed / "COMPLETION.json")
    if (status != "COMPLETED" or receipt["thread_id"] != thread or receipt["usage"] != usages
            or _decode_response(answer, ENVELOPE) != response):
        raise RuntimeError("WAIT_EXECUTION_APPROVAL:saved approval differs from native response")
    return sha_file(role / "RESULT.json")


def exclusion_snapshot():
    paths = [OPERATING / "authority/SEED_REGISTRY.json", OPERATING / "authority/DEV_SEED_REGISTRY.json",
             OPERATING / "continuous_cpu/authority/DEV_SEED_REGISTRY.json"]
    excluded, hashes = set(), {}
    for path in paths:
        before = sha_file(path)
        registry = load_json(path)
        if sha_file(path) != before:
            raise RuntimeError("WAIT_RESOURCE:seed registry advanced during read")
        excluded.update(registry.get("seeds", []))
        excluded.update(seed for batch in registry.get("batches", []) for seed in batch["seeds"])
        hashes[path.relative_to(OPERATING).as_posix()] = before
    return excluded, hashes


def saved_exclusions(directory, live_hashes):
    values, stored = set(), {}
    for key, live_hash in live_hashes.items():
        path = directory / "seed-exclusions" / key
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            raw = (OPERATING / key).read_bytes()
            if source_hash(raw) != live_hash:
                raise RuntimeError("WAIT_RESOURCE:official registry advanced while recording exclusions")
            with path.open("xb") as file:
                file.write(raw)
        registry = load_json(path)
        values.update(registry.get("seeds", []))
        values.update(seed for batch in registry.get("batches", []) for seed in batch["seeds"])
        stored[key] = sha_file(path)
    return values, stored


def require_capacity(adapter):
    if (OPERATING / "state/STOP_REQUEST.json").exists():
        raise RuntimeError("STOPPED:operator STOP")
    db = OPERATING.parent / "broker/ledger/leases.sqlite"
    with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as connection:
        active = connection.execute("SELECT count(*) FROM leases WHERE resource='cpu' AND state!='RELEASED'").fetchone()[0]
    obs = adapter.observe_cpu()
    if active or not obs.available:
        raise RuntimeError("WAIT_RESOURCE:CPU reserved or host pressure")


def verify_worker(run, directory, inputs):
    execution = load_json(run / "EXECUTION.json")
    observation = load_json(run / "_input_observation.json")
    if (execution["source_sha256"] != sha_file(directory / "counterevidence_assay.py")
            or execution["input_sha256"] != sha_file(inputs)
            or execution["input_observation_sha256"] != sha_file(run / "_input_observation.json")
            or execution["harness_sha256"] != source_hash(RESEARCH_HARNESS_CODE.encode())
            or execution["returncode"] != 0 or execution["timed_out_reason"] is not None
            or execution["elapsed_seconds"] > CPU_SECONDS or execution["max_rss_mib"] != RSS_MIB
            or execution["rss_mib"] > RSS_MIB or not execution["role_reads_restricted"]
            or not (0 < execution["native_peak_rss_mib"] <= RSS_MIB)
            or execution["stdout_sha256"] != sha_file(run / "_stdout.log")
            or load_json(run / "_stdout.log") != load_json(run / "RESULT.json")
            or observation["input_open_count"] < 1
            or observation["input_sha256"] != execution["input_sha256"]
            or observation["source_sha256"] != execution["source_sha256"]
            or observation["environment"]["core_sha256"] != CORE_SHA
            or observation["environment"]["threads"] != CPU_THREAD_ENV):
        raise RuntimeError("INTEGRITY_FAILURE:invalid sandbox or independent replay receipt")


def windows_peak_rss(proc):
    from ctypes import POINTER, Structure, WinDLL, byref, c_size_t, sizeof
    from ctypes.wintypes import DWORD, HANDLE

    class MemoryCounters(Structure):
        _fields_ = [("cb", DWORD), ("page_faults", DWORD)] + [
            (name, c_size_t) for name in ("peak_working_set", "working_set", "peak_paged_pool", "paged_pool",
                                        "peak_nonpaged_pool", "nonpaged_pool", "pagefile", "peak_pagefile")
        ]

    read = WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    read.argtypes = [HANDLE, POINTER(MemoryCounters), DWORD]
    counts = MemoryCounters()
    counts.cb = sizeof(counts)
    if not read(int(proc._handle), byref(counts), counts.cb) or not counts.peak_working_set:
        raise RuntimeError("INTEGRITY_FAILURE:kernel peak working set could not be read")
    return counts.peak_working_set / (1024 * 1024)


def execute(repo, directory):
    directory = directory.resolve(strict=True)
    if (directory.parent != DEV_ROOT.resolve() or not directory.name.startswith("frozen-v")
            or not directory.name.removeprefix("frozen-v").isdigit()):
        raise RuntimeError("FORBIDDEN_OPERATION:requires isolated development output root")
    adapter = get_platform_adapter()
    with adapter.host_lock(directory / "development.lock"):
        verify_frozen(directory, repo)
        approval_sha = verify_approval(directory)
        final = directory / "VERDICT.json"
        if final.is_file():
            return load_json(final)
        require_capacity(adapter)
        exclude, snapshot = exclusion_snapshot()
        prior_exclude, stored_hashes = saved_exclusions(directory, snapshot)
        seeds = generate_disjoint_dev_seeds(12, registry_path=directory / "LOCAL_DEV_SEEDS.json",
                                           purpose=f"{CONTRACT}:{approval_sha}", existing_exclude=exclude | prior_exclude,
                                           resume_registered_batch=True)
        if set(seeds) & exclusion_snapshot()[0]:
            raise RuntimeError("INTEGRITY_FAILURE:development seed overlap")
        inputs = directory / "INPUT.json"
        once_write_json(inputs, {"mode": "DEVELOPMENT", "roots": seeds, "approval_sha256": approval_sha,
                                 "manifest_sha256": sha_file(directory / "EXECUTION_MANIFEST.json")})
        issuance = directory / "SEED_ISSUANCE_CUSTODY.json"
        if not issuance.is_file():
            once_write_json(issuance, {"input_sha256": sha_file(inputs), "registry_sha256": stored_hashes,
                                       "local_registry_sha256": sha_file(directory / "LOCAL_DEV_SEEDS.json"),
                                       "approval_sha256": approval_sha, "issued_at_utc": utc_now_iso(), "count": 12})
        saved = load_json(issuance)
        if (saved["input_sha256"] != sha_file(inputs)
                or saved["local_registry_sha256"] != sha_file(directory / "LOCAL_DEV_SEEDS.json")
                or saved["approval_sha256"] != approval_sha or saved["count"] != len(seeds)
                or saved["registry_sha256"] != stored_hashes or set(seeds) & (prior_exclude | exclusion_snapshot()[0])):
            raise RuntimeError("INTEGRITY_FAILURE:seed issuance custody changed")
        source = (directory / "counterevidence_assay.py").read_text(encoding="utf-8")
        outputs = {}
        for name in ("primary", "replay"):
            run = directory / name
            sealed = run / "SEALED_RESULT.json"
            intent = run / "RUN_INTENT.json"
            failure = run / "FAILURE.json"
            if failure.is_file():
                break
            if sealed.is_file():
                try:
                    record = load_json(sealed)
                    if any(record[key] != sha_file(run / file) for key, file in (
                            ("result_sha256", "RESULT.json"), ("execution_sha256", "EXECUTION.json"))):
                        raise RuntimeError("INTEGRITY_FAILURE:sealed CPU result changed")
                    verify_worker(run, directory, inputs)
                    outputs[name] = load_json(run / "RESULT.json")
                except (KeyError, OSError, TypeError, ValueError, RuntimeError) as error:
                    once_write_json(failure, {"error": str(error)})
                    break
                continue
            if intent.is_file():
                break
            try:
                require_capacity(adapter)
            except RuntimeError as error:
                if not str(error).startswith("STOPPED:"):
                    raise
                once_write_json(failure, {"error": str(error)})
                break
            once_write_json(intent, {"started_at_utc": utc_now_iso(), "input_sha256": sha_file(inputs)})
            try:
                result = run_research_source(
                    source=source, input_path=inputs, output_path=run / "RESULT.json",
                    work_dir=run, artifacts_dir=run / "artifacts", repo_root=repo, baseline_root=repo,
                    adapter=adapter, require_torch=False, continuous_contract=True, core_source=directory / "FROZEN_CORE.py",
                    max_total_wall_seconds=CPU_SECONDS, max_rss_mib=RSS_MIB, stall_timeout=75, spin_timeout=100,
                    stop_path=OPERATING / "state/STOP_REQUEST.json",
                    read_native_peak_rss=windows_peak_rss,
                )
                verify_worker(run, directory, inputs)
                if (OPERATING / "state/STOP_REQUEST.json").exists():
                    raise RuntimeError("STOPPED:operator request before sealing CPU result")
            except (KeyError, OSError, TypeError, ValueError, RuntimeError) as error:
                once_write_json(failure, {"error": str(error)})
                break
            outputs[name] = result
            once_write_json(sealed, {"result_sha256": sha_file(run / "RESULT.json"), "execution_sha256": sha_file(run / "EXECUTION.json")})
        if (OPERATING / "state/STOP_REQUEST.json").exists():
            once_write_json(directory / "ADJUDICATION_STOP.json", {"reason": "STOPPED:operator request at adjudication"})
            outputs.pop("replay", None)
        verdict = assess(seeds, outputs.get("primary", {}), outputs.get("replay", {}), sha_file(inputs))
        once_write_json(final, verdict)
        return verdict


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(execute(Path.cwd(), args.directory))
