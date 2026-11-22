"""Freeze and execute the separately reviewed alarm protocol on fresh development roots."""

import argparse
import ast
from hashlib import sha256
from pathlib import Path

from .adapters import get_platform_adapter
from .blind_env import generate_disjoint_dev_seeds
from .core import load_json, once_write_json, sha_file, utc_now_iso
from .counterevidence_development import (
    CORE_SHA, exclusion_snapshot, require_capacity, saved_exclusions, verify_approval, verify_worker, windows_peak_rss,
)
from .research_runner import run_research_source
from .selective_alarm_scoring import assess


CONTRACT = "PM-CPU-CORE-SELECTIVE-ALARM-003"
PROOF = Path("C:/pm-ag-workspace/workspaces/cpu-selective-alarm-proof-20261122")
OLD_INPUT_SHA = "54c43239dbd1e2ba37107105296a31221032a7948dbb1fd9b5804d6e8917bb36"
STOP = Path("C:/pm-ag-workspace/research/state/STOP_REQUEST.json")
WORKER = "counterevidence_assay.py"  # Filename expected by the shared worker-receipt verifier.


def assemble_worker(original, new):
    wanted = {"checksum", "Rule", "rng_for", "make_world", "native_step", "select_rule"}
    lines = original.splitlines(keepends=True)
    definitions = []
    for node in ast.parse(original).body:
        if (isinstance(node, ast.Assign) and (ast.get_source_segment(original, node) or "")
                == "WIDTH, ACTIONS = 3, 3"):
            definitions.append("".join(lines[node.lineno-1:node.end_lineno]))
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted:
            start = min([node.lineno, *(row.lineno for row in node.decorator_list)]) - 1
            definitions.append("".join(lines[start:node.end_lineno]))
    if len(definitions) != len(wanted) + 1:
        raise ValueError("pinned baseline definitions missing")
    imported = "from pm_autonomous.counterevidence_assay import checksum, make_world, native_step, select_rule"
    if new.count(imported) != 1:
        raise ValueError("unexpected selective-alarm source")
    return new.replace(imported, "from dataclasses import dataclass\nfrom random import Random\n\n" +
                       "\n\n".join(definitions))


def frozen_inputs(directory):
    manifest_file = directory / "EXECUTION_MANIFEST.json"
    manifest = load_json(manifest_file)
    if (manifest["contract_id"] != CONTRACT or manifest["development_roots"] != 24
            or any(sha_file(directory / name) != digest for name, digest in manifest["files"].items())
            or sha_file(directory / "FROZEN_CORE.py") != CORE_SHA
            or sha_file(directory / "OLD_INPUT.json") != OLD_INPUT_SHA):
        raise RuntimeError("INTEGRITY_FAILURE:frozen selective alarm input")
    original = (directory / "BASELINE_ASSAY.py").read_text(encoding="utf-8")
    new = Path(__file__).with_name("selective_alarm_assay.py").read_text(encoding="utf-8")
    if (sha256(assemble_worker(original, new).encode()).hexdigest() != manifest["files"][WORKER]
            or any(sha256(Path(__file__).with_name(name).read_text(encoding="utf-8").encode()).hexdigest()
                   != manifest["files"][name] for name in ("selective_alarm_development.py", "selective_alarm_scoring.py"))):
        raise RuntimeError("INTEGRITY_FAILURE:executing a different revision of the contract")
    return manifest_file


def execute(directory):
    directory = directory.resolve(strict=True)
    if directory.parent != PROOF.resolve() or not directory.name.startswith("frozen"):
        raise RuntimeError("FORBIDDEN_OPERATION:selective trial must use its isolated directory")
    adapter = get_platform_adapter()
    with adapter.host_lock(directory / "execution.lock"):
        manifest = frozen_inputs(directory)
        approval = verify_approval(directory)
        final = directory / "VERDICT.json"
        if final.is_file():
            return load_json(final)
        require_capacity(adapter)
        live, hashes = exclusion_snapshot()
        saved, archive_hashes = saved_exclusions(directory, hashes)
        previous = set(load_json(directory / "OLD_INPUT.json")["roots"])
        registry = directory / "DEVELOPMENT_SEEDS.json"
        roots = generate_disjoint_dev_seeds(24, registry_path=registry, purpose=f"{CONTRACT}:{approval}",
                                           existing_exclude=live | saved | previous, resume_registered_batch=True)
        packet = directory / "INPUT.json"
        once_write_json(packet, {"mode": "DEVELOPMENT", "roots": roots, "contract_sha256": sha_file(manifest),
                                 "approval_sha256": approval})
        issuance = directory / "SEED_CUSTODY.json"
        proof = {"root_count": 24, "input_sha256": sha_file(packet), "registry_sha256": sha_file(registry),
                 "source_registry_sha256": archive_hashes, "prior_experiment_sha256": OLD_INPUT_SHA}
        once_write_json(issuance, proof)
        if set(roots) & (exclusion_snapshot()[0] | saved | previous):
            raise RuntimeError("INTEGRITY_FAILURE:reused development root")

        outputs = {}
        for name in ("primary", "replay"):
            work = directory / name
            sealed, intent, failure = (work / name for name in ("SEALED.json", "INTENT.json", "FAILURE.json"))
            if failure.is_file() or intent.is_file() and not sealed.is_file():
                break
            if not sealed.is_file():
                try:
                    require_capacity(adapter)
                except RuntimeError as error:
                    if not str(error).startswith("STOPPED:"):
                        raise
                    once_write_json(failure, {"reason": str(error)})
                    break
            try:
                if not sealed.is_file():
                    once_write_json(intent, {"time": utc_now_iso(), "input_sha256": sha_file(packet)})
                    run_research_source(
                        source=(directory / WORKER).read_text(encoding="utf-8"),
                        input_path=packet, output_path=work / "RESULT.json", work_dir=work,
                        artifacts_dir=work / "artifacts", repo_root=Path.cwd(), baseline_root=Path.cwd(),
                        adapter=adapter, require_torch=False, continuous_contract=True, core_source=directory / "FROZEN_CORE.py",
                        max_total_wall_seconds=120, max_rss_mib=512, stall_timeout=75, spin_timeout=100,
                        stop_path=STOP, read_native_peak_rss=windows_peak_rss,
                    )
                verify_worker(work, directory, packet)
                if STOP.exists():
                    raise RuntimeError("STOPPED:before sealing CPU result")
                once_write_json(sealed, {key: sha_file(work / key) for key in ("RESULT.json", "EXECUTION.json")})
                outputs[name] = load_json(work / "RESULT.json")
            except (KeyError, TypeError, ValueError, RuntimeError, OSError) as error:
                once_write_json(failure, {"reason": str(error)})
                break
        if STOP.exists():
            once_write_json(directory / "STOP_AT_ADJUDICATION.json", {"reason": "operator STOP"})
            outputs.pop("replay", None)
        result = assess(roots, outputs.get("primary", {}), outputs.get("replay", {}), sha_file(packet))
        once_write_json(final, result)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(execute(args.directory))
