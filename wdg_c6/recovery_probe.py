
"""Read-only recovery admissibility check. This module cannot dispatch or promote."""
from hashlib import sha256
import json
from pathlib import Path

from pm_autonomous.providers.kaggle_adapter import _load_cpu_record, _load_cpu_result, _verify_cpu_result
from pm_autonomous.research_runner import _remote_cpu_diagnostic_bindings


def inspect_candidate(*, packet, intent, ack, host, envelope):
    body = json.dumps(packet, sort_keys=True, separators=(",", ":")).encode("utf-8")
    identity = sha256(body).hexdigest()
    manifest = intent.get("manifest", {})
    if (not intent.get("no_resubmit") is True or manifest.get("job_sha256") != identity
            or manifest.get("cpu_only") is not True or ack.get("accepted") is not True
            or ack.get("kernel_ref") != manifest.get("kernel_ref") or host.get("kernel_ref") != ack["kernel_ref"]
            or type(ack.get("version")) is not int or host.get("version") != ack["version"]):
        return {"status": "HOLD_UNBOUND_VERSION_OR_PACKAGE", "release_authorized": False}
    if host.get("state") != "COMPLETE":
        return {"status": "HOLD_EXISTING_EXECUTION_NOT_COMPLETE", "release_authorized": False}
    code = {**packet, "job_sha256": identity}
    try:
        result, execution, _, _ = _verify_cpu_result(envelope, code)
    except RuntimeError as e:
        if str(e).startswith("WAIT_RESOURCE:"):
            return {"status": "HOLD_VERIFIED_FAILURE_ENVELOPE",
                    "classification": (envelope.get("diagnostic") or {}).get("category"),
                    "verified_child": False, "release_authorized": False}
        return {"status": "HOLD_UNVERIFIED_RESULT", "classification": str(e).split(":")[0],
                "release_authorized": False}
    return {"status": "EXISTING_CHILD_VERIFIED_AWAITING_REPLAY_PARITY",
            "verified_child": True, "returncode": execution["returncode"],
            "scientific_payload_sha256": sha256(json.dumps(result, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "release_authorized": False}


def inspect_cache(folder: Path, provider: str):
    packet = _load_cpu_record(folder/"PACKAGE.json")
    intent = _load_cpu_record(folder/"SUBMIT_INTENT.json")
    ack = _load_cpu_record(folder/"SUBMIT_RESULT.json")
    known = ack.get("kernel_ref")
    version = ack.get("version")
    complete = f'{known}/{version} has status "KernelWorkerStatus.COMPLETE"'
    host = {"kernel_ref": known, "version": version, "state": "COMPLETE" if provider == complete else "UNVERIFIED"}
    metadata = folder/"package/kernel-metadata.json"
    script = folder/"package/kernel.py"
    package_files_match = (sha256(metadata.read_bytes()).hexdigest() == intent["metadata_sha256"]
                           and sha256(script.read_bytes()).hexdigest() == intent["script_sha256"])
    if not package_files_match:
        return {"status": "HOLD_UNBOUND_SCRIPT_OR_METADATA", "release_authorized": False}
    envelope = _load_cpu_result(folder/"COLLECTED.json")
    return {"version": version, "kernel_ref": known, "script_and_metadata_verified": True,
            "bindings": _remote_cpu_diagnostic_bindings(packet), **inspect_candidate(
                packet=packet,intent=intent,ack=ack,host=host,envelope=envelope)}
