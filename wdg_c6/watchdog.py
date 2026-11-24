
"""Attribute only the exact combined-wall diagnostic from the pinned remote worker."""
import base64
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile


def match_wall_envelope(packet, envelope):
    """A no-match leaves the exact watchdog unverified."""
    runtime = base64.b64decode(packet["runtime_b64"], validate=True)
    with ZipFile(BytesIO(runtime)) as archive:
        source = archive.read("pm_autonomous/research_runner.py")
    expected = b"TRANSIENT_FAILURE:RESEARCH_TOTAL_WALL_CEILING:combined budget exhausted:"
    compatible = (b"TRANSIENT_FAILURE:{timed_out_reason}:{stderr_text[-800:]}" in source
                  and b"RESEARCH_TOTAL_WALL_CEILING:combined budget exhausted" in source)
    replay = envelope.get("diagnostic") or {}
    exact = compatible and replay.get("category") == "time_budget" and (
        sha256(expected).hexdigest() == replay.get("evidence_sha256"))
    return {"package_compute_budget_seconds": packet["compute_budget_seconds"],
            "pinned_runner_sha256": sha256(source).hexdigest(),
            "diagnostic_exact_match": exact,
            "watchdog": "COMBINED_WALL_DEADLINE" if exact else "UNVERIFIED",
            "method": "Compare the hash of the pinned runner's exact combined deadline message with an empty stderr tail."}
