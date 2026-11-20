"""Replay discovery of a previously unavailable completion from pinned synthetic evidence."""
import argparse
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from evidence.c15_v2_lock_review.package_recovery import verify
from pm_autonomous.c15_lock import ContractFailure, audit_result

from .audit import FROZEN, read, write
from .trust import canonical, digest


def adjudicate(archive):
    anchor = read(FROZEN / "DRIVE_READBACK.json")["download_sha256"]
    if digest(archive.read_bytes()) != anchor:
        raise ValueError("separately retained historical archive pin mismatch")
    identity = verify(archive)
    frozen = read(FROZEN / "SYNTHETIC_SUMMARY.json")
    prefix = "synthetic-fresh/"
    meter_name = "METER-FINAL.json"
    meter_pin = frozen["terminal_meter_anchors"]["fresh"]
    with ZipFile(archive) as source, TemporaryDirectory(prefix="c15-late-synthetic-") as scratch:
        attempt = Path(scratch)
        intent = source.read(prefix + "INTENT.json")
        (attempt / "INTENT.json").write_bytes(intent)
        prior = audit_result(attempt)
        if prior["status"] != "UNKNOWN_OUTCOME":
            raise ValueError("attempt must begin with unknown outcome")
        for name in source.namelist():
            if not name.startswith(prefix) or name in (prefix + "INTENT.json", prefix + meter_name):
                continue
            member = PurePosixPath(name.removeprefix(prefix))
            if member.is_absolute() or ".." in member.parts or "\\" in name or ":" in name:
                raise ValueError("unsafe archive member")
            destination = attempt.joinpath(*member.parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as output:
                output.write(source.read(name))
        completion_without_meter = audit_result(attempt)
        if completion_without_meter["status"] != "INDETERMINATE_MEASUREMENT":
            raise ValueError("completion without independent metering must remain indeterminate")
        (attempt / meter_name).write_bytes(source.read(prefix + meter_name))
        final = audit_result(attempt, meter_pin)
        if canonical(final) != canonical(frozen["decision"]):
            raise ValueError("reconstructed decision differs from the frozen decision")
        perturbations = ("INTENT.json", "METER-FINAL.json", "COMPLETE.json",
                         "c15-v2-fixture-00/two-11-post.json")
        rejected = {}
        for name in perturbations:
            path = attempt / name
            original = path.read_bytes()
            path.write_bytes(original + b"\n")
            try:
                audit_result(attempt, meter_pin)
            except ContractFailure as failure:
                if failure.status != "INTEGRITY_FAILURE":
                    raise
                rejected[name] = failure.status
            else:
                raise ValueError(f"changed audit evidence was accepted: {name}")
            finally:
                path.write_bytes(original)
        return {
            "scope": "SYNTHETIC_DISCOVERY_REPLAY",
            "archive": identity,
            "archived_attempt": prefix.rstrip("/"),
            "intent_sha256": digest(intent),
            "original_observation": prior,
            "completion_without_meter": completion_without_meter,
            "reconciled_status": final["status"],
            "completion_sha256": digest((attempt / "COMPLETE.json").read_bytes()),
            "meter_sha256": meter_pin,
            "reconstructed_estimands": len(final["estimands"]),
            "mutations_rejected": rejected,
            "relaunch_allowed": False,
            "worker_invocations_in_replay": 0,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write(args.output, adjudicate(args.archive))
