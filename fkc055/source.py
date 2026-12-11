"""Pin and recover earlier *operational* inputs separately from offline science."""
from copy import deepcopy
from hashlib import sha256
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

from fkc047.observe import digest
from fkc054.run import plan_for as previous_plan, validate_checkpoint, checksum
from protomind_core.core import _strip_wall_clock

ROOT = Path(__file__).resolve().parent
PARENT = "6bbd8a9deb79d6a454a4fcb8226a5506fdf17c32"
BRANCH = "research/protomind-fkc-055-exact-coverage-continuation"


def location(plan, seed):
    lane = plan["cohort"]
    end = plan["boundary"]
    p = ROOT.parent / "fkc054/results"
    if lane == "pilot":
        meta = [json.loads((p/"pilot_archive_receipt.json").read_bytes())]
    else:
        meta = json.loads((p/"confirmatory_archive_receipts.json").read_bytes())
    row, = [z for z in meta if seed in z["seeds"]]
    return p / row["zip"], row, f"{seed}/relational-P{end}.checkpoint.json.gz"


def operational(plan, seed):
    path, row, name = location(plan, seed)
    if checksum(path) != row["zip_sha256"]:
        raise ValueError("sealed FKC-054 container changed")
    with ZipFile(path) as z:
        data = z.read(name)  # Deliberately no scientific member read here.
    content_sha = sha256(data).hexdigest()
    if content_sha != row["entries"][name] or (plan.get("source_sha256", {}).get(str(seed), content_sha) != content_sha):
        raise ValueError("archived operational checkpoint changed")
    cp = json.loads(gzip.decompress(data))
    earlier = previous_plan(plan["cohort"])
    end = plan["boundary"]
    validate_checkpoint(cp, {"seed": seed, "cohort": plan["cohort"], "plan_digest": digest(earlier)},
                        "relational", earlier["blocks"][-2], end)
    if cp["final_checkpoint"]["config"]["periods"] != end:
        raise ValueError("source is not the exact sealed terminal continuation")
    return cp, content_sha


def extend(cp, plan):
    """Only run horizon and appended four-period boundaries change."""
    native = cp["final_checkpoint"]
    before = native["config"]
    end = cp["end_period"]
    horizon = plan["periods"]
    if before["law_refresh_periods"] != list(range(4, end+1, 4)) or end >= horizon:
        raise ValueError("invalid checkpoint scheduling seam")
    if before["allocs_per_period"] != plan["allocs_per_period"] or plan["review_stride"] != 4:
        raise ValueError("previous research configuration is not compatible")
    cfg = {**before, "periods": horizon,
           "law_refresh_periods": before["law_refresh_periods"] + list(range(end+4, horizon+1, 4))}
    out = {**native, "config": cfg}
    return {**cp, "final_checkpoint": out, "state_digest": digest(_strip_wall_clock(out)),
            "source_state_digest": cp["state_digest"]}


def previous_science(plan, seed):
    """Offline use only. Acquisition imports no assessor and never calls this."""
    path, row, _ = location(plan, seed)
    end = plan["boundary"]
    names = [f"{seed}/prefix-P08.trace.json.gz", f"{seed}/relational-P24.trace.json.gz",
             f"{seed}/relational-P{end}.trace.json.gz"]
    with ZipFile(path) as z:
        out = []
        for name in names:
            data = z.read(name)
            if sha256(data).hexdigest() != row["entries"][name]:
                raise ValueError("prior trace no longer matches the finalized research")
            out.append(json.loads(gzip.decompress(data)))
    return out
