"""Machine verification: checkpoints, root registry, deterministic re-execution, v3.7 reproduction, timer."""
import json
from pathlib import Path
import tempfile
import time

from common_akt import SPEC, STUDY, dump, sha
import numpy as np

RUNS = STUDY / "runs"
STAGE = {"aktBatExp001": "exploration", "aktBatRep001": "replication", "aktLifeExp001": "exploration", "aktLifeRep001": "replication"}


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if "cpu" not in k.lower()}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


def main():
    out = {}
    n = ok = 0; bad = []
    for run, stage in STAGE.items():
        a, b = SPEC["roots"][stage]
        for p in (RUNS / run).glob("root_*.json"):
            r = json.loads(p.read_bytes())
            n += 1; ok += sha((RUNS / run / r["checkpoint"]["file"]).read_bytes()) == r["checkpoint"]["sha256"]
            if not a <= r["root"] <= b:
                bad.append((run, r["root"]))
            for lo, hi in SPEC["sealed"] + SPEC["used_dev_not_for_replication"] + [SPEC["roots"]["reserved_confirmation_not_run"]]:
                if lo <= r["root"] <= hi:
                    bad.append((run, r["root"], "protected"))
    out["checkpoints"] = {"files": n, "sha_match": ok}
    out["roots_outside_or_protected"] = bad
    import battery_akt, life_akt
    det = {}
    for lab, mod, run, root in (("battery", battery_akt, "aktBatRep001", 114201), ("life", life_akt, "aktLifeRep001", 114201)):
        with tempfile.TemporaryDirectory() as d:
            mod.job("replication", root, Path(d))
            new = json.loads((Path(d) / f"root_{root}.json").read_bytes())
        old = json.loads((RUNS / run / f"root_{root}.json").read_bytes())
        new.pop("checkpoint"); old.pop("checkpoint")
        det[lab] = strip(new) == strip(old)
    out["deterministic_reexecution"] = det
    a = json.loads((STUDY / "reports/audit_v37.json").read_bytes())["reproduction"]
    out["v37_followup_reproduction_abs_diff"] = [a["abs_diff_direct"], a["abs_diff_pool"]]
    out["parent_remove_restore_assert"] = "asserted in every battery unit (RemovedRestored == TrueParent, exact)"
    ci = time.get_clock_info("process_time")
    out["process_timer"] = {"implementation": ci.implementation, "resolution_s": ci.resolution}
    out["battery_full_reexecution_current_world"] = {"replication": battery_all("aktBatRep001", "replication"), "exploration": battery_all("aktBatExp001", "exploration")}
    dump(STUDY / "reports/verification.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()


def battery_all(run="aktBatRep001", stage="replication"):
    """Re-execute every battery root with the current world_akt.py (changed after the battery freeze) and compare."""
    import battery_akt
    from concurrent.futures import ProcessPoolExecutor
    rr = list(range(*[SPEC["roots"][stage][0], SPEC["roots"][stage][1] + 1]))
    with tempfile.TemporaryDirectory() as d:
        with ProcessPoolExecutor(2) as ex:
            list(ex.map(battery_akt.job, [stage] * len(rr), rr, [Path(d)] * len(rr)))
        same = 0
        for r in rr:
            new = json.loads((Path(d) / f"root_{r}.json").read_bytes()); old = json.loads((RUNS / run / f"root_{r}.json").read_bytes())
            new.pop("checkpoint"); old.pop("checkpoint")
            same += strip(new) == strip(old)
    return {"roots": len(rr), "identical_after_cpu_strip": same, "world_akt_sha256_now": sha((STUDY / "src/world_akt.py").read_bytes())}
