"""Machine verification for v3.9: checkpoints, root registry, deterministic re-execution, resume equivalence."""
import json
from pathlib import Path
import tempfile
import time

from common_edi import SPEC, STUDY, dump, sha

RUNS = STUDY / "runs"
STAGE = {"ediBatExp001": "exploration", "ediBatRep001": "replication", "ediStopExp001": "exploration",
         "ediStopRep001": "replication", "ediLifeExp001": "exploration", "ediLifeRep001": "replication",
         "ediBatCal001": "calibration", "ediStopCal001": "calibration", "ediLifeCal001": "calibration"}


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if "cpu" not in k.lower() and k != "checkpoint"}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


def main():
    out = {}
    n = ok = 0; bad = []
    prot = SPEC["sealed"] + SPEC["used_dev_not_for_replication"] + [SPEC["roots"]["reserved_confirmation_not_run"]]
    for run, stage in STAGE.items():
        a, b = SPEC["roots"][stage]
        for p in (RUNS / run).glob("root_*.json"):
            r = json.loads(p.read_bytes())
            n += 1; ok += sha((RUNS / run / r["checkpoint"]["file"]).read_bytes()) == r["checkpoint"]["sha256"]
            if not a <= r["root"] <= b or any(lo <= r["root"] <= hi for lo, hi in prot):
                bad.append((run, r["root"]))
    out["checkpoints"] = {"files": n, "sha_match": ok}
    out["roots_outside_or_protected"] = bad
    import battery_edi, life_edi, stop_edi
    det = {}
    for lab, mod, run in (("battery", battery_edi, "ediBatRep001"), ("stop", stop_edi, "ediStopRep001"), ("life", life_edi, "ediLifeRep001")):
        same = 0
        for root in (115201, 115248):
            with tempfile.TemporaryDirectory() as d:
                mod.job("replication", root, Path(d))
                new = json.loads((Path(d) / f"root_{root}.json").read_bytes())
            old = json.loads((RUNS / run / f"root_{root}.json").read_bytes())
            same += strip(new) == strip(old)
        det[lab] = f"{same}/2"
    out["deterministic_reexecution_cpu_stripped"] = det
    res = [r["problems"][p]["EDIStop"]["resume_equivalent"] for f in (RUNS / "ediStopRep001").glob("root_*.json")
           for r in [json.loads(f.read_bytes())] for p in r["problems"]]
    out["operational_resume_equivalence_replication"] = {"tested": sum(x is not None for x in res), "equivalent": sum(x is True for x in res),
                                                          "not_tested_stopped_before_row_20": sum(x is None for x in res)}
    ci = time.get_clock_info("process_time")
    out["process_timer"] = {"implementation": ci.implementation, "resolution_s": ci.resolution}
    dump(STUDY / "reports/verification.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
