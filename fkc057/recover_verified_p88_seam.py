"""Post-lock compatibility for the exact preregistered mid-horizon seed.

There is no fallback to a different source, replay policy, criterion, or schedule.
"""
from argparse import ArgumentParser
from os import getenv
from pathlib import Path
from sys import version_info
from time import perf_counter, process_time

from fkc046.run import blob
from fkc047.observe import digest
from fkc055.coverage import rebind
from protomind_core.core import _strip_wall_clock
from . import run as R, verify as V

SEED = 54121
ANCHOR = "9d91cb55585496ba3a30837d45fb9f0b1857f926e4c4c93d8d098c9a5d753c6d"
ARCHIVE = "1b1095f174c75d4cfc8da4ae5cf443e764ec188d8606b5bf5a852875ed36c71e"


def extend_pinned(cp, plan):
    native = cp["final_checkpoint"]
    cfg = native["config"]
    old_ticks = list(range(4, 97, 4))
    if not (plan["cohort"] == "confirmatory" and plan["anchor"][str(SEED)] == 88
            and plan["source_sha256"][str(SEED)] == ARCHIVE and cp["identity"]["seed"] == SEED
            and cp["end_period"] == native["completed_periods"] == 88
            and cp["state_digest"] == ANCHOR == digest(_strip_wall_clock(native))
            and cfg["periods"] == 96 and cfg["law_refresh_periods"] == old_ticks
            and cfg["allocs_per_period"] == plan["allocs_per_period"] == 22500
            and plan["periods"] == 104 and plan["review_stride"] == 4
            and plan["observed_epochs"] == plan["blocks"] == [100, 104]):
        raise ValueError("not the exact locked verified mid-horizon input")
    expanded = {**cfg, "periods": plan["periods"], "law_refresh_periods": [*old_ticks, 100, 104]}
    if expanded["law_refresh_periods"] != list(range(4, 105, 4)):
        raise ValueError("did not preserve the registered absolute cadence")
    out = {**native, "config": expanded}
    return {**cp, "final_checkpoint": out, "state_digest": digest(_strip_wall_clock(out)),
            "source_state_digest": cp["state_digest"]}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("acquire", "verify"))
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path, nargs="?")
    a = p.parse_args()
    if version_info[:2] != (3, 13) or getenv("PYTHONHASHSEED") != "0":
        p.error("Python 3.13 and PYTHONHASHSEED=0 required")
    if a.action == "acquire":
        if a.output is not None:
            p.error("no output file argument for acquisition")
        rebind(R.run, extend=extend_pinned)("confirmatory", a.data, SEED)
        return
    if a.output is None:
        p.error("supply the verifier report path")
    c, w = process_time(), perf_counter()
    row = rebind(V.assess, extend=extend_pinned)(a.data, "confirmatory", SEED)
    summary = V.summarize(R.plan_for("confirmatory"), [row])
    summary.update(verifier_cpu_s=process_time()-c, verifier_wall_s=perf_counter()-w)
    with a.output.open("xb") as f:
        f.write(blob(summary)+b"\n")
    print("verified", SEED, row["end_state_digest"], flush=True)


if __name__ == "__main__":
    main()
