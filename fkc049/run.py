"""Run stable ERE and matched extraction and revision continuations."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import process_time, perf_counter

from fkc046.run import config, blob, elapsed
from fkc047.observe import digest
from fkc047.run import load, save
from fkc048.run import Trajectory
from protomind_core.core import ProtoMindCore

from .intervention import Reconsider, reset_extractor

ROOT = Path(__file__).parent
ARMS = ("native", "full", "cut", "linked")


def plan_for(cohort):
    plan = json.loads((ROOT / "registry" / (cohort.upper() + ".json")).read_bytes())
    for file, wanted in plan.get("code_sha256", {}).items():
        actual = sha256((ROOT.parent / file).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if wanted != actual:
            raise ValueError(f"Frozen file changed: {file}")
    return plan


class Recorder(Trajectory):
    def __init__(self, core, plan, arm, seed):
        super().__init__(core, plan, "ERE", seed, plan["cohort"], None)
        self.arm_name = arm
        self.exposure = {}
        self.reconsider = {}
        self.scopes = {}
        self.core_begin = self.core.state_digest()
        self.setup = {}

    def execute(self, *args):
        legacy = self.variant
        self.variant = self.arm_name
        try:
            return super().execute(*args)
        finally:
            self.variant = legacy

    def expose(self, period, exposure):
        self.exposure[period] = exposure

    def capture(self, kind, period, raw):
        super().capture(kind, period, raw)
        if kind == "cycle":
            current = self.core._online_endo_state
            self.scopes[period] = {
                "state_edges_sha256": digest(sorted(current.seen_edges)),
                "state_edges": len(current.seen_edges),
                "proved": len(current.proved),
                "ground": len(current.active_tier1_keys()),
                "application_count": len(self.core.app_cache),
                "cache_order_sha256": digest([[f, a, e] for (f, a), e in self.core.app_cache.items()]),
                "observed_terms": [current.rep_tree[k] for k in sorted(current.rep_tree)[-int(self.core.cfg.online_revision_max_observed_terms):]],
                "law_hits": dict(self.core.online_law_hit_counts),
            }

    def linked_sink(self, evidence):
        self.reconsider[self.core.completed_periods + 1] = evidence

    def series(self, end, identity):
        cpu, wall = process_time(), perf_counter()
        schedule = {}
        for period in range(self.core.completed_periods + 1, end + 1):
            _, schedule[period] = elapsed(self.core.step_period)
            if period % 4 == 0:
                cp, timing = elapsed(self.core.checkpoint)
                parts, measuring = elapsed(lambda: {n: len(blob(v)) for n, v in cp.items()})
                self.sizes[period] = {"parts": parts, "bytes": len(blob(cp)), "snapshot": timing,
                                      "measurement": measuring}
        checkpoint, last = elapsed(self.core.checkpoint)
        scientific = self.record(checkpoint, identity)
        scientific.update(arm=self.arm_name, exposure=self.exposure, linked=self.reconsider,
                          scopes=self.scopes, begin=self.core_begin, setup=self.setup, step_times=schedule,
                          terminal_snapshot=last, total={"cpu_s": process_time()-cpu, "wall_s": perf_counter()-wall})
        return scientific


def check_archive(file, expected, periods):
    if not file.is_file():
        return None
    payload = load(file)
    if any(payload.get(k) != v for k, v in expected.items()) or (
            payload["final_checkpoint"]["completed_periods"] != periods):
        raise ValueError(f"Checkpoint identity mismatch {file}")
    return payload


def run(cohort, root, seed):
    plan = plan_for(cohort)
    if seed not in plan["seeds"]:
        raise ValueError("Unregistered seed")
    path = root / str(seed)
    path.mkdir(parents=True, exist_ok=True)
    ident = {"seed": seed, "cohort": cohort, "plan_digest": digest(plan)}
    boundary = plan["boundary"]
    prefix_file = path / "prefix.json.gz"
    prefix = check_archive(prefix_file, {**ident, "arm": "prefix"}, boundary)
    if prefix is None:
        core = ProtoMindCore(config(plan, seed, "ERE"))
        prefix = Recorder(core, plan, "prefix", seed).series(boundary, ident)
        save(prefix_file, prefix)
    for arm in ARMS:
        filename = path / f"{arm}.json.gz"
        if check_archive(filename, {**ident, "arm": arm}, plan["periods"]) is not None:
            continue
        core, restore = elapsed(lambda: ProtoMindCore.from_checkpoint(prefix["final_checkpoint"]))
        record = Recorder(core, plan, arm, seed)
        if record.core_begin != prefix["state_digest"]:
            raise ValueError("Checkpoint failed to restore full unchanged state")
        before = core.checkpoint()
        record.setup = {"restore": restore}
        cut = len(core.app_cache) if arm in {"cut", "linked"} else 0
        if arm != "native":
            _, timing = elapsed(lambda: reset_extractor(core, cut, record.expose))
            record.setup.update(reset=timing)
        after = core.checkpoint()
        record.setup["pre"] = digest(before)
        record.setup["delta"] = {k: v for k, v in after.items() if v != before[k]}
        if arm == "linked":
            core.revise_knowledge_state = Reconsider(core.revise_knowledge_state, plan["closure_slots"],
                                                     record.linked_sink)
        result = record.series(plan["periods"], ident)
        save(filename, result)
        print(seed, arm, "completed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("pilot", "confirmatory"))
    parser.add_argument("output", type=Path)
    parser.add_argument("seeds", type=int, nargs="*")
    args = parser.parse_args()
    for seed in args.seeds or plan_for(args.cohort)["seeds"]:
        run(args.cohort, args.output, seed)


if __name__ == "__main__":
    main()
