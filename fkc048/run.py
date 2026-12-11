"""Capture stable native trajectories and resumable research records."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

from fkc046.run import blob, config, elapsed
from fkc047.observe import digest
from fkc047.run import Study, load, save
from protomind_core.core import ProtoMindCore

HERE = Path(__file__).parent
ARMS = ("ERE", "COH18")


def plan_for(cohort):
    plan = json.loads((HERE / "registry" / (cohort.upper() + ".json")).read_bytes())
    for filename, wanted in plan.get("code_sha256", {}).items():
        data = (HERE.parent / filename).read_bytes().replace(b"\r\n", b"\n")
        if sha256(data).hexdigest() != wanted:
            raise ValueError(f"Locked source changed: {filename}")
    return plan


class Trajectory(Study):
    def __init__(self, core, plan, arm, seed, cohort, prefix):
        super().__init__(core, plan, arm, seed)
        self.cohort = cohort
        self.frames = {}
        if prefix:
            self.frames = {int(k): v for k, v in prefix["frames"].items()}
            self.audit = {int(k): v for k, v in prefix["audit"].items()}
            self.calls = {int(k): v for k, v in prefix["calls"].items()}
            self.sizes = {int(k): v for k, v in prefix["sizes"].items()}
        self.seen = {tuple(edge) for row in self.frames.values() for edge in row["new_edges"]}

    def expand(self, red, bal, **kwargs):
        period = self.core.completed_periods + 1
        edges, capture_cost = elapsed(lambda: {
            (f, a, e) for (f, a), e in self.core.app_cache.items() if e is not None
        })
        if not self.seen <= edges:
            raise ValueError("Successful observation rows are no longer append-only")
        added, partition_cost = elapsed(lambda: sorted(edges - self.seen))
        self.frames[period] = {
            "new_edges": added,
            "observation_capture_cost": {"cpu_s": capture_cost["cpu_s"] + partition_cost["cpu_s"],
                                         "wall_s": capture_cost["wall_s"] + partition_cost["wall_s"]},
            "total_edges": len(edges),
            "endo_proved": len(self.core._online_endo_state.proved),
        }
        self.seen = edges
        return super().expand(red, bal, **kwargs)

    def record(self, checkpoint, identity):
        return {
            **identity, "variant": self.variant, "audit": self.audit, "calls": self.calls,
            "frames": self.frames, "sizes": self.sizes, "administration": self.administration,
            "probes": self.probes, "final_checkpoint": checkpoint,
            "state_digest": self.core.state_digest(),
        }

    def advance(self, path, identity):
        for period in range(self.core.completed_periods + 1, self.plan["periods"] + 1):
            _, native_cost = elapsed(self.core.step_period)
            if period % 4:
                continue
            checkpoint, snapshot_cost = elapsed(self.core.checkpoint)
            parts, measurement_cost = elapsed(lambda: {k: len(blob(v)) for k, v in checkpoint.items()})
            self.sizes[period] = {"bytes": len(blob(checkpoint)), "parts": parts, "step": native_cost,
                                  "snapshot": snapshot_cost, "measurement": measurement_cost}
            if period == self.plan["retirement_period"] and not path.exists():
                save(path, self.record(checkpoint, identity))
        return self.record(self.core.checkpoint(), identity)


def run(cohort, output, seed):
    plan = plan_for(cohort)
    if seed not in plan["seeds"]:
        raise ValueError("Seed outside registered cohort")
    folder = output / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        identity = {"seed": seed, "cohort": cohort, "plan_digest": digest(plan)}
        terminal = folder / f"{arm}.json.gz"
        partial = folder / f"{arm}-boundary.json.gz"
        path = terminal if terminal.exists() else partial
        archive = load(path) if path.exists() else None
        if archive and any(archive.get(k) != v for k, v in {**identity, "variant": arm}.items()):
            raise ValueError(f"Archive identity differs: {path}")
        if terminal.exists():
            if archive["final_checkpoint"]["completed_periods"] != plan["periods"] or not partial.exists():
                raise ValueError(f"Incomplete archive: {terminal}")
            continue
        if archive:
            core = ProtoMindCore.from_checkpoint(archive["final_checkpoint"])
            if core.state_digest() != archive["state_digest"] or core.completed_periods != plan["retirement_period"]:
                raise ValueError(f"Boundary does not restore: {path}")
        else:
            core = ProtoMindCore(config(plan, seed, arm))
        track = Trajectory(core, plan, arm, seed, cohort, archive)
        result = track.advance(partial, identity)
        save(terminal, result)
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
