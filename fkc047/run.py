"""Stable native trajectories and a one-time matched intervention at expansion."""
import argparse
from copy import deepcopy
import gzip
import json
from pathlib import Path
from time import perf_counter, process_time

from fkc046.run import Recorder, blob, choose, config, elapsed, equation, thin
from protomind_core.core import ProtoMindCore

from .observe import digest, inputs, ordered_capture

HERE = Path(__file__).parent
VARIANTS = ("ERE", "COH18", "restore", "withdraw", "matched")


def plan_for(mode):
    plan = json.loads((HERE / "registry" / (mode.upper() + ".json")).read_bytes())
    from hashlib import sha256
    for name, checksum in plan.get("code_sha256", {}).items():
        actual = sha256((HERE.parent / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if actual != checksum:
            raise ValueError(f"Changed locked source {name}")
    return plan


def save(path, data):
    with path.with_suffix(".tmp").open("wb") as stream:
        stream.write(gzip.compress(blob(data), mtime=0))
    path.with_suffix(".tmp").replace(path)


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


class Study(Recorder):
    def __init__(self, core, plan, variant, seed, inherited=None):
        self.variant, self.seed = variant, seed
        super().__init__(core, plan, "COH18" if variant == "COH18" else "ERE")
        self.traces = {}
        self.calls = {}
        if inherited:
            self.justification = deepcopy(inherited["justification"])
            self.prior = set(inherited["prior"])
            self.raw_history = {int(p): v for p, v in inherited["raw_history"].items()}
        self.administration = []
        self.shadow_meter = []

    def execute(self, period, name, red, bal, kw):
        ctx = inputs(red, bal, kw, list(self.core.promoted_tool_eids))
        ident = f"{self.seed}/{self.variant}/{period}/{name}/{digest(ctx)}"
        with ordered_capture(ident) as (seq, monitor_wall):
            result, timing = elapsed(lambda: self.original(red, bal, **kw))
        rec = {**thin(result), "events": seq, "context": ctx, "call": ident, "timing": timing,
               "monitor_callback_wall_ns": monitor_wall[0]}
        return result, rec

    def expand(self, red, bal, **kw):
        p = self.core.completed_periods + 1
        native, local = self.variant == "ERE", p in self.plan["probe_periods"]
        fork = p == self.plan["fork_period"]
        at_fork = self.core.state_digest() if fork else None
        b = None
        if (native and local) or (fork and self.variant in ("restore", "withdraw", "matched")):
            alive = {equation(x) for x in self.core.online_theory.active_red}
            g = kw["admission_gate_cfg"]
            pairs = choose(red, set(self.justification), alive, kw["delta_processed_keys"], g["base_keys"])
            b = {"pairs": pairs, "active_red": sorted(alive), "justification": dict(self.justification)}
        if fork and self.variant in ("withdraw", "matched"):
            slot = 0 if self.variant == "withdraw" else 1
            discard = {pair[slot] for pair in b["pairs"]}
            original_ctx = inputs(red, bal, kw, list(self.core.promoted_tool_eids))
            red = [row for row in red if equation(row) not in discard]
            self.administration.append({"period": p, "removed": sorted(discard), "scope": b,
                                        "unmodified_context": original_ctx})
        response, rec = self.execute(p, "return", red, bal, kw)
        rec["pre_expansion_digest"] = at_fork
        self.calls[p] = rec
        self.raw_history[p] = sorted(response["derivation_dag_all_proved"])
        if native and local:
            before = self.core.state_digest()
            cpu, wall = process_time(), perf_counter()
            shadows = {}
            for i, control in enumerate(("withdraw", "matched")):
                removed = {r[i] for r in b["pairs"]}
                _, shadows[control] = self.execute(p, control,
                    [r for r in red if equation(r) not in removed], bal, kw)
            _, shadows["repeat"] = self.execute(p, "repeat", red, bal, kw)
            after = self.core.state_digest()
            timing = {"cpu_s": process_time() - cpu, "wall_s": perf_counter() - wall}
            self.probes[p] = {"scope": b, "shadow": shadows, "digest_pair": [before, after], "timing": timing}
            self.shadow_meter.append(timing)
        return response

    def run(self, prefix_path=None):
        for p in range(self.core.completed_periods + 1, self.plan["periods"] + 1):
            _, t = elapsed(self.core.step_period)
            if prefix_path is not None and p == self.plan["fork_period"] - 1:
                data = {"checkpoint": self.core.checkpoint(), "state_digest": self.core.state_digest(),
                        "plan_digest": digest(self.plan), "seed": self.seed,
                        "justification": self.justification, "prior": sorted(self.prior),
                        "raw_history": self.raw_history}
                _, write = elapsed(lambda: save(prefix_path, data))
                self.traces["checkpoint_write"] = write
            if p % 4 == 0:
                c = self.core.checkpoint()
                parts, ser = elapsed(lambda: {n: len(blob(v)) for n, v in c.items()})
                state = self.core._online_endo_state
                self.sizes[p] = {"bytes": len(blob(c)), "parts": parts, "counts": self.core.online_theory.counts(),
                                 "state_serialize": ser, "step": t,
                                 "basis": {"discovered": len(self.core.discovered),
                                           "tools": len(self.core.promoted_tool_eids),
                                           "ground_relations": len(state.active_tier1_sorted()),
                                           "app_cache": len(self.core.app_cache)}}
        return {"variant": self.variant, "seed": self.seed, "audit": self.audit, "calls": self.calls,
                "probes": self.probes, "administration": self.administration, "sizes": self.sizes,
                "final_checkpoint": self.core.checkpoint(), "state_digest": self.core.state_digest(),
                "extra_timing": self.traces, "shadow_meter": self.shadow_meter}


def run(mode, destination, seed):
    plan = plan_for(mode)
    plan_digest = digest(plan)
    if seed not in plan["seeds"]:
        raise ValueError("Seed outside registered cohort")
    path = destination / str(seed)
    path.mkdir(parents=True, exist_ok=True)
    prefix_path = path / "common.json.gz"
    for variant in VARIANTS:
        filename = path / f"{variant}.json.gz"
        if filename.exists():
            saved = load(filename)
            if (saved["seed"], saved["variant"], saved["mode"], saved["plan_digest"]) != (
                seed, variant, mode, plan_digest
            ):
                raise ValueError("Completed archive cannot be resumed for this run")
            continue
        if variant in ("ERE", "COH18"):
            core = ProtoMindCore(config(plan, seed, variant))
            prefix, restore_timing = None, None
        else:
            prefix = load(prefix_path)
            if prefix["plan_digest"] != plan_digest or prefix["seed"] != seed:
                raise ValueError("Common checkpoint belongs to a different study")
            core, restore_timing = elapsed(lambda: ProtoMindCore.from_checkpoint(prefix["checkpoint"]))
            if core.state_digest() != prefix["state_digest"]:
                raise ValueError("Native checkpoint was not restored exactly")
        result, timing = elapsed(lambda: Study(core, plan, variant, seed, prefix).run(
            prefix_path if variant == "ERE" else None))
        result.update({"timing": timing, "restore_timing": restore_timing, "mode": mode, "plan_digest": plan_digest,
                       "parent_digest": None if prefix is None else prefix["state_digest"]})
        save(filename, result)
        print(seed, variant, "done", round(timing["cpu_s"], 3), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("pilot", "confirmatory"))
    p.add_argument("out", type=Path)
    p.add_argument("seed", type=int)
    a = p.parse_args()
    run(a.mode, a.out, a.seed)


if __name__ == "__main__":
    main()
