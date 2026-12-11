"""Matched shadow interventions outside the pinned operational Core."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time, perf_counter

from fkc045.run import build_cfg
from protomind_core.core import ProtoMindCore, eq_key_str, dumps_strict_json

HERE = Path(__file__).parent
BASE = HERE.parent / "fkc045/registry/PROTOCOL.json"
EXPERIENCE_ACTIONS = {"MAINTAIN_EXECUTABLE_EXPERIENCE", "REACTIVATE_EXECUTABLE_EXPERIENCE"}
ARMS = ("ERE", "COH18")


def blob(value):
    return dumps_strict_json(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def config(plan, seed, arm):
    cfg = build_cfg(seed, json.loads(BASE.read_bytes()), arm, 1.0, True)
    cfg.periods = plan["periods"]
    cfg.allocs_per_period = plan["allocs_per_period"]
    cfg.law_refresh_periods = list(range(4, cfg.periods + 1, 4))
    return cfg


def equation(a):
    return eq_key_str(a["lhs"], a["rhs"])



def read_plan(mode):
    file = HERE / "registry" / (mode.upper() + ".json")
    data = json.loads(file.read_bytes())
    for name, digest in data.get("code_sha256", {}).items():
        if sha256((HERE.parent / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != digest:
            raise ValueError(f"Frozen file changed: {name}")
    return data


def choose(red, justified, start, processed, base):
    def features(law):
        key = equation(law)
        p = tuple(key.split("=="))
        return p in processed, p in base, law["lhs_size"], law["rhs_size"]

    eligible = {equation(law): law for law in red if equation(law) in start}
    keep = sorted(set(eligible) & justified)
    available = set(eligible) - justified
    pairs = []
    for key in keep:
        d, b, l, r = features(eligible[key])
        if not available:
            break

        def distance(other):
            od, ob, ol, ore = features(eligible[other])
            return d != od, b != ob, abs(l - ol) + abs(r - ore), other

        match = min(available, key=distance)
        near = distance(match)
        pairs.append([key, match, list(near[:3])])
        available.remove(match)
    return pairs


def elapsed(job):
    cpu, wall = process_time(), perf_counter()
    result = job()
    return result, {"cpu_s": process_time() - cpu, "wall_s": perf_counter() - wall}


def thin(out):
    return {"raw": out["derivation_dag_all_proved"],
            "minimal": [equation(lw) for lw in out["new_reducing_min"] + out["new_balanced_min"]],
            "status": out["status_5key"], "operators": out["by_operator"], "cost": out["cost_ledger"]}


class Recorder:
    def __init__(self, core, plan, arm):
        self.core, self.plan, self.arm = core, plan, arm
        self.audit, self.probes, self.sizes, self.prior = {}, {}, {}, set()
        self.raw_history = {}
        self.justification = {}
        self.original = core.expand_equational_knowledge
        core.expand_equational_knowledge = self.expand
        core.audit_sink = self.capture

    def capture(self, kind, period, raw):
        if kind not in {"revision", "cycle"}:
            return
        value = json.loads(raw)
        self.audit.setdefault(period, {})[kind] = value
        if kind == "revision" and self.arm == "ERE":
            for x in value["decision_log"]:
                if x["action"] in EXPERIENCE_ACTIONS:
                    key = eq_key_str(x["orig_lhs"], x["orig_rhs"])
                    self.justification[key] = [period, x["action"]]
        elif kind == "cycle":
            self.prior.update(value["active_out_keys"])
            self.prior.update(value["dormant_out_keys"])
            self.prior.update(equation(x) for x in value["expansion"]["new_min"])
            if self.arm == "ERE":
                for x in value["base_gate"] + value["expansion"]["gate"]["experience_decisions"]:
                    if x["class"] == "U":
                        self.justification[equation(x)] = [period, "U"]

    def expand(self, red, bal, **kwargs):
        p = self.core.completed_periods + 1
        full, native_timing = elapsed(lambda: self.original(red, bal, **kwargs))
        earlier_raw = sorted({k for ids in self.raw_history.values() for k in ids}) if self.arm == "ERE" and p in self.plan["probe_periods"] else []
        self.raw_history[p] = sorted(full["derivation_dag_all_proved"])
        if self.arm != "ERE" or p not in self.plan["probe_periods"]:
            return full
        shadow_cpu, shadow_wall = process_time(), perf_counter()
        assert not kwargs["accumulate_ledger"], "Native design changed"
        active = {equation(law) for law in self.core.online_theory.active_red}
        gate = kwargs["admission_gate_cfg"]
        pairs = choose(red, set(self.justification), active, kwargs["delta_processed_keys"], gate["base_keys"])
        basis = {"predates": sorted(self.prior), "earlier_raw": earlier_raw,
                 "justified": dict(self.justification), "active_red": sorted(active),
                 "red": [[lw["lhs"], lw["rhs"], lw["lhs_size"], lw["rhs_size"]] for lw in red],
                 "bal": [[lw["lhs"], lw["rhs"]] for lw in bal], "base": sorted(gate["base_keys"]),
                 "dormant": sorted(gate["dormant_keys"]), "acc": {k: gate[k] for k in ("max_nodes", "max_term_size", "rw_steps", "short_steps")},
                 "processed": sorted(kwargs["delta_processed_keys"]), "grounds": kwargs["ground_eqs"],
                 "refuted": kwargs["refuted_cands"], "experience": gate["experience"],
                 "tools": list(self.core.promoted_tool_eids),
                 "dag": self.core.export_minimal_dag(self.core.promoted_tool_eids)}
        out = {"basis": basis, "pairs": pairs, "full": thin(full), "timing": {"native_expansion": native_timing}}
        before = self.core.state_digest()
        for i, name in enumerate(("withdraw", "matched")):
            removal = {row[i] for row in pairs}
            complement = [lw for lw in red if equation(lw) not in removal]
            run, t = elapsed(lambda: self.original(complement, bal, **kwargs))
            out[name] = thin(run)
            out[name]["input_red"] = [equation(law) for law in complement]
            out["timing"][name] = t
        repeat, t = elapsed(lambda: self.original(red, bal, **kwargs))
        out["repeat_raw"] = repeat["derivation_dag_all_proved"]
        out["repeat_minimal"] = thin(repeat)["minimal"]
        out["timing"]["unmodified_repeat"] = t
        after = self.core.state_digest()
        out["operational_digest_pair"] = [before, after]
        out["timing"]["shadow_total"] = {"cpu_s": process_time() - shadow_cpu,
                                          "wall_s": perf_counter() - shadow_wall}
        self.probes[p] = out
        return full

    def run(self):
        for step in range(1, self.plan["periods"] + 1):
            rec, timing = elapsed(self.core.step_period)
            if step % 4 == 0:
                data = self.core.checkpoint()
                sizes, serialization = elapsed(lambda: {k: len(blob(v)) for k, v in data.items()})
                self.sizes[step] = {"component_bytes": sizes, "checkpoint_bytes": len(blob(data)),
                                    "state_cpu_wall": serialization, "native_step_cpu_wall": timing,
                                    "active": self.core.online_theory.counts(),
                                    "endo_entries": {} if self.core._online_endo_state is None else
                                    {k: len(v) for k, v in data["online_endo_state"].items()
                                     if isinstance(v, (dict, list, str))},
                                    "exec_allocs": rec["exec_allocs_cum"]}
        return {"audit": self.audit, "probes": self.probes, "sizes": self.sizes,
                "log": self.core.period_logs, "state_digest": self.core.state_digest(),
                "final_checkpoint": self.core.checkpoint(), "raw_history": self.raw_history}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "confirmatory"))
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    plan = read_plan(args.mode)
    if args.seed not in plan["seeds"]:
        parser.error("seed outside registered cohort")
    args.out.mkdir(parents=True, exist_ok=True)
    name = args.out / f"seed_{args.seed}.json.gz"
    if name.exists():
        raise FileExistsError(name)
    records = {}
    for arm in ARMS:
        core = ProtoMindCore(config(plan, args.seed, arm))
        records[arm], timing = elapsed(lambda: Recorder(core, plan, arm).run())
        records[arm]["timing"] = timing
    tmp = name.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(blob({"seed": args.seed, "mode": args.mode, "arms": records}), mtime=0))
    tmp.replace(name)


if __name__ == "__main__":
    main()
