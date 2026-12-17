"""Run PGC lifetimes. Each (world, condition) writes one JSON; existing files are skipped."""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

from .core import Core, CoreConfig
from .evaluate import necessity_analysis, parent_atoms, parent_split, score_lifetime
from .inq_pilot import score_wide
from .world import WIDE_FAMILIES, World, WorldInterface

CONDITIONS = {
    "full": dict(reuse="explain", probe_choice="disagree"),
    "noreuse": dict(reuse="none", probe_choice="disagree"),
    "intrinsic": dict(reuse="intrinsic", probe_choice="disagree"),
    "random": dict(reuse="random", probe_choice="disagree"),
    "probe_random": dict(reuse="explain", probe_choice="random"),
    "gen1": dict(reuse="explain_gen1", probe_choice="disagree"),
    "full_contrib": dict(reuse="explain", probe_choice="disagree", order="contrib"),
    "gen1_contrib": dict(reuse="explain_gen1", probe_choice="disagree", order="contrib"),
    "full_keep": dict(reuse="explain", probe_choice="disagree", fork_period=2, withdraw="keep"),
    "full_control": dict(reuse="explain", probe_choice="disagree", fork_period=2, withdraw="control"),
    "full_remove": dict(reuse="explain", probe_choice="disagree", fork_period=2, withdraw="remove"),
    "split_a_control": dict(reuse="explain", probe_choice="disagree", fork_period=2, withdraw="control"),
    "split_b_control": dict(reuse="explain", probe_choice="disagree", fork_period=2, withdraw="control"),
    "split_a_remove": dict(reuse="explain", probe_choice="disagree", fork_period=2, withdraw="remove"),
    "split_b_remove": dict(reuse="explain", probe_choice="disagree", fork_period=2, withdraw="remove"),
}
YOKED = {"intrinsic", "random"}
SPLIT_HALF = {"split_a_control": "A", "split_b_control": "B", "split_a_remove": "A", "split_b_remove": "B"}


def out_path(out_dir, seed, cond):
    return os.path.join(out_dir, f"{seed}_{cond}.json")


def run_one(seed, cond, out_dir, budget, family, necessity):
    path = out_path(out_dir, seed, cond)
    if os.path.exists(path):
        return path, "skipped"
    yoke = []
    if cond in YOKED:
        with open(out_path(out_dir, seed, "full"), encoding="utf-8") as fh:
            yoke = json.load(fh)["core"]["promotions"]
    cfg = CoreConfig(seed=seed, yoke=yoke, **budget, **CONDITIONS[cond])
    world = World(seed, family=family)
    iface = WorldInterface(world)
    selection = {}

    def intervene(core):
        if cond in SPLIT_HALF:
            split = parent_split(world, core)
            selection.update(fork_period=cfg.fork_period, **split)
            return set(split[SPLIT_HALF[cond]])
        eligible, atoms = parent_atoms(world, core)
        selection.update(fork_period=cfg.fork_period, eligible=eligible, parent_atoms=sorted(atoms))
        return atoms

    t0, c0 = time.perf_counter(), time.process_time()
    core = Core(iface, cfg, intervene if cfg.withdraw != "none" else None)
    rec = core.run()
    core_wall, core_cpu = time.perf_counter() - t0, time.process_time() - c0
    score = score_wide(world, rec) if family in WIDE_FAMILIES else score_lifetime(world, rec)
    nec = necessity_analysis(world, core) if necessity and cfg.reuse == "explain" and cfg.order == "size" else None
    doc = {
        "world_seed": seed,
        "world_family": family,
        "condition": cond,
        "core": rec,
        "evaluator": {
            "world": world.describe(),
            "score": score,
            "necessity": nec,
            "intervention": selection or None,
        },
        "cost": {
            "core_wall_sec": round(core_wall, 2),
            "core_cpu_sec": round(core_cpu, 2),
            "total_wall_sec": round(time.perf_counter() - t0, 2),
            "total_cpu_sec": round(time.process_time() - c0, 2),
        },
    }
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, separators=(",", ":"))
    os.replace(tmp, path)
    return path, "done"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True, help="comma list or a-b range")
    ap.add_argument("--conds", default=",".join(CONDITIONS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--periods", type=int, default=12)
    ap.add_argument("--allocs-per-period", type=int, default=25000000)
    ap.add_argument("--probes-per-period", type=int, default=8)
    ap.add_argument("--family", default="flat", choices=("flat", "hier", "hier_ablate") + WIDE_FAMILIES)
    ap.add_argument("--necessity", action="store_true", help="PGC-001 necessity analysis (size order only)")
    args = ap.parse_args()
    if "-" in args.seeds:
        a, b = args.seeds.split("-")
        seeds = list(range(int(a), int(b) + 1))
    else:
        seeds = [int(s) for s in args.seeds.split(",")]
    conds = args.conds.split(",")
    budget = dict(periods=args.periods, allocs_per_period=args.allocs_per_period,
                  probes_per_period=args.probes_per_period)
    os.makedirs(args.out, exist_ok=True)
    first = [c for c in conds if c not in YOKED]
    second = [c for c in conds if c in YOKED]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for stage in (first, second):
            futs = [ex.submit(run_one, s, c, args.out, budget, args.family, args.necessity)
                    for s in seeds for c in stage]
            for f in futs:
                path, status = f.result()
                print(status, path, flush=True)


if __name__ == "__main__":
    main()
