"""Live learner execution from authenticated, autonomously constructed snapshots."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import platform
from time import process_time_ns
from zipfile import ZipFile

from fkc001.core.instances import make_prims
from fkc002.core.agent import Agent
from fkc002.core.completion import ENGINE_VERSION


HERE = Path(__file__).resolve().parent
REGISTRY = HERE / "registry" / "E1_LINEAGE.json"
ROOT = HERE.parent


def manifest(path):
    return {name: (sha, int(size)) for sha, size, name in
            (line.split(maxsplit=2) for line in path.read_text(encoding="utf-8").splitlines())}


def read_verified(path, expected):
    data = path.read_bytes()
    if (hashlib.sha256(data).hexdigest(), len(data)) != expected:
        raise ValueError(f"Input differs from its manifest: {path}")
    return data


def inputs(raw, config):
    path = ROOT / "fkc003/results/e2_raw.zip"
    expected = manifest(path.parent / "SHA256SUMS")[path.name]
    read_verified(path, expected)
    prior = manifest(ROOT / "fkc002/SHA256SUMS")
    with ZipFile(path) as archive:
        for world in config["worlds"]:
            for seed_id in config["seed_ids"]:
                name = f"e2-live/{world}_s{seed_id}.json"
                e2 = json.loads(archive.read(name))
                source = e2["source"]
                historical = json.loads(read_verified(raw / source, prior["runs_fkc002/" + source]))
                original = next(s for s in historical["snapshots"] if s["frac"] == 1.0)
                if (e2["world"] != world
                        or e2["snapshot_sha256"] != prior["runs_fkc002/" + source][0]):
                    raise ValueError(f"Lineage mismatch in {name}")
                branch = e2["arms"]["FULL_M"]
                parent = branch["final"]
                if any(s.get("cmp_version") != ENGINE_VERSION for s in (original, parent)):
                    raise ValueError(f"Completion format mismatch in {name}")
                if int(e2["arity"]) != config["arity"] - 1:
                    raise ValueError(f"Parent was not exposed to the preceding arity: {name}")
                yield world, seed_id, {
                    "ancestor": original, "parent": parent, "source": source,
                    "ancestor_sha256": e2["snapshot_sha256"], "e2_archive_sha256": expected[0],
                    "parent_episode_cpu_ns": branch["restore_cpu_ns"] + branch["probe_cpu_ns"],
                }


def run_arm(k, prims, snapshot, arity, seed, allocation_ns):
    init = process_time_ns()
    agent = Agent.from_snapshot(k, prims, snapshot, cfg={"m_max": arity, "snapshots": (1.0,)},
                                seed=seed)
    # Expose only the continuation frontier. The original learning, deduction,
    # abstraction, and compaction hooks then operate through Agent.run.
    agent.levels.clear()
    agent.opened.clear()
    agent._open(arity)
    bootstrap = agent.snapshot(0.0)
    restored = process_time_ns() - init
    remaining = max(0, allocation_ns - restored) / 1e9
    summary = agent.run(remaining)
    actual = process_time_ns() - init
    final = agent.snaps[-1]
    if set(bootstrap["levels"]) != {arity} or set(final["levels"]) != {arity}:
        raise ValueError("Continuation exposed an unregistered experience level")
    return {
        "allocated_cpu_ns": allocation_ns, "setup_cpu_ns": restored, "actual_cpu_ns": actual,
        "bootstrap": bootstrap, "final": final, "summary": summary,
        "log": agent.log, "gaps": agent.gaplog,
    }


def run_lineage(world, seed_id, line, config):
    k, prims = make_prims(world)
    world_idx = config["worlds"].index(world)
    seed = config["seed"] + world_idx * 10 + seed_id
    arms = [("INHERIT", line["parent"]), ("ANCESTOR", line["ancestor"]),
            ("REALLOCATE", line["ancestor"])]
    offset = (world_idx + seed_id) % len(arms)
    result = {}
    for arm, snapshot in arms[offset:] + arms[:offset]:
        allocation = config["successor_cpu_ns"]
        if arm == "REALLOCATE":
            allocation += line["parent_episode_cpu_ns"]
        result[arm] = run_arm(k, prims, snapshot, config["arity"], seed, allocation)
    return {
        "world": world, "seed_id": seed_id, "continuation_seed": seed,
        "inputs": line, "arms": result, "order": list(result),
    }


def dump(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        f.write("\n")


def run(raw, out):
    config = json.loads(REGISTRY.read_bytes())["learning"]
    lines = list(inputs(raw, config))
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        futures = {pool.submit(run_lineage, w, s, line, config): (w, s) for w, s, line in lines}
        for future in as_completed(futures):
            w, s = futures[future]
            result = future.result()
            dump(out / f"{w}_s{s}.json", result)
    dump(out / "execution.json", {"lineages": len(lines), "python": platform.python_version(),
                                 "host": platform.platform()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("historical_raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.historical_raw, args.out)
