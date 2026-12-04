"""Run the concept intervention without any evaluator imports or inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import process_time_ns

from fkc001.core.instances import make_prims
from fkc004.lineage import dump

from .concepts import ConceptAgent


REGISTRY = Path(__file__).parent / "registry/E2_CONSTRUCTION.json"


def live(world, seed_id, config):
    k, prims = make_prims(world)
    idx = config["worlds"].index(world)
    seed = config["seed"] + idx * 10 + seed_id
    arms = config["arms"]
    offset = (idx + seed_id) % len(arms)
    rows = {}
    for arm in arms[offset:] + arms[:offset]:
        start = process_time_ns()
        agent = ConceptAgent(k, prims, {"m_max": config["training_arity_bound"],
                                       "snapshots": (1.0,)}, arm, config["experience_window"], seed)
        setup = process_time_ns() - start
        summary = agent.run(max(0, config["cpu_ns"] - setup) / 1e9)
        actual = process_time_ns() - start
        rows[arm] = {"final": agent.snaps[-1], "log": agent.log, "summary": summary,
                     "abstraction_audit": agent.abstraction_audit,
                     "tool_use": dict(agent.tools), "tool_examples": dict(agent.tool_examples),
                     "actual_cpu_ns": actual, "setup_cpu_ns": setup}
    return {"world": world, "seed_id": seed_id, "seed": seed, "arms": rows}


def run(out):
    config = json.loads(REGISTRY.read_bytes())
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        pending = {
            pool.submit(live, w, s, config): f"{w}_s{s}.json"
            for w in config["worlds"] for s in config["seed_ids"]
        }
        for f in as_completed(pending):
            dump(out / pending[f], f.result())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
