"""Continue from self-built tools alone in the same world."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from time import process_time_ns
from zipfile import ZipFile

from fkc001.core.instances import make_prims
from fkc004.lineage import ROOT, dump

from .concepts import ConceptAgent


REGISTRY = Path(__file__).parent / "registry/E3_TOOL_INHERITANCE.json"
WORLD = "T3_000001022"
SOURCE = ROOT / "fkc005/results/e2_learner_raw.zip"


def source_lineage(archive, seed_id):
    raw = archive.read(f"construction/{WORLD}_s{seed_id}.json")
    job = json.loads(raw)
    if (job["world"], job["seed_id"]) != (WORLD, seed_id):
        raise ValueError("The tool archive does not match the requested lineage")
    return job["arms"]["EXPERIENCE"]["final"], hashlib.sha256(raw).hexdigest()


class Successor(ConceptAgent):
    def __init__(self, k, prims, cfg=None, seed=0):
        super().__init__(k, prims, cfg, "EXPERIENCE", cfg["experience_window"], seed)


def continue_lineage(seed_id, snapshot, source_sha, conf):
    k, prims = make_prims(WORLD)
    entries = ["TOOLS", "PRIMITIVES"]
    if seed_id % 2:
        entries.reverse()
    rows = {}
    for arm in entries:
        start = process_time_ns()
        carry = arm == "TOOLS"
        base = dict(snapshot, concepts=snapshot["concepts"] if carry else [],
                    laws=[x for x in snapshot["laws"] if x["origin"] == "def"] if carry else [],
                    R=[], bridges=[], R_status="RUNNING", unfold=snapshot["unfold"] if carry else [])
        config = {"experience_window": conf["experience_window"], "m_max": conf["training_arity"],
                  "snapshots": (1.0,)}
        agent = Successor.from_snapshot(k, prims, base, cfg=config, seed=conf["seed"] + seed_id)
        inherited = len(agent.concepts)
        if inherited != len(base["concepts"]):
            raise ValueError("Restored vocabulary differs from the supplied tools")
        agent.levels.clear()
        agent.opened.clear()
        agent._open(conf["training_arity"])
        setup = process_time_ns() - start
        summary = agent.run(max(0, conf["cpu_ns"] - setup) / 1e9)
        actual = process_time_ns() - start
        rows[arm] = {"final": agent.snaps[-1], "log": agent.log, "summary": summary,
                     "abstraction_audit": agent.abstraction_audit,
                     "tool_use": dict(agent.tools), "tool_examples": dict(agent.tool_examples),
                     "inherited_tools": inherited, "actual_cpu_ns": actual, "setup_cpu_ns": setup}
    return {"world": WORLD, "seed_id": seed_id, "source_sha256": source_sha,
            "source_concepts": snapshot["concepts"], "arms": rows}


def run(out):
    conf = json.loads(REGISTRY.read_bytes())
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != conf["archive_sha256"]:
        raise ValueError("The E2 learner archive differs from the registered input")
    out.mkdir(parents=True, exist_ok=False)
    with ZipFile(SOURCE) as archive, ProcessPoolExecutor(max_workers=3) as pool:
        pending = {pool.submit(continue_lineage, s, *source_lineage(archive, s), conf): s
                   for s in conf["seed_ids"]}
        for f in as_completed(pending):
            dump(out / f"s{pending[f]}.json", f.result())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
