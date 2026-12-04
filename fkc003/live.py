"""Paired live probes with archived memory available or withheld at restoration."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import process_time_ns
from unittest.mock import patch

from fkc001.core.instances import make_prims
from fkc001.evaluator.gt import IndependentSemantics
from fkc002.core.agent import Agent
from fkc002.core.completion import Completion, ENGINE_VERSION
from fkc002.core.models import SmallModels, representative, unfold_concepts
from fkc002.evaluator.assess import bank_world, soundness

from .replay import Query, build, dump, load_run, manifest_hashes


REGISTRY = Path(__file__).parent / "registry" / "E2_LIVE.json"


def novel_model_witnesses(world, snapshot, laws):
    # The common reference includes even demoted laws and compiled equations.
    # A witness must satisfy the stronger reference shared by both arms.
    reference = [(x["lhs"], x["rhs"]) for key in ("laws", "R", "bridges") for x in snapshot[key]]
    _, _, bank, domain = bank_world(world, snapshot["concepts"])
    bodies = {c["sym"]: representative(bank, bank.from_nested(c["body"]), c["arity"])
              for c in snapshot["concepts"]}

    def expand(term):
        return unfold_concepts(bank, bank.from_nested(term), bodies)

    old_eqs = [(expand(l), expand(r)) for l, r in reference]
    new_eqs = [(expand(law["lhs"]), expand(law["rhs"])) for law in laws]
    certs = [[] for _ in laws]
    initial_models = {}
    removed = {}
    for n in (2, 3):
        models = SmallModels(bank, [(s, a) for s, _, a in domain.prims], n)
        rows = models.models_of(old_eqs)
        initial_models[n] = len(rows)
        checked = {}
        excluded = set()
        for i, (l, r) in enumerate(new_eqs):
            violations = [int(row) for row in rows[~models.holds(l, r, rows)]]
            for row in violations:
                if row not in checked:
                    tables = [(name, arity, models.tables[sym][row].tolist())
                              for sym, name, arity in domain.prims]
                    independent = IndependentSemantics(n, tables, snapshot["concepts"])
                    if not all(independent.holds(a, b) for a, b in reference):
                        raise ValueError("Candidate countermodel does not satisfy the common reference")
                    checked[row] = independent
                if checked[row].holds(laws[i]["lhs"], laws[i]["rhs"]):
                    raise ValueError("Independent evaluator rejected candidate countermodel")
            if violations:
                certs[i].append({"size": n, "rows": violations})
                excluded.update(violations)
        removed[n] = len(excluded)
    return {"initial_models": initial_models, "models_excluded": removed,
            "witnesses_by_new_law": certs, "laws_with_witness": sum(map(bool, certs))}


def joined(world, snapshot, queries):
    kb = build(world, snapshot, range(len(snapshot["bridges"])))
    out = []
    for i, q in enumerate(queries):
        if kb.nf(kb.bank.from_nested(q.left)) == kb.nf(kb.bank.from_nested(q.right)):
            if not q.equal:
                raise ValueError("Replay joined a false identity")
            out.append(i)
    return out


def run_pair(world, hist, sid, seed, archive, replay, config):
    start = process_time_ns()
    name = f"{'e1/e1' if hist == 'FKC2' else 'r1/r1'}_{world}_{hist}_s{sid}.json"
    snapshot, sha = load_run(archive, name, manifest_hashes())
    if snapshot.get("cmp_version") != ENGINE_VERSION:
        raise ValueError("Probe requires a current-format completion snapshot")
    samples = json.loads((replay / f"{world}_queries.json").read_bytes())
    queries = {scope: [Query(**q) for q in samples[scope]] for scope in ("old", "frontier")}
    baseline = {scope: set(joined(world, snapshot, workload)) for scope, workload in queries.items()}
    k, prims = make_prims(world)
    arity = config["arity_by_carrier"][str(k)]
    out = {}
    # Counterbalance order across source seeds and named instances.
    arms = ["FULL_M", "NO_PRIOR_M"]
    if (sid + list(config["instances"]).index(world)) % 2:
        arms.reverse()
    shared_state = None
    for arm in arms:
        initial = snapshot if arm == "FULL_M" else dict(snapshot, bridges=[])
        t0 = process_time_ns()
        # Only the restoration call is intercepted. The live probe runs stock
        # completion with its ordinary settings and its own allocated budget.
        with patch.object(Completion, "run", lambda completion, **_: completion.status()):
            ag = Agent.from_snapshot(k, prims, initial, seed=seed)
        restored = ag.snapshot(0.0)
        state = {key: restored[key] for key in ("laws", "R", "R_status", "R_passive", "R_deferred")}
        if shared_state is not None and shared_state != state:
            raise ValueError("The paired probes do not share an initial theory and completion state")
        shared_state = state
        restore_ns = process_time_ns() - t0
        count = len(ag.th.laws)
        t0 = process_time_ns()
        trace = ag.probe_level(arity, config["probe_cpu_seconds"])
        probe_ns = process_time_ns() - t0
        final = ag.snapshot(1.0)
        audit = soundness(final, k, prims)
        if audit["false"] or audit["concept_tables_false"]:
            raise ValueError("Unsound output from prospectively run agent")
        laws = final["laws"][count:]
        if final["concepts"] != snapshot["concepts"]:
            raise ValueError("This probe protocol requires a fixed vocabulary")
        novelty = novel_model_witnesses(world, snapshot, laws)
        retained = {}
        for scope, workload in queries.items():
            after = set(joined(world, final, workload))
            retained[scope] = {"joined": sorted(after), "gains_vs_archive": sorted(after - baseline[scope]),
                               "losses_vs_archive": sorted(baseline[scope] - after)}
        out[arm] = {"restore_cpu_ns": restore_ns, "probe_cpu_ns": probe_ns, "trace": trace,
                    "novelty": novelty, "replay": retained, "soundness": audit,
                    "new_laws": laws, "final": final}
    return f"{world}_s{sid}.json", {"world": world, "history": hist, "source": name,
            "snapshot_sha256": sha, "probe_seed": seed, "arity": arity,
            "arms": out, "worker_cpu_ns": process_time_ns() - start}


def run(raw, replay, out):
    config = json.loads(REGISTRY.read_bytes())
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        jobs = [pool.submit(run_pair, w, h, s, config["seed"] + 10 * i + s, raw, replay, config)
                for i, (w, h) in enumerate(config["instances"].items()) for s in range(3)]
        total_cpu = 0
        for job in as_completed(jobs):
            name, result = job.result()
            dump(out / name, result)
            total_cpu += result["worker_cpu_ns"]
    dump(out / "execution.json", {"pairs": len(jobs), "total_worker_cpu_ns": total_cpu})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.raw, args.replay, args.out)
