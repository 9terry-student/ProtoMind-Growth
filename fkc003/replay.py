"""FKC-003 E1: paired replay of self-generated knowledge on fresh experience."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
from time import process_time_ns

import numpy as np

from fkc001.core.egraph import derivable
from fkc001.core.instances import make_prims
from fkc001.core.world import Evaluator
from fkc001.evaluator.gt import IndependentSemantics, random_prim_term
from fkc002.core.knowledge import KB
from fkc002.core.models import SmallModels, representative, unfold_concepts
from fkc002.evaluator.assess import bank_world, soundness


REGISTRY = Path(__file__).parent / "registry" / "E1_REPLAY.json"
BASE = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Query:
    left: tuple | int
    right: tuple | int
    equal: bool


def pair_key(query):
    return frozenset((repr(query.left), repr(query.right)))


def sample(world, arity, seed, config, excluded=()):
    k, prims, bank, domain = bank_world(world, [])
    ev = Evaluator(domain, bank, arity)
    prim_syms = [s for s, _, _ in domain.prims]
    rng = np.random.default_rng(seed)
    terms = set()
    representatives = {}
    positives = []
    for _ in range(config["max_draw_blocks"]):
        for _ in range(config["terms"]):
            size = int(rng.integers(1, config["size_max"] + 1))
            t = random_prim_term(bank, prim_syms, rng, size, arity)
            if t in terms:
                continue
            terms.add(t)
            table = ev.ev(t).tobytes()
            rep = representatives.setdefault(table, t)
            if t != rep:
                query = Query(bank.to_nested(rep), bank.to_nested(t), True)
                if pair_key(query) not in excluded:
                    positives.append(query)
        if len(representatives) >= 2 and len(positives) >= config["positives"]:
            break
    classes = list(representatives.values())
    if len(classes) < 2 or len(positives) < config["positives"]:
        raise ValueError(f"Insufficient pairs for {world} arity={arity} seed={seed}")
    positives = [positives[int(i)] for i in
                 rng.choice(len(positives), config["positives"], replace=False)]
    negatives = []
    for _ in range(config["negatives"]):
        left, right = rng.choice(classes, 2, replace=False)
        negatives.append(Query(bank.to_nested(int(left)), bank.to_nested(int(right)), False))
    queries = positives + negatives
    rng.shuffle(queries)
    sem = IndependentSemantics(k, prims, [])
    for q in queries:
        if sem.holds(q.left, q.right) != q.equal:
            raise ValueError("Independent evaluator disagrees with a workload label")
    return queries


def build(world, snapshot, memory):
    _, _, bank, _ = bank_world(world, snapshot["concepts"])
    kb = KB(bank)
    for e in snapshot["R"]:
        kb.cmp.th.add(bank.from_nested(e["lhs"]), bank.from_nested(e["rhs"]), 0, "completion")
    for i in memory:
        e = snapshot["bridges"][i]
        law = kb.mem.add(bank.from_nested(e["lhs"]), bank.from_nested(e["rhs"]), 0, e["origin"])
        if law is None:
            raise ValueError("Duplicate decision-memory entry")
    for c in snapshot["concepts"]:
        if c["sym"] in snapshot["unfold"]:
            kb.unfold[c["sym"]] = representative(bank, bank.from_nested(c["body"]), c["arity"])
    return kb


def encode(bank, queries):
    return [(bank.from_nested(q.left), bank.from_nested(q.right), q.equal) for q in queries]


def clear_caches(kb):
    kb._memo.clear()
    kb._exp.clear()
    kb.cmp.th.memo.clear()
    kb.mem.memo.clear()


def evaluate(kb, queries, config):
    pairs = encode(kb.bank, queries)
    answers = [kb.nf(l) == kb.nf(r) for l, r, _ in pairs]
    timed = pairs[:config["timed_queries"]]
    times = []
    limited = []
    for _ in range(config["repeats"]):
        clear_caches(kb)
        start = process_time_ns()
        results = []
        within_budget = 0
        for offset in range(0, len(timed), 16):
            results.extend(kb.nf(l) == kb.nf(r) for l, r, _ in timed[offset:offset + 16])
            now = process_time_ns() - start
            if now <= config["budget_ns"]:
                within_budget = len(results)
        times.append(process_time_ns() - start)
        limited.append({"queries": within_budget, "equalities": sum(results[:within_budget])})
        if answers[:len(timed)] != results:
            raise ValueError("Replay decisions changed across repeats")
    if any(ok and not q.equal for ok, q in zip(answers, queries)):
        raise ValueError("False equality in replay")
    return answers, {"cpu_ns": times, "median_cpu_ns": median(times), "budget": limited,
                     "decided": sum(answers)}


def classify(world, snapshot, queries, config):
    """Apply asymmetric tests to E, using only active axioms and their definitions."""
    k, prims, bank, domain = bank_world(world, snapshot["concepts"])
    bodies = {c["sym"]: representative(bank, bank.from_nested(c["body"]), c["arity"])
              for c in snapshot["concepts"]}
    axioms = [(a["lhs"], a["rhs"]) for a in snapshot["laws"] if a["kind"] == "axiom"]
    expanded = [(unfold_concepts(bank, bank.from_nested(l), bodies),
                 unfold_concepts(bank, bank.from_nested(r), bodies)) for l, r in axioms]
    models = []
    for n in (2, 3):
        mod = SmallModels(bank, [(s, a) for s, _, a in domain.prims], n)
        models.append((mod, mod.models_of(expanded)))
    verified = {}
    rows = []
    for q, (l, r, _) in zip(queries, encode(bank, queries)):
        proof = derivable(bank, expanded, l, r, **config["egraph"])
        witness = None
        for model, keep in models:
            violations = keep[~model.holds(l, r, keep)]
            if len(violations):
                row = int(violations[0])
                key = model.n, row
                if key not in verified:
                    tables = [(name, arity, model.tables[sym][row].tolist())
                              for sym, name, arity in domain.prims]
                    sem = IndependentSemantics(model.n, tables, snapshot["concepts"])
                    if not all(sem.holds(a, b) for a, b in axioms):
                        raise ValueError("Countermodel fails independent axiom check")
                    verified[key] = tables, sem
                tables, sem = verified[key]
                if sem.holds(q.left, q.right):
                    raise ValueError("Countermodel fails independent witness check")
                witness = {"carrier": model.n, "row": row, "tables": tables}
                break
        if proof and witness:
            raise ValueError("Equational search and independently checked countermodel disagree")
        rows.append({"proved_by_egraph": proof, "countermodel": witness})
    return rows


def replay(world, snapshot, calibration, workloads, config, source, seed):
    k, prims = make_prims(world)
    audit = soundness(snapshot, k, prims)
    if audit["false"] or audit["concept_tables_false"]:
        raise ValueError(f"Snapshot failed independent soundness audit: {source}")
    full = list(range(len(snapshot["bridges"])))
    start = process_time_ns()
    kb = build(world, snapshot, full)
    for q in calibration:
        kb.nf(kb.bank.from_nested(q.left))
        kb.nf(kb.bank.from_nested(q.right))
    use = [law.uses for law in kb.mem.laws]
    count = (len(full) + 3) // 4
    ranked = sorted(sorted(full, key=lambda i: (-use[i], i))[:count])
    rank_ns = process_time_ns() - start
    arms = {"R": [], "BRIDGES": [i for i in full if snapshot["bridges"][i]["origin"] == "bridge"],
            "FULL_M": full, "RANKED": ranked}
    rng = np.random.default_rng(seed)
    for i in range(3):
        arms[f"RANDOM_{i}"] = sorted(map(int, rng.choice(full, size=count, replace=False)))

    results = {}
    for scope, queries in workloads.items():
        data = {}
        for arm in rng.permutation(list(arms)).tolist():
            answers, metrics = evaluate(build(world, snapshot, arms[arm]), queries, config)
            data[arm] = dict(metrics, ids=[i for i, ok in enumerate(answers) if ok])
        results[scope] = data
    frontier = workloads["frontier"]
    tested = set(results["frontier"]["R"]["ids"])
    gaps = [i for i, q in enumerate(frontier) if q.equal and i not in tested][:config["gap_count"]]
    classified = classify(world, snapshot, [frontier[i] for i in gaps], config)
    return {"source": source, "soundness": audit, "R_status": snapshot["R_status"],
            "certified_levels": [int(m) for m, lev in snapshot["levels"].items() if lev["certified"]],
            "arms": arms, "rank_calibration_cpu_ns": rank_ns, "use_counts": use, "workloads": results,
            "frontier_gap_audit": dict(zip(gaps, classified))}


def manifest_hashes():
    return {name: sha for sha, _, name in (line.split(maxsplit=2) for line in
            (BASE / "fkc002/SHA256SUMS").read_text(encoding="utf-8").splitlines())}


def load_run(raw, name, hashes):
    path = raw / name
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if hashes["runs_fkc002/" + name] != sha:
        raise ValueError(f"Unverified input {path}")
    run = json.loads(data)
    return next(s for s in run["snapshots"] if s["frac"] == 1.0), sha


def dump(path, data):
    path.write_text(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")


def run_snapshot(job):
    world, hist, s, raw, calibration, workloads, config, seed, hashes = job
    start = process_time_ns()
    name = f"{'e1/e1' if hist == 'FKC2' else 'r1/r1'}_{world}_{hist}_s{s}.json"
    snapshot, sha = load_run(raw, name, hashes)
    result = replay(world, snapshot, calibration, workloads, config, name, seed + 10 + s)
    return f"{world}_{hist}_s{s}.json", dict(
        result, snapshot_sha256=sha, worker_cpu_ns=process_time_ns() - start)


def run(raw, out):
    config = json.loads(REGISTRY.read_text(encoding="utf-8"))
    hashes = manifest_hashes()
    out.mkdir(parents=True, exist_ok=False)
    start = process_time_ns()
    jobs = []
    for widx, (world, histories) in enumerate(config["instances"].items()):
        k, _ = make_prims(world)
        seed = config["seed"] + 100 * widx
        calibration = sample(world, 2, seed, config)
        arities = {"old": 2, "frontier": 6 if k == 2 else 4}
        excluded = {pair_key(q) for q in calibration if q.equal}
        workloads = {scope: sample(world, m, seed + i, config, excluded)
                     for i, (scope, m) in enumerate(arities.items(), 1)}
        dump(out / f"{world}_queries.json", {s: [vars(q) for q in qs] for s, qs in
             dict(workloads, calibration=calibration).items()})
        for hist in histories:
            for s in config["condition_seeds"]:
                jobs.append((world, hist, s, raw, calibration, workloads, config, seed, hashes))
    job_iter = iter(jobs)
    worker_cpu = 0
    completed = 0
    stop = False
    workers = config["workers"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        active = {pool.submit(run_snapshot, next(job_iter)) for _ in range(workers)}
        while active:
            finished, active = wait(active, return_when=FIRST_COMPLETED)
            for future in finished:
                name, result = future.result()
                dump(out / name, result)
                worker_cpu += result["worker_cpu_ns"]
                completed += 1
            stop = stop or worker_cpu + process_time_ns() - start > config["stop_cpu_ns"]
            if not stop:
                for _ in finished:
                    job = next(job_iter, None)
                    if job is not None:
                        active.add(pool.submit(run_snapshot, job))
    if completed != len(jobs):
        raise RuntimeError(f"Registered CPU stop withheld {len(jobs) - completed} snapshots")
    dump(out / "execution.json", {"python": platform.python_version(), "numpy": np.__version__,
                                  "platform": platform.platform(), "workers": workers,
                                  "worker_cpu_ns": worker_cpu,
                                  "cpu_ns": worker_cpu + process_time_ns() - start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.raw, args.out)
