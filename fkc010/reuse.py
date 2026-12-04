"""Does a novelty-only utility score hide reuse of already encountered work?"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import process_time_ns
from zipfile import ZipFile

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc005.construction_readout import learned_ops
from fkc005.headroom import primitive_ops, reach
from fkc006.observations import restore
from fkc007.abstraction import native_candidate
from fkc007.abstraction_readout import variables
from fkc007.readout import calls, symbols, vector_oracle

from .experience import terms
from .prediction import fingerprint_set
from .source import CONTEXTS, PHASE, REGISTRY, WORLD, states
from .verdict import metrics


RULE = PHASE / "registry/D2_REUSE_SCOPE.json"


def collect(i, parent, cfg, spec):
    seed = spec["seed"] + 100 * i
    start = process_time_ns()
    a = restore(WORLD, parent, seed, cfg)
    restored = process_time_ns() - start
    cohorts = {context: [terms(a, seed + 10*c + j, cfg, context, spec["window"], spec["draws"])
                         for j in range(3)] for c, context in enumerate(CONTEXTS)}
    return {"seed_id": i, "cohorts": cohorts, "restore_cpu_ns": restored}


def compare(i, parent, cfg, original, frozen_scores, sample):
    start = process_time_ns()
    arity = cfg["arity"]
    k, prims = make_prims(WORLD)
    base = primitive_ops(prims)
    ops = base + learned_ops(parent, len(base))
    anchor = vector_oracle(k, arity, ops)
    known, _, _ = reach(k, arity, ops, 2)
    a = restore(WORLD, parent, 0, cfg)
    prefix_keys = {mode: fingerprint_set(anchor, row) for mode, row in original["prefixes"].items()}
    workloads = {c: [fingerprint_set(anchor, r) - known.keys() for r in cohort]
                 for c, cohort in sample["cohorts"].items()}
    targets = set().union(*(x for v in workloads.values() for x in v))
    scored = []
    for old in frozen_scores["trials"]:
        if not old.get("prefix_scores"):
            continue
        body = old["body"]
        p = a.bank.from_nested(body)
        possible = native_candidate(a, p, arity, targets)
        if "hits" not in possible:
            raise ValueError("A frozen candidate is no longer nonredundant")
        n = len(variables(body))
        tab = vector_oracle(k, n, ops)(body)
        added = (0, tab[:1]) if len(set(tab)) == 1 else (n, tab)
        independent = vector_oracle(k, arity, ops + [added])
        outcomes = {}
        actual = {bytes.fromhex(fp): t for fp, t in possible["hits"].items()}
        for v, t in actual.items():
            if (v not in targets or calls(t) > 2 or len(ops) not in symbols(t)
                    or independent(t).tobytes() != v):
                raise ValueError("Scope witness failed independent verification")
        charge = calls(body)
        for prefix in old["prefix_scores"]:
            prior = prefix_keys[prefix]
            outcomes[prefix] = {}
            for context, suites in workloads.items():
                out = []
                for cohort in suites:
                    all_hits = actual.keys() & cohort
                    old_hits = all_hits & prior
                    overall = len(all_hits) - charge
                    novel = overall - len(old_hits)
                    out.append({"novel": novel, "all": overall, "repeat_hits": len(old_hits)})
                outcomes[prefix][context] = out
        scored.append({"body": body, "scopes": outcomes, "verified_witnesses": len(actual)})
    cases = []
    for row in scored:
        for values in row["scopes"].values():
            for q in values.values():
                cohort_positive = all(v["all"] > 0 for v in q[1:])
                cases.append({"NOVEL": q[0]["novel"], "ALL_WORK": q[0]["all"],
                              "future_reuse": cohort_positive,
                              "future_novel": all(v["novel"] > 0 for v in q[1:])})
    m = {}
    for label in ("future_reuse", "future_novel"):
        m[label] = {}
        for mode in ("NOVEL", "ALL_WORK"):
            info = metrics(cases, mode, label)
            pos = [r for r in cases if r[mode] > 0]
            tp = sum(q[label] for q in pos)
            info.update(true_positive=tp, false_positive=len(pos)-tp,
                        false_negative=info["positives"]-tp)
            m[label][mode] = info
    return {"seed_id": i, "trials": scored, "measures": m,
            "stable_reuse_without_stable_novelty": sum(
                q["future_reuse"] and not q["future_novel"] for q in cases),
            "wholly_repeated_stable_reuse": sum(
                all(v["all"] > 0 and v["novel"] == -calls(row["body"]) for v in cohort[1:])
                for row in scored for by_context in row["scopes"].values() for cohort in by_context.values()),
            "assessment_cpu_ns": process_time_ns() - start}


def run(experience=None, scored=None, cohort=None):
    spec = json.loads(RULE.read_bytes())
    cfg = json.loads(REGISTRY.read_bytes())["learning"]
    if cfg["draws"] != spec["draws"] or cfg["window"] != spec["window"]:
        raise ValueError("Changed budget for scope comparison")
    if experience is None:
        with ProcessPoolExecutor(max_workers=3) as pool:
            jobs = [pool.submit(collect, i, s["LATE"], cfg, spec) for i, s, _ in states()]
            return {"rows": [j.result() for j in jobs]}
    x, y = experience.read_bytes(), scored.read_bytes()
    if (sha256(x).hexdigest() != spec["e1_experience_sha256"]
            or sha256(y).hexdigest() != spec["e1_scored_sha256"].lower()):
        raise ValueError("Incorrect frozen inputs")
    samples = json.loads(cohort.read_bytes())["rows"]
    previous = json.loads(y)["rows"]
    with ZipFile(BytesIO(x)) as z, ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(compare, i, s["LATE"], cfg,
                            json.loads(z.read(f"experience/s{i}.json"))["stages"]["LATE"],
                            previous[i]["stages"]["LATE"], samples[i])
                for i, s, _ in states()]
        return {"rows": [j.result() for j in jobs]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--experience", type=Path)
    p.add_argument("--scored", type=Path)
    p.add_argument("--cohort", type=Path)
    a = p.parse_args()
    dump(a.out, run(a.experience, a.scored, a.cohort))
