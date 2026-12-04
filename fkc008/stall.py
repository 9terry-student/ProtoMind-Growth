"""Read-only replay of a stalled admission on frozen endogenous experience."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time_ns
from zipfile import ZipFile

from fkc001.core.instances import make_prims
from fkc002.evaluator.assess import soundness
from fkc004.lineage import dump
from fkc005.construction_readout import learned_ops
from fkc005.headroom import primitive_ops, reach
from fkc006.observations import restore
from fkc007.abstraction import fragments, native_candidate, shallow_terms
from fkc007.abstraction_readout import variables
from fkc007.readout import calls, symbols, vector_oracle

from .trajectory import PHASE, WORLD


REG = PHASE / "registry/D1_STALL.json"


def stall(i, source, cfg):
    start = process_time_ns()
    with ZipFile(source) as z:
        row = json.loads(z.read(f"development/s{i}.json"))
    cycle = row["arms"]["CARRY"][cfg["cycle"] - 1]
    if cycle["admission"]["admitted"] is not None:
        raise ValueError("The registered stalled cycle admitted a tool")
    warm = cycle["final"]
    arity = cfg["arity"]
    agent = restore(WORLD, warm, 0, {"arity": arity, "window": 640})
    bank = agent.bank
    raw = cycle["before"]["corpus"]
    a = raw[:cfg["prefix"]]
    b = raw[cfg["prefix"]:]
    c = cycle["after"]["corpus"][-cfg["validation_count"]:]
    prefix = [bank.from_nested(t) for t in a]
    ev = agent.evaluator(arity)
    first = {ev.ev(t).tobytes() for t in prefix}
    second = {ev.ev(bank.from_nested(t)).tobytes() for t in b}
    third = {ev.ev(bank.from_nested(t)).tobytes() for t in c}
    parent_fast = {ev.ev(t).tobytes() for t in shallow_terms(bank, arity)}
    observed = second - first - parent_fast
    later = third - first - second - parent_fast
    if len(observed) != cycle["admission"]["endogenous_opportunities"]:
        raise ValueError("Frozen admission opportunity changed")
    native_sources = fragments(agent, prefix)
    ranked = sorted((p for p, n in native_sources.items() if n >= 2),
                    key=lambda p: (-native_sources[p], bank.key[p]))
    earlier = {json.dumps(t["body"]): t for t in cycle["admission"]["candidates"]}
    all_targets = observed | later
    candidates = []
    for rank, p in enumerate(ranked[:cfg["candidate_limit"]], 1):
        if rank > len(earlier) and process_time_ns() - start >= cfg["cpu_ceiling_per_seed_ns"]:
            break
        body = bank.to_nested(p)
        native = native_candidate(agent, p, arity, all_targets)
        recorded = earlier.get(json.dumps(body))
        if rank <= len(earlier) and recorded is None:
            raise ValueError("Original shortlist rank failed replay")
        trial = {"rank": rank, "body": body, "previously_tried": recorded is not None}
        if "rejection" in native:
            trial["rejection"] = native["rejection"]
            if recorded is not None and recorded.get("rejection") != native["rejection"]:
                raise ValueError("A recorded semantic rejection failed replay")
        else:
            old_hits = {fp: t for fp, t in native["hits"].items() if bytes.fromhex(fp) in observed}
            late_hits = {fp: t for fp, t in native["hits"].items() if bytes.fromhex(fp) in later}
            if recorded is not None and recorded.get("hits") != old_hits:
                raise ValueError("A recorded candidate failed replay")
            trial.update(size=bank.size[p], original_score=len(old_hits) - bank.size[p],
                         future_score=len(late_hits) - bank.size[p],
                         original_hits=old_hits, future_hits=late_hits)
        candidates.append(trial)
    paid = process_time_ns() - start
    k, prims = make_prims(WORLD)
    init = primitive_ops(prims)
    ops = init + learned_ops(warm, len(init))
    oracle = vector_oracle(k, arity, ops)
    original_classes = {oracle(t).tobytes() for t in b}
    prefix_classes = {oracle(t).tobytes() for t in a}
    late_classes = {oracle(t).tobytes() for t in c}
    independent, _, _ = reach(k, arity, ops, 2)
    original_targets = original_classes - prefix_classes - independent.keys()
    future_targets = late_classes - prefix_classes - original_classes - independent.keys()
    if original_targets != observed or future_targets != later:
        raise ValueError("Independent partition validation failed")
    for trial in candidates:
        if "size" not in trial:
            continue
        body = trial["body"]
        n = len(variables(body))
        table = vector_oracle(k, n, ops)(body)
        is_constant = len(set(table)) == 1
        expanded = vector_oracle(k, arity, ops + [(0, table[:1]) if is_constant else (n, table)])
        for source, expected in (("original", original_targets), ("future", future_targets)):
            for fp, term in trial[f"{source}_hits"].items():
                if (bytes.fromhex(fp) not in expected or calls(term) > 2
                        or len(ops) not in symbols(term) or expanded(term).tobytes().hex() != fp):
                    raise ValueError("Invalid capacity witness")
    positive = [r for r in candidates if max(r.get("original_score", 0), r.get("future_score", 0)) > 0]
    best = max(positive, key=lambda r: max(r["original_score"], r["future_score"]), default=None)
    probe = None
    if best:
        n = len(variables(best["body"]))
        table = vector_oracle(k, n, ops)(best["body"])
        op = (0, table[:1]) if len(set(table)) == 1 else (n, table)
        old, _, _ = reach(k, 6, ops, 2)
        new, _, _ = reach(k, 6, ops + [op], 2)
        ref, _, _ = reach(k, 6, init, 4)
        gains = new.keys() - old.keys()
        probe = {"rank": best["rank"], "reference_gain": len(gains & ref.keys()),
                 "unrestricted_gain": len(gains)}
    return {"seed_id": i, "eligible_original": len(observed), "eligible_future": len(later),
            "supported_candidates": len(ranked), "candidates": candidates, "probe": probe,
            "replay_cpu_ns": paid, "assessment_cpu_ns": process_time_ns() - start - paid}


def analyze(source, out):
    cfg = json.loads(REG.read_bytes())
    if sha256(source.read_bytes()).hexdigest() != cfg["source_archive_sha256"]:
        raise ValueError("Unregistered E1 archive")
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(stall, range(3), [source]*3, [cfg]*3))
    dump(out, {"rows": rows})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    analyze(args.source, args.out)
