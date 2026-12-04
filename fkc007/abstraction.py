"""Test whether endogenous relationship records supply reusable compositions."""
import argparse
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path
from time import process_time_ns
from zipfile import ZipFile

import numpy as np

from fkc001.core.world import Evaluator, World
from fkc004.lineage import dump
from fkc005.concepts import stock_scores
from fkc006.observations import restore

from .experiment import REGISTRY, WORLD
from .search import Search


E2 = REGISTRY.with_name("E2_ABSTRACTION.json")


def fragments(agent, terms):
    bank = agent.bank
    counts = Counter()
    for t in set(terms):
        local = set()
        for u in bank.occurrences(t):
            if bank.size[u] >= 2:
                local.update(agent._fragment(u, depth) for depth in (1, 2, 3, 99))
        local.discard(None)
        counts.update(p for p in local if bank.nvars(p) and agent.tool_symbols(p))
    return counts


def shallow_terms(bank, arity, only=None):
    """Enumerate <=2 calls, optionally requiring a particular operator."""
    args = range(arity)
    unary_layer = {s: [bank.mk(s, a) for a in product(args, repeat=n)]
                   for s, n in bank.arity.items()}
    if only is None:
        yield from args
        for layer in unary_layer.values():
            yield from layer
    else:
        yield from unary_layer[only]
    for sym, width in bank.arity.items():
        for inner, layer in unary_layer.items():
            if only is not None and only not in (sym, inner):
                continue
            for pos in range(width):
                for others in product(args, repeat=width - 1):
                    for term in layer:
                        yield bank.mk(sym, (*others[:pos], term, *others[pos:]))


def native_candidate(agent, p, arity, target):
    bank = agent.bank
    r = bank.nvars(p)
    table = agent.evaluator(r).ev(p)
    rejected = agent._concept_redundancy(r, table)
    if rejected:
        return {"rejection": rejected}
    constant = bool(np.all(table == table[0]))
    symbol = max(bank.arity) + 1
    body = bank.to_nested(p)
    # A disposable evaluator exercises the proposed operator without altering the learner.
    from fkc001.core.bank import Bank
    sandbox = Bank()
    world = World(agent.k, [])
    world.ops.update(agent.world.ops)
    for s, n in bank.arity.items():
        sandbox.add_sym(s, n, str(s))
    sandbox.add_sym(symbol, 0 if constant else r, str(symbol))
    world.add_op(symbol, 0 if constant else r, table[:1] if constant else table)
    ev = Evaluator(world, sandbox, arity)
    hits = {}
    for t in shallow_terms(sandbox, arity, only=symbol):
        value = ev.ev(t).tobytes()
        if value in target and value not in hits:
            hits[value] = sandbox.to_nested(t)
    return {"body": body, "score": len(hits) - bank.size[p], "size": bank.size[p],
            "hits": {v.hex(): hits[v] for v in sorted(hits)}}


def admission(agent, prefix, suffix, relations, arm, cfg, deadline):
    bank = agent.bank
    raw = fragments(agent, prefix)
    relational = fragments(agent, relations)
    def rank(counts):
        return sorted((p for p in counts if counts[p] >= 2),
                      key=lambda p: (-counts[p], bank.key[p]))

    for t in prefix:
        agent.experience.append(t)
    mdl = agent.cfg["mdl_tau"]
    agent.cfg["mdl_tau"] = -float("inf")
    try:
        scores, _ = stock_scores(agent, prefix)
    finally:
        agent.cfg["mdl_tau"] = mdl
    score_by_term = {p: score for score, _, p in scores}
    raw_rank = rank(raw)
    rel_rank = rank(relational)
    ev = agent.evaluator(cfg["arity"])
    early = {ev.ev(t).tobytes() for t in prefix}
    later = {ev.ev(t).tobytes() for t in suffix}
    shallow = {ev.ev(t).tobytes() for t in shallow_terms(bank, cfg["arity"])}
    targets = later - early - shallow
    details = {"prefix_classes": len(early), "suffix_classes": len(later),
               "endogenous_opportunities": len(targets), "raw_recurring": len(raw_rank),
               "rel_recurring": len(rel_rank), "stock_threshold": mdl,
               "admitted": None, "candidates": [], "deadline_reached": False}
    if arm == "STOCK":
        agent.abstraction()
        details["stock"] = agent.abstraction_audit
        if agent.concepts and agent.abstraction_audit[-1]["installed"] is not None:
            details["admitted"] = agent.concepts[-1]
        return details
    shortlist = raw_rank[:cfg["shared_slots"]]
    if arm == "RELATIONS":
        if cfg.get("early_relation_slots"):
            raw_control = set(raw_rank[:cfg["slots"]])
            available = [p for p in rel_rank if p not in raw_control]
            slots = cfg["slots"] - cfg["shared_slots"]
            start = cfg["early_relation_slots"]
            shortlist[start:start] = available[:slots]
        else:
            available = [p for p in rel_rank if p not in shortlist]
            shortlist.extend(available[:cfg["slots"] - len(shortlist)])
    shortlist.extend(p for p in raw_rank if p not in shortlist)
    best = None
    for p in shortlist[:cfg["slots"]]:
        if process_time_ns() >= deadline:
            details["deadline_reached"] = True
            break
        trial = native_candidate(agent, p, cfg["arity"], targets)
        trial.update(body=bank.to_nested(p), raw_support=raw[p], relation_support=relational[p],
                     stock_bits=score_by_term.get(p))
        details["candidates"].append(trial)
        if trial.get("score", 0) > 0 and (best is None or trial["score"] > best[0]):
            best = trial["score"], p
    if best is not None:
        score, p = best
        r = bank.nvars(p)
        table = agent.evaluator(r).ev(p)
        agent._make_concept(p, r, table, score, bool(np.all(table == table[0])))
        details["admitted"] = agent.concepts[-1]
    return details


def run_arm(row, arm, cfg):
    start = process_time_ns()
    seed = cfg["seed"] + row["seed_id"]
    agent = restore(WORLD, row["parent"]["vocabulary"], seed, cfg)
    archive = row["arms"]["ADAPTIVE"]["record"]["corpus"]
    ids = [agent.bank.from_nested(t) for t in archive]
    related = []
    if arm == "RELATIONS":
        for pair in row["arms"]["RELATIONAL"]["rule_list"]:
            l, r = map(agent.bank.from_nested, pair)
            if agent.valid(l, r) is not True:
                raise ValueError("Saved relation failed exact native verification")
            related.extend((l, r))
    admission_end = start + cfg["admission_cpu_ns"]
    result = admission(agent, ids[:cfg["prefix"]], ids[cfg["prefix"]:],
                       related, arm, cfg, admission_end)
    admission_cpu = process_time_ns() - start
    search = Search(agent, None, "ADAPTIVE", seed, cfg)
    if cfg.get("early_relation_slots"):
        search.first_tools = len(row["parent"]["vocabulary"]["concepts"])
    search_start = process_time_ns()
    search.explore(start + cfg["cpu_ns"])
    search_cpu = process_time_ns() - search_start
    return {"admission": result, "admission_cpu_ns": admission_cpu, "search_cpu_ns": search_cpu,
            "final": agent.snapshot(1.0), "record": search.record(),
            "contributing_relations": row["arms"]["RELATIONAL"]["rule_list"] if arm == "RELATIONS" else []}


def run(source, out, registry=E2):
    config = json.loads(registry.read_bytes())
    if hashlib.sha256(source.read_bytes()).hexdigest() != config["source_sha256"]:
        raise ValueError("Unregistered source archive")
    cfg = config["learning"]
    out.mkdir(parents=True, exist_ok=False)
    with ZipFile(source) as z:
        for i in cfg["seed_ids"]:
            row = json.loads(z.read(f"learner/s{i}.json"))
            names = cfg["arms"]
            names = names[i:] + names[:i]
            arms = {arm: run_arm(row, arm, cfg) for arm in names}
            dump(out / f"s{i}.json", {"seed_id": i, "arms": arms})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--registry", type=Path, default=E2)
    args = p.parse_args()
    run(args.source, args.out, args.registry)
