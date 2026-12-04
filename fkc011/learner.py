"""Native code for reversible activation and candidate utility."""
from collections import defaultdict
from time import process_time_ns

import numpy as np

from fkc001.core.bank import Bank
from fkc001.core.world import Evaluator, World
from fkc005.concepts import stock_scores
from fkc007.abstraction import fragments, shallow_terms


class Active:
    """Limit proposed syntax while retaining all known tables and definitions."""
    def __init__(self, agent, alphabet):
        self.agent = agent
        self.alphabet = sorted(alphabet)

    def syms(self):
        return self.alphabet

    def __getattr__(self, name):
        return getattr(self.agent, name)


def executable_store(agent, symbols):
    bank = Bank()
    world = World(agent.k, [])
    for sym in symbols:
        n, table = agent.world.ops[sym]
        bank.add_sym(sym, n, str(sym))
        world.add_op(sym, n, table)
    return bank, world


def native_catalog(agent, arity, organize):
    """Every function is paired with the symbol sets of its short implementations."""
    active = set(agent.syms())
    bank, world = executable_store(agent, sorted(active))
    ev = Evaluator(world, bank, arity)
    proposals = defaultdict(set)
    for t in shallow_terms(bank, arity):
        fp = ev.ev(t).tobytes()
        if organize:
            mask = 0
            for node in bank.occurrences(t):
                mask |= 1 << bank.sym[node]
            proposals[fp].add(mask)
        else:
            proposals[fp]
    audit = []
    if organize:
        remaining = sum(1 << s for s in active)
        for tool in agent.concepts:
            sym = tool["sym"]
            subset = remaining & ~(1 << sym)
            lost = sum(not any(m & ~subset == 0 for m in masks) for masks in proposals.values())
            if lost == 0:
                active.remove(sym)
                remaining = subset
            audit.append({"symbol": sym, "lost_if_omitted": lost, "omitted": lost == 0})
    return active, proposals.keys(), audit


def short_candidate(agent, alphabet, term, arity, symbol, table, constant, targets):
    bank, world = executable_store(agent, sorted(alphabet))
    r = 0 if constant else agent.bank.nvars(term)
    bank.add_sym(symbol, r, str(symbol))
    world.add_op(symbol, r, table[:1] if constant else table)
    ev = Evaluator(world, bank, arity)
    found = {}
    for t in shallow_terms(bank, arity, only=symbol):
        fp = ev.ev(t).tobytes()
        if fp in targets and fp not in found:
            found[fp] = bank.to_nested(t)
    return found


def admission(agent, alphabet, parent_short, prefix, validation, scope, cfg, stop):
    bank = agent.bank
    support = fragments(agent, prefix)
    rank = sorted((p for p in support if support[p] >= 2), key=lambda p: (-support[p], bank.key[p]))
    ev = agent.evaluator(cfg["arity"])
    earlier = {ev.ev(t).tobytes() for t in prefix}
    later = {ev.ev(t).tobytes() for t in validation} - parent_short
    target = later - earlier if scope == "NOVEL" else later
    audit = {"scope": scope, "total_recurring": len(rank), "target_count": len(target),
             "repeated_count": len(later & earlier), "tests": [], "installed": None}
    chosen = None
    best = 0
    sym = max(bank.arity) + 1
    for p in rank[:cfg["slots"]]:
        if process_time_ns() >= stop:
            break
        r = bank.nvars(p)
        table = agent.evaluator(r).ev(p)
        reason = agent._concept_redundancy(r, table)
        rec = {"body": bank.to_nested(p), "support": support[p]}
        audit["tests"].append(rec)
        if reason:
            rec["rejected"] = reason
            continue
        constant = bool(np.all(table == table[0]))
        hits = short_candidate(agent, alphabet, p, cfg["arity"], sym, table, constant, target)
        score = len(hits) - bank.size[p]
        rec.update(score=score, repeated_hits=sum(v in earlier for v in hits),
                   witness={v.hex(): hits[v] for v in sorted(hits)})
        if score > best:
            best = score
            chosen = p, r, table, constant
    if chosen:
        agent._make_concept(*chosen[:3], best, chosen[3])
        audit["installed"] = agent.concepts[-1]
    return audit
