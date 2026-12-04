"""Autonomous finite-algebra constructions and a tool-level relationship record."""
from collections import Counter, defaultdict
from itertools import product
from time import process_time_ns

import numpy as np

from fkc001.core.bank import NV
from fkc001.core.instances import make_prims
from fkc005.transfer import Successor


def restore(world, snapshot, seed, config, tools=True):
    k, prims = make_prims(world)
    base = dict(snapshot, concepts=snapshot["concepts"] if tools else [],
                unfold=snapshot["unfold"] if tools else [],
                laws=[x for x in snapshot["laws"] if x["origin"] == "def"] if tools else [],
                R=[], bridges=[], R_status="RUNNING")
    cfg = {"experience_window": config["window"], "m_max": config["arity"]}
    agent = Successor.from_snapshot(k, prims, base, cfg=cfg, seed=seed)
    agent.levels.clear()
    agent.opened.clear()
    return agent


def template(bank, left, right):
    """Canonicalize the operator and object variable names in both orientations."""
    versions = []
    for a, b in ((left, right), (right, left)):
        variables = {}
        operators = {}

        def encode(t):
            if t < NV:
                return (0, variables.setdefault(t, len(variables)))
            s = bank.sym[t]
            return (1, operators.setdefault(s, len(operators)), bank.arity[s],
                    *(encode(c) for c in bank.args[t]))

        key = encode(a), encode(b)
        versions.append((key, tuple(operators)))
    return min(versions)


def slots(shape):
    ops = {}

    def visit(t):
        if t[0] == 1:
            ops[t[1]] = t[2]
            for child in t[3:]:
                visit(child)

    for side in shape:
        visit(side)
    return [ops[i] for i in range(len(ops))]


def instance(bank, shape, binding):
    def term(t):
        if t[0] == 0:
            return t[1]
        return bank.mk(binding[t[1]], tuple(term(x) for x in t[3:]))

    return tuple(term(x) for x in shape)


def supported_relationship(agent, left, right, values):
    """Ignore constant coincidences and identities that follow by unfolding alone."""
    if left < NV or right < NV or np.all(values == values[0]):
        return False
    if not (agent.tool_symbols(left) or agent.tool_symbols(right)):
        return False
    return agent.th.expand(left) != agent.th.expand(right)


class Observations:
    def __init__(self, agent, arity, max_size, cap):
        self.agent = agent
        self.evaluator = agent.evaluator(arity)
        self.arity = arity
        self.max_size = max_size
        self.cap = cap
        self.representatives = defaultdict(dict)
        self.seen = set()
        self.facts = {}
        self.metrics = Counter()
        self.raw = []
        self.tool_classes = Counter()
        self.examples = defaultdict(list)

    def collect(self, n, record=True):
        agent = self.agent
        bank = agent.bank
        for _ in range(n):
            t = agent.random_term(int(agent.rng.integers(1, self.max_size + 1)), self.arity)
            self.raw.append(t)
            self.metrics["proposals"] += 1
            if t in self.seen:
                continue
            self.seen.add(t)
            values = self.evaluator.ev(t)
            vector = values.tobytes()
            if vector not in self.representatives:
                for used in agent.tool_symbols(t):
                    self.tool_classes[used] += 1
                    if len(self.examples[used]) < 3:
                        self.examples[used].append({"term": bank.to_nested(t), "function": vector.hex()})
            variants = self.representatives[vector]
            sym = bank.sym[t]
            if record and len(self.facts) < self.cap:
                for other in variants.values():
                    if len(self.facts) >= self.cap:
                        break
                    if not supported_relationship(agent, t, other, values):
                        continue
                    shape, binding = template(bank, t, other)
                    if len(binding) > 2:
                        continue
                    l, r = instance(bank, shape, binding)
                    key = bank.canonical_law(l, r)[:2]
                    if key in self.facts:
                        continue
                    self.facts[key] = {
                        "family": shape, "binding": binding,
                        "observed": [bank.to_nested(t), bank.to_nested(other)],
                        "equation": [bank.to_nested(x) for x in (l, r)],
                    }
            old = variants.get(sym)
            if old is None or bank.key[t] < bank.key[old]:
                variants[sym] = t

    def counts(self):
        return dict(self.metrics, distinct_terms=len(self.seen), classes=len(self.representatives),
                    table_evaluations=self.evaluator.nevals, relations=len(self.facts))


def pool(agent, facts):
    families = defaultdict(set)
    old = set()
    for fact in facts:
        shape, binding = fact["family"], fact["binding"]
        families[shape].add(binding)
        old.add(agent.bank.canonical_law(*instance(agent.bank, shape, binding))[:2])
    proposals = []
    seen = set()
    for shape, observed in families.items():
        arities = slots(shape)
        symbols = [[s for s in agent.syms() if agent.bank.arity[s] == a] for a in arities]
        for binding in product(*symbols):
            if (binding in observed or len(set(binding)) != len(binding)
                    or all(s < len(agent.prim_syms) for s in binding)):
                continue
            l, r = instance(agent.bank, shape, binding)
            key = agent.bank.canonical_law(l, r)[:2]
            if key in old or key in seen or agent.th.expand(l) == agent.th.expand(r):
                continue
            seen.add(key)
            proposals.append((shape, binding))
    return families, proposals


def prefix(world, source, seed, config):
    rows = {}
    outputs = {}
    for arm, carry, record in (("TOOLS", True, True), ("TOOLS_COUNT_ONLY", True, False),
                               ("PRIMITIVES", False, False)):
        start = process_time_ns()
        agent = restore(world, source, seed, config, carry)
        setup = process_time_ns() - start
        stream = Observations(agent, config["arity"], config["max_size"], config["relation_cap"])
        stream.collect(config["prefix_proposals"], record=record)
        propagation = process_time_ns() - start - setup
        families, candidates = pool(agent, stream.facts.values())
        supports = Counter(len(families[shape]) for shape, _ in candidates)
        rows[arm] = dict(stream.counts(), setup_cpu_ns=setup, observation_cpu_ns=propagation,
                         candidate_index_cpu_ns=process_time_ns() - start - setup - propagation,
                         candidates=len(candidates), candidates_by_prior_support=dict(supports))
        outputs[arm] = agent, stream, families, candidates
    return rows, outputs
