"""Endogenous construction under a paid budget, with optional learned relations."""
from collections import Counter, defaultdict, deque
from math import log, sqrt
from random import Random
from time import process_time_ns

from fkc001.core.bank import NV
from fkc001.core.theory import Theory
from fkc006.observations import restore


def sample(bank, rng, alphabet, size, arity):
    """The existing size-partition construction distribution on a chosen alphabet."""
    if size == 0:
        return rng.randrange(arity)
    pool = alphabet if size == 1 else [s for s in alphabet if bank.arity[s]]
    sym = rng.choice(pool)
    n = bank.arity[sym]
    if n == 0:
        return bank.mk(sym, ())
    cuts = sorted(rng.randrange(size) for _ in range(n - 1))
    points = [0, *cuts, size - 1]
    return bank.mk(sym, tuple(sample(bank, rng, alphabet, b-a, arity)
                              for a, b in zip(points, points[1:])))


def compile_relations(agent, facts, limit):
    bank = agent.bank
    entries = {}
    for left, right in facts:
        l, r, n = bank.canonical_law(bank.from_nested(left), bank.from_nested(right))
        if l == r or bank.vmask[r] & ~bank.vmask[l]:
            continue
        entries[(l, r)] = n
    ordered = sorted(entries, key=lambda x: (bank.weight[x[0]] + bank.weight[x[1]],
                                            bank.key[x[0]], bank.key[x[1]]))
    rules = Theory(bank)
    checked = []
    for l, r in ordered[:limit]:
        if agent.valid(l, r) is not True:
            raise ValueError("An archived learned relationship failed native verification")
        rules.add(l, r, entries[l, r], "inherited")
        checked.append([bank.to_nested(l), bank.to_nested(r)])
    return rules, checked


class Search:
    def __init__(self, agent, rules, mode, seed, config):
        self.agent = agent
        self.bank = agent.bank
        self.rules = rules
        self.rng = Random(seed)
        self.mode = mode
        self.config = config
        self.arity = config["arity"]
        self.ev = agent.evaluator(self.arity)
        self.seen = {}
        self.seen_raw = set()
        self.by_class = {}
        self.first_two_call_tool = {}
        self.trace = []
        self.checked_skips = []
        self.prefix_checkpoints = {}
        self.counters = Counter()
        self.actions = defaultdict(Counter)
        self.recent = deque(maxlen=config["window"])
        self.first_tools = len(agent.concepts)
        self.new_tool_classes = Counter()

    def palettes(self):
        primitives = list(self.agent.prim_syms)
        all_ops = self.agent.syms()
        if all_ops == primitives:
            return {"primitive": primitives}
        if self.mode == "UNIFORM":
            return {"all": all_ops}
        learned = [s for s in all_ops if s not in primitives]
        return dict(primitive=primitives, all=all_ops,
                    **{f"op_{s}": [*primitives, s] for s in learned})

    def choose(self, size, palettes):
        contextual = (size - 1) // 2
        counts = self.actions[contextual]
        total = sum(counts[name, "draws"] for name in palettes)

        def score(name):
            n = counts[name, "draws"]
            if not n:
                return float("inf")
            return counts[name, "new"] / n + sqrt(log(total + 1) / (2 * n))

        name = max(self.rng.sample(list(palettes), k=len(palettes)), key=score)
        return name, palettes[name], counts

    def tick(self, palettes):
        b = self.bank
        size = self.rng.randint(1, self.config["max_size"])
        name, ops, counts = self.choose(size, palettes)
        t = sample(b, self.rng, ops, size, self.arity)
        self.counters["proposals"] += 1
        counts[name, "draws"] += 1
        key = self.rules.nf(t) if self.rules is not None else t
        if key in self.seen:
            self.counters["duplicates"] += 1
            if key != t and t not in self.seen_raw:
                self.counters["relation_skips"] += 1
                if len(self.checked_skips) < 16:
                    # Fixed diagnostic cap. The audit is outside the main reward.
                    prev, vector = self.seen[key]
                    self.checked_skips.append({"term": t, "prior": prev, "key": key,
                                               "function": vector.hex()})
        else:
            values = self.ev.ev(t).tobytes()
            self.counters["executed"] += 1
            self.seen[key] = t, values
            self.recent.append(t)
            tool_ids = self.agent.tool_symbols(t)
            if tool_ids:
                self.counters["executed_with_tool"] += 1
                if b.size[t] <= 2:
                    self.first_two_call_tool.setdefault(values, t)
            old = self.by_class.get(values)
            if old is None:
                counts[name, "new"] += 1
                self.counters["new_with_tool" if tool_ids else "new_without_tool"] += 1
                for s in tool_ids:
                    if s >= len(self.agent.prim_syms) + self.first_tools:
                        self.new_tool_classes[s] += 1
            if old is None or b.key[t] < b.key[old]:
                self.by_class[values] = t
        self.seen_raw.add(t)
        if self.counters["proposals"] in self.config["checkpoints"]:
            self.prefix_checkpoints[str(self.counters["proposals"])] = self.counts()

    def counts(self):
        return dict(self.counters, classes=len(self.by_class), table_evaluations=self.ev.nevals)

    def explore(self, deadline):
        palettes = self.palettes()
        while process_time_ns() < deadline:
            for _ in range(self.config["batch"]):
                self.tick(palettes)

    def abstract(self, index):
        self.agent.epoch = index
        self.agent.experience.clear()
        self.agent.experience.extend(self.recent)
        self.agent.abstraction()

    def record(self):
        b = self.bank
        return {
            "counts": self.counts(), "by_class": {f.hex(): b.to_nested(t) for f, t in self.by_class.items()},
            "two_call_with_tool": {f.hex(): b.to_nested(t) for f, t in self.first_two_call_tool.items()},
            "new_tool_classes": dict(self.new_tool_classes), "checkpoints": self.prefix_checkpoints,
            "skips": [dict(x, **{k: b.to_nested(x[k]) for k in ("term", "prior", "key")})
                      for x in self.checked_skips],
            "abstraction": self.agent.abstraction_audit,
            "actions": {str(ctx): {name: {"draws": v[name, "draws"], "new": v[name, "new"]}
                                    for name in {a for a, _ in v}}
                        for ctx, v in self.actions.items()},
            "corpus": [b.to_nested(t) for t in self.recent],
        }


def episode(world, parent, facts, arm, seed, cpu_ns, config):
    start = process_time_ns()
    agent = restore(world, parent, seed, config, tools=not arm.startswith("COLD"))
    rules, verified = compile_relations(agent, facts, config["relation_limit"]) if arm == "RELATIONAL" else (None, [])
    search = Search(agent, rules, arm, seed, config)
    costs = {"restore_and_verify_ns": process_time_ns() - start, "search_ns": 0, "abstraction_ns": 0}
    windows = config["windows"]
    for i in range(windows):
        nominal_end = start + cpu_ns * (i + 1) // windows
        reserve = cpu_ns // (windows * 10)
        t0 = process_time_ns()
        search.explore(nominal_end - reserve)
        costs["search_ns"] += process_time_ns() - t0
        t0 = process_time_ns()
        search.abstract(i)
        costs["abstraction_ns"] += process_time_ns() - t0
        t0 = process_time_ns()
        search.explore(nominal_end)
        costs["search_ns"] += process_time_ns() - t0
    actual = process_time_ns() - start
    return {"final": agent.snapshot(1.0), "record": search.record(), "rule_list": verified,
            "costs": costs, "actual_cpu_ns": actual, "allocation_ns": cpu_ns}
