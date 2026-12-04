"""Compare which endogenous constructions are visible to stock concept admission."""
from collections import Counter, defaultdict, deque

import numpy as np

from fkc001.core.bank import NV
from fkc002.core.agent import Agent


def normalized_corpus(agent):
    return [agent.th.nf(level.reps[table]) for level in agent.levels.values() for table in level.order]


def stock_scores(agent, terms):
    """FKC-001's original approximate description-length score and ordering."""
    b = agent.bank
    cfg = agent.cfg
    corpus = sorted({t for t in terms if t >= NV and b.size[t] >= 2},
                    key=lambda t: b.key[t])[:cfg["corpus_max"]]
    fragments = Counter()
    token_counts = Counter()
    leaves = 0
    for t in corpus:
        leaves += b.weight[t] - b.size[t]
        for u in b.occurrences(t):
            token_counts[b.sym[u]] += 1
            if b.size[u] >= 2:
                local = {agent._fragment(u, d) for d in (1, 2, 3, 99)}
                local.discard(None)
                fragments.update(local)
    variable_bits = np.log2(max(cfg["m_max"], 2))

    def description_length(counts, nleaves):
        total = sum(counts.values()) + nleaves
        bits = nleaves * (np.log2(total / nleaves) + variable_bits) if nleaves else 0.0
        for n in counts.values():
            if n > 0:
                bits += n * np.log2(total / n)
        return bits

    initial = description_length(token_counts, leaves)
    vocab = len(b.arity)
    scores = []
    feasible = []
    recurring = 0
    rejected_counts = 0
    for p, uses in fragments.items():
        if uses < 2:
            continue
        recurring += 1
        nvars = b.nvars(p)
        nleaves = b.weight[p] - b.size[p]
        counts = Counter(token_counts)
        for u in b.occurrences(p):
            counts[b.sym[u]] -= uses
        if min(counts.values()) < 0:
            rejected_counts += 1
            continue
        counts["new"] = uses
        after_leaves = max(leaves - uses * (nleaves - nvars), 1)
        body = b.weight[p] * np.log2(vocab + 2) + nleaves * np.log2(max(nvars, 2))
        score = float(initial - (description_length(counts, after_leaves) + body))
        feasible.append(score)
        if score > cfg["mdl_tau"]:
            scores.append((score, b.key[p], p))
    scores.sort(reverse=True)
    return scores, {"corpus_size": len(corpus), "recurring_fragments": recurring,
                    "token_accounting_rejects": rejected_counts, "above_threshold": len(scores),
                    "best_score": max(feasible, default=None)}


class ConceptAgent(Agent):
    def __init__(self, k, prims, config, arm, experience_size, seed):
        super().__init__(k, prims, cfg=config, seed=seed)
        self.arm = arm
        self.experience = deque(maxlen=experience_size)
        self.abstraction_audit = []
        self.sample_depth = 0
        self.is_sampling = False
        self.last_sample = None
        self.tools = defaultdict(Counter)
        self.tool_examples = defaultdict(list)

    def tool_symbols(self, term):
        return {self.bank.sym[u] for u in self.bank.occurrences(term)
                if self.bank.sym[u] >= len(self.prim_syms)}

    def record_experience(self, term, mode):
        self.experience.append(term)
        if not self.concepts:
            return
        for sym in self.tool_symbols(term):
            self.tools[sym][f"{mode}_proposals"] += 1

    def record_new_class(self, term, level, mode, table):
        if not self.concepts:
            return
        for sym in self.tool_symbols(term):
            self.tools[sym][f"{mode}_new_classes"] += 1
            if len(self.tool_examples[sym]) < 6:
                self.tool_examples[sym].append({"arity": level.m, "mode": mode,
                                                "term": self.bank.to_nested(term),
                                                "function": table.hex()})

    def _item(self, level, item, counters):
        args = tuple(level.reps[level.order[i]] for i in item[1:])
        term = self.bank.mk(item[0], args)
        self.record_experience(term, "closure")
        if item[0] >= len(self.prim_syms):
            self.tools[item[0]]["closure_root_table_calls"] += 1
        before = len(level.order)
        super()._item(level, item, counters)
        if len(level.order) > before:
            self.record_new_class(term, level, "closure", level.order[-1])

    def random_term(self, size, arity):
        self.sample_depth += 1
        try:
            term = super().random_term(size, arity)
        finally:
            self.sample_depth -= 1
        if self.sample_depth == 0:
            self.last_sample = term
            self.record_experience(term, "sample")
        return term

    def _sample(self, level, deadline):
        self.is_sampling = True
        try:
            super()._sample(level, deadline)
        finally:
            self.is_sampling = False

    def _handle(self, level, table, term):
        result = super()._handle(level, table, term)
        if self.is_sampling and self.concepts:
            for sym in self.tool_symbols(term):
                self.tools[sym]["sample_normalized_forms"] += 1
            if result[2]:
                self.record_new_class(self.last_sample, level, "sample", table)
        return result

    def shortlist(self, scores):
        for score, _, p in scores[:60]:
            arity = self.bank.nvars(p)
            table = self.evaluator(max(arity, 1)).ev(p).copy()
            rejection = self._concept_redundancy(arity, table)
            yield score, p, arity, table, rejection
            if rejection is None:
                break

    def abstraction(self):
        event = {"epoch": self.epoch, "t": round(self.elapsed(), 6), "installed": None}
        self.abstraction_audit.append(event)
        if len(self.concepts) >= self.cfg["max_concepts"]:
            event["cap_reached"] = True
            return 0
        is_raw = self.arm != "CANONICAL"
        terms = self.experience if is_raw else normalized_corpus(self)
        scores, measures = stock_scores(self, terms)
        event["selected_corpus"] = measures
        rejects = Counter()
        event["semantic_rejects"] = rejects
        if self.arm == "SHADOW":
            baseline, comparable = stock_scores(self, normalized_corpus(self))
            event["same_state_canonical"] = {
                **comparable,
                "admissible": any(rejection is None for *_, rejection in self.shortlist(baseline)),
            }
        for score, p, arity, table, rejection in self.shortlist(scores):
            if rejection is not None:
                self.stats["concept_reject_" + rejection] += 1
                rejects[rejection] += 1
                continue
            event["admissible"] = {"score": score, "body": self.bank.to_nested(p), "arity": arity}
            if self.arm == "SHADOW":
                return 0
            self._make_concept(p, arity, table, score, bool(np.all(table == table[0])))
            event["installed"] = self.concepts[-1]["sym"]
            return 1
        return 0
