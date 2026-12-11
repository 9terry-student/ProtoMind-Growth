"""Review-local shared exact experience index; no new work scheduling or knowledge rule."""
from collections import Counter
from types import FunctionType

from fkc053.live import pkey
from fkc054 import policy as P
from protomind_core import core as C


def rebind(original, **new_globals):
    """The locked code object stays unchanged; link only named phase-specific callbacks."""
    out = FunctionType(original.__code__, {**original.__globals__, **new_globals},
                       original.__name__, original.__defaults__, original.__closure__)
    out.__kwdefaults__ = original.__kwdefaults__
    return out


class Index:
    """One current index per invocation; retained only within a scheduled review."""
    def __init__(self):
        self.table = None
        self.identity = None
        self.relations = None
        self.counts = Counter(active=0, dormant=0, queries=0, builds=0, shared=0,
                              indexed_observations=0, max_rules=0, max_observations=0)
        self.target = None
        self.active_count = 0

    def bind(self, target, pools):
        self.target = target
        self.active_count = len(pools[0])

    def _get(self, pairs, relations, max_steps):
        ident = (tuple(pkey(z) for z in pairs), max_steps)
        if self.table is None or self.identity != ident or relations is not self.relations:
            self.table = C._ExperienceCoverage(pairs, relations, max_steps)
            self.identity, self.relations = ident, relations
            self.counts["builds"] += 1
            self.counts["indexed_observations"] += len(relations)
            self.counts["max_rules"] = max(len(pairs), self.counts["max_rules"])
            self.counts["max_observations"] = max(len(relations), self.counts["max_observations"])
        else:
            self.counts["shared"] += 1
        return self.table

    def factory(self, full, relations, steps):
        current, expected = self.active_count, self.target

        class Query:
            def contributes_remove(_, i):
                if pkey(full[i]) != expected or len(full) not in (current, current + 1):
                    raise ValueError("coverage query does not match the live target/pool")
                self.counts["queries"] += 1
                if len(full) == current:
                    self.counts["active"] += 1
                    return self._get(full, relations, steps).contributes_remove(i)
                self.counts["dormant"] += 1
                base = full[:i] + full[i+1:]
                answer = self._get(base, relations, steps).contributes_add(*full[i], prio=i)
                if answer is None:
                    return None
                # Insertion and deletion compare the same two deterministic paths in
                # opposite directions. FKC-054 records the with-rule paths as base.
                return {**answer, "kind": "EXPERIENCE_REMOVE",
                        "without_left_nf": answer["base_left_nf"], "without_right_nf": answer["base_right_nf"],
                        "base_left_nf": answer["left_nf"], "base_right_nf": answer["right_nf"]}

        return Query()


class CoreAdapter:
    """Only the assessor's one constructor resolves through the review-local memo."""
    def __init__(self, index):
        self._ExperienceCoverage = index.factory

    def __getattr__(self, key):
        return getattr(C, key)


class SharedScheduled(P.Scheduled):
    def __call__(self, sr, bal, **kw):
        index, sink = Index(), self.sink
        classifier = rebind(P.classify, C=CoreAdapter(index))

        def bound(k, pools, *rest):
            index.bind(k, pools)
            return classifier(k, pools, *rest)

        def record(period, row):
            # Data flow only out of the algorithm and only a bounded scalar summary.
            sink(period, {**row, "coverage_index": dict(index.counts)})

        self.sink = record
        try:
            return rebind(P.Scheduled.__call__, classify=bound)(self, sr, bal, **kw)
        finally:
            self.sink = sink
