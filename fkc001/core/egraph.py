"""Bounded equality saturation (e-graph) for deciding T |- s = t with detours.

PROVENANCE: HUMAN_SPECIFIED_PRIOR (the logic of equality, Birkhoff's rules).
Ordered rewriting only follows size-decreasing steps; equational proofs may need to go
through larger terms.  The e-graph applies every law in both directions to every
equivalence class until the two terms meet, nothing changes, or a node/iteration bound
is hit.  True is a proof (sound); False means "not found within the bound".
Congruence is restored incrementally (parent lists + worklist, as in egg).
"""
from collections import defaultdict

from .bank import NV


class EGraph:
    def __init__(self, bank, node_limit=800, class_cap=8, match_cap=3000, step_budget=60000):
        self.bank = bank
        self.class_cap = class_cap      # enodes per class examined by e-matching
        self.match_cap = match_cap      # matches applied per iteration
        self.step_budget = step_budget  # e-matching steps per iteration
        self.steps = 0
        self.parent = []
        self.nodes = []          # class -> list of enode keys (may hold stale keys)
        self.uses = []           # class -> list of (enode key, class)
        self.hc = {}
        self.by_sym = defaultdict(set)
        self.work = []
        self.node_limit = node_limit
        self.nnodes = 0

    def find(self, a):
        p = self.parent
        root = a
        while p[root] != root:
            root = p[root]
        while p[a] != root:
            p[a], a = root, p[a]
        return root

    def canon(self, key):
        f = self.find
        return (key[0], tuple(f(c) for c in key[1]))

    def add_node(self, sym, ch):
        key = (sym, tuple(self.find(c) for c in ch))
        c = self.hc.get(key)
        if c is not None:
            return self.find(c)
        c = len(self.parent)
        self.parent.append(c)
        self.nodes.append([key])
        self.uses.append([])
        for x in set(key[1]):
            self.uses[x].append((key, c))
        self.hc[key] = c
        self.by_sym[sym].add(c)
        self.nnodes += 1
        return c

    def add_term(self, t, memo):
        r = memo.get(t)
        if r is not None:
            return r
        b = self.bank
        if t < NV:
            r = self.add_node(-1 - t, ())
        else:
            r = self.add_node(b.sym[t], tuple(self.add_term(a, memo) for a in b.args[t]))
        memo[t] = r
        return r

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return False
        if len(self.nodes[a]) + len(self.uses[a]) < len(self.nodes[b]) + len(self.uses[b]):
            a, b = b, a
        self.parent[b] = a
        self.nodes[a].extend(self.nodes[b])
        self.nodes[b] = []
        self.uses[a].extend(self.uses[b])
        self.uses[b] = []
        self.work.append(a)
        return True

    def rebuild(self):
        while self.work:
            todo = {self.find(c) for c in self.work}
            self.work = []
            for c in todo:
                self._repair(c)

    def _repair(self, c):
        hc = self.hc
        seen = {}
        for key, pc in self.uses[c]:
            if hc.get(key) is not None and key != self.canon(key):
                del hc[key]
            nk = self.canon(key)
            pc = self.find(pc)
            o = seen.get(nk)
            if o is not None and self.find(o) != pc:
                self.union(o, pc)
                pc = self.find(pc)
            seen[nk] = pc
            hc[nk] = pc
        c = self.find(c)
        self.uses[c] = list(seen.items())
        self.nodes[c] = list({self.canon(k) for k in self.nodes[c]})

    # ---- e-matching ----
    def _match(self, p, c, bind, out):
        self.steps -= 1
        if self.steps < 0:
            return
        c = self.find(c)
        if p < NV:
            bc = bind.get(p)
            if bc is None:
                nb = dict(bind)
                nb[p] = c
                out.append(nb)
            elif self.find(bc) == c:
                out.append(bind)
            return
        b = self.bank
        sym = b.sym[p]
        pargs = b.args[p]
        n = 0
        for s, ch in self.nodes[c]:
            if s != sym:
                continue
            n += 1
            if n > self.class_cap:
                break
            binds = [bind]
            for pa, ca in zip(pargs, ch):
                nxt = []
                for bd in binds:
                    self._match(pa, ca, bd, nxt)
                binds = nxt
                if not binds:
                    break
            out.extend(binds)

    def _inst(self, p, bind):
        b = self.bank
        if p < NV:
            c = bind.get(p)
            if c is None:
                c = self.add_node(-1, ())      # unbound variable -> x0
            return c
        return self.add_node(b.sym[p], tuple(self._inst(a, bind) for a in b.args[p]))

    def saturate(self, rules, goal, iters=5):
        b = self.bank
        by_sym = defaultdict(list)
        for pat, oth in rules:
            if pat >= NV:
                by_sym[b.sym[pat]].append((pat, oth))
        for _ in range(iters):
            if self.find(goal[0]) == self.find(goal[1]):
                return True
            matches = []
            self.steps = self.step_budget
            for sym, rl in by_sym.items():
                cls = {self.find(c) for c in self.by_sym.get(sym, ())}
                for c in cls:
                    for pat, oth in rl:
                        out = []
                        self._match(pat, c, {}, out)
                        for bd in out[: self.class_cap]:
                            matches.append((c, oth, bd))
                    if len(matches) > self.match_cap:
                        break
            changed = False
            for c, oth, bd in matches:
                if self.nnodes > self.node_limit:
                    break
                if self.union(c, self._inst(oth, bd)):
                    changed = True
            self.rebuild()
            if self.find(goal[0]) == self.find(goal[1]):
                return True
            if not changed or self.nnodes > self.node_limit:
                break
        return self.find(goal[0]) == self.find(goal[1])


def derivable(bank, laws, s, t, node_limit=800, iters=5, step_budget=60000):
    """laws: iterable of (lhs, rhs) term ids (variables = pattern variables)."""
    if s == t:
        return True
    rules = []
    for l, r in laws:
        rules.append((l, r))
        rules.append((r, l))
    g = EGraph(bank, node_limit, step_budget=step_budget)
    memo = {}
    a = g.add_term(s, memo)
    c = g.add_term(t, memo)
    return g.saturate(rules, (a, c), iters)
