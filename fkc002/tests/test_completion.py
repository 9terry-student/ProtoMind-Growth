"""Completion engine: ground convergence checked against exhaustive semantics.

For an axiom set that is a basis of a finite algebra A, a COMPLETE result must make
normal forms decide A-equality exactly: semantically equal random terms share a normal
form and semantically different ones never do.  A missed or wrong critical pair breaks
the first property, an unsound step the second.
Run: python -m fkc002.tests.test_completion
"""
from collections import defaultdict

import numpy as np

from fkc001.core.bank import Bank
from fkc001.core.instances import make_prims
from fkc001.core.world import Evaluator, World
from fkc001.evaluator import gt
from fkc002.core.completion import Completion, prove

BASES = {
    "AND": ["f(x,x)=x", "f(x,y)=f(y,x)", "f(f(x,y),z)=f(x,f(y,z))"],
    "XOR": ["f(x,y)=f(y,x)", "f(f(x,y),z)=f(x,f(y,z))", "f(f(x,x),y)=y"],
    "T3_012120201": ["f(x,y)=f(y,x)", "f(f(x,y),z)=f(x,f(y,z))", "f(x,f(x,f(x,y)))=y"],
}


def setup(world):
    k, prims = make_prims(world)
    bank = Bank()
    w = World(k, prims)
    for sym, name, arity in w.prims:
        bank.add_sym(sym, arity, name)
    symmap = {name: sym for sym, name, _ in w.prims}
    return k, prims, bank, w, symmap


def decide_check(world, m, n_terms=1500, seed=7):
    k, prims, bank, w, symmap = setup(world)
    c = Completion(bank)
    for i, s in enumerate(BASES[world]):
        l, r = s.split("=")
        c.add_axiom(gt.parse(l, bank, symmap), gt.parse(r, bank, symmap), i)
    st = c.run(budget_s=20)
    assert st == "COMPLETE", (world, st, dict(c.stats))
    ev = Evaluator(w, bank, m)
    rng = np.random.default_rng(seed)
    groups = defaultdict(set)
    nf_tab = {}
    for _ in range(n_terms):
        t = gt.random_prim_term(bank, [0], rng, int(rng.integers(1, 11)), m)
        tb = ev.ev(t).tobytes()
        nf = c.th.nf(t)
        groups[tb].add(nf)
        assert nf_tab.setdefault(nf, tb) == tb, ("unsound", world, bank.show(t))
    split = sum(len(v) - 1 for v in groups.values())
    assert split == 0, (world, m, split)
    return len(c.active()), dict(c.stats)


def test_bases_decide():
    for world in BASES:
        for m in (3, 5):
            n, _ = decide_check(world, m)
            print(world, m, "active", n, "OK")


def test_prove_certifies_independence():
    k, prims, bank, w, symmap = setup("T3_021210102")
    p = lambda s: gt.parse(s, bank, symmap)
    ax = [(p("f(x,x)"), p("x")), (p("f(x,y)"), p("f(y,x)"))]
    # associativity does not follow from idempotence + commutativity
    assert prove(bank, ax, p("f(f(x,y),z)"), p("f(x,f(y,z))")) is False
    assert prove(bank, ax, p("f(y,f(x,x))"), p("f(x,y)")) is True
    print("prove OK")


def sig_bank(spec):
    """Bank over [(name, arity)]; precedence = list order (later = greater)."""
    bank = Bank()
    for sym, (name, ar) in enumerate(spec):
        bank.add_sym(sym, ar, name)
    return bank, {name: sym for sym, (name, _) in enumerate(spec)}


def test_interreduction_keeps_residual():
    # an equation removed by interreduction must be processed again (it was seen before)
    bank, s = sig_bank([("a", 0), ("h", 1), ("g", 1), ("f", 1)])
    a = bank.mk(s["a"], ())
    g_a, h_a = bank.mk(s["g"], (a,)), bank.mk(s["h"], (a,))
    c = Completion(bank)
    c.add_axiom(bank.mk(s["f"], (g_a,)), a, 0)
    c.run(budget_s=5)
    c.add_axiom(g_a, h_a, 1)
    assert c.run(budget_s=5) == "COMPLETE"
    assert c.joinable(bank.mk(s["f"], (h_a,)), a)
    # same defect with variables: f(f(x,x),y) = y, then f(x,x) = x  |-  f(x,y) = y
    bank, s = sig_bank([("f", 2)])
    f = lambda x, y: bank.mk(s["f"], (x, y))
    c = Completion(bank)
    c.add_axiom(f(f(0, 0), 1), 1, 0)
    c.run(budget_s=5)
    c.add_axiom(f(0, 0), 0, 1)
    assert c.run(budget_s=5) == "COMPLETE"
    assert c.joinable(f(0, 1), 1)
    print("interreduction OK")


def test_root_self_overlap_with_extra_variable():
    # g(x) = f(y): two instances share g(x) and give f(x) = f(y)
    bank, s = sig_bank([("f", 1), ("g", 1)])
    f = lambda x: bank.mk(s["f"], (x,))
    g = lambda x: bank.mk(s["g"], (x,))
    assert prove(bank, [(g(0), f(1))], f(0), f(1)) is True
    print("self-overlap OK")


def test_trivializing_axiom_is_not_certified():
    bank, _ = sig_bank([("f", 2)])
    assert prove(bank, [(0, 1)], 1, 0) is None
    print("trivializing OK")


if __name__ == "__main__":
    test_bases_decide()
    test_prove_certifies_independence()
    test_interreduction_keeps_residual()
    test_root_self_overlap_with_extra_variable()
    test_trivializing_axiom_is_not_certified()
