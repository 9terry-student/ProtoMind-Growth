"""R013 evaluator-side worlds. EVALUATOR_ONLY (Core modules never import this file).

Physics and lives are those of worlds12 (PhysWorld12: transport delay D, resonance R, leak K, latch) so that R012 results
remain the reference; R013 adds
  * hidden-atom task grammar: every LTI task is a composition of depth 2-3 (a primitive D, R or K is never a task by
    itself) and latches are gated by a DELAYED press -> primitive factors are never directly observed;
  * universes with modified physics (delta shift = partial change; another root = no common structure);
  * the concept audit: which Core concepts implement which true factor (delay delta, leak pole p, resonance pole pair
    (rho, theta), resonance zero rho cos theta) and how many concepts are false;
  * canonical task words (multiset of mechanisms) to classify a task as NOVEL (its combination never occurred in an earlier
    life of the chain) or REPEATED. Used for analysis only, never given to the Core.
Provenance: EXTERNAL_RESEARCH_AGENT test bed."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts_r012"))
from worlds12 import Universe, Life, formation, mechanism_modules, task_set, random_tree, _delay, D_O, M_ACT, T_EP  # noqa: F401


class Universe13(Universe):
    def __init__(self, root, delta_shift=0, phys_root=None):
        super().__init__(phys_root if phys_root is not None else root, delta_shift)
        self.root = root

    def ev(self, tree, X, A):
        t = tree[0]
        if t == "prod":                                    # bilinear interaction (R13-X)
            return self.ev(tree[1], X, A) * self.ev(tree[2], X, A)
        if t == "evt":                                     # threshold event of a mechanism signal (R13-X)
            return (self.ev(tree[1], X, A) > self.evt_c(tree[1], tree[2])).astype(float)
        return super().ev(tree, X, A)

    def evt_c(self, sub, q):
        """universe constant: quantile q of the mechanism signal on a fixed reference rollout (EVALUATOR_ONLY)."""
        self._evc = getattr(self, "_evc", {}); k = (repr(sub), q)
        if k not in self._evc:
            ref = Life(self, [("x", 0)] * 4, self.root * 100 + 99); O, A, _ = ref.collect(8, 7)
            self._evc[k] = float(np.quantile(self.ev(sub, O[:, :-1, :3], A), q))
        return self._evc[k]

    def true_factors(self):
        return dict(delay=("delay", self.delta), pole=("pole", self.p), pair=("pair", self.rho, self.theta),
                    zero=("zero", self.rho * np.cos(self.theta)))


def child_x(rng):
    """R13-X child tasks: product of two mechanisms, latch gated by a threshold EVENT of a mechanism, product with a raw
    channel, and an ordinary depth-2 LTI control target."""
    a, b, c = (int(i) for i in rng.permutation(3)); X = lambda i: ("x", i)
    return [("prod", ("K", X(a)), ("D", X(b))), ("latch", X(c), ("evt", ("K", X(a)), 0.75)), ("prod", ("R", X(c)), X(a)), ("D", ("R", X(b)))]


def hidden_tree(rng):
    """depth 2-3 compositions of the physics (no primitive alone) or latch(src, D(press)) with src a channel or a
    depth-1 mechanism of a channel."""
    if rng.random() < 0.25:
        src = ("x", int(rng.integers(3)))
        if rng.random() < 0.5:
            src = (str(rng.choice(["D", "R", "K"])), src)
        return ("latch", src, ("D", ("a", int(rng.integers(3)))))
    t = ("x", int(rng.integers(3)))
    for _ in range(int(rng.integers(2, 4))):
        t = (str(rng.choice(["D", "R", "K"])), t)
    return t


def canon(tree):
    """role-free canonical word of a task (commutative LTI part as a sorted multiset)."""
    if tree[0] == "latch":
        return ("latch", canon(tree[1]), canon(tree[2]))
    if tree[0] in ("x", "a"):
        return (tree[0],)
    letters = []
    t = tree
    while t[0] in ("D", "R", "K", "G", "S"):
        letters.append(t[0]); t = t[1]
    return ("lti", "".join(sorted(letters)), t[0])


def _close(f, g, tol):
    if f[0] != g[0]:
        return False
    if f[0] == "delay":
        return int(f[1]) == int(g[1])
    return all(abs(a - b) < t for a, b, t in zip(f[1:], g[1:], tol))


TOL = dict(pole=(0.03,), pair=(0.03, 0.05), zero=(0.06,), delay=(0,))


def concept_audit(K, uni):
    """EVALUATOR_ONLY: match every live concept revision against the true factors of uni."""
    tf = uni.true_factors(); rec = dict(n_concepts=0, n_live_revs=0, true_found={k: False for k in tf}, active_true={k: False for k in tf},
                                        false_revs=0, chunk_R=False, rev_detail=[])
    for cid, C in K.c.items():
        live = [r for r in C["revs"].values() if r["status"] != "retired"]
        if not live:
            continue
        rec["n_concepts"] += 1
        if C["type"] == "chunk":
            types = sorted(K.c[m]["type"] for m in C["members"])
            if types == ["pair", "zero"]:
                rec["chunk_R"] = True
            continue
        for r in live:
            rec["n_live_revs"] += 1
            f = (C["type"],) + tuple(float(v) for v in r["mu"])
            hit = [k for k, g in tf.items() if _close(f, g, TOL[g[0]])]
            if hit:
                rec["true_found"][hit[0]] = True
                if r["status"] == "active":
                    rec["active_true"][hit[0]] = True
            else:
                rec["false_revs"] += 1
            rec["rev_detail"].append(dict(cid=cid, rid=r["rid"], type=C["type"], mu=[round(float(v), 4) for v in r["mu"]], status=r["status"],
                                          conf=r["conf"], cex=r["cex"], match=hit[0] if hit else None))
    return rec
