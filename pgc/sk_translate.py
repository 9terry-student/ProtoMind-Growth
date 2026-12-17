"""Evaluator-side translation of world expressions into S/K terms (INQ-001 design v6, section 10).

PROVENANCE: EVALUATOR_ONLY. Gives an upper bound on the S/K size of a phenomenon; a larger
translation does not mean no smaller S/K term exists. Terms use the substrate's format: "S",
"K", and 2-tuples for application; "$name" strings are variables during abstraction only.

Rules (fixed in the design): constants are `church_term(n)`, succ is `_SUCC`, mul is `_B`, add is
the abstraction of m f (n f z) over z, f, n, m, pow(a, b) is the Church power (b a); variables are
removed by, in order, [v]v = S K K, [v]E = K E when v is not in E, [v](E v) = E when v is not in E,
[v](E1 E2) = S [v]E1 [v]E2; a unary expression is abstracted over x, a binary one over y then x.
"""

from .core import _B, _SUCC, church_term

_I = (("S", "K"), "K")


def _free(v, t):
    if isinstance(t, str):
        return t == v
    return _free(v, t[0]) or _free(v, t[1])


def abstract(v, t):
    if t == v:
        return _I
    if not _free(v, t):
        return ("K", t)
    if t[1] == v and not _free(v, t[0]):
        return t[0]
    return (("S", abstract(v, t[0])), abstract(v, t[1]))


ADD = abstract("$m", abstract("$n", abstract("$f", abstract("$z", (("$m", "$f"), (("$n", "$f"), "$z"))))))


def _body(e):
    tag = e[0]
    if tag in ("x", "y"):
        return "$" + tag
    if tag == "c":
        return church_term(e[1])
    if tag == "succ":
        return (_SUCC, _body(e[1]))
    a, b = _body(e[1]), _body(e[2])
    if tag == "add":
        return ((ADD, a), b)
    if tag == "mul":
        return ((_B, a), b)
    if tag == "pow":
        return (b, a)
    raise ValueError(tag)


def translate(expr, arity):
    t = _body(expr)
    if arity == 2:
        t = abstract("$y", t)
    return abstract("$x", t)


def leaves(t):
    return 1 if isinstance(t, str) else leaves(t[0]) + leaves(t[1])
