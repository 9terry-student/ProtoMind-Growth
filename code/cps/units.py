"""Operation-unit discovery by compressing admitted structures (CORE module; R009 directive C).
A unit is a template over {prod, leak} with argument holes ("arg", k) and pole slots ("P", k).
Templates are generalisations of sub-structures: every leaf (channel or item) becomes a distinct argument.
Description-length gain of adopting a template of size s (operations) with occurrence count c:
    gain = c * (s - 1) - s        (each use saves s-1 symbols; the definition costs s symbols)
Adopt templates with gain > 0 and s >= 2 (top-k). Default poles = mean of instance poles."""
import itertools
import numpy as np
from .core0 import key, has_act, subexprs


def generalise(e):
    """template, pole list, argument list of expression e (leaves -> args in order of appearance)."""
    args, poles = [], []
    def g(x):
        if x[0] in ("ch", "act"):
            args.append(x); return ("arg", len(args) - 1)
        if x[0] == "prod":
            a = g(x[1]); b = g(x[2]); return ("prod", a, b)
        poles.append(float(x[1])); k = len(poles) - 1
        return ("leak", ("P", k), g(x[2]))
    t = g(e)
    return t, poles, args


def size(t):
    if t[0] == "arg":
        return 0
    if t[0] == "prod":
        return 1 + size(t[1]) + size(t[2])
    return 1 + size(t[2])


def tkey(t):
    if t[0] == "arg":
        return ("arg",)
    if t[0] == "prod":
        return ("prod",) + tuple(sorted([tkey(t[1]), tkey(t[2])], key=repr))
    return ("leak", tkey(t[2]))


def discover(structures, top=2, min_size=2):
    """structures: admitted expressions of a life. Returns list of (template, default poles, info)."""
    occ = {}
    for f in structures:
        if has_act(f):
            continue
        for s in subexprs(f):
            t, poles, args = generalise(s)
            if size(t) < min_size:
                continue
            k = tkey(t)
            d = occ.setdefault(k, dict(t=t, poles=[], count=0, size=size(t)))
            d["count"] += 1; d["poles"].append(poles)
    out = []
    for k, d in occ.items():
        gain = d["count"] * (d["size"] - 1) - d["size"]
        if gain > 0:
            P = np.array(d["poles"]).mean(0).tolist() if d["poles"] and d["poles"][0] else []
            out.append((d["t"], P, dict(count=d["count"], size=d["size"], gain=gain)))
    out.sort(key=lambda x: (-x[2]["gain"], -x[2]["size"]))
    return out[:top]


def all_templates(max_size=3):
    """every template over {prod, leak} with distinct-argument leaves, up to max_size operations (for SHUF control)."""
    def build(n):
        if n == 0:
            yield ("arg",)
            return
        for t in build(n - 1):
            yield ("leak", t)
        for a in range(n):
            for l in build(a):
                for r in build(n - 1 - a):
                    yield ("prod", l, r)
    seen, out = set(), []
    for n in range(2, max_size + 1):
        for t in build(n):
            k = tkey_raw(t)
            if k not in seen:
                seen.add(k); out.append(t)
    return out


def tkey_raw(t):
    if t[0] == "arg":
        return ("arg",)
    if t[0] == "prod":
        return ("prod",) + tuple(sorted([tkey_raw(t[1]), tkey_raw(t[2])], key=repr))
    return ("leak", tkey_raw(t[1]))


def number(t):
    """turn a raw shape into a template with numbered args and pole slots."""
    cnt = {"a": 0, "p": 0}
    def g(x):
        if x[0] == "arg":
            cnt["a"] += 1; return ("arg", cnt["a"] - 1)
        if x[0] == "prod":
            a = g(x[1]); b = g(x[2]); return ("prod", a, b)
        cnt["p"] += 1; k = cnt["p"] - 1
        return ("leak", ("P", k), g(x[1]))
    tt = g(t)
    return tt, cnt["p"]
