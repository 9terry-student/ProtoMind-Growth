"""RKL-2 library refactoring (R012 D12-07). CORE module: never imports world / evaluator code.

Diagnosis (exp ldiag): in natural chains the library stores whole compositions (e.g. D.K.K, K.R) as monolithic operators;
their shared primitive factors are never formed, so the next life cannot recombine them. Composition of LTI operators is
multiplication of transfer functions, so a library can be FACTORISED algebraically:
    G_k(z) = z^-d_k * N_k(z) / prod_i (1 - p_i z^-1)
Every stored exact / structured operator is split into a leading pure delay z^-d, real-pole factors and complex-pole-pair
factors. Factors that recur across >= 2 stored operators (same delay; poles within tolerance) are evidence of a shared
mechanism and are added to the library as new PRIMITIVE operators (how = 'factor', parents = the operators that share it,
gen = 1 + max parent gen). The new primitives then enter the knowledge directions, compositions, gate generation (exact
delays) and pole reuse of the next life. This is knowledge acting on knowledge: the library compresses itself into a
generating set (MDL of the library), not a human-specified list. Zeros stay with the composite operators (honest limit)."""
import numpy as np


def factors(M, tol_rel=1e-9):
    out = []
    b = {k: v for k, v in M["b"].items() if abs(v) > tol_rel * max(abs(x) for x in M["b"].values())}
    if not b:
        return out
    d0 = min(b)
    if d0 >= 1:
        out.append(("delay", int(d0)))
    if M["a"]:
        for p in np.roots(np.r_[1.0, -np.asarray(M["a"], float)]):
            if abs(p.imag) < 1e-6:
                out.append(("pole", float(p.real)))
            elif p.imag > 0:
                out.append(("pair", float(abs(p)), float(np.angle(p))))
    return out


def _same(f, g, tp=0.03, ta=0.05):
    if f[0] != g[0]:
        return False
    if f[0] == "delay":
        return f[1] == g[1]
    if f[0] == "pole":
        return abs(f[1] - g[1]) < tp
    return abs(f[1] - g[1]) < tp and abs(f[2] - g[2]) < ta


def refactor(lib, born=None, min_share=2):
    """add shared primitive factors of stored exact / structured LTI operators; returns the list of new operator ids."""
    rows = []
    for k, M in lib.mods.items():
        if M["kind"] == "lti" and M.get("status") in ("admitted", None) and M["level"] in ("exact", "structured"):
            for f in factors(M):
                rows.append((f, k))
    clusters = []
    for f, k in rows:
        for c in clusters:
            if _same(f, c["f"]):
                c["mods"].add(k); break
        else:
            clusters.append(dict(f=f, mods={k}))
    new = []
    for c in clusters:
        if len(c["mods"]) < min_share:
            continue
        f = c["f"]
        if f[0] == "delay":
            b, a, lvl = {f[1]: 1.0}, (), "exact"
        elif f[0] == "pole":
            b, a, lvl = {0: 1.0 - f[1]}, (f[1],), "structured"
        else:
            r, th = f[1], f[2]; b, a, lvl = {0: 1.0}, (2 * r * np.cos(th), -r * r), "structured"
        before = set(lib.mods)
        mid = lib.add_lti(b, a, level=lvl, status="admitted", how="factor", parents=sorted(c["mods"]), born=born,
                          gen=1 + max(lib.gen(p) for p in c["mods"]))
        if mid not in before:
            new.append(mid)
            lib.mods[mid]["usage"] = float(len(c["mods"]))     # evidence count: the factor is implicitly used by every sharer
    return new
