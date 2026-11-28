"""Stage 0a judge (numpy). Combines observable scores (score.py, observable inputs only) with
evaluator risks (targets) and applies the criteria frozen in Addendum A2 §5. Fail-closed."""
import argparse, ast, inspect
from pathlib import Path
import numpy as np
from . import score as SC
from .common import (ROOTS, FAMILIES, SPLITS, W_AUC, BOOT_SEED, BOOT_N, FORBIDDEN_IN_SCORE, probe_node_grid,
                     K_NODES, jdump)
from .integrity import CANDS, TOL, identity, read_json, read_worker, stem

TIE = 1e-12


def per_root(pred, tgt, candidates=CANDS):
    """Return dict[cand][metric][split] -> per-law AUC array [G, L]."""
    P_ = pred["y_fact"].shape[-1]
    _, wn = probe_node_grid(P_, pred["alt_nodes"].shape[1])
    y = pred["y_fact"][:, None]; o = pred["o_last"][:, None]           # [G,1,L,P] broadcast over T
    dr, dn = tgt["delta_real"][:, None], tgt["delta_nodes"][:, None]
    out = {}
    for c in candidates:
        if c == "zero":
            n_ = np.zeros_like(pred["mix_n"]); r_ = np.zeros_like(pred["mix_r"])
        else:
            n_, r_ = pred[c + "_n"], pred[c + "_r"]
        m = dict(S_rb=SC.score_rb(n_, wn, y, o), S_rb_b0zero=SC.score_rb(n_, wn, y, 0.0 * o),
                 S_gh=SC.score_ghost(r_, y, o),
                 E1=(r_ - dr) ** 2, E2=np.einsum("gtlpk,pk->gtlp", (n_ - dn) ** 2, wn),
                 Z1=np.broadcast_to(dr ** 2, r_.shape), Z2=np.broadcast_to(np.einsum("gtlpk,pk->gtlp", dn ** 2, wn), r_.shape))
        out[c] = {k: {s: np.einsum("t,gtl->gl", W_AUC, v[..., sl].mean(-1)) for s, sl in SPLITS.items()} for k, v in m.items()}
    return out


def boot_ci(x, level=0.90):
    ix = np.random.Generator(np.random.PCG64(BOOT_SEED)).integers(0, len(x), size=(BOOT_N, len(x)))
    mb = np.asarray(x)[ix].mean(1); a = (1 - level) / 2
    return [float(np.quantile(mb, a)), float(np.quantile(mb, 1 - a))]


def static_boundary_check():
    src = inspect.getsource(SC); tree = ast.parse(src)
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.arg for n in ast.walk(tree) if isinstance(n, ast.arg)}
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    bad = sorted(x for x in names | attrs if any(x == f or (len(f) >= 4 and f.lower() in x.lower()) for f in FORBIDDEN_IN_SCORE))
    imports = sorted({a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names})
    return dict(forbidden_identifiers=bad, imports=imports, passed=(not bad and imports == ["numpy"]))


def load_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files if k != "identity_sha256"}


def engineering_checks(pred, tgt, meta, reference=None):
    st = static_boundary_check()
    _, wn = probe_node_grid(pred["y_fact"].shape[-1], pred["alt_nodes"].shape[1])
    obs = pred["y_fact"][:, None]
    baseline = pred["o_last"][:, None]
    original = SC.score_rb(pred["mix_n"], wn, obs, baseline)
    perturbed = SC.score_rb(pred["mix_n"], wn, obs + 0.123, baseline)
    depends = bool(np.isfinite(original).all() and np.isfinite(perturbed).all() and np.any(original != perturbed))
    future, gauge = meta["future_y_node_maxdiff"], meta["parent_gauge_node_maxdiff"]

    def valid(xs):
        return bool(len(xs) == 4 and np.isfinite(xs).all() and all(0 <= x <= TOL for x in xs))

    def identical(a, b):
        return all(np.isfinite(v).all() and np.array_equal(v, b[c][metric][split])
                   for c, metrics in a.items() for metric, splits in metrics.items() for split, v in splits.items())

    if reference is None:
        reference = per_root(pred, tgt)
    repeat = identical(reference, per_root(pred, tgt))
    order = CANDS[::-1]
    permuted = per_root(pred, tgt, candidates=order)
    restored = {c: permuted[c] for c in CANDS}
    perm = tuple(permuted) == order and identical(reference, restored)
    return {
        "P2_information_boundary": dict(static=st, future_y_node_maxdiff=future, score_depends_on_factual_y=depends,
                                        passed=bool(st["passed"] and valid(future) and depends)),
        "P8_gauge_permutation": dict(parent_gauge_node_maxdiff=gauge, recompute_identical=repeat,
                                     candidate_order=list(CANDS), actual_permuted_order=list(permuted),
                                     permutation_identical=perm, passed=bool(valid(gauge) and repeat and perm)),
    }


def judge(pred_dir, tgt_dir, meta):
    def inputs(f, r):
        data = []
        for kind, folder in (("pred", pred_dir), ("tgt", tgt_dir)):
            name = stem(kind, f, r, K_NODES)
            if "artifact_hashes" in meta:
                ident = identity(kind, f, r, K_NODES, meta["run_context_sha256"])
                arrays, _, _ = read_worker(folder, ident, meta["artifact_hashes"][name])
            else:
                arrays = load_arrays(folder / f"{name}.npz")
            data.append(arrays)
        return data

    R = {f: {} for f in FAMILIES}
    for f in FAMILIES:
        for r in ROOTS:
            pair = inputs(f, r)
            R[f][r] = per_root(*pair)
            if (f, r) == ("W2", ROOTS[0]):
                pred, tgt = pair
    val = lambda f, c, k, s="All": np.stack([R[f][r][c][k][s].mean(-1) for r in ROOTS])       # [root, G]
    law = lambda f, c, k, s="All": np.stack([R[f][r][c][k][s] for r in ROOTS])                # [root, G, L]
    res = dict(meta=meta, criteria={}, report={})
    C = res["criteria"]
    # ---- P1 integrity
    C["P1_integrity"] = meta["integrity"]
    C.update(engineering_checks(pred, tgt, meta, R["W2"][ROOTS[0]]))
    # ---- P3a primary calibration: W2, mix - k2, All, G1..G3 (intersection-union, 90% CI each)
    p3a = []
    for g in range(3):
        dS = val("W2", "mix", "S_rb")[:, g] - val("W2", "k2", "S_rb")[:, g]
        dE2 = val("W2", "mix", "E2")[:, g] - val("W2", "k2", "E2")[:, g]
        ci = boot_ci(dS - dE2); m = 0.5 * abs(dE2.mean())
        p3a.append(dict(G=g + 1, mean_dS=float(dS.mean()), mean_dE2=float(dE2.mean()), ci90=ci, margin=m,
                        passed=bool(-m < ci[0] and ci[1] < m)))
    C["P3a_primary_calibration_W2_mix_minus_k2"] = dict(cells=p3a, passed=all(x["passed"] for x in p3a))
    # ---- P3b global calibration: S vs E2 - Z2, f x G x {mix,k1,k2}
    p3b = []
    for f in FAMILIES:
        for c in ("mix", "k1", "k2"):
            for g in range(3):
                d_ = val(f, c, "S_rb")[:, g] - (val(f, c, "E2")[:, g] - val(f, c, "Z2")[:, g])
                ci = boot_ci(d_); m = 0.10 * val(f, c, "Z2")[:, g].mean()
                p3b.append(dict(family=f, cand=c, G=g + 1, mean=float(d_.mean()), ci90=ci, margin=float(m), passed=bool(-m < ci[0] and ci[1] < m)))
    C["P3b_global_calibration"] = dict(cells=p3b, passed=all(x["passed"] for x in p3b))
    # ---- P4 direction screening (A1 retained): W2 mix-k2, sign(dS_rb) vs sign(dE1), >= 6/8 each G
    p4 = []
    for g in range(3):
        dS = val("W2", "mix", "S_rb")[:, g] - val("W2", "k2", "S_rb")[:, g]
        dE1 = val("W2", "mix", "E1")[:, g] - val("W2", "k2", "E1")[:, g]
        tie = np.abs(dE1) <= TIE
        agree = int(np.sum((np.sign(dS) == np.sign(dE1)) & (dS != 0) & ~tie))
        p4.append(dict(G=g + 1, agree=agree, ties_excluded=int(tie.sum()), n=int((~tie).sum()), passed=bool(agree >= 6)))
    C["P4_direction_screening"] = dict(cells=p4, passed=all(x["passed"] for x in p4))
    # ---- P5 power: W2 mix-k2, G2 and G3: median_r |dE2_r| / SE_law(dS_r) >= 2
    p5 = []
    for g in (1, 2):
        dl = law("W2", "mix", "S_rb")[:, g] - law("W2", "k2", "S_rb")[:, g]              # [root, L]
        se = dl.std(1, ddof=1) / np.sqrt(dl.shape[1])
        dE2 = val("W2", "mix", "E2")[:, g] - val("W2", "k2", "E2")[:, g]
        ratio = np.abs(dE2) / np.maximum(se, 1e-300)
        p5.append(dict(G=g + 1, median_ratio=float(np.median(ratio)), per_root=ratio.tolist(), se=se.tolist(), passed=bool(np.median(ratio) >= 2)))
    C["P5_power"] = dict(cells=p5, passed=all(x["passed"] for x in p5))
    res["STAGE0A_PASS"] = bool(all(C[k]["passed"] for k in C))
    # ---- report (non-gating)
    rep = res["report"]
    for f in FAMILIES:
        for s in SPLITS:
            for a_, b_ in (("mix", "k2"), ("k1", "k2"), ("mix", "k2only"), ("k2", "k2only")):
                key = f"{f}/{s}/{a_}-{b_}"
                rows = []
                for g in range(3):
                    x = {k: (val(f, a_, k, s)[:, g] - val(f, b_, k, s)[:, g]) for k in ("S_rb", "S_rb_b0zero", "S_gh", "E1", "E2")}
                    ld = law(f, a_, "S_rb", s)[:, g] - law(f, b_, "S_rb", s)[:, g]; lg = law(f, a_, "S_gh", s)[:, g] - law(f, b_, "S_gh", s)[:, g]
                    rows.append(dict(G=g + 1, **{f"mean_{k}": float(v.mean()) for k, v in x.items()},
                                     dir_agree_rb_vs_E1=int(np.sum(np.sign(x["S_rb"]) == np.sign(x["E1"]))),
                                     dir_agree_gh_vs_E1=int(np.sum(np.sign(x["S_gh"]) == np.sign(x["E1"]))),
                                     dir_agree_E2_vs_E1=int(np.sum(np.sign(x["E2"]) == np.sign(x["E1"]))),
                                     law_var_ratio_ghost_over_rb=float(lg.var() / max(ld.var(), 1e-300)),
                                     per_root={k: v.tolist() for k, v in x.items()}))
                rep[key] = rows
        rep[f"{f}/zero_risk"] = {s: dict(Z1=val(f, "zero", "Z1", s).mean(0).tolist(), Z2=val(f, "zero", "Z2", s).mean(0).tolist()) for s in SPLITS}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True); ap.add_argument("--tgt", type=Path, required=True)
    ap.add_argument("--meta", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from .collect_meta import collect
    meta = read_json(a.meta)
    verified = collect(a.pred, a.tgt, a.meta.with_name("run_context.json"), "full",
                       records=meta["artifact_hashes"])
    if meta != verified or not verified["engineering_passed"]:
        raise ValueError("scientific judge requires matching, complete engineering evidence")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        res = judge(a.pred, a.tgt, meta)
    res["status"] = "STAGE0A_PASS" if res["STAGE0A_PASS"] else "STAGE0A_SCIENTIFIC_FAIL"
    jdump(a.out, res)
    print("STAGE0A_PASS", res["STAGE0A_PASS"], {k: v["passed"] for k, v in res["criteria"].items()})


if __name__ == "__main__":
    main()
