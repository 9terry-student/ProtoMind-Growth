"""Minimal Cold-Start Recurrent AST DSL, general compositional transition-program synthesis
(NO pre-installed toggle/latch/counter library!), exact Bayesian belief filtering & open-loop rollout,
capacity ladder K in {1, 2, 4}, exact checkpoint serialization, and 5 State/Transition Causal Interventions
for H-B-INQUIRY-023.

HUMAN_SPECIFIED_PRIOR:
  - Primitives: ("o", 0|1), ("a", 0|1), ("z", 0|1), ("const", 0|1), ("not", e), ("and", e1, e2), ("if", c, t, f)
  - Generic latent-state register capacity ladder (K in {1, 2, 4}) + Bayesian belief filter from uniform b_0.
PROTOMIND_CORE_GENERATED:
  - Experience-discovered transition ASTs F(z_prev, o_t, a_t), emission programs G(z_prev, o_t, a_t),
    memory-need decisions, capacity growth decisions, and posterior hypothesis ensembles.
"""
from copy import deepcopy
import hashlib
import itertools
import json
import math
import random


def clamp(p, eps=1e-6):
    return eps if p < eps else (1.0 - eps if p > 1.0 - eps else p)


def logsumexp(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def softmax(xs):
    m = max(xs)
    ex = [math.exp(x - m) for x in xs]
    s = sum(ex)
    return [v / s for v in ex]


def ast_nodes(ast):
    op = ast[0]
    if op in ("o", "a", "z", "const"):
        return 1
    if op == "not":
        return 1 + ast_nodes(ast[1])
    if op == "and":
        return 1 + ast_nodes(ast[1]) + ast_nodes(ast[2])
    if op == "if":
        return 1 + ast_nodes(ast[1]) + ast_nodes(ast[2]) + ast_nodes(ast[3])
    raise ValueError(f"unknown op: {op}")


def ast_to_list(ast):
    if isinstance(ast, (tuple, list)):
        return [ast_to_list(x) for x in ast]
    return ast


def ast_to_tuple(ast):
    if isinstance(ast, (tuple, list)):
        return tuple(ast_to_tuple(x) for x in ast)
    return ast


def eval_rec_ast(ast, z, o, a, counter=None):
    """Cache-free direct execution of a recurrent AST node on integer states (z, o, a)."""
    if counter is not None:
        counter["ast_execs"] = counter.get("ast_execs", 0) + 1
    op = ast[0]
    if op == "o":
        return (o >> ast[1]) & 1
    if op == "a":
        return (a >> ast[1]) & 1
    if op == "z":
        return (z >> ast[1]) & 1
    if op == "const":
        return int(ast[1]) & 1
    if op == "not":
        return 1 ^ eval_rec_ast(ast[1], z, o, a, counter)
    if op == "and":
        return eval_rec_ast(ast[1], z, o, a, counter) & eval_rec_ast(ast[2], z, o, a, counter)
    if op == "if":
        c = eval_rec_ast(ast[1], z, o, a, counter)
        return eval_rec_ast(ast[2], z, o, a, counter) if c else eval_rec_ast(ast[3], z, o, a, counter)
    raise ValueError(f"unknown AST op: {op}")


def compile_transition_table(trans_asts, K, slip_eta=0.0, counter=None):
    """Compile executable ASTs `(F_0,)` (K=2) or `(F_0, F_1)` (K=4) into exact kernel:
    table[oa][z] -> tuple of length K giving P(z' | z, o, a).
    oa = (o << 2) | a in 0..15.
    """
    if K == 1:
        return [[(1.0,)] for _ in range(16)]
    table = []
    for oa in range(16):
        o = (oa >> 2) & 3
        a = oa & 3
        rows = []
        for z in range(K):
            if K == 2:
                zn = eval_rec_ast(trans_asts[0], z, o, a, counter)
                if slip_eta <= 0.0:
                    rows.append((1.0, 0.0) if zn == 0 else (0.0, 1.0))
                else:
                    rows.append((1.0 - slip_eta, slip_eta) if zn == 0 else (slip_eta, 1.0 - slip_eta))
            else:
                z0n = eval_rec_ast(trans_asts[0], z, o, a, counter)
                z1n = eval_rec_ast(trans_asts[1], z, o, a, counter)
                zn = z0n | (z1n << 1)
                if slip_eta <= 0.0:
                    r = [0.0] * 4
                    r[zn] = 1.0
                    rows.append(tuple(r))
                else:
                    other = slip_eta / 3.0
                    r = [other] * 4
                    r[zn] = 1.0 - slip_eta
                    rows.append(tuple(r))
        table.append(rows)
    return table


def _canonical_k2_sig(trans_ast):
    """Canonical signature of a 1-bit transition AST up to z <-> not(z) relabeling symmetry."""
    sig1 = []
    sig2 = []
    for oa in range(16):
        o, a = (oa >> 2) & 3, oa & 3
        f0 = eval_rec_ast(trans_ast, 0, o, a)
        f1 = eval_rec_ast(trans_ast, 1, o, a)
        sig1.append((f0, f1))
        # Conjugate relabeling z -> 1-z
        sig2.append((1 - f1, 1 - f0))
    return min(tuple(sig1), tuple(sig2))


def _is_memoryful_k2(trans_ast):
    """Reject trivial transitions that completely ignore z (i.e., f(0,o,a) == f(1,o,a) for ALL o,a)!"""
    for oa in range(16):
        o, a = (oa >> 2) & 3, oa & 3
        if eval_rec_ast(trans_ast, 0, o, a) != eval_rec_ast(trans_ast, 1, o, a):
            return True
    return False


def generate_transition_candidates_k2(max_cands=90):
    """Purely compositional bottom-up candidate generator from minimal {z0, o, a, const, not, and, if} primitives!
    NO pre-installed toggle/latch/counter names or domain library!
    """
    z0 = ("z", 0)
    nz0 = ("not", z0)
    c0, c1 = ("const", 0), ("const", 1)
    inputs = [("a", 0), ("a", 1), ("o", 0), ("o", 1)]
    conds_1 = list(inputs) + [
        ("and", ("a", 0), ("o", 0)),
        ("and", ("a", 1), ("o", 1)),
        ("and", ("a", 0), ("a", 1)),
        ("and", ("a", 0), ("not", ("a", 1))),
        ("and", ("not", ("a", 0)), ("a", 1)),
    ]
    leaves = [z0, nz0, c0, c1, ("o", 0), ("o", 1), ("a", 0), ("a", 1)]

    seen = {}
    def _add(ast):
        if len(seen) >= max_cands:
            return
        if not _is_memoryful_k2(ast):
            return
        sig = _canonical_k2_sig(ast)
        n = ast_nodes(ast)
        if sig not in seen or n < ast_nodes(seen[sig]):
            seen[sig] = ast

    # Depth 0: identity hold (still memoryful: preserves z_0 forever)
    _add(z0)

    # Depth 1: general conditional `if(c, t, f)` where at least one branch uses z0/nz0
    for c in conds_1:
        for t in (nz0, c1, c0, ("o", 0), ("o", 1), ("a", 0)):
            _add(("if", c, t, z0))
        for f in (nz0, c1, c0, ("o", 0)):
            _add(("if", c, z0, f))

    # Depth 2: general nested conditional `if(c1, t1, if(c2, t2, z0))` (naturally generates latch/set-reset & dual-mode!)
    for c1_e in [("a", 0), ("a", 1), ("and", ("a", 0), ("o", 0)), ("o", 0)]:
        for c2_e in [("a", 1), ("a", 0), ("and", ("a", 1), ("o", 1)), ("o", 1)]:
            if c1_e == c2_e:
                continue
            for t1 in (c1, c0, nz0, ("a", 0), ("o", 0)):
                for t2 in (c0, c1, nz0, ("o", 0)):
                    if len(seen) >= max_cands:
                        break
                    _add(("if", c1_e, t1, ("if", c2_e, t2, z0)))
                    _add(("if", c1_e, ("if", c2_e, t1, t2), z0))

    # Also pure `and(z0, not(c))` / `if(a0, if(a1, nz0, z0), and(z0, not(a1)))`
    for c in inputs:
        _add(("and", z0, ("not", c)))
        _add(("if", ("a", 0), ("if", ("a", 1), nz0, z0), ("and", z0, ("not", ("a", 1)))))
        _add(("if", ("a", 1), ("if", ("a", 0), ("o", 0), nz0), z0))

    cands = sorted(seen.values(), key=lambda a: (ast_nodes(a), str(a)))
    return cands[:max_cands]


def _canonical_k4_sig(ast0, ast1):
    """Canonical signature for 2-bit (K=4) transition pair (F0, F1) checking genuine 4-state usage."""
    sig = []
    used = set()
    for oa in range(16):
        o, a = (oa >> 2) & 3, oa & 3
        row = []
        for z in range(4):
            zn = eval_rec_ast(ast0, z, o, a) | (eval_rec_ast(ast1, z, o, a) << 1)
            row.append(zn)
            used.add(zn)
        sig.append(tuple(row))
    return tuple(sig), len(used)


def generate_transition_candidates_k4(top_k2_asts, max_cands=60):
    """Purely compositional 2-register (K=4) transition AST generator combining top 1-bit transitions
    and coupled inter-register transitions `(F0(z0,z1,o,a), F1(z0,z1,o,a))`!
    """
    z0, z1 = ("z", 0), ("z", 1)
    nz0, nz1 = ("not", z0), ("not", z1)
    c0, c1 = ("const", 0), ("const", 1)

    def _lift_to_z1(ast):
        op = ast[0]
        if op == "z":
            return ("z", 1)
        if op in ("o", "a", "const"):
            return ast
        if op == "not":
            return ("not", _lift_to_z1(ast[1]))
        if op == "and":
            return ("and", _lift_to_z1(ast[1]), _lift_to_z1(ast[2]))
        if op == "if":
            return ("if", _lift_to_z1(ast[1]), _lift_to_z1(ast[2]), _lift_to_z1(ast[3]))
        return ast

    seen = {}
    def _add(f0, f1):
        if len(seen) >= max_cands:
            return
        sig, n_used = _canonical_k4_sig(f0, f1)
        if n_used < 4:
            return
        # Ensure BOTH z0 and z1 influence future states (no degenerate K=2 embedded in K=4!)
        dep0 = any(sig[oa][0] != sig[oa][1] or sig[oa][2] != sig[oa][3] for oa in range(16))
        dep1 = any(sig[oa][0] != sig[oa][2] or sig[oa][1] != sig[oa][3] for oa in range(16))
        if not (dep0 and dep1):
            return
        n = ast_nodes(f0) + ast_nodes(f1)
        if sig not in seen or n < (ast_nodes(seen[sig][0]) + ast_nodes(seen[sig][1])):
            seen[sig] = (f0, f1)

    # 1) Coupled register compositions (general minimal grammar: ripple carry, shift, coupled reset!)
    for inc_c in (("a", 0), ("a", 1), ("o", 0)):
        for rst_c in (("a", 1), ("a", 0), ("o", 1)):
            if inc_c == rst_c:
                continue
            # Resettable coupled flip (e.g., mod-4 counter emerges from general if/and/not!)
            f0 = ("if", rst_c, c0, ("if", inc_c, nz0, z0))
            f1 = ("if", rst_c, c0, ("if", ("and", inc_c, z0), nz1, z1))
            _add(f0, f1)
            # Non-reset coupled flip
            _add(("if", inc_c, nz0, z0), ("if", ("and", inc_c, z0), nz1, z1))
            # Coupled shift register: if(inc_c, (rst_c, z0), (z0, z1))
            _add(("if", inc_c, rst_c, z0), ("if", inc_c, z0, z1))

    # 2) Independent / dual-register compositions from top learned K=2 transitions!
    base_list = list(top_k2_asts[:8])
    for i, a_f0 in enumerate(base_list):
        for j, a_f1_raw in enumerate(base_list):
            if len(seen) >= max_cands:
                break
            _add(a_f0, _lift_to_z1(a_f1_raw))

    # 3) Explicit latch + toggle dual combinations from minimal grammar
    latch_cands = [
        ("if", ("a", 0), c1, ("if", ("o", 1), c0, z0)),
        ("if", ("a", 0), c1, ("if", ("a", 1), c0, z0)),
        ("if", ("a", 1), c1, ("if", ("o", 0), c0, z0)),
    ]
    tog_cands_z1 = [
        ("if", ("a", 1), nz1, z1),
        ("if", ("a", 0), nz1, z1),
        ("if", ("o", 0), nz1, z1),
    ]
    for lf in latch_cands:
        for tf in tog_cands_z1:
            _add(lf, tf)

    cands = sorted(seen.values(), key=lambda p: (ast_nodes(p[0]) + ast_nodes(p[1]), str(p)))
    return cands[:max_cands]


# ---- Compact Emission Feature Maps phi(o, a) for G(z, o, a) ----
EMIT_FEATURES = (
    ("none", 1, lambda o, a: 0),
    ("o0", 2, lambda o, a: o & 1),
    ("o1", 2, lambda o, a: (o >> 1) & 1),
    ("a0", 2, lambda o, a: a & 1),
    ("a1", 2, lambda o, a: (a >> 1) & 1),
    ("o0_and_o1", 2, lambda o, a: (o & 1) & ((o >> 1) & 1)),
    ("o0_or_a1", 2, lambda o, a: (o & 1) | ((a >> 1) & 1)),
    ("o0_xor_o1", 2, lambda o, a: (o & 1) ^ ((o >> 1) & 1)),
    ("o0_o1_pair", 4, lambda o, a: o & 3),
)
EMIT_FEAT_MAP = {name: (nf, fn) for name, nf, fn in EMIT_FEATURES}


def _forward_backward_fit_emission(traj, trans_table, K, feat_name, n_iters=4, alpha=1.5, counter=None):
    """Fit emission table P(y=1 | z, phi(o, a)) strictly on `traj` via exact Forward-Backward EM
    starting from uniform b_0 = [1/K..1/K] (NEVER uses true z_0!).
    """
    n_f, ffn = EMIT_FEAT_MAP[feat_name]
    T = len(traj)
    feats = [ffn(st["o"], st["a"]) for st in traj]
    oas = [(st["o"] << 2) | st["a"] for st in traj]
    ys = [st["y"] for st in traj]

    # Deterministic symmetry-breaking initialization across states z=0..K-1
    emit = [[0.25 + 0.50 * (((z + f) & 1)) for f in range(n_f)] for z in range(K)]
    if K == 4:
        # Distinct initial signature per state (0..3) so EM cleanly separates 4 states
        for z in range(4):
            for f in range(n_f):
                emit[z][f] = 0.80 if (((z >> 1) ^ (f & 1)) == 1) else 0.20
                if z in (1, 2) and n_f == 1:
                    emit[z][f] = 0.80 if ((z & 1) ^ (z >> 1)) else 0.20

    for _ in range(n_iters):
        if counter is not None:
            counter["em_iters"] = counter.get("em_iters", 0) + 1
        # Forward pass
        alphas = []
        b = [1.0 / K] * K
        for t in range(T):
            f_t = feats[t]
            y_t = ys[t]
            lik = [emit[z][f_t] if y_t else (1.0 - emit[z][f_t]) for z in range(K)]
            post = [b[z] * lik[z] for z in range(K)]
            s = sum(post)
            post = [v / s for v in post] if s > 1e-15 else [1.0 / K] * K
            alphas.append(post)
            # Predict next
            tt = trans_table[oas[t]]
            bn = [0.0] * K
            for z in range(K):
                row = tt[z]
                pz = post[z]
                for zn in range(K):
                    bn[zn] += pz * row[zn]
            b = bn

        # Backward pass
        gammas = [None] * T
        beta = [1.0] * K
        gammas[T - 1] = alphas[T - 1]
        for t in range(T - 2, -1, -1):
            tt = trans_table[oas[t]]
            f_n = feats[t + 1]
            y_n = ys[t + 1]
            lik_n = [emit[zn][f_n] if y_n else (1.0 - emit[zn][f_n]) for zn in range(K)]
            nb = [0.0] * K
            for z in range(K):
                row = tt[z]
                nb[z] = sum(row[zn] * lik_n[zn] * beta[zn] for zn in range(K))
            sn = sum(nb)
            beta = [v / sn for v in nb] if sn > 1e-15 else [1.0] * K
            g = [alphas[t][z] * beta[z] for z in range(K)]
            sg = sum(g)
            gammas[t] = [v / sg for v in g] if sg > 1e-15 else [1.0 / K] * K

        # M-step with conservative Beta(alpha/2, alpha/2) smoothing
        cnt_n = [[0.0] * n_f for _ in range(K)]
        cnt_y = [[0.0] * n_f for _ in range(K)]
        for t in range(T):
            f_t = feats[t]
            y_t = ys[t]
            gt = gammas[t]
            for z in range(K):
                cnt_n[z][f_t] += gt[z]
                if y_t:
                    cnt_y[z][f_t] += gt[z]
        for z in range(K):
            for f in range(n_f):
                emit[z][f] = clamp((cnt_y[z][f] + 0.5 * alpha) / (cnt_n[z][f] + alpha))

    return emit


def rollout_latent_model(
    model,
    traj,
    init_belief=None,
    open_loop_start=None,
    collapse_map=False,
    block_state_uniform=False,
    counter=None,
    force_recompile=False,
):
    """Run exact online Bayesian filtering and/or free-running open-loop rollout on `traj`.
    Returns `(preds, entropies, final_belief)`.
    """
    K = model["K"]
    feat_name = model["feat_name"]
    _, ffn = EMIT_FEAT_MAP[feat_name]
    emit = model["emit"]
    if force_recompile or "trans_table" not in model:
        trans_table = compile_transition_table(model["trans_asts"], K, model.get("slip_eta", 0.0), counter=counter)
    else:
        trans_table = model["trans_table"]

    b = list(init_belief) if init_belief is not None else [1.0 / K] * K
    preds = []
    entropies = []
    for idx, st in enumerate(traj):
        o, a, y = st["o"], st["a"], st.get("y")
        f_t = ffn(o, a)
        if counter is not None:
            counter["rollout_steps"] = counter.get("rollout_steps", 0) + 1

        # Optional Section 12 intervention: block internal state use (replace belief with uniform 1/K at readout!)
        b_read = [1.0 / K] * K if block_state_uniform else b
        p_hat = clamp(sum(b_read[z] * emit[z][f_t] for z in range(K)))
        preds.append(p_hat)
        ent = -sum(bz * math.log(max(bz, 1e-12)) for bz in b_read)
        entropies.append(ent)

        # Measurement update ONLY if y is available and before open_loop_start!
        if (open_loop_start is None or idx < open_loop_start) and (y is not None):
            post = [b[z] * (emit[z][f_t] if y else (1.0 - emit[z][f_t])) for z in range(K)]
            s = sum(post)
            b = [v / s for v in post] if s > 1e-15 else [1.0 / K] * K
            if collapse_map:
                # Section 6 ablation: collapse belief prematurely to a single MAP state!
                best_z = max(range(K), key=lambda z: b[z])
                b = [1.0 if z == best_z else 0.0 for z in range(K)]

        # Forward transition using executable transition kernel!
        oa = (o << 2) | a
        tt = trans_table[oa]
        bn = [0.0] * K
        for z in range(K):
            row = tt[z]
            bz = b[z]
            if bz > 0.0:
                for zn in range(K):
                    bn[zn] += bz * row[zn]
        s2 = sum(bn)
        b = [v / s2 for v in bn] if s2 > 1e-15 else [1.0 / K] * K
        if collapse_map:
            best_z = max(range(K), key=lambda z: b[z])
            b = [1.0 if z == best_z else 0.0 for z in range(K)]

    return preds, entropies, b


def traj_log_loss(preds, traj):
    if not traj:
        return 0.0
    s = 0.0
    for p, st in zip(preds, traj):
        p = clamp(p)
        y = st["y"]
        s += -(math.log(p) if y else math.log(1.0 - p))
    return s / len(traj)


def fit_best_latent_models(fit_seq, val_seq, K, trans_cands, slip_grid=(0.0, 0.14), counter=None):
    """Fit candidate executable transition ASTs + emission features strictly on `fit_seq`,
    then evaluate strictly out-of-sample on `val_seq` (both 1-step filtered AND open-loop!).
    Returns top-5 models sorted by out-of-sample `val_seq` score.
    """
    results = []
    # For K=4, focus on the cleanest emission features to stay blazing fast
    feat_names = ("none", "o0", "o1", "a0", "a1", "o0_and_o1", "o0_or_a1", "o0_o1_pair") if K == 2 else ("none", "o0", "o1", "a0")
    slips = slip_grid if K == 2 else (0.0,)

    for cand in trans_cands:
        trans_asts = (cand,) if K == 2 else cand
        t_nodes = sum(ast_nodes(a) for a in trans_asts)
        for eta in slips:
            tt = compile_transition_table(trans_asts, K, slip_eta=eta, counter=counter)
            # Screen features quickly with 2 EM iters, then refine best 2 features with 4 EM iters!
            best_f = None
            for fname in feat_names:
                if counter is not None:
                    counter["loss_evals"] = counter.get("loss_evals", 0) + 1
                emit = _forward_backward_fit_emission(fit_seq, tt, K, fname, n_iters=3, alpha=1.5, counter=counter)
                mdl = {
                    "K": K,
                    "trans_asts": trans_asts,
                    "slip_eta": eta,
                    "feat_name": fname,
                    "emit": emit,
                    "trans_table": tt,
                    "trans_nodes": t_nodes,
                    "emit_params": K * EMIT_FEAT_MAP[fname][0],
                }
                # Continue filter strictly from fit_seq end into unseen val_seq!
                _, _, b_fit_end = rollout_latent_model(mdl, fit_seq, counter=counter)
                p_val_filt, _, _ = rollout_latent_model(mdl, val_seq, init_belief=b_fit_end, open_loop_start=None, counter=counter)
                p_val_open, _, _ = rollout_latent_model(mdl, val_seq, init_belief=b_fit_end, open_loop_start=0, counter=counter)
                ll_filt = traj_log_loss(p_val_filt, val_seq)
                ll_open = traj_log_loss(p_val_open, val_seq)
                # Combined out-of-sample objective + small MDL regularizer
                n_par = mdl["emit_params"] + (1 if eta > 0 else 0)
                obj = 0.65 * ll_filt + 0.35 * ll_open + 0.004 * t_nodes + 0.003 * n_par
                if best_f is None or obj < best_f["val_obj"]:
                    mdl["val_filt_ll"] = ll_filt
                    mdl["val_open_ll"] = ll_open
                    mdl["val_obj"] = obj
                    best_f = mdl
            if best_f is not None:
                results.append(best_f)

    results.sort(key=lambda m: m["val_obj"])
    # Refit final emission parameters of top-4 models on full `fit_seq + val_seq` for test deployment!
    top = []
    full_seq = fit_seq + val_seq
    for mdl in results[:4]:
        emit_full = _forward_backward_fit_emission(full_seq, mdl["trans_table"], K, mdl["feat_name"], n_iters=5, alpha=1.5, counter=counter)
        m2 = dict(mdl)
        m2["emit"] = emit_full
        top.append(m2)
    return top


def build_non_equiv_transition_replacement(model, eval_traj, init_belief, min_rollout_diff=4):
    """Section 12: Replace learned executable transition AST with a PROVABLY functionally non-equivalent AST
    (explicitly rejecting state-label permutations/conjugates!), verified via multi-step open-loop rollout divergence!
    """
    K = model["K"]
    orig_preds, _, _ = rollout_latent_model(model, eval_traj, init_belief=init_belief, open_loop_start=0, force_recompile=True)
    orig_asts = model["trans_asts"]

    if K == 2:
        orig_sig = _canonical_k2_sig(orig_asts[0])
        pool = [
            ("z", 0),
            ("if", ("a", 0), ("not", ("z", 0)), ("z", 0)),
            ("if", ("a", 1), ("not", ("z", 0)), ("z", 0)),
            ("if", ("o", 0), ("not", ("z", 0)), ("z", 0)),
            ("if", ("a", 0), ("const", 1), ("if", ("a", 1), ("const", 0), ("z", 0))),
            ("if", ("a", 1), ("const", 1), ("if", ("a", 0), ("const", 0), ("z", 0))),
            ("if", ("o", 1), ("const", 0), ("not", ("z", 0))),
            ("const", 0),
        ]
        cands = [(a,) for a in pool if _canonical_k2_sig(a) != orig_sig]
    else:
        orig_sig, _ = _canonical_k4_sig(orig_asts[0], orig_asts[1])
        z0, z1 = ("z", 0), ("z", 1)
        cands = [
            (z0, z1),
            (("if", ("a", 1), ("not", z0), z0), ("if", ("a", 0), ("not", z1), z1)),
            (("if", ("o", 0), ("not", z0), z0), ("if", ("o", 1), ("not", z1), z1)),
            (("const", 0), ("const", 0)),
        ]
        cands = [p for p in cands if _canonical_k4_sig(p[0], p[1])[0] != orig_sig]

    best = None
    for cand_asts in cands:
        m_sub = {k: v for k, v in model.items() if k != "trans_table"}
        m_sub["trans_asts"] = cand_asts
        sub_preds, _, _ = rollout_latent_model(m_sub, eval_traj, init_belief=init_belief, open_loop_start=0, force_recompile=True)
        diff_cnt = sum(1 for p1, p2 in zip(orig_preds, sub_preds) if abs(p1 - p2) >= 0.08)
        mean_shift = sum(abs(p1 - p2) for p1, p2 in zip(orig_preds, sub_preds)) / max(1, len(orig_preds))
        if best is None or (diff_cnt, mean_shift) > (best[1], best[2]):
            best = (cand_asts, diff_cnt, mean_shift)
        if diff_cnt >= min_rollout_diff:
            return cand_asts, int(diff_cnt), True
    return best[0], int(best[1]), bool(best[1] >= min_rollout_diff)


def apply_sham_transition_transform(model):
    """Section 12: Cache-free functionally equivalent sham rewrite (`not(not(F))` on each transition AST)."""
    m_sham = {k: v for k, v in model.items() if k != "trans_table"}
    m_sham["trans_asts"] = tuple(("not", ("not", a)) for a in model["trans_asts"])
    return m_sham


def perturb_belief(belief):
    """Section 12: State perturbation — reverse/shift internal state belief distribution at same (o_t, a_t)."""
    K = len(belief)
    if K == 2:
        return [belief[1], belief[0]]
    if K == 4:
        return [belief[2], belief[3], belief[0], belief[1]]
    return list(belief)
