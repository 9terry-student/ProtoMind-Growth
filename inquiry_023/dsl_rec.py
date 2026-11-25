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
import itertools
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


def _canonical_k2_sig(trans_ast, counter=None):
    """Canonical signature of a 1-bit transition AST up to z <-> not(z) relabeling symmetry."""
    sig1 = []
    sig2 = []
    for oa in range(16):
        o, a = (oa >> 2) & 3, oa & 3
        f0 = eval_rec_ast(trans_ast, 0, o, a, counter)
        f1 = eval_rec_ast(trans_ast, 1, o, a, counter)
        sig1.append((f0, f1))
        # Conjugate relabeling z -> 1-z
        sig2.append((1 - f1, 1 - f0))
    return min(tuple(sig1), tuple(sig2))


def generate_transition_candidates_k2(max_cands=90, counter=None):
    """Enumerate bounded expressions uniformly over public observation/action bits."""
    state = ("z", 0)
    arguments = [("o", i) for i in range(2)] + [("a", i) for i in range(2)]
    constants = [("const", i) for i in range(2)]
    terminals = [state, ("not", state), *constants, *arguments]
    conditions = arguments + [("and", x, y) for x, y in itertools.combinations(arguments, 2)]
    proposals = [state, ("not", state)]
    for cond in conditions:
        for lhs, rhs in itertools.permutations(terminals, 2):
            if state in (lhs, rhs) or ("not", state) in (lhs, rhs):
                proposals.append(("if", cond, lhs, rhs))
    for outer, inner in itertools.permutations(arguments, 2):
        for lhs, rhs in itertools.permutations(terminals[1:4], 2):
            proposals.append(("if", outer, lhs, ("if", inner, rhs, state)))

    shortest = {}
    for expr in proposals:
        sig = _canonical_k2_sig(expr, counter)
        retains = sum(f0 != f1 for f0, f1 in sig)
        if retains == 0:
            continue
        if sig not in shortest or (ast_nodes(expr), expr) < (ast_nodes(shortest[sig]), shortest[sig]):
            shortest[sig] = expr
    groups = {}
    for sig, expr in shortest.items():
        # Keep a mix of how often a transition preserves or forgets previous state.
        profile = (sum(a != b for a, b in sig), sum(a > b for a, b in sig))
        groups.setdefault(profile, []).append(expr)
    for group in groups.values():
        group.sort(key=lambda expr: (ast_nodes(expr), expr))
    if counter is not None:
        counter["syntax_proposals"] += len(proposals)
    ordered = sorted(groups)
    candidates = []
    for depth in range(max(map(len, groups.values()))):
        for key in ordered:
            if depth < len(groups[key]):
                candidates.append(groups[key][depth])
                if len(candidates) == max_cands:
                    return candidates
    return candidates


def _replace_state(ast, index):
    if ast[0] == "z":
        return ("z", index)
    return tuple(_replace_state(t, index) if isinstance(t, tuple) else t for t in ast)


def generate_transition_candidates_k4(top_k2_asts, max_cands=60, counter=None):
    """Compose prior learned bit updates with generic registers and conditionals."""
    z0, z1 = ("z", 0), ("z", 1)
    learned = list(dict.fromkeys(top_k2_asts))
    base = list(dict.fromkeys([z0, ("not", z0), *learned]))
    second = [_replace_state(expr, 1) for expr in base]
    groups = [
        list(itertools.product(base, second)),
        [(f, _replace_state(g, 0)) for f, g in itertools.product(base, second)],
        [(_replace_state(f, 1), g) for f, g in itertools.product(base, second)],
        [(("if", z1, f, z0), ("if", z0, g, z1)) for f, g in itertools.product(base, second)],
        [(("if", z1, z0, f), ("if", z0, g, z1)) for f, g in itertools.product(base, second)],
    ]
    rng = random.Random(2304)
    for group in groups:
        rng.shuffle(group)
    seen = set()
    candidates = []
    for rows in itertools.zip_longest(*groups):
        for pair in rows:
            if pair is None:
                continue
            kernel = tuple(eval_rec_ast(pair[0], z, o, a, counter) |
                           eval_rec_ast(pair[1], z, o, a, counter) << 1
                           for o in range(4) for a in range(4) for z in range(4))
            if kernel in seen or all(len(set(kernel[i:i+4])) == 1 for i in range(0, 64, 4)):
                continue
            seen.add(kernel)
            candidates.append(pair)
            if len(candidates) == max_cands:
                break
        if len(candidates) == max_cands:
            break
    if counter is not None:
        counter["syntax_proposals"] += sum(map(len, groups))
    return candidates


# These are sensor partitions for fitting probabilities, supplied as a generic prior.
# No output relationship or numerical coefficient is preset.
EMIT_FEATURES = (
    ("none", 1, lambda o, a: 0),
    ("o0", 2, lambda o, a: o & 1),
    ("o1", 2, lambda o, a: (o >> 1) & 1),
    ("a0", 2, lambda o, a: a & 1),
    ("a1", 2, lambda o, a: (a >> 1) & 1),
    ("observation", 4, lambda o, a: o),
    ("action", 4, lambda o, a: a),
    ("observation_action", 16, lambda o, a: (o << 2) | a),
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

    # Exchangeable symmetry breaking, independent of world and outcome.
    rng = random.Random(23031 + 31*K + n_f)
    emit = [[0.2 + 0.6*rng.random() for _ in range(n_f)] for _ in range(K)]

    for _ in range(n_iters):
        if counter is not None:
            counter["em_iters"] = counter.get("em_iters", 0) + 1
        if counter is not None:
            counter["em_sequence_steps"] += 3 * T - 1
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
    if len(preds) != len(traj):
        raise ValueError('prediction length must equal outcome length')
    for p, st in zip(preds, traj):
        p = clamp(p)
        y = st["y"]
        s += -(math.log(p) if y else math.log(1.0 - p))
    return s / len(traj)


def fit_best_latent_models(fit_seq, val_seq, K, trans_cands, slip_grid=(0.0, 0.125, 0.25), counter=None, retained=None):
    """Fit candidate executable transition ASTs + emission features strictly on `fit_seq`,
    then evaluate strictly out-of-sample on `val_seq` (both 1-step filtered AND open-loop!).
    Returns top-5 models sorted by out-of-sample `val_seq` score.
    """
    results = []
    feat_names = tuple(EMIT_FEAT_MAP) if K == 2 else ("none", "o0", "o1", "a0", "a1", "observation", "action")
    slips = slip_grid if K == 2 else (0.0,)

    for cand in trans_cands:
        trans_asts = (cand,) if K == 2 else cand
        t_nodes = sum(ast_nodes(a) for a in trans_asts)
        for eta in slips:
            tt = compile_transition_table(trans_asts, K, slip_eta=eta, counter=counter)
            # Fit each partition on the fit segment; rank against the chronological validation segment.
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
    if retained is not None:
        retained.extend(results)
    # Refit final emission parameters of top-4 models on full `fit_seq + val_seq` for test deployment!
    top = []
    full_seq = fit_seq + val_seq
    for mdl in results[:4]:
        emit_full = _forward_backward_fit_emission(full_seq, mdl["trans_table"], K, mdl["feat_name"], n_iters=5, alpha=1.5, counter=counter)
        m2 = dict(mdl)
        m2["emit"] = emit_full
        top.append(m2)
    return top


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
