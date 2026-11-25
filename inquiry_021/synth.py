"""Budget-controlled bottom-up & counterexample-driven program synthesis, operator extraction (Paths A/B/C),
local structural revision (Exp C), and Bayesian program averaging for H-B-INQUIRY-021.
"""
import hashlib
import math
import random

if __package__:
    from inquiry_010.core import logprob
    from inquiry_014.policy import clamp
    from inquiry_020.inference import logsumexp_list, softmax_list
    from inquiry_021.dsl import (
        ALL64,
        X_MASKS,
        OperatorLibrary,
        abstract_ast_to_operator,
        ast_called_ops,
        ast_depth,
        ast_nodes,
        collect_subexpressions,
        eval_mask64,
        inline_ast,
    )
else:
    import prior
    import prior014
    import inference020 as inf20
    import dsl as dsl_mod
    logprob = prior.logprob
    clamp = prior014.clamp
    logsumexp_list, softmax_list = inf20.logsumexp_list, inf20.softmax_list
    (
        ALL64, X_MASKS, OperatorLibrary, abstract_ast_to_operator,
        ast_called_ops, ast_depth, ast_nodes, collect_subexpressions,
        eval_mask64, inline_ast,
    ) = (
        dsl_mod.ALL64, dsl_mod.X_MASKS, dsl_mod.OperatorLibrary,
        dsl_mod.abstract_ast_to_operator, dsl_mod.ast_called_ops, dsl_mod.ast_depth,
        dsl_mod.ast_nodes, dsl_mod.collect_subexpressions, dsl_mod.eval_mask64,
        dsl_mod.inline_ast,
    )


def _beta_binom_mll(n, o):
    if n <= 0:
        return 0.0
    return math.lgamma(o + 0.5) + math.lgamma(n - o + 0.5) - math.lgamma(n + 1.0) - math.log(math.pi)


def score_mask64(mask64, obs, n_nodes, complexity_pen=0.45):
    """Exact Beta-Binomial marginal log-likelihood of binary partition `mask64` minus AST complexity penalty."""
    n0 = o0 = n1 = o1 = 0
    for x, y in obs:
        if (mask64 >> x) & 1:
            n1 += 1
            o1 += y
        else:
            n0 += 1
            o0 += y
    mll = _beta_binom_mll(n0, o0) + _beta_binom_mll(n1, o1)
    p0 = clamp((o0 + 0.5) / (n0 + 1.0))
    p1 = clamp((o1 + 0.5) / (n1 + 1.0))
    return mll - complexity_pen * n_nodes, mll, (n0, o0, n1, o1), (p0, p1)


def null_mll_and_prob(obs):
    n = len(obs)
    o = sum(y for _, y in obs)
    mll = _beta_binom_mll(n, o)
    p = clamp((o + 0.5) / (n + 1.0))
    return mll, p


def mask64_predictive_grid(mask64, p0, p1):
    return [p1 if ((mask64 >> x) & 1) else p0 for x in range(64)]


def _counterexample_flip_ast(p_ast, r_ast):
    """Pure {not, and} counterexample error-flip repair: keep P where R=0, flip P where R=1."""
    return ("and", ("not", ("and", p_ast, r_ast)), ("not", ("and", ("not", p_ast), ("not", r_ast))))


def _counterexample_union_ast(p_ast, r_ast):
    """Pure {not, and} union repair: P OR R."""
    return ("not", ("and", ("not", p_ast), ("not", r_ast)))


def synthesize_programs(
    obs,
    lib,
    budget,
    use_lib_ops=True,
    allow_ce_repair=True,
    ce_rounds=1,
    complexity_pen=0.45,
):
    """Budget-strict bottom-up beam + counterexample-driven program synthesizer.

    Strictly counts every distinct candidate evaluated against `budget['max_evals']`.
    """
    max_evals = int(budget["max_evals"])
    max_depth = int(budget["max_depth"])
    max_nodes = int(budget["max_nodes"])
    beam_w = int(budget["beam_width"])

    null_ev, null_p = null_mll_and_prob(obs)
    if not obs:
        return {
            "best": None,
            "top_candidates": [],
            "null_ev": null_ev,
            "null_p": null_p,
            "evals_used": 0,
            "dedup_pruned": 0,
            "max_depth_reached": 0,
        }

    seen_canon = {}  # min(m, ~m) -> (score, ast, m64, raw_mll, probs, nodes)
    evals_used = 0
    dedup_pruned = 0
    max_d = 0

    def _try_add(ast, force_allow_size=False):
        nonlocal evals_used, dedup_pruned, max_d
        if evals_used >= max_evals:
            return False
        sz = ast_nodes(ast)
        if not force_allow_size and sz > max_nodes:
            return False
        m64 = eval_mask64(ast, lib)
        if m64 == 0 or m64 == ALL64:
            dedup_pruned += 1
            return False
        canon = min(m64, ALL64 ^ m64)
        prev = seen_canon.get(canon)
        if prev is not None and prev[5] <= sz:
            dedup_pruned += 1
            return False
        evals_used += 1
        sc, raw_mll, _, probs = score_mask64(m64, obs, sz, complexity_pen=complexity_pen)
        d = ast_depth(ast)
        if d > max_d:
            max_d = d
        if prev is None or sc > prev[0]:
            seen_canon[canon] = (sc, ast, m64, raw_mll, probs, sz)
        return True

    # Layer 0: raw sensor literals ("x", 0..5)
    for i in range(6):
        _try_add(("x", i))

    active_ops = lib.active_ops(max_ops=6) if (use_lib_ops and lib is not None) else []

    # Bottom-up beam expansion up to max_depth
    for depth in range(1, max_depth + 1):
        if evals_used >= max_evals:
            break
        ranked = sorted(seen_canon.values(), key=lambda z: -z[0])
        # Fair diversity-preserving beam: top beam_w overall + up to 15 distinct newly formed depth-(d-1) expressions
        # (ensures zero-marginal-correlation intermediate subtrees like XOR(x0,x1) aren't evicted by 1-node literals!)
        beam_map = {}
        for z in ranked[:beam_w]:
            beam_map[z[1]] = z
        if depth >= 2:
            # Prefer higher-depth / library-call expressions from previous layer for multi-layer composition
            prev_layer = [z for z in ranked if ast_depth(z[1]) == depth - 1]
            # Sort by (is_call, raw_mll) so all 15 depth-1 OP calls are available for depth-2 composition
            prev_layer.sort(key=lambda z: (z[1][0] == "call", z[3]), reverse=True)
            for z in prev_layer[:20]:
                beam_map[z[1]] = z
        beam_asts = list(beam_map.keys())
        # Include top negated literals for AND polarity coverage
        neg_asts = [("not", a) for a in beam_asts[:6] if a[0] != "not"]
        pool = beam_asts + neg_asts

        # 1. Active library operator calls (strictly inside the SAME max_evals budget!)
        for op_entry in active_ops:
            if evals_used >= max_evals:
                break
            oid = op_entry["id"]
            ar = op_entry["arity"]
            if ar == 2:
                # Prioritize pairing raw/call expressions up to budget (6 literals + 15 depth-1 calls = 21)
                call_args = [a for a in beam_asts if a[0] in ("x", "call")][:22]
                # At depth >= 2, try call-with-call and call-with-var first so depth-2 compositions aren't starved
                if depth >= 2:
                    call_only = [a for a in call_args if a[0] == "call"]
                    var_only = [a for a in call_args if a[0] == "x"]
                    for i in range(len(call_only)):
                        for j in range(i + 1, len(call_only)):
                            if evals_used >= max_evals:
                                break
                            _try_add(("call", oid, (call_only[i], call_only[j])))
                    for ca in call_only:
                        for va in var_only:
                            if evals_used >= max_evals:
                                break
                            _try_add(("call", oid, (ca, va)))
                else:
                    for i in range(len(call_args)):
                        for j in range(i + 1, len(call_args)):
                            if evals_used >= max_evals:
                                break
                            _try_add(("call", oid, (call_args[i], call_args[j])))
            elif ar == 3:
                call_args3 = [a for a in beam_asts if a[0] in ("x", "call")]
                if depth >= 2:
                    call_only = [a for a in call_args3 if a[0] == "call"][:8]
                    var_only = [a for a in call_args3 if a[0] == "x"]
                    for ca in call_only:
                        for i in range(len(var_only)):
                            for j in range(i + 1, len(var_only)):
                                if evals_used >= max_evals:
                                    break
                                _try_add(("call", oid, (ca, var_only[i], var_only[j])))
                else:
                    top_n = min(len(call_args3), 6)
                    for i in range(top_n):
                        for j in range(i + 1, top_n):
                            for k in range(j + 1, top_n):
                                if evals_used >= max_evals:
                                    break
                                _try_add(("call", oid, (call_args3[i], call_args3[j], call_args3[k])))

        # 2. Primitive binary AND combinations over pool
        for i in range(len(pool)):
            if evals_used >= max_evals:
                break
            for j in range(i + 1, len(pool)):
                if evals_used >= max_evals:
                    break
                _try_add(("and", pool[i], pool[j]))

    # Path B: Counterexample-driven residual repair (strictly inside remaining max_evals budget!)
    if allow_ce_repair and evals_used < max_evals:
        for _ in range(ce_rounds):
            ranked = sorted(seen_canon.values(), key=lambda z: -z[0])
            if not ranked:
                break
            # Try repairing top-3 base hypotheses against residual counterexamples
            for base_entry in ranked[:3]:
                if evals_used >= max_evals:
                    break
                _, p_ast, p_m64, _, (p0, p1), _ = base_entry
                # Identify counterexample indicator: e_y = 1 where current best prediction is wrong!
                pred_flip = (p0 > p1)
                ce_obs = []
                n_err = 0
                for x, y in obs:
                    p_bit = ((p_m64 >> x) & 1) ^ int(pred_flip)
                    err = int(p_bit != y)
                    n_err += err
                    ce_obs.append((x, err))
                if n_err < 3:
                    continue
                # Find best residual patch R among current beam + raw vars predicting error locations `ce_obs`
                res_cands = []
                for _, r_ast, r_m64, _, _, _ in ranked[:12]:
                    if r_ast == p_ast:
                        continue
                    r_sc, _, _, _ = score_mask64(r_m64, ce_obs, ast_nodes(r_ast), complexity_pen=0.2)
                    res_cands.append((r_sc, r_ast))
                res_cands.sort(key=lambda z: -z[0])
                for _, r_ast in res_cands[:4]:
                    if evals_used >= max_evals:
                        break
                    # Generic pure-{not,and} counterexample repairs (Path B)
                    _try_add(_counterexample_flip_ast(p_ast, r_ast), force_allow_size=(ce_rounds >= 2 or ast_nodes(p_ast) + ast_nodes(r_ast) <= 4))
                    _try_add(_counterexample_union_ast(p_ast, r_ast), force_allow_size=(ce_rounds >= 2 or ast_nodes(p_ast) + ast_nodes(r_ast) <= 4))
                    # Conditional exception repair ("if", R, not(P), P)
                    _try_add(("if", r_ast, ("not", p_ast), p_ast), force_allow_size=True)
                    # Also try calling active library operators to combine P and R!
                    for op_entry in active_ops:
                        if evals_used >= max_evals:
                            break
                        if op_entry["arity"] == 2:
                            _try_add(("call", op_entry["id"], (p_ast, r_ast)), force_allow_size=True)

    ranked_final = sorted(seen_canon.values(), key=lambda z: -z[0])
    top_k = ranked_final[:12]
    best = top_k[0] if top_k else None
    return {
        "best": best,
        "top_candidates": top_k,
        "null_ev": null_ev,
        "null_p": null_p,
        "evals_used": evals_used,
        "dedup_pruned": dedup_pruned,
        "max_depth_reached": max_d,
    }


def predict_from_synth(synth_res, lib=None, override_ast_list=None):
    """Bayesian Model Averaging over synthesized top programs + NULL expert."""
    null_ev = synth_res["null_ev"]
    null_grid = [synth_res["null_p"]] * 64
    cands = synth_res["top_candidates"] if override_ast_list is None else override_ast_list
    if not cands:
        return null_grid, {"struct_weight": 0.0, "map_kind": "NULL", "best_ast": None, "best_gain_vs_null": 0.0}

    # Exact BMA: 0.5 prior on NULL, 0.5 spread across synthesized program family
    prog_scores = [z[0] for z in cands]
    prog_ev = logsumexp_list(prog_scores) - math.log(len(cands))
    p_ws = softmax_list(prog_scores)
    prog_grid = [0.0] * 64
    for w, (_, ast, m64, _, (p0, p1), _) in zip(p_ws, cands):
        # Re-evaluate mask64 through `lib` if provided (supports live causal interventions on `lib`!)
        use_m64 = eval_mask64(ast, lib) if lib is not None else m64
        g = mask64_predictive_grid(use_m64, p0, p1)
        for x in range(64):
            prog_grid[x] += w * g[x]

    s_ws = softmax_list([null_ev, prog_ev])
    grid = [clamp(s_ws[0] * null_grid[x] + s_ws[1] * prog_grid[x]) for x in range(64)]
    best = cands[0]
    return grid, {
        "struct_weight": round(s_ws[1], 5),
        "map_kind": "PROGRAM" if s_ws[1] >= s_ws[0] else "NULL",
        "best_ast": best[1],
        "best_score": round(best[0], 4),
        "best_gain_vs_null": round(best[0] - null_ev, 4),
        "best_nodes": best[5],
        "best_called_ops": ast_called_ops(best[1]),
    }


def extract_and_register_operators(best_ast, lib, world_idx, n_obs, min_gain_vs_null, gain_vs_null):
    """Paths A/B/C: abstract non-trivial reusable subexpressions (including Level >= 2 calls) into `lib`."""
    if best_ast is None or gain_vs_null < min_gain_vs_null:
        return []
    registered = []
    # Collect non-trivial subexpressions (prefer larger structured patterns & Level>=2 compositions)
    subs = collect_subexpressions(best_ast, min_nodes=3, max_nodes=14)
    # Sort so multi-layer calls and rich subtrees are considered cleanly
    subs.sort(key=lambda a: (len(ast_called_ops(a)) > 0, ast_nodes(a)), reverse=True)
    for sub in subs:
        # Don't wrap a bare single call `("call", "OP_1", (x0, x1))` into a duplicate wrapper
        if sub[0] == "call" and all(a[0] == "x" for a in sub[2]):
            continue
        res = abstract_ast_to_operator(sub, lib)
        if res is None:
            continue
        body, arity, _, _ = res
        parents = ast_called_ops(body)
        cause = "multilayer_composition" if parents else ("counterexample_repair" if sub[0] in ("if", "and", "not") and ast_nodes(sub) >= 6 else "subexpr_abstraction")
        oid, status = lib.register(
            body, arity, cause=cause, world_idx=world_idx,
            status="PROVISIONAL_OP", creation_obs=n_obs,
        )
        if oid is not None:
            registered.append({"op_id": oid, "event": status, "cause": cause, "arity": arity, "level": lib.get_active(oid)["level"]})
            if len(lib.order) >= 6:
                break
    return registered


def local_counterexample_revision(base_ast, obs, lib, complexity_pen=0.45):
    """Exp C: Try local structural revisions (slot swap, conditional exception wrap) before full deletion."""
    if base_ast is None or not obs:
        return None
    base_m = eval_mask64(base_ast, lib)
    base_sc, _, _, base_probs = score_mask64(base_m, obs, ast_nodes(base_ast), complexity_pen=complexity_pen)
    best = (base_sc, "unrevised", base_ast, base_m, base_probs)

    # 1. Conditional exception wrap on any single raw axis ("if", ("x", r), ("not", base_ast), base_ast)
    for r in range(6):
        for cond in (("x", r), ("not", ("x", r))):
            cand = ("if", cond, ("not", base_ast), base_ast)
            m = eval_mask64(cand, lib)
            sc, _, _, pr = score_mask64(m, obs, ast_nodes(base_ast) + 2, complexity_pen=complexity_pen)
            if sc > best[0] + 0.5:
                best = (sc, f"conditional_exception_x{r}", cand, m, pr)

    # 2. Local slot replacement inside top-level ("call", oid, args)
    if base_ast[0] == "call":
        oid, args = base_ast[1], base_ast[2]
        for s_idx in range(len(args)):
            for r in range(6):
                new_args = list(args)
                new_args[s_idx] = ("x", r)
                cand = ("call", oid, tuple(new_args))
                m = eval_mask64(cand, lib)
                sc, _, _, pr = score_mask64(m, obs, ast_nodes(cand), complexity_pen=complexity_pen)
                if sc > best[0] + 0.5:
                    best = (sc, f"slot_replace_arg{s_idx}_x{r}", cand, m, pr)

    return {
        "revised": best[1] != "unrevised",
        "revision_type": best[1],
        "ast": best[2],
        "mask64": best[3],
        "probs": best[4],
        "score": round(best[0], 4),
        "gain_vs_unrevised": round(best[0] - base_sc, 4),
    }


def build_random_macro_library(ref_lib, seed_key):
    """Build RANDOM-MACRO control library with the EXACT same count and arity of non-trivial macros."""
    rng = random.Random(int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:16], 16))
    rlib = OperatorLibrary()
    # Non-trivial random AST templates per arity in pure {arg, not, and}
    t2 = [
        ("and", ("arg", 0), ("not", ("arg", 1))),
        ("and", ("not", ("arg", 0)), ("arg", 1)),
        ("and", ("not", ("arg", 0)), ("not", ("arg", 1))),
        ("not", ("and", ("not", ("arg", 0)), ("arg", 1))),
        ("not", ("and", ("arg", 0), ("not", ("arg", 1)))),
    ]
    t3 = [
        ("and", ("and", ("arg", 0), ("not", ("arg", 1))), ("arg", 2)),
        ("and", ("not", ("and", ("arg", 0), ("arg", 1))), ("arg", 2)),
        ("not", ("and", ("and", ("arg", 0), ("arg", 1)), ("not", ("arg", 2)))),
        ("and", ("arg", 0), ("not", ("and", ("not", ("arg", 1)), ("arg", 2)))),
    ]
    for entry in ref_lib.active.values():
        pool = t2 if entry["arity"] == 2 else t3
        rng.shuffle(pool)
        for cand in pool:
            oid, st = rlib.register(cand, entry["arity"], cause="random_macro", world_idx=entry["creation_world"])
            if oid is not None and st == "created":
                break
    return rlib
