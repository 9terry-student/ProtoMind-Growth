"""Evidence-grounded program synthesis, exact cost ledger, creation-time provenance,
general conditional-split synthesis (zero XOR template bias), explicit toggleable
EXTERNAL_RESIDUAL_TEMPLATE_PRIOR, adaptive/balanced/lib-first compute allocation,
and leak-free prequential OOS uncertainty-calibrated approximate Bayesian inference for H-B-INQUIRY-022.
"""
import hashlib
import math
import random

if __package__:
    from inquiry_014.policy import clamp
    from inquiry_020.inference import logsumexp_list, softmax_list
    from inquiry_022.dsl import (
        ALL64,
        OperatorLibrary,
        abstract_ast_to_operator,
        ast_called_ops,
        ast_depth,
        ast_free_vars,
        ast_nodes,
        collect_subexpressions,
        cross_world_anti_unify,
        eval_mask64,
        inline_ast,
        op_truth_table_int,
    )
else:
    import prior014
    import inference020 as inf20
    import dsl as dsl_mod
    clamp = prior014.clamp
    logsumexp_list, softmax_list = inf20.logsumexp_list, inf20.softmax_list
    (
        ALL64, OperatorLibrary, abstract_ast_to_operator, ast_called_ops,
        ast_depth, ast_free_vars, ast_nodes, collect_subexpressions,
        cross_world_anti_unify, eval_mask64, inline_ast, op_truth_table_int,
    ) = (
        dsl_mod.ALL64, dsl_mod.OperatorLibrary, dsl_mod.abstract_ast_to_operator,
        dsl_mod.ast_called_ops, dsl_mod.ast_depth, dsl_mod.ast_free_vars,
        dsl_mod.ast_nodes, dsl_mod.collect_subexpressions, dsl_mod.cross_world_anti_unify,
        dsl_mod.eval_mask64, dsl_mod.inline_ast, dsl_mod.op_truth_table_int,
    )


class ProvenanceTracker:
    """Assigns immutable creation-time event IDs and generator paths (zero post-hoc classification!)."""

    def __init__(self):
        self.seq = 0

    def next_event(self, generator_path, world_idx, n_obs, eval_cost, parent_event_ids=None, parent_ops=None):
        self.seq += 1
        eid = f"E{self.seq:05d}"
        return {
            "event_id": eid,
            "generator_path": generator_path,
            "world_idx": int(world_idx),
            "n_obs_at_creation": int(n_obs),
            "eval_cost_at_creation": int(eval_cost),
            "parent_event_ids": list(parent_event_ids or []),
            "parent_ops": list(parent_ops or []),
        }


def new_cost_ledger():
    return {
        "candidates_generated": 0,
        "ast_execs": 0,
        "loss_evals": 0,
        "residual_evals": 0,
        "dedup_checks": 0,
        "dedup_pruned": 0,
        "call_ops": 0,
        "inline_ops": 0,
    }


def _beta_binom_mll(n, o, alpha=1.0):
    if n <= 0:
        return 0.0
    a = alpha * 0.5
    return (
        math.lgamma(o + a)
        + math.lgamma(n - o + a)
        - math.lgamma(n + alpha)
        - (2.0 * math.lgamma(a) - math.lgamma(alpha))
    )


def null_mll_and_prob(obs, alpha=2.0):
    n = len(obs)
    o = sum(y for _, y in obs)
    mll = _beta_binom_mll(n, o, alpha=alpha)
    p = clamp((o + alpha * 0.5) / (n + alpha))
    return mll, p


def score_mask64_calibrated(mask64, obs, n_nodes, complexity_pen=0.50, alpha=2.0, def_nodes_extra=0):
    """Score binary partition with conservative Beta(alpha/2, alpha/2) shrinkage + structural & op-definition complexity."""
    n0 = o0 = n1 = o1 = 0
    for x, y in obs:
        if (mask64 >> x) & 1:
            n1 += 1
            o1 += y
        else:
            n0 += 1
            o0 += y
    n_tot = n0 + n1
    o_tot = o0 + o1
    p_base = (o_tot + 1.0) / (n_tot + 2.0) if n_tot > 0 else 0.5
    mll = _beta_binom_mll(n0, o0, alpha=alpha) + _beta_binom_mll(n1, o1, alpha=alpha)
    # Hierarchical shrinkage toward global base rate p_base (prevents extreme overconfident 0.99 from small splits!)
    p0 = clamp((o0 + alpha * p_base) / (n0 + alpha))
    p1 = clamp((o1 + alpha * p_base) / (n1 + alpha))
    eff_pen = complexity_pen * (n_nodes + 0.15 * def_nodes_extra)
    return mll - eff_pen, mll, (n0, o0, n1, o1), (p0, p1)


def score_mask64_021_legacy(mask64, obs, n_nodes, complexity_pen=0.45):
    """Faithful 021 scoring (Jeffreys Beta(0.5,0.5)) for direct LIBRARY-021 regression comparison."""
    n0 = o0 = n1 = o1 = 0
    for x, y in obs:
        if (mask64 >> x) & 1:
            n1 += 1; o1 += y
        else:
            n0 += 1; o0 += y
    mll = _beta_binom_mll(n0, o0, alpha=1.0) + _beta_binom_mll(n1, o1, alpha=1.0)
    p0 = clamp((o0 + 0.5) / (n0 + 1.0))
    p1 = clamp((o1 + 0.5) / (n1 + 1.0))
    return mll - complexity_pen * n_nodes, mll, (n0, o0, n1, o1), (p0, p1)


def eval_grid_log_loss(grid, obs_val):
    if not obs_val:
        return 0.0
    s = 0.0
    for x, y in obs_val:
        p = clamp(grid[x])
        s += -(math.log(p) if y else math.log(1.0 - p))
    return s / len(obs_val)


def eval_mask64_val_log_loss(mask64, probs, obs_val):
    if not obs_val:
        return 0.0
    p0, p1 = probs
    s = 0.0
    for x, y in obs_val:
        p = clamp(p1 if ((mask64 >> x) & 1) else p0)
        s += -(math.log(p) if y else math.log(1.0 - p))
    return s / len(obs_val)


def mask64_predictive_grid(mask64, p0, p1, obs_seen=None, free_vars=None, p_base=0.5, dampen_unseen=False):
    """Build 64-context predictive grid, optionally dampening unseen variable-combination uncertainty."""
    seen_patterns = None
    if dampen_unseen and obs_seen and free_vars and len(free_vars) >= 2:
        seen_patterns = set()
        for x, _ in obs_seen:
            pat = tuple((x >> v) & 1 for v in free_vars)
            seen_patterns.add(pat)
    grid = []
    for x in range(64):
        p = p1 if ((mask64 >> x) & 1) else p0
        if seen_patterns is not None:
            pat = tuple((x >> v) & 1 for v in free_vars)
            if pat not in seen_patterns:
                # Smooth unseen-combination epistemic dampening toward base rate
                p = 0.80 * p + 0.20 * p_base
        grid.append(clamp(p))
    return grid


# ---- Explicit EXTERNAL_RESIDUAL_TEMPLATE_PRIOR (Audit Item 1 & Section 4) ----
def _external_residual_flip_ast(p_ast, r_ast):
    """EXTERNAL_RESIDUAL_TEMPLATE_PRIOR: XOR-equivalent error flip template."""
    return ("if", r_ast, ("not", p_ast), p_ast)


def _external_residual_union_ast(p_ast, r_ast):
    """EXTERNAL_RESIDUAL_TEMPLATE_PRIOR: OR-equivalent union template."""
    return ("not", ("and", ("not", p_ast), ("not", r_ast)))


def _fit_local_regional_expert(obs, alpha=2.0):
    """Lightweight independent local 2-axis smoothed count table expert (Section 6)."""
    if not obs:
        return [0.5] * 64, 0.0
    n_tot = len(obs)
    o_tot = sum(y for _, y in obs)
    p_base = (o_tot + 1.0) / (n_tot + 2.0)
    best = None
    for a in range(6):
        for b in range(a + 1, 6):
            cnts = [[0, 0] for _ in range(4)]
            for x, y in obs:
                idx = (((x >> a) & 1) << 1) | ((x >> b) & 1)
                cnts[idx][0] += 1
                cnts[idx][1] += y
            mll = sum(_beta_binom_mll(n, o, alpha=alpha) for n, o in cnts if n > 0) - math.log(15.0) - 2.2
            if best is None or mll > best[0]:
                best = (mll, (a, b), cnts)
    a, b = best[1]
    cnts = best[2]
    grid = []
    for x in range(64):
        idx = (((x >> a) & 1) << 1) | ((x >> b) & 1)
        n, o = cnts[idx]
        grid.append(clamp((o + alpha * p_base) / (n + alpha)))
    return grid, best[0]


def synthesize_programs(
    obs,
    lib,
    budget,
    world_idx,
    provenance,
    use_lib_ops=True,
    allow_residual_template=True,
    allocation_mode="adaptive",
    legacy_021=False,
    complexity_pen=0.50,
    blocked_op_ids=None,
    ledger=None,
):
    """Strict-budget program synthesizer with:
      - ZERO `force_allow_size=True` exceptions (strict `ast_nodes <= max_nodes` for ALL policies!)
      - General `{x, const, not, and, if}` bottom-up + conditional-split synthesis (NO XOR template bias!)
      - Toggleable `EXTERNAL_RESIDUAL_TEMPLATE_PRIOR` (`allow_residual_template`)
      - Asymmetric operator argument-order support (for IMP, AND-NOT, MUX, etc.)
      - Configurable budget allocation: `primitive_only`, `lib_first`, `balanced`, `adaptive`
      - Full execution & evaluation cost accounting in `ledger`
    """
    if ledger is None:
        ledger = new_cost_ledger()
    max_evals = int(budget["max_evals"])
    max_depth = int(budget["max_depth"])
    max_nodes = int(budget["max_nodes"])
    beam_w = int(budget["beam_width"])

    null_ev, null_p = null_mll_and_prob(obs, alpha=1.0 if legacy_021 else 2.0)
    if not obs:
        return {
            "best": None,
            "top_candidates": [],
            "null_ev": null_ev,
            "null_p": null_p,
            "evals_used": 0,
            "max_depth_reached": 0,
            "ledger": ledger,
            "allocation_trace": {"mode": allocation_mode, "prim_evals": 0, "lib_evals": 0},
        }

    # For adaptive allocation, split obs chronologically into inner train (75%) + val (25%) for channel arbitration
    if allocation_mode == "adaptive" and use_lib_ops and lib is not None and len(obs) >= 16:
        split_k = max(12, int(len(obs) * 0.75))
        probe_tr, probe_val = obs[:split_k], obs[split_k:]
    else:
        probe_tr, probe_val = obs, []

    blocked = set(blocked_op_ids or ())
    active_ops = (
        [e for e in lib.active_ops(max_ops=6) if e["id"] not in blocked]
        if (use_lib_ops and lib is not None)
        else []
    )
    if not active_ops:
        eff_mode = "primitive_only"
    else:
        eff_mode = allocation_mode

    # Partition seen_canon entries: canon -> dict(score, ast, m64, raw_mll, probs, nodes, prov, channel)
    seen_canon = {}
    evals_used = 0
    prim_evals = 0
    lib_evals = 0
    max_d = 0

    def _op_def_nodes(ast):
        if lib is None:
            return 0
        return sum(lib.get_active(oid)["ast_nodes"] for oid in ast_called_ops(ast))

    def _try_add(ast, generator_path, channel, cap_evals, score_obs=obs, parent_eids=None):
        nonlocal evals_used, prim_evals, lib_evals, max_d
        if evals_used >= max_evals or evals_used >= cap_evals:
            return False
        ledger["candidates_generated"] += 1
        sz = ast_nodes(ast)
        # Audit Item 7 fix: STRICT max_nodes cap for ALL policies, ZERO force_allow_size bypass!
        if sz > max_nodes:
            return False
        m64 = eval_mask64(ast, lib, counter=ledger)
        ledger["dedup_checks"] += 1
        if m64 == 0 or m64 == ALL64:
            ledger["dedup_pruned"] += 1
            return False
        canon = min(m64, ALL64 ^ m64)
        prev = seen_canon.get(canon)
        if prev is not None and prev["nodes"] <= sz:
            ledger["dedup_pruned"] += 1
            return False
        evals_used += 1
        ledger["loss_evals"] += 1
        if channel == "lib":
            lib_evals += 1
        else:
            prim_evals += 1
        if legacy_021:
            sc, raw_mll, _, probs = score_mask64_021_legacy(m64, score_obs, sz, complexity_pen=0.45)
        else:
            sc, raw_mll, _, probs = score_mask64_calibrated(
                m64, score_obs, sz, complexity_pen=complexity_pen, alpha=2.0, def_nodes_extra=_op_def_nodes(ast),
            )
        d = ast_depth(ast)
        if d > max_d:
            max_d = d
        if prev is None or sc > prev["score"]:
            prov = provenance.next_event(
                generator_path=generator_path,
                world_idx=world_idx,
                n_obs=len(score_obs),
                eval_cost=evals_used,
                parent_event_ids=parent_eids,
                parent_ops=ast_called_ops(ast),
            )
            seen_canon[canon] = {
                "score": sc,
                "ast": ast,
                "m64": m64,
                "raw_mll": raw_mll,
                "probs": probs,
                "nodes": sz,
                "prov": prov,
                "channel": channel,
            }
        return True

    # Layer 0: raw sensor literals ("x", 0..5)
    for i in range(6):
        _try_add(("x", i), "primitive_bottom_up", "prim", max_evals)

    def _run_primitive_step(depth_limit, cap_evals, step_obs=obs):
        for depth in range(1, depth_limit + 1):
            if evals_used >= cap_evals:
                break
            ranked = sorted(
                [z for z in seen_canon.values() if z["channel"] == "prim"],
                key=lambda z: -z["score"],
            )
            beam = [z["ast"] for z in ranked[:beam_w]]
            beam_eids = {z["ast"]: z["prov"]["event_id"] for z in ranked[:beam_w]}
            neg_asts = [("not", a) for a in beam[:6] if a[0] != "not"]
            pool = beam + neg_asts

            # 1) General conditional-split synthesis: if(c, best_T, best_F) — ZERO XOR template bias!
            wide_strong = (eff_mode == "primitive_only" and max_evals >= 800)
            split_cands = [("x", i) for i in range(6)]
            if depth >= 2:
                split_cands += [a for a in beam[:(12 if wide_strong else 4)] if a[0] != "x" and ast_nodes(a) <= (6 if wide_strong else 4)]
            branch_pool = [("const", 0), ("const", 1)] + [("x", i) for i in range(6)] + [("not", ("x", i)) for i in range(6)]
            branch_pool += [a for a in beam[:(14 if wide_strong else 6)] if ast_nodes(a) <= (6 if wide_strong else 5) and a not in branch_pool]
            branch_masks = [(ba, eval_mask64(ba, lib, counter=ledger)) for ba in branch_pool]

            top_b = 3 if wide_strong else 2
            for c_ast in split_cands:
                if evals_used >= cap_evals:
                    break
                cm = eval_mask64(c_ast, lib, counter=ledger)
                obs_t = [(x, y) for x, y in step_obs if ((cm >> x) & 1)]
                obs_f = [(x, y) for x, y in step_obs if not ((cm >> x) & 1)]
                if len(obs_t) < 2 or len(obs_f) < 2:
                    continue
                best_t = []
                best_f = []
                for ba, bm in branch_masks:
                    if ast_nodes(c_ast) + ast_nodes(ba) + 2 > max_nodes:
                        continue
                    ledger["residual_evals"] += 2
                    mt = sum(1 for x, y in obs_t if ((bm >> x) & 1) == y)
                    mf = sum(1 for x, y in obs_f if ((bm >> x) & 1) == y)
                    best_t.append((mt / len(obs_t) - 0.02 * ast_nodes(ba), ba))
                    best_f.append((mf / len(obs_f) - 0.02 * ast_nodes(ba), ba))
                best_t.sort(key=lambda z: -z[0])
                best_f.sort(key=lambda z: -z[0])
                for _, bt in best_t[:top_b]:
                    for _, bf in best_f[:top_b]:
                        if evals_used >= cap_evals:
                            break
                        if bt == bf:
                            continue
                        _try_add(
                            ("if", c_ast, bt, bf),
                            "general_conditional_split",
                            "prim",
                            cap_evals,
                            score_obs=step_obs,
                            parent_eids=[beam_eids.get(c_ast, "")],
                        )

            # 2) Primitive binary AND combinations over pool
            for i in range(len(pool)):
                if evals_used >= cap_evals:
                    break
                for j in range(i + 1, len(pool)):
                    if evals_used >= cap_evals:
                        break
                    _try_add(
                        ("and", pool[i], pool[j]),
                        "primitive_bottom_up",
                        "prim",
                        cap_evals,
                        score_obs=step_obs,
                    )
            # For high-budget FIXED-STRONG, also try negated ANDs (`not(and(a, b))` / OR-like) to use full compute!
            if wide_strong and evals_used < cap_evals:
                for i in range(min(len(pool), 14)):
                    if evals_used >= cap_evals:
                        break
                    for j in range(i + 1, min(len(pool), 14)):
                        if evals_used >= cap_evals:
                            break
                        _try_add(("not", ("and", pool[i], pool[j])), "primitive_bottom_up", "prim", cap_evals, score_obs=step_obs)

    def _run_library_step(depth_limit, cap_evals, step_obs=obs):
        if not active_ops:
            return
        for depth in range(1, depth_limit + 1):
            if evals_used >= cap_evals:
                break
            ranked = sorted(seen_canon.values(), key=lambda z: -z["score"])
            beam_map = {}
            for z in ranked[:beam_w]:
                beam_map[z["ast"]] = z
            if depth >= 2:
                prev_layer = [z for z in ranked if ast_depth(z["ast"]) == depth - 1]
                prev_layer.sort(key=lambda z: (z["ast"][0] == "call", z["raw_mll"]), reverse=True)
                for z in prev_layer[:18]:
                    beam_map[z["ast"]] = z
            beam_asts = list(beam_map.keys())
            call_args = [a for a in beam_asts if a[0] in ("x", "call", "and") and ast_nodes(a) <= 5][:20]

            for op_entry in active_ops:
                if evals_used >= cap_evals:
                    break
                oid = op_entry["id"]
                ar = op_entry["arity"]
                sym = op_entry.get("symmetric", False)
                gpath = "multilayer_op_composition" if depth >= 2 else "library_op_call"

                if ar == 2:
                    if depth >= 2:
                        call_only = [a for a in call_args if a[0] == "call"][:12]
                        other_args = [a for a in call_args if a[0] != "call"][:8]
                        # call-with-call
                        for i in range(len(call_only)):
                            for j in range(i + 1, len(call_only)):
                                if evals_used >= cap_evals:
                                    break
                                _try_add(("call", oid, (call_only[i], call_only[j])), gpath, "lib", cap_evals, score_obs=step_obs)
                                if not sym and evals_used < cap_evals:
                                    _try_add(("call", oid, (call_only[j], call_only[i])), gpath, "lib", cap_evals, score_obs=step_obs)
                        # call-with-other
                        for ca in call_only:
                            for oa in other_args:
                                if evals_used >= cap_evals:
                                    break
                                _try_add(("call", oid, (ca, oa)), gpath, "lib", cap_evals, score_obs=step_obs)
                                if not sym and evals_used < cap_evals:
                                    _try_add(("call", oid, (oa, ca)), gpath, "lib", cap_evals, score_obs=step_obs)
                    else:
                        var_only = [("x", i) for i in range(6)]
                        for i in range(len(var_only)):
                            for j in range(i + 1, len(var_only)):
                                if evals_used >= cap_evals:
                                    break
                                _try_add(("call", oid, (var_only[i], var_only[j])), gpath, "lib", cap_evals, score_obs=step_obs)
                                if not sym and evals_used < cap_evals:
                                    _try_add(("call", oid, (var_only[j], var_only[i])), gpath, "lib", cap_evals, score_obs=step_obs)
                elif ar == 3:
                    var_only = [("x", i) for i in range(6)]
                    if depth >= 2:
                        call_only = [a for a in call_args if a[0] in ("call", "and")][:8]
                        for ca in call_only:
                            for i in range(len(var_only)):
                                for j in range(i + 1, len(var_only)):
                                    if evals_used >= cap_evals:
                                        break
                                    _try_add(("call", oid, (ca, var_only[i], var_only[j])), gpath, "lib", cap_evals, score_obs=step_obs)
                                    if not sym and evals_used < cap_evals:
                                        _try_add(("call", oid, (var_only[i], ca, var_only[j])), gpath, "lib", cap_evals, score_obs=step_obs)
                                        _try_add(("call", oid, (var_only[i], var_only[j], ca)), gpath, "lib", cap_evals, score_obs=step_obs)
                    else:
                        for i in range(6):
                            for j in range(i + 1, 6):
                                for k in range(j + 1, 6):
                                    if evals_used >= cap_evals:
                                        break
                                    _try_add(("call", oid, (var_only[i], var_only[j], var_only[k])), gpath, "lib", cap_evals, score_obs=step_obs)
                                    if not sym and evals_used < cap_evals:
                                        _try_add(("call", oid, (var_only[i], var_only[k], var_only[j])), gpath, "lib", cap_evals, score_obs=step_obs)
                                        _try_add(("call", oid, (var_only[j], var_only[i], var_only[k])), gpath, "lib", cap_evals, score_obs=step_obs)
                                        _try_add(("call", oid, (var_only[j], var_only[k], var_only[i])), gpath, "lib", cap_evals, score_obs=step_obs)
                                        _try_add(("call", oid, (var_only[k], var_only[i], var_only[j])), gpath, "lib", cap_evals, score_obs=step_obs)
                                        _try_add(("call", oid, (var_only[k], var_only[j], var_only[i])), gpath, "lib", cap_evals, score_obs=step_obs)

            # Combine top library calls with raw/negated literals ONLY at depth >= 2 (so depth-2 call compositions aren't starved!)
            if depth >= 2 or depth == depth_limit:
                ranked_now = sorted(seen_canon.values(), key=lambda z: -z["score"])
                lib_top = [z["ast"] for z in ranked_now if z["ast"][0] == "call"][:8]
                lit_pool = [("x", i) for i in range(6)] + [("not", ("x", i)) for i in range(6)]
                for i in range(len(lib_top)):
                    for j in range(i + 1, len(lib_top)):
                        if evals_used >= cap_evals:
                            break
                        _try_add(("and", lib_top[i], lib_top[j]), "multilayer_op_composition", "lib", cap_evals, score_obs=step_obs)
                for la in lib_top[:6]:
                    for lb in lit_pool:
                        if evals_used >= cap_evals:
                            break
                        _try_add(("and", la, lb), "multilayer_op_composition", "lib", cap_evals, score_obs=step_obs)
                # General IF using library call as selector or branch!
                for la in lib_top[:4]:
                    if evals_used >= cap_evals:
                        break
                    lm = eval_mask64(la, lib, counter=ledger)
                    obs_t = [(x, y) for x, y in step_obs if ((lm >> x) & 1)]
                    obs_f = [(x, y) for x, y in step_obs if not ((lm >> x) & 1)]
                    if len(obs_t) >= 2 and len(obs_f) >= 2:
                        bpool = [("const", 0), ("const", 1)] + [("x", i) for i in range(6)] + [("not", ("x", i)) for i in range(6)]
                        bt = max(bpool, key=lambda b: sum(1 for x, y in obs_t if ((eval_mask64(b, lib, counter=ledger) >> x) & 1) == y) / len(obs_t) - 0.02 * ast_nodes(b))
                        bf = max(bpool, key=lambda b: sum(1 for x, y in obs_f if ((eval_mask64(b, lib, counter=ledger) >> x) & 1) == y) / len(obs_f) - 0.02 * ast_nodes(b))
                        if bt != bf:
                            _try_add(("if", la, bt, bf), "multilayer_op_composition", "lib", cap_evals, score_obs=step_obs)

    def _run_external_residual_template(cap_evals, step_obs=obs):
        if not allow_residual_template or evals_used >= cap_evals:
            return
        ranked = sorted(seen_canon.values(), key=lambda z: -z["score"])
        for base_z in ranked[:3]:
            if evals_used >= cap_evals:
                break
            p_ast, p_m64, (p0, p1) = base_z["ast"], base_z["m64"], base_z["probs"]
            pred_flip = (p0 > p1)
            ce_obs = []
            n_err = 0
            for x, y in step_obs:
                p_bit = ((p_m64 >> x) & 1) ^ int(pred_flip)
                err = int(p_bit != y)
                n_err += err
                ce_obs.append((x, err))
            if n_err < 3:
                continue
            res_cands = []
            for z in ranked[:12]:
                if z["ast"] == p_ast:
                    continue
                ledger["residual_evals"] += 1
                rsc, _, _, _ = score_mask64_calibrated(z["m64"], ce_obs, z["nodes"], complexity_pen=0.2)
                res_cands.append((rsc, z["ast"], z["prov"]["event_id"]))
            res_cands.sort(key=lambda z: -z[0])
            for _, r_ast, r_eid in res_cands[:4]:
                if evals_used >= cap_evals:
                    break
                ch = "lib" if (ast_called_ops(p_ast) or ast_called_ops(r_ast)) else "prim"
                peids = [base_z["prov"]["event_id"], r_eid]
                _try_add(_external_residual_flip_ast(p_ast, r_ast), "external_residual_template", ch, cap_evals, score_obs=step_obs, parent_eids=peids)
                _try_add(_external_residual_union_ast(p_ast, r_ast), "external_residual_template", ch, cap_evals, score_obs=step_obs, parent_eids=peids)
                for op_entry in active_ops:
                    if evals_used >= cap_evals:
                        break
                    if op_entry["arity"] == 2:
                        _try_add(("call", op_entry["id"], (p_ast, r_ast)), "external_residual_template", "lib", cap_evals, score_obs=step_obs, parent_eids=peids)

    # ---- Execute Chosen Compute Allocation Strategy (Section 7) ----
    alloc_trace = {"mode": eff_mode}
    if eff_mode == "primitive_only":
        _run_primitive_step(max_depth, int(max_evals * 0.85) if allow_residual_template else max_evals)
        _run_external_residual_template(max_evals)
    elif eff_mode == "lib_first":
        _run_library_step(max_depth, int(max_evals * 0.80))
        _run_primitive_step(max_depth, int(max_evals * 0.92))
        _run_external_residual_template(max_evals)
    elif eff_mode == "balanced":
        half = max_evals // 2
        _run_primitive_step(min(2, max_depth), half)
        _run_library_step(max_depth, int(max_evals * 0.90))
        _run_external_residual_template(max_evals)
    elif eff_mode == "adaptive":
        # Phase 1: Fair probe (25% prim + 35% lib, covering depth-2 library compositions!) scored on inner train split!
        p1_prim_cap = int(max_evals * 0.25)
        p1_lib_cap = int(max_evals * 0.60)
        _run_primitive_step(min(2, max_depth), p1_prim_cap, step_obs=probe_tr)
        _run_library_step(min(2, max_depth), p1_lib_cap, step_obs=probe_tr)

        # Arbitrate remaining 40% strictly using held-out probe_val log-loss (NOT training fit!)
        prim_cands = [z for z in seen_canon.values() if z["channel"] == "prim"]
        lib_cands = [z for z in seen_canon.values() if z["channel"] == "lib"]
        if probe_val and prim_cands and lib_cands:
            best_p = max(prim_cands, key=lambda z: z["score"])
            best_l = max(lib_cands, key=lambda z: z["score"])
            p_val_ll = eval_mask64_val_log_loss(best_p["m64"], best_p["probs"], probe_val)
            l_val_ll = eval_mask64_val_log_loss(best_l["m64"], best_l["probs"], probe_val)
            alloc_trace["probe_prim_val_ll"] = round(p_val_ll, 4)
            alloc_trace["probe_lib_val_ll"] = round(l_val_ll, 4)
            rem = max_evals - evals_used
            if l_val_ll + 0.02 <= p_val_ll:
                alloc_trace["adaptive_winner"] = "lib"
                _run_library_step(max_depth, evals_used + int(rem * 0.78), step_obs=obs)
                _run_primitive_step(max_depth, evals_used + int(rem * 0.14), step_obs=obs)
            elif p_val_ll + 0.02 <= l_val_ll:
                alloc_trace["adaptive_winner"] = "prim"
                _run_primitive_step(max_depth, evals_used + int(rem * 0.78), step_obs=obs)
                _run_library_step(max_depth, evals_used + int(rem * 0.14), step_obs=obs)
            else:
                alloc_trace["adaptive_winner"] = "tie"
                _run_library_step(max_depth, evals_used + int(rem * 0.50), step_obs=obs)
                _run_primitive_step(max_depth, evals_used + int(rem * 0.38), step_obs=obs)
        else:
            alloc_trace["adaptive_winner"] = "balanced_fallback"
            _run_library_step(max_depth, int(max_evals * 0.85), step_obs=obs)
            _run_primitive_step(max_depth, int(max_evals * 0.92), step_obs=obs)
        _run_external_residual_template(max_evals, step_obs=obs)
    else:
        raise ValueError(f"unknown allocation_mode: {eff_mode}")

    # Re-score ALL discovered candidates consistently on full `obs` (keeping exact creation provenance intact!)
    if probe_val:
        for z in seen_canon.values():
            sc, raw_mll, _, probs = score_mask64_calibrated(
                z["m64"], obs, z["nodes"], complexity_pen=complexity_pen, alpha=2.0, def_nodes_extra=_op_def_nodes(z["ast"]),
            )
            z["score"] = sc
            z["raw_mll"] = raw_mll
            z["probs"] = probs

    ranked_final = sorted(seen_canon.values(), key=lambda z: -z["score"])
    top_k = ranked_final[:12]
    best = top_k[0] if top_k else None
    alloc_trace["prim_evals"] = prim_evals
    alloc_trace["lib_evals"] = lib_evals
    return {
        "best": best,
        "top_candidates": top_k,
        "null_ev": null_ev,
        "null_p": null_p,
        "evals_used": evals_used,
        "max_depth_reached": max_d,
        "ledger": ledger,
        "allocation_trace": alloc_trace,
    }


def predict_from_synth_legacy021(synth_res, lib=None, override_cands=None):
    """Faithful 021 BMA predictor (for LIBRARY-021 regression comparison)."""
    null_ev = synth_res["null_ev"]
    null_grid = [synth_res["null_p"]] * 64
    cands = synth_res["top_candidates"] if override_cands is None else override_cands
    if not cands:
        return null_grid, {"struct_weight": 0.0, "map_kind": "NULL", "best_ast": None, "best_gain_vs_null": 0.0, "best_called_ops": []}
    prog_scores = [z["score"] for z in cands]
    prog_ev = logsumexp_list(prog_scores) - math.log(len(cands))
    p_ws = softmax_list(prog_scores)
    prog_grid = [0.0] * 64
    for w, z in zip(p_ws, cands):
        # Always evaluate cleanly via AST when lib is given (or cache-free inline when requested)
        use_m64 = eval_mask64(z["ast"], lib) if lib is not None else z["m64"]
        g = mask64_predictive_grid(use_m64, z["probs"][0], z["probs"][1])
        for x in range(64):
            prog_grid[x] += w * g[x]
    s_ws = softmax_list([null_ev, prog_ev])
    grid = [clamp(s_ws[0] * null_grid[x] + s_ws[1] * prog_grid[x]) for x in range(64)]
    best = cands[0]
    return grid, {
        "inference_mode": "LEGACY_021_POST_SELECTED_BMA",
        "struct_weight": round(s_ws[1], 5),
        "map_kind": "PROGRAM" if s_ws[1] >= s_ws[0] else "NULL",
        "best_ast": best["ast"],
        "best_score": round(best["score"], 4),
        "best_gain_vs_null": round(best["score"] - null_ev, 4),
        "best_nodes": best["nodes"],
        "best_called_ops": ast_called_ops(best["ast"]),
        "best_prov": best["prov"],
    }


def predict_from_synth_calibrated(
    synth_res,
    obs,
    lib=None,
    override_cands=None,
    prequential_ev=None,
    force_exec_ast=True,
    version_pins=None,
    counter=None,
):
    """Section 6: Uncertainty-Calibrated Approximate Bayesian Program Inference.

    EXPLICIT CLASSIFICATION: Approximate inference over the searched program subspace
    (NOT exact full-program-space marginalization!).
    Combines:
      1) Multiplicity-corrected structural log-evidence (-log(max(1, evals_used)) instead of -log(len(top_k)))
      2) Leak-free prequential out-of-sample log-evidence when sequential batches exist (`prequential_ev`)
      3) Conservative hierarchical parameter shrinkage + unseen-combination epistemic dampening
      4) Independent local 2-axis regional expert alongside NULL and synthesized programs
      5) Cache-free live AST execution (`force_exec_ast=True`) for faithful causal interventions & inline checks
    """
    null_ev = synth_res["null_ev"]
    null_p = synth_res["null_p"]
    null_grid = [null_p] * 64
    cands = synth_res["top_candidates"] if override_cands is None else override_cands
    loc_grid, loc_ev = _fit_local_regional_expert(obs, alpha=2.0)

    if not cands:
        exps = [("NULL", null_ev, null_grid), ("LOCAL", loc_ev, loc_grid)]
        ws = softmax_list([e[1] for e in exps])
        grid = [clamp(ws[0] * null_grid[x] + ws[1] * loc_grid[x]) for x in range(64)]
        return grid, {
            "inference_mode": "APPROXIMATE_SEARCH_SUBSPACE_BMA_OOS_CALIBRATED",
            "struct_weight": round(ws[1], 5),
            "map_kind": "LOCAL" if ws[1] > ws[0] else "NULL",
            "best_ast": None,
            "best_gain_vs_null": 0.0,
            "best_called_ops": [],
        }

    # Sub-program BMA with temperature/structural uncertainty across top candidates
    prog_scores = [z["score"] for z in cands]
    n_searched = max(len(cands), int(synth_res.get("evals_used", len(cands))))
    # Multiplicity correction over searched hypotheses (fixes 021 winner's curse!)
    prog_ev_prior = logsumexp_list(prog_scores) - math.log(n_searched)
    p_ws = softmax_list(prog_scores)

    prog_grid = [0.0] * 64
    for w, z in zip(p_ws, cands):
        # Audit Item 8 fix: ALWAYS execute AST directly when force_exec_ast=True (never trust stale m64!)
        if force_exec_ast:
            use_m64 = eval_mask64(z["ast"], lib, version_pins=version_pins, counter=counter)
        else:
            use_m64 = z["m64"]
        fvars = ast_free_vars(z["ast"])
        g = mask64_predictive_grid(
            use_m64, z["probs"][0], z["probs"][1],
            obs_seen=obs, free_vars=fvars, p_base=null_p, dampen_unseen=True,
        )
        for x in range(64):
            prog_grid[x] += w * g[x]

    # Combine full multiplicity-corrected current marginal log-evidence with a leak-free OOS overfit damper!
    # Crucially, do NOT discard 75% of current n=40 evidence because of stale n=12 errors from an earlier AST;
    # instead apply multiplicity correction `-log(n_searched)` on current evidence plus an OOS penalty ONLY
    # when the policy's most recent out-of-sample batch underperformed NULL (guards against overfit without killing newly discovered laws!).
    ev_null = null_ev
    ev_loc = loc_ev
    ev_prog = prog_ev_prior
    if prequential_ev is not None and prequential_ev.get("last_batch_n", 0) >= 6:
        oos_delta = prequential_ev["last_batch_prog_ll_sum"] - prequential_ev["last_batch_null_ll_sum"]
        if oos_delta < 0.0:
            ev_prog += 0.5 * oos_delta
        loc_delta = prequential_ev["last_batch_local_ll_sum"] - prequential_ev["last_batch_null_ll_sum"]
        if loc_delta < 0.0:
            ev_loc += 0.5 * loc_delta

    exps = [("NULL", ev_null, null_grid), ("LOCAL", ev_loc, loc_grid), ("PROGRAM", ev_prog, prog_grid)]
    s_ws = softmax_list([e[1] for e in exps])
    grid = [clamp(sum(w * e[2][x] for w, e in zip(s_ws, exps))) for x in range(64)]
    map_idx = max(range(len(exps)), key=lambda i: s_ws[i])
    best = cands[0]
    return grid, {
        "inference_mode": "APPROXIMATE_SEARCH_SUBSPACE_BMA_OOS_CALIBRATED",
        "struct_weight": round(s_ws[2], 5),
        "local_weight": round(s_ws[1], 5),
        "null_weight": round(s_ws[0], 5),
        "map_kind": exps[map_idx][0],
        "best_ast": best["ast"],
        "best_score": round(best["score"], 4),
        "best_gain_vs_null": round(prog_ev_prior - null_ev, 4),
        "best_nodes": best["nodes"],
        "best_called_ops": ast_called_ops(best["ast"]),
        "best_prov": best["prov"],
    }


def extract_operators_single_world(
    best_cand,
    lib,
    world_idx,
    obs_val,
    provenance,
    min_intra_val_gain=0.03,
    obs_train=None,
):
    """Single-world subexpression extraction WITH independent intra-world holdout validation check!
    Records exact creation-time provenance (`single_world_subexpr_extract` or `multilayer_op_composition`).
    """
    if best_cand is None:
        return []
    best_ast = best_cand["ast"]
    # Validate best_cand strictly on held-out obs_val BEFORE extracting!
    if obs_val:
        _, null_p_tr = null_mll_and_prob(obs_train or obs_val, alpha=2.0)
        null_val_ll = eval_grid_log_loss([null_p_tr] * 64, obs_val)
        cand_val_ll = eval_mask64_val_log_loss(best_cand["m64"], best_cand["probs"], obs_val)
        val_gain = null_val_ll - cand_val_ll
        if val_gain < min_intra_val_gain:
            return []
    else:
        val_gain = 0.0

    registered = []
    subs = collect_subexpressions(best_ast, min_nodes=3, max_nodes=13)
    subs.sort(key=lambda a: (len(ast_called_ops(a)) > 0, ast_nodes(a)), reverse=True)
    for sub in subs:
        if sub[0] == "call" and all(a[0] == "x" for a in sub[2]):
            continue
        res = abstract_ast_to_operator(sub, lib)
        if res is None:
            continue
        body, arity, _, _ = res
        parents = ast_called_ops(body)
        gpath = "multilayer_op_composition" if parents else "single_world_subexpr_extract"
        ev = provenance.next_event(
            generator_path=gpath,
            world_idx=world_idx,
            n_obs=len(obs_train or []),
            eval_cost=best_cand["prov"]["eval_cost_at_creation"],
            parent_event_ids=[best_cand["prov"]["event_id"]],
            parent_ops=parents,
        )
        oid, status = lib.register(
            body,
            arity,
            generator_path=gpath,
            world_idx=world_idx,
            event_id=ev["event_id"],
            parent_event_ids=ev["parent_event_ids"],
            status="PROVISIONAL_OP",
            creation_obs=len(obs_train or []),
            creation_eval_cost=ev["eval_cost_at_creation"],
            validation_info={
                "world": world_idx,
                "stage": "intra_world_holdout",
                "val_gain_vs_null": round(val_gain, 5),
                "n_val_obs": len(obs_val),
                "passed_intra": True,
            },
        )
        if oid is not None:
            registered.append({
                "op_id": oid,
                "event": status,
                "event_id": ev["event_id"],
                "generator_path": gpath,
                "arity": arity,
                "level": lib.get_active(oid)["level"],
                "intra_val_gain": round(val_gain, 5),
            })
            if len(lib.order) >= 6:
                break
    return registered


def extract_operators_cross_world_au(
    cand1,
    cand2,
    lib,
    world_idx,
    obs_val,
    provenance,
    min_intra_val_gain=0.03,
    obs_train=None,
):
    """Genuine cross-world Plotkin anti-unification between ASTs discovered in two DISTINCT worlds!"""
    if cand1 is None or cand2 is None:
        return []
    if obs_val:
        _, null_p_tr = null_mll_and_prob(obs_train or obs_val, alpha=2.0)
        null_val_ll = eval_grid_log_loss([null_p_tr] * 64, obs_val)
        cand_val_ll = eval_mask64_val_log_loss(cand2["m64"], cand2["probs"], obs_val)
        val_gain = null_val_ll - cand_val_ll
        if val_gain < min_intra_val_gain:
            return []
    else:
        val_gain = 0.0

    au_cands = cross_world_anti_unify(cand1["ast"], cand2["ast"], lib)
    registered = []
    for body, arity, _, _, _ in au_cands:
        parents = ast_called_ops(body)
        ev = provenance.next_event(
            generator_path="cross_world_anti_unification",
            world_idx=world_idx,
            n_obs=len(obs_train or []),
            eval_cost=cand2["prov"]["eval_cost_at_creation"],
            parent_event_ids=[cand1["prov"]["event_id"], cand2["prov"]["event_id"]],
            parent_ops=parents,
        )
        oid, status = lib.register(
            body,
            arity,
            generator_path="cross_world_anti_unification",
            world_idx=world_idx,
            event_id=ev["event_id"],
            parent_event_ids=ev["parent_event_ids"],
            status="PROVISIONAL_OP",
            creation_obs=len(obs_train or []),
            creation_eval_cost=ev["eval_cost_at_creation"],
            validation_info={
                "world": world_idx,
                "stage": "cross_world_au_intra_holdout",
                "val_gain_vs_null": round(val_gain, 5),
                "n_val_obs": len(obs_val),
                "passed_intra": True,
            },
        )
        if oid is not None:
            registered.append({
                "op_id": oid,
                "event": status,
                "event_id": ev["event_id"],
                "generator_path": "cross_world_anti_unification",
                "arity": arity,
                "level": lib.get_active(oid)["level"],
                "intra_val_gain": round(val_gain, 5),
            })
            if len(lib.order) >= 6:
                break
    return registered


def build_random_macro_library(ref_lib, seed_key, provenance):
    """Build RANDOM-MACRO control library with exact same count & arity as `ref_lib`."""
    rng = random.Random(int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:16], 16))
    rlib = OperatorLibrary()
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
        pool = list(t2 if entry["arity"] == 2 else t3)
        rng.shuffle(pool)
        for cand in pool:
            ev = provenance.next_event("random_macro", entry["creation_world"], 0, 0)
            oid, st = rlib.register(
                cand, entry["arity"], generator_path="random_macro",
                world_idx=entry["creation_world"], event_id=ev["event_id"],
            )
            if oid is not None and st == "created":
                break
    return rlib
