"""Exp C: Genuine non-isomorphic counterexample revision, strict version management,
autonomous W1 recall vs pinned snapshot retention, and W4 4-case follow-up with
`ablate_revision_only` vs `ablate_all_library` for H-B-INQUIRY-022 (Sections 10, 11, 12).
"""
if __package__:
    from inquiry_014.policy import clamp
    from inquiry_022.dsl import (
        ALL64,
        _all_2ary_candidate_asts,
        _diverse_3ary_candidate_asts,
        abstract_ast_to_operator,
        ast_called_ops,
        ast_free_vars,
        ast_nodes,
        eval_mask64,
        op_truth_table_int,
    )
    from inquiry_022.synth import (
        eval_mask64_val_log_loss,
        mask64_predictive_grid,
        new_cost_ledger,
        null_mll_and_prob,
        predict_from_synth_calibrated,
        score_mask64_calibrated,
        synthesize_programs,
    )
else:
    import prior014
    import dsl as dsl_mod
    import synth as syn_mod
    clamp = prior014.clamp
    (
        ALL64, _all_2ary_candidate_asts, _diverse_3ary_candidate_asts, abstract_ast_to_operator,
        ast_called_ops, ast_free_vars, ast_nodes, eval_mask64, op_truth_table_int,
    ) = (
        dsl_mod.ALL64, dsl_mod._all_2ary_candidate_asts, dsl_mod._diverse_3ary_candidate_asts,
        dsl_mod.abstract_ast_to_operator, dsl_mod.ast_called_ops, dsl_mod.ast_free_vars,
        dsl_mod.ast_nodes, dsl_mod.eval_mask64, dsl_mod.op_truth_table_int,
    )
    (
        eval_mask64_val_log_loss, mask64_predictive_grid, new_cost_ledger,
        null_mll_and_prob, predict_from_synth_calibrated, score_mask64_calibrated,
        synthesize_programs,
    ) = (
        syn_mod.eval_mask64_val_log_loss, syn_mod.mask64_predictive_grid, syn_mod.new_cost_ledger,
        syn_mod.null_mll_and_prob, syn_mod.predict_from_synth_calibrated, syn_mod.score_mask64_calibrated,
        syn_mod.synthesize_programs,
    )


def _is_program_non_equiv(m1, m2):
    return m1 != m2 and m1 != (ALL64 ^ m2)


def _fit_and_eval_strategy(ast, lib_obj, tr_obs, val_obs, full_obs, version_pins=None):
    m64 = eval_mask64(ast, lib_obj, version_pins=version_pins)
    sc_tr, _, _, pr_tr = score_mask64_calibrated(m64, tr_obs, ast_nodes(ast), complexity_pen=0.35, alpha=2.0)
    val_ll = eval_mask64_val_log_loss(m64, pr_tr, val_obs) if val_obs else 0.0
    sc_full, _, _, pr_full = score_mask64_calibrated(m64, full_obs, ast_nodes(ast), complexity_pen=0.35, alpha=2.0)
    return {
        "ast": ast,
        "m64": m64,
        "val_ll": val_ll,
        "tr_score": sc_tr,
        "full_score": sc_full,
        "probs": pr_full,
        "nodes": ast_nodes(ast),
        "version_pins": dict(version_pins) if version_pins is not None else lib_obj.current_version_pins(),
    }


def compete_revision_strategies(locked_prog, w3_obs_all, lib, budget, provenance):
    """Section 10: Compete all 6 revision strategies on sequential counterexample batches using
    independent chronological holdout validation (train on first 70% of post-CE obs, select on last 30%).
    """
    n = len(w3_obs_all)
    cut = max(14, int(n * 0.70))
    tr_obs = w3_obs_all[:cut]
    val_obs = w3_obs_all[cut:]
    _, p_base = null_mll_and_prob(w3_obs_all, alpha=2.0)
    base_ast = locked_prog["ast"]
    base_pins = locked_prog["version_pins"]
    base_m64 = eval_mask64(base_ast, lib, version_pins=base_pins)

    # 1. keep_existing
    s_keep = _fit_and_eval_strategy(base_ast, lib, tr_obs, val_obs, w3_obs_all, version_pins=base_pins)
    s_keep["strategy"] = "keep_existing"
    s_keep["lib"] = lib.copy()
    s_keep["genuine_non_equiv"] = False

    # 2. full_resynthesis (no lock to old program, same budget, fresh primitives + lib)
    res_full = synthesize_programs(
        tr_obs, lib, budget, world_idx=3, provenance=provenance,
        use_lib_ops=True, allow_residual_template=True, allocation_mode="adaptive",
    )
    if res_full["best"] is not None:
        s_full = _fit_and_eval_strategy(res_full["best"]["ast"], lib, tr_obs, val_obs, w3_obs_all)
    else:
        s_full = dict(s_keep)
    s_full["strategy"] = "full_resynthesis"
    s_full["lib"] = lib.copy()
    s_full["genuine_non_equiv"] = _is_program_non_equiv(s_full["m64"], base_m64)

    # 3. local_scope_patch: if(cond, patch_expr, base_ast) + 2-level nested exception support
    cond_pool = [("x", i) for i in range(6)] + [("not", ("x", i)) for i in range(6)]
    for i in range(6):
        for j in range(i + 1, 6):
            cond_pool.append(("and", ("x", i), ("x", j)))
            cond_pool.append(("and", ("not", ("x", i)), ("x", j)))
            cond_pool.append(("and", ("x", i), ("not", ("x", j))))
    patch_pool = [("const", 0), ("const", 1), ("not", base_ast)] + [("x", i) for i in range(6)]
    for i in range(6):
        for j in range(i + 1, 6):
            patch_pool.append(("and", ("x", i), ("x", j)))

    best_patch = None
    # Single-exception local patches
    top_single_patches = []
    for cond in cond_pool:
        cm = eval_mask64(cond, lib)
        exc_obs = [(x, y) for x, y in tr_obs if ((cm >> x) & 1)]
        if len(exc_obs) < 2:
            continue
        # Quickly pick top-2 patch_expr on exc_obs
        scored_p = []
        for pe in patch_pool:
            pm = eval_mask64(pe, lib, version_pins=base_pins)
            acc = sum(1 for x, y in exc_obs if ((pm >> x) & 1) == y) / len(exc_obs)
            scored_p.append((acc - 0.015 * ast_nodes(pe), pe))
        scored_p.sort(key=lambda z: -z[0])
        for _, pe in scored_p[:2]:
            cand_ast = ("if", cond, pe, base_ast)
            cand_m = eval_mask64(cand_ast, lib, version_pins=base_pins)
            if not _is_program_non_equiv(cand_m, base_m64):
                continue
            sc_tr, _, _, pr_tr = score_mask64_calibrated(cand_m, tr_obs, ast_nodes(cand_ast), complexity_pen=0.25, alpha=2.0)
            top_single_patches.append((sc_tr, cand_ast))

    top_single_patches.sort(key=lambda z: -z[0])
    local_cands = [ast for _, ast in top_single_patches[:10]]
    # Also try 2-exception nested patch on top-3 single patches (for ce_multi_exception!)
    for _, p1_ast in top_single_patches[:3]:
        for cond2 in cond_pool[:24]:
            cm2 = eval_mask64(cond2, lib)
            exc2 = [(x, y) for x, y in tr_obs if ((cm2 >> x) & 1)]
            if len(exc2) < 2:
                continue
            for pe2 in (("const", 0), ("const", 1)):
                c2 = ("if", cond2, pe2, p1_ast)
                local_cands.append(c2)

    for cand_ast in local_cands:
        ev = _fit_and_eval_strategy(cand_ast, lib, tr_obs, val_obs, w3_obs_all, version_pins=base_pins)
        if not _is_program_non_equiv(ev["m64"], base_m64):
            continue
        if best_patch is None or (ev["val_ll"] + 0.008 * ev["nodes"]) < (best_patch["val_ll"] + 0.008 * best_patch["nodes"]):
            best_patch = ev

    if best_patch is not None:
        s_patch = best_patch
        s_patch["strategy"] = "local_scope_patch"
        s_patch["lib"] = lib.copy()
        s_patch["genuine_non_equiv"] = True
    else:
        s_patch = None

    # 4. arg_remapping: remap arguments inside top-level ("call", oid, args)
    s_remap = None
    if base_ast[0] == "call":
        oid, args = base_ast[1], base_ast[2]
        for s_idx in range(len(args)):
            for r in range(6):
                na = list(args)
                na[s_idx] = ("x", r)
                cand_ast = ("call", oid, tuple(na))
                cand_m = eval_mask64(cand_ast, lib, version_pins=base_pins)
                if not _is_program_non_equiv(cand_m, base_m64):
                    continue
                ev = _fit_and_eval_strategy(cand_ast, lib, tr_obs, val_obs, w3_obs_all, version_pins=base_pins)
                if s_remap is None or ev["val_ll"] < s_remap["val_ll"]:
                    s_remap = ev
        if s_remap is not None:
            s_remap["strategy"] = "arg_remapping"
            s_remap["lib"] = lib.copy()
            s_remap["genuine_non_equiv"] = True

    # 5. sub_op_body_revision: GENUINELY revise body of called OP_k to a strictly non-equivalent v2!
    s_oprev = None
    called = ast_called_ops(base_ast)
    if called:
        target_oid = called[0]
        orig_entry = lib.get_active(target_oid)
        arity = orig_entry["arity"]
        body_cands = _all_2ary_candidate_asts() if arity == 2 else _diverse_3ary_candidate_asts()
        for new_body in body_cands:
            lib_try = lib.copy()
            ev_meta = provenance.next_event("sub_op_body_revision", 3, len(tr_obs), 0, parent_ops=[target_oid])
            new_v, st = lib_try.revise_operator(target_oid, new_body, world_idx=3, generator_path="sub_op_body_revision", event_id=ev_meta["event_id"])
            if new_v is None:
                continue  # Strictly rejects equivalent/trivial AST!
            new_pins = lib_try.current_version_pins()
            ev = _fit_and_eval_strategy(base_ast, lib_try, tr_obs, val_obs, w3_obs_all, version_pins=new_pins)
            if not _is_program_non_equiv(ev["m64"], base_m64):
                continue
            ev["revised_op_id"] = target_oid
            ev["revised_op_new_version"] = new_v
            ev["revised_op_old_tt"] = orig_entry["truth_table"]
            ev["revised_op_new_tt"] = lib_try.get_active(target_oid)["truth_table"]
            ev["lib"] = lib_try
            if s_oprev is None or ev["val_ll"] < s_oprev["val_ll"]:
                s_oprev = ev
        if s_oprev is not None:
            s_oprev["strategy"] = "sub_op_body_revision"
            s_oprev["genuine_non_equiv"] = True

    # 6. sub_op_recombine: keep OP_k@v1 intact and recombine into new outer AST with raw vars/and/if
    s_recomb = None
    if called:
        oid = called[0]
        for i in range(6):
            for op_c in (
                ("and", base_ast, ("x", i)),
                ("and", base_ast, ("not", ("x", i))),
                ("not", ("and", ("not", base_ast), ("not", ("x", i)))),
            ):
                cm = eval_mask64(op_c, lib, version_pins=base_pins)
                if not _is_program_non_equiv(cm, base_m64):
                    continue
                ev = _fit_and_eval_strategy(op_c, lib, tr_obs, val_obs, w3_obs_all, version_pins=base_pins)
                if s_recomb is None or ev["val_ll"] < s_recomb["val_ll"]:
                    s_recomb = ev
        if s_recomb is not None:
            s_recomb["strategy"] = "sub_op_recombine"
            s_recomb["lib"] = lib.copy()
            s_recomb["genuine_non_equiv"] = True

    # Compete all valid candidates strictly by held-out validation LL + small complexity regularizer
    # Order structured local/op-body revisions before blind full_resynthesis on exact objective ties
    competitors = [c for c in (s_keep, s_oprev, s_patch, s_remap, s_recomb, s_full) if c is not None]
    keep_obj = s_keep["val_ll"] + 0.004 * s_keep["nodes"]

    def _obj(c):
        return c["val_ll"] + 0.004 * c["nodes"]

    best_non_keep = min([c for c in competitors if c["strategy"] != "keep_existing"], key=_obj)
    if _obj(best_non_keep) + 0.03 <= keep_obj:
        winner = best_non_keep
    else:
        winner = s_keep

    # Build final predictive grids for unrevised, full_resynthesis, and winner
    g_unrev = mask64_predictive_grid(s_keep["m64"], s_keep["probs"][0], s_keep["probs"][1], w3_obs_all, ast_free_vars(s_keep["ast"]), p_base, True)
    g_full = mask64_predictive_grid(s_full["m64"], s_full["probs"][0], s_full["probs"][1], w3_obs_all, ast_free_vars(s_full["ast"]), p_base, True)
    g_win = mask64_predictive_grid(winner["m64"], winner["probs"][0], winner["probs"][1], w3_obs_all, ast_free_vars(winner["ast"]), p_base, True)

    return {
        "winner": winner,
        "unrevised": s_keep,
        "full_resynth": s_full,
        "all_val_lls": {c["strategy"]: round(c["val_ll"], 5) for c in competitors},
        "grid_unrevised": g_unrev,
        "grid_full_resynth": g_full,
        "grid_winner": g_win,
    }


def autonomous_w1_recall(w1_recall_obs, w1_pinned_prog, w3_winner, lib_after_w3, budget, provenance):
    """Section 12: Given fresh small W1 live observations (NO hint which version belongs to W1!),
    autonomously select among {v1_pinned_prog, w3_revised_prog, fresh_synth} via chronological OOS validation!
    """
    cut = max(8, int(len(w1_recall_obs) * 0.65))
    tr, val = w1_recall_obs[:cut], w1_recall_obs[cut:]
    _, p_base = null_mll_and_prob(w1_recall_obs, alpha=2.0)

    cands = []
    # Candidate A: frozen v1 program
    c_v1 = _fit_and_eval_strategy(w1_pinned_prog["ast"], lib_after_w3, tr, val, w1_recall_obs, version_pins=w1_pinned_prog["version_pins"])
    c_v1["choice"] = "v1_pinned"
    cands.append(c_v1)

    # Candidate B: W3 revised program
    c_v2 = _fit_and_eval_strategy(w3_winner["ast"], lib_after_w3, tr, val, w1_recall_obs, version_pins=w3_winner["version_pins"])
    c_v2["choice"] = "w3_revised"
    cands.append(c_v2)

    # Candidate C: fresh primitive synthesis
    s_fresh = synthesize_programs(tr, None, budget, world_idx=1, provenance=provenance, use_lib_ops=False, allow_residual_template=False, allocation_mode="primitive_only")
    if s_fresh["best"] is not None:
        c_fr = _fit_and_eval_strategy(s_fresh["best"]["ast"], lib_after_w3, tr, val, w1_recall_obs, version_pins={})
        c_fr["choice"] = "fresh_synth"
        cands.append(c_fr)

    best = min(cands, key=lambda c: c["val_ll"] + 0.005 * c["nodes"])
    grid = mask64_predictive_grid(best["m64"], best["probs"][0], best["probs"][1], w1_recall_obs, ast_free_vars(best["ast"]), p_base, True)
    return grid, best["choice"], {c["choice"]: round(c["val_ll"], 5) for c in cands}


def run_w4_with_revision_ablations(w4_obs, lib_pre_rev, lib_post_rev, revised_prog_ast, budget, provenance):
    """Section 12: Run W4 with:
      1) Full post-revision library (including any revised operator v2 or revised macro!)
      2) `ablate_revision_only`: ONLY removes the revised structure / v2 version (retains all pre-revision v1 ops!)
      3) `ablate_all_library` (`FIXED-BASE-NO-TEMPLATE`): removes entire library!
    """
    # If W3 produced a genuine revised structure (like a local_scope_patch), register it as a reusable 3-ary operator
    # ONLY inside `lib_post_rev` (NEVER in `lib_pre_rev`!), so W4 can genuinely test `ablate_revision_only`!
    lib_with_rev = lib_post_rev.copy()
    if revised_prog_ast is not None:
        abs_res = abstract_ast_to_operator(revised_prog_ast, lib_with_rev)
        if abs_res is not None:
            body, arity, _, _ = abs_res
            ev = provenance.next_event("revised_structure_register", 3, 0, 0)
            oid_r, st_r = lib_with_rev.register(body, arity, generator_path="revised_structure_register", world_idx=3, event_id=ev["event_id"], status="REVISED_OP")
            if oid_r is not None and oid_r in lib_with_rev.order:
                # Prioritize the newly revised structure in active search order without dropping v1 ops
                lib_with_rev.order.remove(oid_r)
                lib_with_rev.order.insert(0, oid_r)

    s_full = synthesize_programs(w4_obs, lib_with_rev, budget, world_idx=4, provenance=provenance, use_lib_ops=True, allow_residual_template=True, allocation_mode="adaptive")
    g_full, m_full = predict_from_synth_calibrated(s_full, w4_obs, lib=lib_with_rev)

    # Also test direct version-aware recall of v1 vs v2 ops if operator was revised!
    s_ablate_rev = synthesize_programs(w4_obs, lib_pre_rev, budget, world_idx=4, provenance=provenance, use_lib_ops=True, allow_residual_template=True, allocation_mode="adaptive")
    g_ablate_rev, m_ablate_rev = predict_from_synth_calibrated(s_ablate_rev, w4_obs, lib=lib_pre_rev)

    s_ablate_all = synthesize_programs(w4_obs, None, budget, world_idx=4, provenance=provenance, use_lib_ops=False, allow_residual_template=False, allocation_mode="primitive_only")
    g_ablate_all, m_ablate_all = predict_from_synth_calibrated(s_ablate_all, w4_obs, lib=None)

    return {
        "grid_with_revision": g_full,
        "grid_ablate_revision_only": g_ablate_rev,
        "grid_ablate_all_library": g_ablate_all,
        "called_with_revision": m_full.get("best_called_ops", []),
        "called_ablate_revision_only": m_ablate_rev.get("best_called_ops", []),
    }
