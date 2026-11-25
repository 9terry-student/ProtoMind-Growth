"""Worker core orchestrating all 9 causal controls, 4 operator interventions, Exp C genealogy revision,
and temporal rollout synthesis for H-B-INQUIRY-021.
"""
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time

if __package__:
    from inquiry_010.core import logprob
    from inquiry_014.policy import clamp
    from inquiry_019.invariant import observed_effect_spread
    from inquiry_020.inference import build_normalized_bindings, evaluate_coherent_bindings, logsumexp_list, softmax_list
    from inquiry_021.dsl import (
        OperatorLibrary,
        apply_sham_rewrite,
        ast_called_ops,
        ast_nodes,
        ast_to_list,
        build_non_equivalent_replacement,
        eval_mask64,
        inline_ast,
    )
    from inquiry_021.synth import (
        build_random_macro_library,
        extract_and_register_operators,
        local_counterexample_revision,
        mask64_predictive_grid,
        predict_from_synth,
        score_mask64,
        synthesize_programs,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import prior
    import prior014
    import invariant019 as inv19
    import inference020 as inf20
    import dsl as dsl_mod
    import synth as syn_mod
    logprob = prior.logprob
    clamp = prior014.clamp
    observed_effect_spread = inv19.observed_effect_spread
    build_normalized_bindings, evaluate_coherent_bindings, logsumexp_list, softmax_list = (
        inf20.build_normalized_bindings, inf20.evaluate_coherent_bindings,
        inf20.logsumexp_list, inf20.softmax_list,
    )
    (
        OperatorLibrary, apply_sham_rewrite, ast_called_ops, ast_nodes, ast_to_list,
        build_non_equivalent_replacement, eval_mask64, inline_ast,
    ) = (
        dsl_mod.OperatorLibrary, dsl_mod.apply_sham_rewrite, dsl_mod.ast_called_ops,
        dsl_mod.ast_nodes, dsl_mod.ast_to_list, dsl_mod.build_non_equivalent_replacement,
        dsl_mod.eval_mask64, dsl_mod.inline_ast,
    )
    (
        build_random_macro_library, extract_and_register_operators, local_counterexample_revision,
        mask64_predictive_grid, predict_from_synth, score_mask64, synthesize_programs,
    ) = (
        syn_mod.build_random_macro_library, syn_mod.extract_and_register_operators,
        syn_mod.local_counterexample_revision, syn_mod.mask64_predictive_grid,
        syn_mod.predict_from_synth, syn_mod.score_mask64, syn_mod.synthesize_programs,
    )


def _learn_3ary_raw_table(obs, world_idx):
    """Learn best 3-raw-axis count table for STRONG-HIERARCHICAL (020 baseline without operator synthesis)."""
    best = None
    for a in range(6):
        for b in range(a + 1, 6):
            for c in range(b + 1, 6):
                counts = [[0, 0] for _ in range(8)]
                for x, y in obs:
                    idx = (((x >> a) & 1) << 2) | (((x >> b) & 1) << 1) | ((x >> c) & 1)
                    counts[idx][0] += 1
                    counts[idx][1] += int(y)
                mll = sum(
                    math.lgamma(o + 0.5) + math.lgamma(n - o + 0.5) - math.lgamma(n + 1.0) - math.log(math.pi)
                    for n, o in counts if n > 0
                )
                if best is None or mll > best[0]:
                    best = (mll, (a, b, c), counts)
    return {
        "rid": f"HR_W{world_idx}",
        "world_idx": world_idx,
        "arity": 3,
        "axes": best[1],
        "counts": best[2],
    }


def _predict_strong_hierarchical(obs, prev_tables):
    """020 STRONG-HIERARCHICAL baseline: learnable-alignment continuous shrinkage pooling over raw 3-axis tables."""
    if not obs:
        return [0.5] * 64, {"struct_weight": 0.0, "map_kind": "NULL"}
    n_obs = len(obs)
    o_obs = sum(y for _, y in obs)
    null_ev = math.lgamma(o_obs + 0.5) + math.lgamma(n_obs - o_obs + 0.5) - math.lgamma(n_obs + 1.0) - math.log(math.pi)
    null_grid = [clamp((o_obs + 0.5) / (n_obs + 1.0))] * 64

    # Local best 3-axis table
    best_loc = _learn_3ary_raw_table(obs, 3)
    a, b, c = best_loc["axes"]
    loc_counts = best_loc["counts"]
    loc_ev = sum(
        math.lgamma(o + 0.5) + math.lgamma(n - o + 0.5) - math.lgamma(n + 1.0) - math.log(math.pi)
        for n, o in loc_counts if n > 0
    ) - math.log(20.0)
    loc_grid = [
        clamp((loc_counts[(((x >> a) & 1) << 2) | (((x >> b) & 1) << 1) | ((x >> c) & 1)][1] + 0.5) /
              (loc_counts[(((x >> a) & 1) << 2) | (((x >> b) & 1) << 1) | ((x >> c) & 1)][0] + 1.0))
        for x in range(64)
    ]

    # Hierarchical aligned pooling from W1/W2 tables onto top-2 local raw axes as concepts
    cvecs = {"W3_C0": [(x >> a) & 1 for x in range(64)], "W3_C1": [(x >> b) & 1 for x in range(64)]}
    invs = [
        {
            "iid": f"H{i}",
            "origin_type": "SINGLE_SOURCE_PROVISIONAL",
            "arity": 3,
            "alignments": [{"weight": 1.0, "pooled_counts": pt["counts"]}],
        }
        for i, pt in enumerate(prev_tables)
        if observed_effect_spread(pt["counts"]) >= 0.35
    ]
    bds, _ = build_normalized_bindings(
        invs, [(1.0, cvecs, False)], shrinkage_grid=(0.2, 0.5, 1.0), max_bindings_cap=600,
    ) if invs else ([], {})
    ev_h = evaluate_coherent_bindings(bds, obs) if bds else None

    exps = [("NULL", null_ev, null_grid), ("LOCAL_3TBL", loc_ev, loc_grid)]
    if ev_h is not None:
        exps.append(("HIER_POOL", ev_h["marg_log_ev"], ev_h["grid"]))
    ws = softmax_list([e[1] for e in exps])
    grid = [clamp(sum(w * e[2][x] for w, e in zip(ws, exps))) for x in range(64)]
    map_idx = max(range(len(exps)), key=lambda i: ws[i])
    return grid, {"struct_weight": round(1.0 - ws[0], 5), "map_kind": exps[map_idx][0]}


class Session21:
    """Worker RPC session running all 9 policies, 4 causal operator interventions, Exp C genealogy, and temporal eval."""

    def __init__(self):
        self.c = None
        self.ident = ""
        self.lib_growth = OperatorLibrary()
        self.lib_compress = OperatorLibrary()
        self.lib_no_reuse = OperatorLibrary()
        self.lib_random = None
        self.hier_tables = []
        self.w1_snapshot_prog = None  # Frozen W1 program + version pin for Exp C retention test
        self.w1_obs_saved = []
        self.w3_obs = []
        self.w3_lib_growth_synth = None
        self.w3_unrevised_ast = None
        self.w3_unrevised_grid = None
        self.policy_evals_total = {}
        self.discovery_trace = []

    def init(self, config, ident):
        self.c = config
        self.ident = ident
        self.policy_evals_total = {p: 0 for p in config["policies"]}
        return {"ok": True}

    def learn_discovery_world(self, world_idx, obs, sealed_xs=None):
        """Process W1 or W2: fit programs, extract/register operators (Paths A/B/C), track compression."""
        obs_t = [(int(x), int(y)) for x, y in obs]
        if world_idx == 1:
            self.w1_obs_saved = list(obs_t)

        # Learn hierarchical table for STRONG-HIERARCHICAL
        self.hier_tables.append(_learn_3ary_raw_table(obs_t, world_idx))

        # LIBRARY-GROWTH synthesis (uses current active library on W2 so Level-2 operators can emerge!)
        res_lg = synthesize_programs(
            obs_t, self.lib_growth, self.c["synth_budget_base"],
            use_lib_ops=True, allow_ce_repair=True, ce_rounds=1,
        )
        self.policy_evals_total["LIBRARY-GROWTH"] += res_lg["evals_used"]
        grid_lg, meta_lg = predict_from_synth(res_lg, self.lib_growth)

        # Extract & register operators on LIBRARY-GROWTH (Paths A/B/C)
        reg_events = extract_and_register_operators(
            meta_lg["best_ast"],
            self.lib_growth,
            world_idx=world_idx,
            n_obs=len(obs_t),
            min_gain_vs_null=self.c["op_promotion_min_log_gain"],
            gain_vs_null=meta_lg["best_gain_vs_null"],
        )

        # Save frozen W1 program with snapshot version pinning for Exp C retention check
        if world_idx == 1 and meta_lg["best_ast"] is not None:
            self.w1_snapshot_prog = {
                "ast": meta_lg["best_ast"],
                "lib_snapshot": self.lib_growth.copy(),
                "probs": res_lg["best"][4],
            }

        # COMPRESSION-ONLY & NO-OPERATOR-REUSE get identical operator libraries after W1/W2 (but blocked on W3!)
        self.lib_compress = self.lib_growth.copy()
        self.lib_no_reuse = self.lib_growth.copy()

        # After W2, build matched RANDOM-MACRO library (exact same operator count & arity!)
        if world_idx == 2:
            self.lib_random = build_random_macro_library(self.lib_growth, f"{self.ident}/rand-macro")

        # Compression comparison: AST nodes with library vs fully inlined nodes
        best_ast = meta_lg["best_ast"]
        n_ast = ast_nodes(best_ast) if best_ast else 0
        n_inl = ast_nodes(inline_ast(best_ast, self.lib_growth)) if best_ast else 0

        rec = {
            "world_idx": world_idx,
            "evals_used": res_lg["evals_used"],
            "best_gain_vs_null": meta_lg["best_gain_vs_null"],
            "best_ast_nodes": n_ast,
            "best_inline_nodes": n_inl,
            "registered_events": reg_events,
            "active_library": self.lib_growth.summary(),
        }
        if sealed_xs is not None:
            rec["w1_initial_sealed_preds"] = [round(grid_lg[x], 6) for x in sealed_xs]
        self.discovery_trace.append(rec)
        return rec

    def observe_and_lock_w3(self, batch_obs, sealed_xs, is_final=False):
        for x, y in batch_obs:
            self.w3_obs.append((int(x), int(y)))
        obs = self.w3_obs
        b_base = self.c["synth_budget_base"]
        b_large = self.c["synth_budget_large"]

        # 1. FIXED-BASE (no library, base budget)
        s_fb = synthesize_programs(obs, None, b_base, use_lib_ops=False, allow_ce_repair=False)
        g_fb, m_fb = predict_from_synth(s_fb, None)

        # 2. FIXED-LARGE (no library, 3x budget & deeper)
        s_fl = synthesize_programs(obs, None, b_large, use_lib_ops=False, allow_ce_repair=False)
        g_fl, m_fl = predict_from_synth(s_fl, None)

        # 3. LIBRARY-GROWTH (active invented library, SAME base budget as FIXED-BASE!)
        s_lg = synthesize_programs(obs, self.lib_growth, b_base, use_lib_ops=True, allow_ce_repair=True, ce_rounds=1)
        g_lg, m_lg = predict_from_synth(s_lg, self.lib_growth)

        # 4. COMPRESSION-ONLY (has compressed library for storage, FORBIDDEN in W3 synthesis -> same as FIXED-BASE!)
        s_co = synthesize_programs(obs, self.lib_compress, b_base, use_lib_ops=False, allow_ce_repair=False)
        g_co, m_co = predict_from_synth(s_co, None)

        # 5. NO-OPERATOR-REUSE (allows W1/W2 ops + local CE repair, blocks calling ops in W3 synthesis!)
        s_nr = synthesize_programs(obs, self.lib_no_reuse, b_base, use_lib_ops=False, allow_ce_repair=True, ce_rounds=1)
        g_nr, m_nr = predict_from_synth(s_nr, None)

        # 6. INLINE-EQUIVALENT (exact inline expansion of LIBRARY-GROWTH's top programs into pure {x,not,and,if}!)
        inlined_cands = [
            (sc, inline_ast(ast, self.lib_growth), m64, rmll, pr, sz)
            for sc, ast, m64, rmll, pr, sz in s_lg["top_candidates"]
        ]
        g_ie, m_ie = predict_from_synth(s_lg, None, override_ast_list=inlined_cands)

        # 7. RANDOM-MACRO (same base budget, same # and arity of random macros!)
        s_rm = synthesize_programs(obs, self.lib_random, b_base, use_lib_ops=True, allow_ce_repair=True, ce_rounds=1)
        g_rm, m_rm = predict_from_synth(s_rm, self.lib_random)

        # 8. STRONG-PROGRAM-SYNTHESIS (3x budget + 2-round CE repair, NO cross-world library!)
        s_sp = synthesize_programs(obs, None, b_large, use_lib_ops=False, allow_ce_repair=True, ce_rounds=2)
        g_sp, m_sp = predict_from_synth(s_sp, None)

        # 9. STRONG-HIERARCHICAL (020 continuous shrinkage count-table baseline)
        g_sh, m_sh = _predict_strong_hierarchical(obs, self.hier_tables)

        if is_final:
            self.w3_lib_growth_synth = s_lg
            # Promote operators that were genuinely reused in W3 with independent log-gain >= threshold!
            promoted_ops = []
            called_in_best = m_lg["best_called_ops"]
            best_gain_vs_nr = m_lg["best_score"] - (m_nr["best_score"] if m_nr["best_ast"] else s_nr["null_ev"])
            for oid in called_in_best:
                ex = self.lib_growth.get_active(oid)
                # Independent promotion: requires non-null gain vs null AND reuse across >= 2 distinct worlds!
                n_worlds = len(set(ex["reuse_worlds"]) | {3})
                if (
                    m_lg["best_gain_vs_null"] >= self.c["op_promotion_min_log_gain"]
                    and n_worlds >= self.c["op_promotion_min_reuse_worlds"]
                ):
                    self.lib_growth.promote(oid, world_idx=3, log_gain=m_lg["best_gain_vs_null"])
                    promoted_ops.append(oid)

            # Register any newly formed Level>=2 composite operator from W3 for genealogy tracking
            extract_and_register_operators(
                m_lg["best_ast"], self.lib_growth, world_idx=3, n_obs=len(obs),
                min_gain_vs_null=self.c["op_promotion_min_log_gain"], gain_vs_null=m_lg["best_gain_vs_null"],
            )

            # ---- 4 CAUSAL INTERVENTIONS ON ACTUALLY REFERENCED OPERATORS (Section 8) ----
            interventions = self._run_causal_interventions(s_lg, m_lg, sealed_xs)
        else:
            promoted_ops = []
            interventions = None

        eval_counts = {
            "FIXED-BASE": s_fb["evals_used"],
            "FIXED-LARGE": s_fl["evals_used"],
            "LIBRARY-GROWTH": s_lg["evals_used"],
            "COMPRESSION-ONLY": s_co["evals_used"],
            "INLINE-EQUIVALENT": s_lg["evals_used"],
            "NO-OPERATOR-REUSE": s_nr["evals_used"],
            "RANDOM-MACRO": s_rm["evals_used"],
            "STRONG-PROGRAM-SYNTHESIS": s_sp["evals_used"],
            "STRONG-HIERARCHICAL": 0,
        }
        if is_final:
            for k, v in eval_counts.items():
                self.policy_evals_total[k] += v

        def _pack(grid, meta, s_res=None, extra=None):
            d = {
                "sealed_preds": [round(grid[x], 6) for x in sealed_xs],
                "struct_weight": meta["struct_weight"],
                "map_kind": meta["map_kind"],
                "evals_used": s_res["evals_used"] if s_res else 0,
                "dedup_pruned": s_res["dedup_pruned"] if s_res else 0,
                "max_depth_reached": s_res["max_depth_reached"] if s_res else 0,
            }
            if meta.get("best_ast") is not None:
                d["best_nodes"] = meta["best_nodes"]
                d["best_called_ops"] = meta["best_called_ops"]
                d["best_gain_vs_null"] = meta["best_gain_vs_null"]
                if s_res is not None and extra and extra.get("inline_nodes") is not None:
                    d["best_inline_nodes"] = extra["inline_nodes"]
            if extra:
                d.update({k: v for k, v in extra.items() if k != "inline_nodes"})
            return d

        lg_inl_n = ast_nodes(inline_ast(m_lg["best_ast"], self.lib_growth)) if m_lg.get("best_ast") else 0
        return {
            "policies": {
                "FIXED-BASE": _pack(g_fb, m_fb, s_fb),
                "FIXED-LARGE": _pack(g_fl, m_fl, s_fl),
                "LIBRARY-GROWTH": _pack(g_lg, m_lg, s_lg, extra={
                    "inline_nodes": lg_inl_n,
                    "promoted_ops": promoted_ops,
                    "interventions": interventions,
                    "active_library": self.lib_growth.summary() if is_final else None,
                }),
                "COMPRESSION-ONLY": _pack(g_co, m_co, s_co),
                "INLINE-EQUIVALENT": _pack(g_ie, m_ie, s_lg),
                "NO-OPERATOR-REUSE": _pack(g_nr, m_nr, s_nr),
                "RANDOM-MACRO": _pack(g_rm, m_rm, s_rm),
                "STRONG-PROGRAM-SYNTHESIS": _pack(g_sp, m_sp, s_sp),
                "STRONG-HIERARCHICAL": _pack(g_sh, m_sh, None),
            }
        }

    def _run_causal_interventions(self, s_lg, m_lg, sealed_xs):
        """Run all 4 mandatory causal interventions (Section 8) on actually referenced operators in W3."""
        called = m_lg.get("best_called_ops", [])
        if not called:
            return {"referenced_ops": [], "ran": False}

        # Pick primary referenced operator in best W3 program
        target_oid = called[0]
        orig_grid, _ = predict_from_synth(s_lg, self.lib_growth)

        # 1. Readout Use Blocking (`block_use`): drop all candidates calling target_oid from readout BMA
        non_calling = [z for z in s_lg["top_candidates"] if target_oid not in ast_called_ops(z[1])]
        g_block, _ = predict_from_synth(s_lg, self.lib_growth, override_ast_list=non_calling)

        # 2. Non-Equivalent Content Substitution (`non_equiv_sub`)
        lib_sub = self.lib_growth.copy()
        orig_entry = lib_sub.get_active(target_oid)
        repl_ast, repl_hd = build_non_equivalent_replacement(orig_entry, lib_sub, min_hamming=self.c["op_min_non_equiv_hamming"])
        lib_sub.active[target_oid]["ast"] = repl_ast
        g_sub, _ = predict_from_synth(s_lg, lib_sub)

        # 3. Original Restoration (`restore_orig`)
        lib_sub.active[target_oid]["ast"] = self.lib_growth.get_active(target_oid)["ast"]
        g_rest, _ = predict_from_synth(s_lg, lib_sub)

        # 4. Sham Rewrite (`not(not(body))`) & Inline Equivalence
        lib_sham = self.lib_growth.copy()
        lib_sham.active[target_oid]["ast"] = apply_sham_rewrite(lib_sham.get_active(target_oid))
        g_sham, _ = predict_from_synth(s_lg, lib_sham)

        inlined_cands = [
            (sc, inline_ast(ast, self.lib_growth), m64, rmll, pr, sz)
            for sc, ast, m64, rmll, pr, sz in s_lg["top_candidates"]
        ]
        g_inl, _ = predict_from_synth(s_lg, None, override_ast_list=inlined_cands)

        return {
            "ran": True,
            "referenced_ops": called,
            "target_op": target_oid,
            "non_equiv_hamming": int(repl_hd),
            "orig_preds": [round(orig_grid[x], 6) for x in sealed_xs],
            "block_use_preds": [round(g_block[x], 6) for x in sealed_xs],
            "non_equiv_sub_preds": [round(g_sub[x], 6) for x in sealed_xs],
            "restore_orig_preds": [round(g_rest[x], 6) for x in sealed_xs],
            "sham_preds": [round(g_sham[x], 6) for x in sealed_xs],
            "inline_preds": [round(g_inl[x], 6) for x in sealed_xs],
        }

    def run_exp_c_revision_and_w4(self, w1_sealed_xs, w3_sealed_xs, w4_obs, w4_sealed_xs):
        """Exp C: Test local counterexample revision on W3, Snapshot v1 W1 retention, and W4 sub-operator reuse."""
        # Find best unrevised call-program on W3 (without "if" conditional exception)
        base_cands = [z for z in self.w3_lib_growth_synth["top_candidates"] if z[1][0] != "if"]
        unrev_ast = base_cands[0][1] if base_cands else None
        if unrev_ast is not None:
            um = eval_mask64(unrev_ast, self.lib_growth)
            _, _, _, (up0, up1) = score_mask64(um, self.w3_obs, ast_nodes(unrev_ast))
            g_unrev = mask64_predictive_grid(um, up0, up1)
        else:
            g_unrev = [0.5] * 64

        rev = local_counterexample_revision(unrev_ast, self.w3_obs, self.lib_growth)
        if rev is not None and rev["revised"]:
            g_rev = mask64_predictive_grid(rev["mask64"], rev["probs"][0], rev["probs"][1])
            # Also record a versioned revision in active library if a parent op was involved, preserving v1 snapshot!
            called = ast_called_ops(unrev_ast) if unrev_ast else []
            if called:
                oid = called[0]
                # Revise live version note while frozen Snapshot v1 remains untouched
                self.lib_growth.revise_operator(oid, self.lib_growth.get_active(oid)["ast"], world_idx=3, cause=rev["revision_type"])
        else:
            g_rev = list(g_unrev)

        # Check W1 Snapshot v1 retention after W3 revision!
        if self.w1_snapshot_prog is not None:
            snap_ast = self.w1_snapshot_prog["ast"]
            snap_lib = self.w1_snapshot_prog["lib_snapshot"]
            sm = eval_mask64(snap_ast, snap_lib)
            sp0, sp1 = self.w1_snapshot_prog["probs"]
            g_w1_ret = mask64_predictive_grid(sm, sp0, sp1)
        else:
            g_w1_ret = [0.5] * 64

        # W4 reuse test: compare LIBRARY-GROWTH (reusing preserved valid sub-operator!) vs FIXED-BASE on W4!
        w4_t = [(int(x), int(y)) for x, y in w4_obs]
        s_w4_lg = synthesize_programs(w4_t, self.lib_growth, self.c["synth_budget_base"], use_lib_ops=True, allow_ce_repair=True, ce_rounds=1)
        g_w4_lg, m_w4_lg = predict_from_synth(s_w4_lg, self.lib_growth)
        s_w4_fb = synthesize_programs(w4_t, None, self.c["synth_budget_base"], use_lib_ops=False, allow_ce_repair=False)
        g_w4_fb, m_w4_fb = predict_from_synth(s_w4_fb, None)

        return {
            "revision_applied": bool(rev and rev["revised"]),
            "revision_type": rev["revision_type"] if rev else "none",
            "w3_unrevised_preds": [round(g_unrev[x], 6) for x in w3_sealed_xs],
            "w3_revised_preds": [round(g_rev[x], 6) for x in w3_sealed_xs],
            "w1_retained_preds": [round(g_w1_ret[x], 6) for x in w1_sealed_xs],
            "w4_library_growth_preds": [round(g_w4_lg[x], 6) for x in w4_sealed_xs],
            "w4_fixed_base_preds": [round(g_w4_fb[x], 6) for x in w4_sealed_xs],
            "w4_called_ops": m_w4_lg.get("best_called_ops", []),
        }

    def run_temporal_world(self, world_idx, train_trace, eval_obs_list):
        """Run LIBRARY-GROWTH vs FIXED-BASE vs FIXED-LARGE vs STRONG-PROGRAM-SYNTHESIS on sequential temporal rollout."""
        obs_t = [(int(x), int(y)) for x, y in train_trace]
        b_base = self.c["synth_budget_base"]
        b_large = self.c["synth_budget_large"]

        if world_idx in (1, 2):
            res_lg = synthesize_programs(obs_t, self.lib_growth, b_base, use_lib_ops=True, allow_ce_repair=True, ce_rounds=1)
            _, meta_lg = predict_from_synth(res_lg, self.lib_growth)
            reg = extract_and_register_operators(
                meta_lg["best_ast"], self.lib_growth, world_idx=world_idx, n_obs=len(obs_t),
                min_gain_vs_null=self.c["op_promotion_min_log_gain"], gain_vs_null=meta_lg["best_gain_vs_null"],
            )
            return {"world_idx": world_idx, "registered": reg, "library": self.lib_growth.summary()}

        # T3 independent sequential rollout evaluation
        s_fb = synthesize_programs(obs_t, None, b_base, use_lib_ops=False, allow_ce_repair=False)
        g_fb, m_fb = predict_from_synth(s_fb, None)
        s_fl = synthesize_programs(obs_t, None, b_large, use_lib_ops=False, allow_ce_repair=False)
        g_fl, m_fl = predict_from_synth(s_fl, None)
        s_lg = synthesize_programs(obs_t, self.lib_growth, b_base, use_lib_ops=True, allow_ce_repair=True, ce_rounds=1)
        g_lg, m_lg = predict_from_synth(s_lg, self.lib_growth)
        s_sp = synthesize_programs(obs_t, None, b_large, use_lib_ops=False, allow_ce_repair=True, ce_rounds=2)
        g_sp, m_sp = predict_from_synth(s_sp, None)

        return {
            "world_idx": 3,
            "policies": {
                "FIXED-BASE": {"preds": [round(g_fb[x], 6) for x in eval_obs_list], "evals": s_fb["evals_used"]},
                "FIXED-LARGE": {"preds": [round(g_fl[x], 6) for x in eval_obs_list], "evals": s_fl["evals_used"]},
                "LIBRARY-GROWTH": {
                    "preds": [round(g_lg[x], 6) for x in eval_obs_list],
                    "evals": s_lg["evals_used"],
                    "called_ops": m_lg.get("best_called_ops", []),
                },
                "STRONG-PROGRAM-SYNTHESIS": {"preds": [round(g_sp[x], 6) for x in eval_obs_list], "evals": s_sp["evals_used"]},
            },
            "active_library": self.lib_growth.summary(),
        }

    def finalize_summary(self):
        return {
            "library_bytes": self.lib_growth.serialized_bytes(),
            "active_op_count": len(self.lib_growth.order),
            "dedup_pruned_ops": self.lib_growth.dedup_pruned,
            "max_op_level": max((e["level"] for e in self.lib_growth.active.values()), default=0),
            "verified_op_count": sum(1 for e in self.lib_growth.active.values() if e["status"] == "VERIFIED_OP"),
            "policy_evals_total": self.policy_evals_total,
            "library_genealogy": self.lib_growth.summary(),
        }


def serve():
    start = time.process_time()
    sess = Session21()
    for line in sys.stdin:
        args = json.loads(line)
        op = args.pop("op")
        if op == "finish":
            print(json.dumps({"cpu_seconds": time.process_time() - start}), flush=True)
            return
        res = getattr(sess, op)(**args)
        print(json.dumps(res, separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    serve()
