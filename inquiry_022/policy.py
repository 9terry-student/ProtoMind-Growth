"""Worker core orchestrating all 12 orthogonal policies, leak-free prequential OOS scoring,
independent operator verification, strengthened 4 causal interventions (cache-free inline/sham,
operator+program-level non-equivalence, readout vs training blocking, fixed-param vs refit),
Exp C genuine non-isomorphic revision & W4 ablations, and separated temporal regression for H-B-INQUIRY-022.
"""
import json
import math
from pathlib import Path
import sys
import time

if __package__:
    from inquiry_014.policy import clamp
    from inquiry_019.invariant import observed_effect_spread
    from inquiry_020.inference import build_normalized_bindings, evaluate_coherent_bindings, softmax_list
    from inquiry_022.dsl import (
        OperatorLibrary,
        apply_sham_rewrite,
        ast_called_ops,
        ast_free_vars,
        ast_nodes,
        build_non_equivalent_replacement,
        eval_inlined_independently,
        eval_mask64,
        inline_ast,
    )
    from inquiry_022.revision import (
        autonomous_w1_recall,
        compete_revision_strategies,
        run_w4_with_revision_ablations,
    )
    from inquiry_022.synth import (
        ProvenanceTracker,
        _fit_local_regional_expert,
        build_random_macro_library,
        eval_grid_log_loss,
        eval_mask64_val_log_loss,
        extract_operators_cross_world_au,
        extract_operators_single_world,
        mask64_predictive_grid,
        new_cost_ledger,
        null_mll_and_prob,
        predict_from_synth_calibrated,
        predict_from_synth_legacy021,
        score_mask64_calibrated,
        synthesize_programs,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import prior014
    import invariant019 as inv19
    import inference020 as inf20
    import dsl as dsl_mod
    import revision as rev_mod
    import synth as syn_mod
    clamp = prior014.clamp
    observed_effect_spread = inv19.observed_effect_spread
    build_normalized_bindings, evaluate_coherent_bindings, softmax_list = (
        inf20.build_normalized_bindings, inf20.evaluate_coherent_bindings, inf20.softmax_list,
    )
    (
        OperatorLibrary, apply_sham_rewrite, ast_called_ops, ast_free_vars, ast_nodes,
        build_non_equivalent_replacement, eval_inlined_independently, eval_mask64, inline_ast,
    ) = (
        dsl_mod.OperatorLibrary, dsl_mod.apply_sham_rewrite, dsl_mod.ast_called_ops,
        dsl_mod.ast_free_vars, dsl_mod.ast_nodes, dsl_mod.build_non_equivalent_replacement,
        dsl_mod.eval_inlined_independently, dsl_mod.eval_mask64, dsl_mod.inline_ast,
    )
    autonomous_w1_recall, compete_revision_strategies, run_w4_with_revision_ablations = (
        rev_mod.autonomous_w1_recall, rev_mod.compete_revision_strategies, rev_mod.run_w4_with_revision_ablations,
    )
    (
        ProvenanceTracker, _fit_local_regional_expert, build_random_macro_library,
        eval_grid_log_loss, eval_mask64_val_log_loss, extract_operators_cross_world_au,
        extract_operators_single_world, mask64_predictive_grid, new_cost_ledger,
        null_mll_and_prob, predict_from_synth_calibrated, predict_from_synth_legacy021,
        score_mask64_calibrated, synthesize_programs,
    ) = (
        syn_mod.ProvenanceTracker, syn_mod._fit_local_regional_expert, syn_mod.build_random_macro_library,
        syn_mod.eval_grid_log_loss, syn_mod.eval_mask64_val_log_loss, syn_mod.extract_operators_cross_world_au,
        syn_mod.extract_operators_single_world, syn_mod.mask64_predictive_grid, syn_mod.new_cost_ledger,
        syn_mod.null_mll_and_prob, syn_mod.predict_from_synth_calibrated, syn_mod.predict_from_synth_legacy021,
        syn_mod.score_mask64_calibrated, syn_mod.synthesize_programs,
    )


def _learn_3ary_raw_table(obs, world_idx):
    """Raw 3-axis count table for STRONG-STRUCTURAL-BASELINE (explicitly distinguished from full 020 backbone!)."""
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
                    math.lgamma(o + 1.0) + math.lgamma(n - o + 1.0) - math.lgamma(n + 2.0)
                    for n, o in counts if n > 0
                )
                if best is None or mll > best[0]:
                    best = (mll, (a, b, c), counts)
    return {"rid": f"SB_W{world_idx}", "world_idx": world_idx, "arity": 3, "axes": best[1], "counts": best[2]}


def _predict_strong_structural_baseline(obs, prev_tables):
    if not obs:
        return [0.5] * 64, {"struct_weight": 0.0, "map_kind": "NULL"}
    null_ev, null_p = null_mll_and_prob(obs, alpha=2.0)
    null_grid = [null_p] * 64
    best_loc = _learn_3ary_raw_table(obs, 3)
    a, b, c = best_loc["axes"]
    loc_counts = best_loc["counts"]
    loc_ev = sum(
        math.lgamma(o + 1.0) + math.lgamma(n - o + 1.0) - math.lgamma(n + 2.0)
        for n, o in loc_counts if n > 0
    ) - math.log(20.0)
    loc_grid = [
        clamp((loc_counts[(((x >> a) & 1) << 2) | (((x >> b) & 1) << 1) | ((x >> c) & 1)][1] + 1.0) /
              (loc_counts[(((x >> a) & 1) << 2) | (((x >> b) & 1) << 1) | ((x >> c) & 1)][0] + 2.0))
        for x in range(64)
    ]
    cvecs = {"W3_C0": [(x >> a) & 1 for x in range(64)], "W3_C1": [(x >> b) & 1 for x in range(64)]}
    invs = [
        {
            "iid": f"S{i}",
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


def _merge_ledgers(dst, src):
    for k, v in src.items():
        dst[k] = dst.get(k, 0) + v


class Session22:
    """Worker RPC session running all 12 policies, leak-free prequential verification,
    strengthened causal interventions, Exp C genuine revision, and temporal regression."""

    def __init__(self):
        self.c = None
        self.ident = ""
        self.prov = ProvenanceTracker()

        # Distinct libraries for strictly isolated orthogonal ablations!
        self.lib_verified = OperatorLibrary()         # Full: single-world extract + cross-world AU + template allowed
        self.lib_no_template = OperatorLibrary()      # NO external residual template in W1/W2/W3!
        self.lib_021 = OperatorLibrary()              # 021 legacy library (single extract only, 021 scoring)
        self.lib_no_extract = OperatorLibrary()       # ONLY cross-world anti-unification (single-world extract OFF!)
        self.lib_no_au = OperatorLibrary()            # ONLY single-world extract (cross-world AU OFF!)
        self.lib_random = None

        self.w1_cands = {}       # policy_key -> best candidate dict from W1 (for cross-world AU!)
        self.hier_tables = []
        self.w1_pinned_prog = None
        self.w3_obs = []
        self.w3_locked_pre_ce = None
        self.lib_pre_revision = None

        self.cost_w1w2 = {}      # policy -> CostLedger for W1+W2
        self.cost_w3 = {}        # policy -> CostLedger for W3
        self.preq = {}           # policy -> leak-free cumulative OOS state across W3 batches
        self.prev_batch_state = {}
        self.prev_non_op_cands = {}  # oid -> non-op baseline candidate synthesized on obs[:t]
        self.discovery_trace = []

    def init(self, config, ident):
        self.c = config
        self.ident = ident
        for p in config["policies"]:
            self.cost_w1w2[p] = new_cost_ledger()
            self.cost_w3[p] = new_cost_ledger()
            self.preq[p] = {
                "null_oos_ll_sum": 0.0,
                "local_oos_ll_sum": 0.0,
                "prog_oos_ll_sum": 0.0,
                "n_oos": 0,
                "last_batch_null_ll_sum": 0.0,
                "last_batch_local_ll_sum": 0.0,
                "last_batch_prog_ll_sum": 0.0,
                "last_batch_n": 0,
            }
        return {"ok": True}

    def _split_train_val(self, obs):
        cut = max(12, int(len(obs) * 0.75))
        return obs[:cut], obs[cut:]

    def learn_discovery_world(self, world_idx, obs, sealed_xs=None):
        obs_t = [(int(x), int(y)) for x, y in obs]
        tr, val = self._split_train_val(obs_t)
        b_base = self.c["synth_budget_base"]
        min_intra = self.c["op_verification"]["min_intra_val_gain_nats"]

        self.hier_tables.append(_learn_3ary_raw_table(obs_t, world_idx))

        # 1) LIBRARY-VERIFIED (and LIB-FIRST / BALANCED / NO-REUSE share same discovery budget accounting)
        l_ver = new_cost_ledger()
        res_ver = synthesize_programs(
            tr, self.lib_verified, b_base, world_idx=world_idx, provenance=self.prov,
            use_lib_ops=True, allow_residual_template=True, allocation_mode="adaptive", ledger=l_ver,
        )
        for p in ("LIBRARY-VERIFIED", "LIBRARY-LIB-FIRST", "LIBRARY-BALANCED", "LIBRARY-NO-REUSE"):
            _merge_ledgers(self.cost_w1w2[p], l_ver)
        reg_ver = extract_operators_single_world(
            res_ver["best"], self.lib_verified, world_idx, val, self.prov, min_intra_val_gain=min_intra, obs_train=tr,
        )
        if world_idx == 1:
            self.w1_cands["ver"] = res_ver["best"]
        elif world_idx == 2:
            reg_ver += extract_operators_cross_world_au(
                self.w1_cands.get("ver"), res_ver["best"], self.lib_verified, world_idx, val,
                self.prov, min_intra_val_gain=min_intra, obs_train=tr,
            )

        # Save W1 pinned program (apples-to-apples pinned predictor for Exp C W1 pinned retention!)
        grid_w1 = None
        if world_idx == 1 and res_ver["best"] is not None:
            p1_pins = self.lib_verified.current_version_pins()
            p1_ast = res_ver["best"]["ast"]
            p1_probs = res_ver["best"]["probs"]
            sm1 = eval_mask64(p1_ast, self.lib_verified, version_pins=p1_pins)
            grid_w1 = mask64_predictive_grid(sm1, p1_probs[0], p1_probs[1])
            self.w1_pinned_prog = {
                "ast": p1_ast,
                "version_pins": p1_pins,
                "probs": p1_probs,
                "lib_snapshot": self.lib_verified.copy(),
            }

        # 2) LIBRARY-NO-RESIDUAL-TEMPLATE (ZERO external XOR/OR template in W1/W2!)
        l_nt = new_cost_ledger()
        res_nt = synthesize_programs(
            tr, self.lib_no_template, b_base, world_idx=world_idx, provenance=self.prov,
            use_lib_ops=True, allow_residual_template=False, allocation_mode="adaptive", ledger=l_nt,
        )
        _merge_ledgers(self.cost_w1w2["LIBRARY-NO-RESIDUAL-TEMPLATE"], l_nt)
        extract_operators_single_world(
            res_nt["best"], self.lib_no_template, world_idx, val, self.prov, min_intra_val_gain=min_intra, obs_train=tr,
        )
        if world_idx == 1:
            self.w1_cands["nt"] = res_nt["best"]
        elif world_idx == 2:
            extract_operators_cross_world_au(
                self.w1_cands.get("nt"), res_nt["best"], self.lib_no_template, world_idx, val,
                self.prov, min_intra_val_gain=min_intra, obs_train=tr,
            )

        # 3) LIBRARY-021 (legacy 021 scoring, lib_first, single extract only, no holdout gate!)
        l_21 = new_cost_ledger()
        res_21 = synthesize_programs(
            obs_t, self.lib_021, b_base, world_idx=world_idx, provenance=self.prov,
            use_lib_ops=True, allow_residual_template=True, allocation_mode="lib_first", legacy_021=True, ledger=l_21,
        )
        _merge_ledgers(self.cost_w1w2["LIBRARY-021"], l_21)
        if res_21["best"] is not None and (res_21["best"]["score"] - res_21["null_ev"]) >= 3.5:
            extract_operators_single_world(
                res_21["best"], self.lib_021, world_idx, [], self.prov, min_intra_val_gain=0.0, obs_train=obs_t,
            )

        # 4) LIBRARY-NO-EXTRACTION (cross-world anti-unification ONLY; single-world extraction disabled!)
        l_ne = new_cost_ledger()
        res_ne = synthesize_programs(
            tr, self.lib_no_extract, b_base, world_idx=world_idx, provenance=self.prov,
            use_lib_ops=True, allow_residual_template=True, allocation_mode="adaptive", ledger=l_ne,
        )
        _merge_ledgers(self.cost_w1w2["LIBRARY-NO-EXTRACTION"], l_ne)
        if world_idx == 1:
            self.w1_cands["ne"] = res_ne["best"]
        elif world_idx == 2:
            extract_operators_cross_world_au(
                self.w1_cands.get("ne"), res_ne["best"], self.lib_no_extract, world_idx, val,
                self.prov, min_intra_val_gain=min_intra, obs_train=tr,
            )

        # 5) LIBRARY-NO-CROSS-WORLD-ABSTRACTION (single-world extraction ONLY; anti-unification disabled!)
        l_na = new_cost_ledger()
        res_na = synthesize_programs(
            tr, self.lib_no_au, b_base, world_idx=world_idx, provenance=self.prov,
            use_lib_ops=True, allow_residual_template=True, allocation_mode="adaptive", ledger=l_na,
        )
        _merge_ledgers(self.cost_w1w2["LIBRARY-NO-CROSS-WORLD-ABSTRACTION"], l_na)
        extract_operators_single_world(
            res_na["best"], self.lib_no_au, world_idx, val, self.prov, min_intra_val_gain=min_intra, obs_train=tr,
        )

        # After W2, build matched RANDOM-MACRO library and freeze pre-revision snapshot
        if world_idx == 2:
            self.lib_random = build_random_macro_library(self.lib_verified, f"{self.ident}/rand-macro", self.prov)
            self.lib_pre_revision = self.lib_verified.copy()

        rec = {
            "world_idx": world_idx,
            "evals_used_verified": res_ver["evals_used"],
            "registered_events": reg_ver,
            "active_library": self.lib_verified.summary(),
        }
        if sealed_xs is not None and grid_w1 is not None:
            rec["w1_initial_sealed_preds"] = [round(grid_w1[x], 6) for x in sealed_xs]
        self.discovery_trace.append(rec)
        return rec

    def _update_prequential_scores(self, new_batch):
        """Section 5: Score locked predictions from obs[:t] on strictly UNSEEN new_batch (NEVER overwrite past scores!)."""
        if not self.prev_batch_state:
            return []
        for pname, st in self.prev_batch_state.items():
            pq = self.preq[pname]
            b_null = -eval_grid_log_loss(st["null_grid"], new_batch) * len(new_batch)
            b_loc = -eval_grid_log_loss(st["local_grid"], new_batch) * len(new_batch)
            b_prog = -eval_grid_log_loss(st["prog_grid"], new_batch) * len(new_batch)
            pq["null_oos_ll_sum"] += b_null
            pq["local_oos_ll_sum"] += b_loc
            pq["prog_oos_ll_sum"] += b_prog
            pq["n_oos"] += len(new_batch)
            pq["last_batch_null_ll_sum"] = b_null
            pq["last_batch_local_ll_sum"] = b_loc
            pq["last_batch_prog_ll_sum"] = b_prog
            pq["last_batch_n"] = len(new_batch)

        # Independent cross-world operator verification for LIBRARY-VERIFIED & LIBRARY-NO-RESIDUAL-TEMPLATE!
        promoted = []
        ov = self.c["op_verification"]
        for key, lib_obj in (("LIBRARY-VERIFIED", self.lib_verified), ("LIBRARY-NO-RESIDUAL-TEMPLATE", self.lib_no_template)):
            st = self.prev_batch_state.get(key)
            if not st or not st.get("best_cand"):
                continue
            bc = st["best_cand"]
            called = ast_called_ops(bc["ast"])
            if not called:
                continue
            null_val_ll = eval_grid_log_loss(st["null_grid"], new_batch)
            lib_val_ll = eval_mask64_val_log_loss(bc["m64"], bc["probs"], new_batch)
            gain_vs_null = null_val_ll - lib_val_ll
            for oid in called:
                if oid not in lib_obj.active:
                    continue
                ex = lib_obj.get_active(oid)
                non_op = self.prev_non_op_cands.get((key, oid))
                if non_op is not None:
                    non_op_val_ll = eval_mask64_val_log_loss(non_op["m64"], non_op["probs"], new_batch)
                else:
                    non_op_val_ll = null_val_ll
                gain_vs_non_op = non_op_val_ll - lib_val_ll
                n_worlds = len(set(ex["reuse_worlds"]) | {3})
                passed = (
                    gain_vs_null >= ov["min_cross_val_gain_vs_null_nats"]
                    and gain_vs_non_op >= ov["min_cross_val_gain_vs_non_op_nats"]
                    and n_worlds >= ov["min_reuse_worlds"]
                )
                lib_obj.record_independent_validation(oid, 3, gain_vs_null, gain_vs_non_op, len(new_batch), passed)
                if passed and key == "LIBRARY-VERIFIED":
                    promoted.append({
                        "op_id": oid,
                        "val_gain_vs_null": round(gain_vs_null, 5),
                        "val_gain_vs_non_op": round(gain_vs_non_op, 5),
                        "n_val_obs": len(new_batch),
                    })
        return promoted

    def _pure_prog_grid(self, synth_res, obs, lib):
        cands = synth_res["top_candidates"]
        if not cands:
            return [synth_res["null_p"]] * 64
        ws = softmax_list([z["score"] for z in cands])
        grid = [0.0] * 64
        for w, z in zip(ws, cands):
            g = mask64_predictive_grid(z["m64"], z["probs"][0], z["probs"][1], obs, ast_free_vars(z["ast"]), synth_res["null_p"], True)
            for x in range(64):
                grid[x] += w * g[x]
        return [clamp(v) for v in grid]

    def observe_and_lock_w3(self, batch_obs, sealed_xs, batch_idx=0, is_final=False):
        new_b = [(int(x), int(y)) for x, y in batch_obs]
        # Step 1: Strictly BEFORE adding new_b to training obs, evaluate locked predictions on new_b!
        newly_promoted = self._update_prequential_scores(new_b) if batch_idx > 0 else []

        self.w3_obs.extend(new_b)
        obs = self.w3_obs
        b_base = self.c["synth_budget_base"]
        b_strong = self.c["synth_budget_strong"]

        # Policy specifications: (name, lib_obj, budget, use_lib, allow_tmpl, alloc_mode, legacy021)
        specs = [
            ("LIBRARY-VERIFIED", self.lib_verified, b_base, True, True, "adaptive", False),
            ("LIBRARY-NO-RESIDUAL-TEMPLATE", self.lib_no_template, b_base, True, False, "adaptive", False),
            ("LIBRARY-021", self.lib_021, b_base, True, True, "lib_first", True),
            ("LIBRARY-LIB-FIRST", self.lib_verified, b_base, True, True, "lib_first", False),
            ("LIBRARY-BALANCED", self.lib_verified, b_base, True, True, "balanced", False),
            ("LIBRARY-NO-REUSE", self.lib_verified, b_base, False, True, "primitive_only", False),
            ("LIBRARY-NO-EXTRACTION", self.lib_no_extract, b_base, True, True, "adaptive", False),
            ("LIBRARY-NO-CROSS-WORLD-ABSTRACTION", self.lib_no_au, b_base, True, True, "adaptive", False),
            ("FIXED-BASE-NO-TEMPLATE", None, b_base, False, False, "primitive_only", False),
            ("FIXED-STRONG", None, b_strong, False, True, "primitive_only", False),
            ("RANDOM-MACRO", self.lib_random, b_base, True, True, "adaptive", False),
        ]

        out_policies = {}
        new_prev_state = {}
        self.prev_non_op_cands = {}
        s_ver_final = None
        m_ver_final = None
        g_nr_final = None

        for pname, lobj, bud, ulib, atmpl, amode, leg21 in specs:
            led = new_cost_ledger()
            sres = synthesize_programs(
                obs, lobj, bud, world_idx=3, provenance=self.prov,
                use_lib_ops=ulib, allow_residual_template=atmpl,
                allocation_mode=amode, legacy_021=leg21, ledger=led,
            )
            if is_final:
                _merge_ledgers(self.cost_w3[pname], led)
            if leg21:
                grid, meta = predict_from_synth_legacy021(sres, lobj)
            else:
                grid, meta = predict_from_synth_calibrated(
                    sres, obs, lib=lobj, prequential_ev=self.preq[pname], force_exec_ast=True,
                )

            # Save locked predictions for next batch's leak-free prequential scoring!
            if not is_final:
                loc_g, _ = _fit_local_regional_expert(obs, alpha=2.0)
                new_prev_state[pname] = {
                    "null_grid": [sres["null_p"]] * 64,
                    "local_grid": loc_g,
                    "prog_grid": self._pure_prog_grid(sres, obs, lobj),
                    "best_cand": sres["best"],
                }
                # Prepare non-op baseline strictly on same obs[:t] for independent operator validation!
                if pname in ("LIBRARY-VERIFIED", "LIBRARY-NO-RESIDUAL-TEMPLATE") and sres["best"] is not None:
                    for oid in ast_called_ops(sres["best"]["ast"]):
                        s_no = synthesize_programs(
                            obs, lobj, bud, world_idx=3, provenance=self.prov,
                            use_lib_ops=True, allow_residual_template=atmpl,
                            allocation_mode=amode, blocked_op_ids=[oid],
                        )
                        self.prev_non_op_cands[(pname, oid)] = s_no["best"]

            if pname == "LIBRARY-VERIFIED":
                s_ver_final, m_ver_final = sres, meta
                if batch_idx == 0 and sres["best"] is not None:
                    self.w3_locked_pre_ce = {
                        "ast": sres["best"]["ast"],
                        "version_pins": self.lib_verified.current_version_pins(),
                        "probs": sres["best"]["probs"],
                    }
            if pname == "LIBRARY-NO-REUSE":
                g_nr_final = grid

            best_ast = meta.get("best_ast")
            inl_nodes = ast_nodes(inline_ast(best_ast, lobj)) if (best_ast is not None and lobj is not None) else (meta.get("best_nodes", 0))
            p_pack = {
                "sealed_preds": [round(grid[x], 6) for x in sealed_xs],
                "struct_weight": meta["struct_weight"],
                "map_kind": meta["map_kind"],
                "evals_used": sres["evals_used"],
                "max_depth_reached": sres["max_depth_reached"],
                "best_nodes": meta.get("best_nodes", 0),
                "best_inline_nodes": inl_nodes,
                "best_called_ops": meta.get("best_called_ops", []),
                "best_generator_path": meta["best_prov"]["generator_path"] if meta.get("best_prov") else "none",
                "allocation_trace": sres["allocation_trace"],
            }
            if is_final:
                p_pack["w3_ledger"] = led
            out_policies[pname] = p_pack

        # 12th policy: STRONG-STRUCTURAL-BASELINE (raw 3-axis count table pooling)
        g_sb, m_sb = _predict_strong_structural_baseline(obs, self.hier_tables)
        out_policies["STRONG-STRUCTURAL-BASELINE"] = {
            "sealed_preds": [round(g_sb[x], 6) for x in sealed_xs],
            "struct_weight": m_sb["struct_weight"],
            "map_kind": m_sb["map_kind"],
            "evals_used": 0,
            "max_depth_reached": 0,
            "best_nodes": 0,
            "best_inline_nodes": 0,
            "best_called_ops": [],
            "best_generator_path": "raw_3axis_table_baseline",
        }

        self.prev_batch_state = new_prev_state

        # Strengthened 4 Causal Interventions on LIBRARY-VERIFIED at final W3 lock!
        interventions = None
        if is_final and s_ver_final is not None:
            interventions = self._run_causal_interventions_022(s_ver_final, m_ver_final, sealed_xs, g_nr_final)
            out_policies["LIBRARY-VERIFIED"]["interventions"] = interventions
            out_policies["LIBRARY-VERIFIED"]["promoted_ops_batch"] = newly_promoted
            out_policies["LIBRARY-VERIFIED"]["active_library"] = self.lib_verified.summary()
        elif newly_promoted:
            out_policies["LIBRARY-VERIFIED"]["promoted_ops_batch"] = newly_promoted

        return {"policies": out_policies}

    def _run_causal_interventions_022(self, s_ver, m_ver, sealed_xs, g_block_training):
        """Section 9 & Audit Items 8, 9:
        1) Original execution baseline
        2) `block_readout` (readout-stage drop of calling candidates) SEPARATE from `block_training` (W3 synthesis without op)
        3) `non_equiv_sub_fixed_params` (operator-level AND program-level sealed non-equivalence verified!)
           AND `non_equiv_sub_refit` (refit parameters on same W3 obs after substitution)
        4) `restore_orig` (full recovery check)
        5) `sham` (`not(not(body))`) AND `inline_equiv` (CACHE-FREE independent execution with lib=None!)
        """
        called = m_ver.get("best_called_ops", [])
        if not called:
            return {"ran": False, "referenced_ops": []}

        target_oid = called[0]
        obs = self.w3_obs
        preq_ev = self.preq["LIBRARY-VERIFIED"]
        best_ast = m_ver["best_ast"]

        # 1. Original
        g_orig, _ = predict_from_synth_calibrated(s_ver, obs, lib=self.lib_verified, prequential_ev=preq_ev, force_exec_ast=True)

        # 2a. Readout-stage blocking
        non_calling = [z for z in s_ver["top_candidates"] if target_oid not in ast_called_ops(z["ast"])]
        g_blk_ro, _ = predict_from_synth_calibrated(s_ver, obs, lib=self.lib_verified, override_cands=non_calling, prequential_ev=preq_ev, force_exec_ast=True)

        # 2b. Training-stage blocking (re-synthesize W3 with target_oid specifically disabled!)
        s_blk_tr = synthesize_programs(
            obs, self.lib_verified, self.c["synth_budget_base"], world_idx=3, provenance=self.prov,
            use_lib_ops=True, allow_residual_template=True, allocation_mode="adaptive", blocked_op_ids=[target_oid],
        )
        g_blk_tr, _ = predict_from_synth_calibrated(s_blk_tr, obs, lib=self.lib_verified, prequential_ev=preq_ev, force_exec_ast=True)

        # 3a. Non-equivalent substitution (fixed params & fixed BMA weights, operator + program non-equiv verified!)
        lib_sub = self.lib_verified.copy()
        orig_entry = lib_sub.get_active(target_oid)
        repl_ast, op_hd, prog_diff, prog_ok = build_non_equivalent_replacement(
            orig_entry, lib_sub,
            min_hamming=self.c["op_min_non_equiv_hamming"],
            host_prog_ast=best_ast,
            eval_xs=sealed_xs,
            min_prog_diff=self.c["program_min_sealed_diff"],
        )
        lib_sub.active[target_oid]["ast"] = repl_ast
        g_sub_fixed, _ = predict_from_synth_calibrated(s_ver, obs, lib=lib_sub, prequential_ev=preq_ev, force_exec_ast=True)

        # 3b. Refit-alternative diagnosis (re-fit (p0, p1) on W3 obs under substituted operator!)
        refit_cands = []
        for z in s_ver["top_candidates"]:
            sub_m = eval_mask64(z["ast"], lib_sub)
            sc_r, rm_r, _, pr_r = score_mask64_calibrated(sub_m, obs, z["nodes"], complexity_pen=0.50, alpha=2.0)
            refit_cands.append({**z, "score": sc_r, "m64": sub_m, "raw_mll": rm_r, "probs": pr_r})
        g_sub_refit, _ = predict_from_synth_calibrated(s_ver, obs, lib=lib_sub, override_cands=refit_cands, prequential_ev=preq_ev, force_exec_ast=True)

        # 4. Restore original
        lib_sub.active[target_oid]["ast"] = self.lib_verified.get_active(target_oid)["ast"]
        g_rest, _ = predict_from_synth_calibrated(s_ver, obs, lib=lib_sub, prequential_ev=preq_ev, force_exec_ast=True)

        # 5a. Sham rewrite (`not(not(body))`), cache-free live execution!
        lib_sham = self.lib_verified.copy()
        lib_sham.active[target_oid]["ast"] = apply_sham_rewrite(lib_sham.get_active(target_oid))
        g_sham, _ = predict_from_synth_calibrated(s_ver, obs, lib=lib_sham, prequential_ev=preq_ev, force_exec_ast=True)

        # 5b. Audit Item 8 fix: Cache-free independent INLINE execution with lib=None (NO cached m64!)
        inl_cands = []
        for z in s_ver["top_candidates"]:
            inl_ast, fresh_m64 = eval_inlined_independently(z["ast"], self.lib_verified)
            inl_cands.append({**z, "ast": inl_ast, "m64": fresh_m64})
        g_inl, _ = predict_from_synth_calibrated(s_ver, obs, lib=None, override_cands=inl_cands, prequential_ev=preq_ev, force_exec_ast=True)

        return {
            "ran": True,
            "referenced_ops": called,
            "target_op": target_oid,
            "op_non_equiv_hamming": int(op_hd),
            "program_sealed_diff_count": int(prog_diff),
            "program_level_nonequiv_verified": bool(prog_ok),
            "orig_preds": [round(g_orig[x], 6) for x in sealed_xs],
            "block_readout_preds": [round(g_blk_ro[x], 6) for x in sealed_xs],
            "block_training_preds": [round(g_blk_tr[x], 6) for x in sealed_xs],
            "non_equiv_sub_fixed_preds": [round(g_sub_fixed[x], 6) for x in sealed_xs],
            "non_equiv_sub_refit_preds": [round(g_sub_refit[x], 6) for x in sealed_xs],
            "restore_orig_preds": [round(g_rest[x], 6) for x in sealed_xs],
            "sham_preds": [round(g_sham[x], 6) for x in sealed_xs],
            "inline_preds": [round(g_inl[x], 6) for x in sealed_xs],
        }

    def run_exp_c_revision_and_w4(self, w1_sealed_xs, w1_recall_obs, w3_sealed_xs, w4_obs, w4_sealed_xs):
        """Exp C: Compete 6 revision strategies on non-isomorphic counterexample batches,
        separate W1 pinned snapshot vs autonomous recall, and evaluate W4 with `ablate_revision_only`."""
        locked = self.w3_locked_pre_ce or {
            "ast": ("x", 0),
            "version_pins": self.lib_verified.current_version_pins(),
            "probs": (0.5, 0.5),
        }
        res_c = compete_revision_strategies(locked, self.w3_obs, self.lib_verified, self.c["synth_budget_base"], self.prov)
        win = res_c["winner"]
        lib_post = win["lib"]

        # W1 Pinned Snapshot Retention (direct pinned v1 execution)
        if self.w1_pinned_prog is not None:
            p1 = self.w1_pinned_prog
            sm = eval_mask64(p1["ast"], lib_post, version_pins=p1["version_pins"])
            g_w1_pin = mask64_predictive_grid(sm, p1["probs"][0], p1["probs"][1])
        else:
            g_w1_pin = [0.5] * 64

        # W1 Autonomous Recall (NO hint which version belongs to W1!)
        w1_rec_t = [(int(x), int(y)) for x, y in w1_recall_obs]
        if self.w1_pinned_prog is not None:
            g_w1_auto, w1_auto_choice, w1_auto_vals = autonomous_w1_recall(
                w1_rec_t, self.w1_pinned_prog, win, lib_post, self.c["synth_budget_base"], self.prov,
            )
        else:
            g_w1_auto, w1_auto_choice, w1_auto_vals = [0.5] * 64, "none", {}

        # W4 with `ablate_revision_only` vs `ablate_all_library`
        w4_t = [(int(x), int(y)) for x, y in w4_obs]
        rev_ast_for_w4 = win["ast"] if (win["genuine_non_equiv"] and win["strategy"] in ("local_scope_patch", "sub_op_recombine", "arg_remapping")) else None
        w4_res = run_w4_with_revision_ablations(
            w4_t, self.lib_pre_revision, lib_post, rev_ast_for_w4, self.c["synth_budget_base"], self.prov,
        )

        return {
            "selected_strategy": win["strategy"],
            "genuine_non_equiv_revision": bool(win["genuine_non_equiv"] and win["strategy"] != "keep_existing"),
            "op_body_revised": bool(win["strategy"] == "sub_op_body_revision"),
            "revised_op_id": win.get("revised_op_id"),
            "revised_op_new_version": win.get("revised_op_new_version"),
            "revised_op_old_tt": win.get("revised_op_old_tt"),
            "revised_op_new_tt": win.get("revised_op_new_tt"),
            "strategy_val_lls": res_c["all_val_lls"],
            "w3_unrevised_preds": [round(res_c["grid_unrevised"][x], 6) for x in w3_sealed_xs],
            "w3_full_resynth_preds": [round(res_c["grid_full_resynth"][x], 6) for x in w3_sealed_xs],
            "w3_winner_preds": [round(res_c["grid_winner"][x], 6) for x in w3_sealed_xs],
            "w1_pinned_preds": [round(g_w1_pin[x], 6) for x in w1_sealed_xs],
            "w1_autonomous_preds": [round(g_w1_auto[x], 6) for x in w1_sealed_xs],
            "w1_autonomous_choice": w1_auto_choice,
            "w1_autonomous_val_lls": w1_auto_vals,
            "w4_with_revision_preds": [round(w4_res["grid_with_revision"][x], 6) for x in w4_sealed_xs],
            "w4_ablate_revision_only_preds": [round(w4_res["grid_ablate_revision_only"][x], 6) for x in w4_sealed_xs],
            "w4_ablate_all_library_preds": [round(w4_res["grid_ablate_all_library"][x], 6) for x in w4_sealed_xs],
            "w4_called_with_revision": w4_res["called_with_revision"],
            "w4_called_ablate_revision_only": w4_res["called_ablate_revision_only"],
        }

    def run_temporal_world(self, world_idx, train_trace, eval_obs_list):
        """Separated 021 temporal regression rollout (NEVER mixed into static metrics; feeds 023 prep)."""
        obs_t = [(int(x), int(y)) for x, y in train_trace]
        tr, val = self._split_train_val(obs_t)
        b_base = self.c["synth_budget_base"]
        b_strong = self.c["synth_budget_strong"]

        if world_idx in (1, 2):
            res_v = synthesize_programs(tr, self.lib_verified, b_base, world_idx=world_idx, provenance=self.prov, use_lib_ops=True, allow_residual_template=True, allocation_mode="adaptive")
            reg = extract_operators_single_world(res_v["best"], self.lib_verified, world_idx, val, self.prov, min_intra_val_gain=0.03, obs_train=tr)
            if world_idx == 1:
                self.w1_cands["temp"] = res_v["best"]
            else:
                reg += extract_operators_cross_world_au(self.w1_cands.get("temp"), res_v["best"], self.lib_verified, world_idx, val, self.prov, min_intra_val_gain=0.03, obs_train=tr)
            return {"world_idx": world_idx, "registered": reg, "library": self.lib_verified.summary()}

        s_fb = synthesize_programs(obs_t, None, b_base, world_idx=3, provenance=self.prov, use_lib_ops=False, allow_residual_template=False, allocation_mode="primitive_only")
        g_fb, _ = predict_from_synth_calibrated(s_fb, obs_t, lib=None)
        s_fs = synthesize_programs(obs_t, None, b_strong, world_idx=3, provenance=self.prov, use_lib_ops=False, allow_residual_template=True, allocation_mode="primitive_only")
        g_fs, _ = predict_from_synth_calibrated(s_fs, obs_t, lib=None)
        s_lv = synthesize_programs(obs_t, self.lib_verified, b_base, world_idx=3, provenance=self.prov, use_lib_ops=True, allow_residual_template=True, allocation_mode="adaptive")
        g_lv, m_lv = predict_from_synth_calibrated(s_lv, obs_t, lib=self.lib_verified)
        return {
            "world_idx": 3,
            "policies": {
                "FIXED-BASE-NO-TEMPLATE": {"preds": [round(g_fb[x], 6) for x in eval_obs_list], "evals": s_fb["evals_used"]},
                "FIXED-STRONG": {"preds": [round(g_fs[x], 6) for x in eval_obs_list], "evals": s_fs["evals_used"]},
                "LIBRARY-VERIFIED": {
                    "preds": [round(g_lv[x], 6) for x in eval_obs_list],
                    "evals": s_lv["evals_used"],
                    "called_ops": m_lv.get("best_called_ops", []),
                },
            },
            "active_library": self.lib_verified.summary(),
        }

    def finalize_summary(self):
        return {
            "total_storage_bytes": self.lib_verified.total_storage_bytes(),
            "total_definition_nodes": self.lib_verified.total_definition_nodes(),
            "active_op_count": len(self.lib_verified.order),
            "verified_op_count": sum(1 for e in self.lib_verified.active.values() if e["status"] == "VERIFIED_OP"),
            "provisional_op_count": sum(1 for e in self.lib_verified.active.values() if e["status"] == "PROVISIONAL_OP"),
            "provenance_integrity_ok": self.lib_verified.provenance_integrity_ok(),
            "max_op_level": max((e["level"] for e in self.lib_verified.active.values()), default=0),
            "no_extract_op_count": len(self.lib_no_extract.order),
            "no_template_verified_op_count": sum(1 for e in self.lib_no_template.active.values() if e["status"] == "VERIFIED_OP"),
            "cost_w1w2": self.cost_w1w2,
            "cost_w3": self.cost_w3,
            "library_genealogy": self.lib_verified.summary(),
        }


def serve():
    start = time.process_time()
    sess = Session22()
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
