"""Offline only. Replay the stock period with independently checked action choices."""
from protomind_core.core import PersistentEndoState, VerifyStatus, _BASE_ENDO_SOURCES, _canon_sig, _psize, _stack_sig, build_rule_index, check_dag_integrity, dumps_strict_json, eq_key_str, rewrite_with_trace, time


def replay_period(self):
    """Run the next developmental period with pure alloc cap + cache-stall rollover."""
    t0 = time.perf_counter()
    gi = self.completed_periods
    period_num = gi + 1
    cap = period_num * int(self.cfg.allocs_per_period)
    max_allocs = int(self.cfg.limits["max_allocs"])
    horizon = int(self.cfg.horizon)
    pmode = self.cfg.policy_mode
    use_policy = pmode in ("survival", "hindsight")
    use_goal = pmode == "hindsight"
    max_consec_cached = int(self.cfg.max_consec_cached_eps)
    emit_snapshot = False
    use_law_fb = bool(self.cfg.online_law_feedback) and self.online_law_snapshot is not None
    if use_law_fb:
        snap_idx = self.online_law_snapshot_count - 1
        snap = self.online_law_snapshot
        active_teids = snap["tool_eids"]
        active_n_tools = len(active_teids)
        active_rules = [(lw["lhs"], lw["rhs"]) for lw in snap["laws"]]
        active_rule_sources = [str(lw.get("source", "unknown")) for lw in snap["laws"]]
        active_rule_revised = [bool(lw.get("revised", False)) for lw in snap["laws"]]
        active_rule_eq_keys = [eq_key_str(lw["lhs"], lw["rhs"]) for lw in snap["laws"]]
        active_rule_index = build_rule_index(active_rules) if active_rules else None
        rw_max = int(self.cfg.online_rewrite_max_steps)
    else:
        snap_idx = -1
        active_teids = []
        active_n_tools = 0
        active_rules = []
        active_rule_sources = []
        active_rule_revised = []
        active_rule_eq_keys = []
        active_rule_index = None
        rw_max = 0

    allocs_start = self.exec_allocs
    theory_start = self.theory_allocs
    evals_start = self.unique_eval_calls
    hits_start = self.cache_hits
    alt_start = self.alternative_constructions
    eps_start = self.total_episodes
    steps_start = self.total_steps
    disc_start = len(self.discovered)
    bank_start = len(self.id_key)
    law_hits_start = self.online_law_hits
    law_saved_start = self.online_law_evals_saved

    actions = self.actions
    action_depth = self.action_depth
    push_counts = self.action_push_counts
    n_act = len(actions)
    na = 1 + n_act
    rng = self.rng
    rng_rr = rng.randrange

    if use_policy:
        upd_every = int(self.cfg.hindsight_update_every_eps)
        decay = float(self.cfg.hindsight_iter_decay)
        prune = float(self.cfg.policy_prune_threshold)
        eps_exp = float(self.cfg.hindsight_epsilon_explore)
        bw = self.cfg.hindsight_backoff_weights
        w_stk = float(bw["stack_sig"])
        w_goal = float(bw["goal_sig"])
        w_sg = float(bw["stack_x_goal_sig"])
        w_exact = float(bw["stack_x_exact_goal"])
        self._prepare_policy_tables(na)
        c_marg = self._pol_marg
        c_stk = self._pol_stk
        c_goal = self._pol_goal
        c_full = self._pol_full
        c_exact = self._pol_exact
        batch_obs = []
        rng_rand = rng.random
        gen_hits = 0

    consec_cached_eps = 0
    gen_eps = 0
    stop_reason = "alloc_cap"
    new_derived_mediated = 0
    new_bank_total = 0

    while self._budget_used() + max_allocs <= cap:
        gen_eps += 1
        self.total_episodes += 1
        ep_had_uncached = False
        self._execution_replay.begin(self, gen_eps)
        out_of_budget = False

        if use_goal:
            goal = self.discovered[rng_rr(len(self.discovered))]
            gsig = _canon_sig(self.id_key[goal])
            hit = False
        if use_policy:
            traj = []

        stk = []
        dstk = []
        mstk = []
        tstk = []

        for t in range(horizon):
            rem = horizon - t
            slen = len(stk)
            can_app = slen >= 2
            can_push = slen + 1 <= rem

            if not can_app and not can_push:
                break

            if not use_policy:
                if can_app and can_push:
                    act = rng_rr(na)
                elif can_app:
                    act = 0
                else:
                    act = 1 + rng_rr(n_act)
            else:
                if can_app and can_push:
                    legal = range(na)
                elif can_app:
                    legal = (0,)
                else:
                    legal = range(1, na)
                tp0 = time.perf_counter()
                ssig = _stack_sig(stk, self.id_key, rem)
                if rng_rand() < eps_exp or len(legal) == 1:
                    act = legal[rng_rr(len(legal))]
                else:
                    sk = c_stk.get(ssig)
                    ex = c_exact.get((ssig, goal)) if use_goal else None
                    fl = c_full.get((ssig, gsig)) if use_goal else None
                    gl = c_goal.get(gsig) if use_goal else None
                    tot_w = 0.0
                    ws = []
                    for a in legal:
                        w = c_marg[a]
                        if sk is not None:
                            w += w_stk * sk[a]
                        if gl is not None:
                            w += w_goal * gl[a]
                        if fl is not None:
                            w += w_sg * fl[a]
                        if ex is not None:
                            w += w_exact * ex[a]
                        ws.append(w)
                        tot_w += w
                    self.policy_weight_ops += len(legal)
                    r = rng_rand() * tot_w
                    acc = 0.0
                    act = legal[-1]
                    for a, w in zip(legal, ws):
                        acc += w
                        if acc >= r:
                            act = a
                            break
                self.policy_wall_sec += time.perf_counter() - tp0
                act = self._execution_replay.program(t, act, legal)
                traj.append((ssig, act))

            self._execution_replay.touch(self,gen_eps,t,act,stk)
            self.total_steps += 1
            if act == 0:
                ai = stk.pop()
                fi = stk.pop()
                da = dstk.pop()
                df = dstk.pop()
                ma = mstk.pop()
                mf = mstk.pop()
                ta = tstk.pop()
                tf = tstk.pop()
                used_d = mf or ma
                nt = [tf, ta] if (tf is not None and ta is not None) else None
                prev_bank = len(self.id_key)
                resolved_by_law = False
                need_rw_fallback = False
                rw_had_eval = False
                if (
                    use_law_fb
                    and active_rules
                    and nt is not None
                    and (fi, ai) not in self.app_cache
                    and self._tree_max_tool_idx(nt) < active_n_tools
                ):
                    tr0 = time.perf_counter()
                    self.rewrite_attempts += 1
                    rw, trace = rewrite_with_trace(
                        nt, active_rules, max_steps=rw_max, rule_index=active_rule_index
                    )
                    self.rewrite_wall_sec += time.perf_counter() - tr0
                    if trace and _psize(rw) < _psize(nt):
                        self.online_law_hits += 1
                        used_idxs = sorted({
                            int(st["law_idx"])
                            for st in trace
                            if 0 <= st.get("law_idx", -1) < len(active_rule_sources)
                        })
                        used_sources = sorted({active_rule_sources[li] for li in used_idxs})
                        used_derived = any(s not in _BASE_ENDO_SOURCES for s in used_sources)
                        used_revised = any(active_rule_revised[li] for li in used_idxs)
                        for li in used_idxs:
                            rek = active_rule_eq_keys[li]
                            self.online_law_hit_counts[rek] = self.online_law_hit_counts.get(rek, 0) + 1
                        for us in used_sources:
                            self.online_law_hits_by_source[us] = self.online_law_hits_by_source.get(us, 0) + 1
                        ceid = self._eval_tool_tree_cached(rw, active_teids)
                        if ceid is not None:
                            self.app_cache[(fi, ai)] = ceid
                            self.alternative_constructions += 1
                            self.online_law_evals_saved += 1
                            self._period_trace_records.append({
                                "snapshot_idx": snap_idx,
                                "period": period_num,
                                "resolution_kind": "cached_shortcut",
                                "rule_sources": used_sources,
                                "used_derived_law": bool(used_derived),
                                "used_revised_law": bool(used_revised),
                                "used_derived_or_revised_law": bool(used_derived or used_revised),
                                "fi": int(fi),
                                "ai": int(ai),
                                "resolved_eid": int(ceid),
                                "orig": nt,
                                "rewritten": rw,
                                "trace": trace,
                            })
                            eid = ceid
                            ok_b = True
                            did_eval = False
                            resolved_by_law = True
                            nt = rw
                        elif self.cfg.online_eval_uncached_rewrite:
                            rw_eid, rw_ok, rw_evals, rw_new_bank = self._eval_tool_tree_exec(
                                rw, active_teids, True, cap, period_num
                            )
                            if not rw_ok:
                                out_of_budget = True
                                break
                            self.online_rw_intermediate_evals += int(rw_evals)
                            self.online_rw_intermediate_new_bank += int(rw_new_bank)
                            if rw_eid is not None:
                                self.app_cache[(fi, ai)] = rw_eid
                                self.alternative_constructions += 1
                                self.online_uncached_rewrite_execs += 1
                                self._period_trace_records.append({
                                    "snapshot_idx": snap_idx,
                                    "period": period_num,
                                    "resolution_kind": "uncached_rewrite_exec",
                                    "rule_sources": used_sources,
                                    "used_derived_law": bool(used_derived),
                                    "used_revised_law": bool(used_revised),
                                    "used_derived_or_revised_law": bool(used_derived or used_revised),
                                    "rw_intermediate_evals": int(rw_evals),
                                    "rw_intermediate_new_bank": int(rw_new_bank),
                                    "fi": int(fi),
                                    "ai": int(ai),
                                    "resolved_eid": int(rw_eid),
                                    "orig": nt,
                                    "rewritten": rw,
                                    "trace": trace,
                                })
                                eid = rw_eid
                                ok_b = True
                                did_eval = rw_evals > 0
                                resolved_by_law = True
                                nt = rw
                            else:
                                self.online_uncached_rewrite_none += 1
                                need_rw_fallback = True
                                rw_had_eval = rw_evals > 0
                if not resolved_by_law:
                    eid, ok_b, did_eval = self._apply_ids(fi, ai, df, da, used_d, cap, period_num)
                    if need_rw_fallback:
                        self.online_uncached_rewrite_fallback_calls += 1
                if not ok_b:
                    out_of_budget = True
                    break
                if did_eval or rw_had_eval:
                    ep_had_uncached = True
                if eid is None:
                    break
                if len(self.id_key) > prev_bank:
                    new_bank_total += 1
                    if used_d:
                        new_derived_mediated += 1
                stk.append(eid)
                dstk.append(max(df, da))
                mstk.append(used_d)
                tstk.append(nt)
                if nt is not None and did_eval:
                    self._record_observed_tree(nt)
                if len(stk) == 1:
                    if use_goal and eid == goal and not hit:
                        hit = True
                        gen_hits += 1
                    if eid not in self.discovered_set:
                        self.discovered_set.add(eid)
                        self.discovered.append(eid)
                    if use_policy and t >= 1:
                        batch_obs.append((eid, list(traj)))
            else:
                idx = act - 1
                push_counts[idx] += 1
                eid = actions[idx]
                stk.append(eid)
                dstk.append(action_depth[idx])
                mstk.append(idx >= 2)
                tstk.append(idx - 2 if idx >= 2 else None)

        self._execution_replay.done(self)
        if out_of_budget:
            stop_reason = "alloc_cap"
            break

        if ep_had_uncached:
            consec_cached_eps = 0
        else:
            consec_cached_eps += 1
            if consec_cached_eps >= max_consec_cached:
                stop_reason = "cache_saturated"
                break

        if use_policy and (gen_eps % upd_every == 0):
            self._apply_policy_batch(batch_obs, na, decay, prune, use_goal)

    if use_policy and self.cfg.flush_final_batch and batch_obs:
        self._apply_policy_batch(batch_obs, na, decay, prune, use_goal)

    k_add = self.cfg.tool_add_schedule[gi] if gi < len(self.cfg.tool_add_schedule) else 0
    promoted = self._execution_replay.named.promote(self,period_num,k_add)
    ok_all, errs_all = check_dag_integrity(self.id_pair, self.id_rules, self.promoted_tool_eids)
    if not ok_all:
        self.dangling_or_cyclic_errors += len(errs_all)

    # Optional autonomous online law refresh (independently verified PROVED, size-reducing only)
    laws_refreshed_count = 0
    if (
        self.cfg.online_law_feedback
        and self.cfg.law_feedback_source != "none"
        and period_num in self.cfg.law_refresh_periods
        and len(self.promoted_tool_eids) >= 4
    ):
        tt0 = time.perf_counter()
        src_mode = str(self.cfg.law_feedback_source)
        _pre_5 = (
            int(self.endo_conjectures_tested),
            int(self.endo_conjectures_proved),
            int(self.endo_conjectures_refuted),
            int(self.endo_conjectures_invalid),
            int(self.endo_conjectures_unresolved),
        )
        _otl0 = self.online_theory.ledger
        _pre_th_5 = tuple(int(_otl0["theory_" + f]) for f in ("tested", "proved", "refuted", "invalid", "unresolved"))
        _pre_rev_5 = tuple(int(_otl0["revision_" + f]) for f in ("tested", "proved", "refuted", "invalid", "unresolved"))
        if src_mode == "batch":
            lres = self.discover_laws(
                rng_seed=int(self.cfg.seed) * 100 + period_num,
                max_tools_2var=int(self.cfg.online_law_max_tools_2var),
                max_tools_3var=int(self.cfg.online_law_max_tools_3var),
                rewrite_max_steps=6,
                ground_sub_samples=0,
                run_shuffled_ctrl=False,
            )
            sr_laws = [
                lw for lw in lres["t_min_laws"]
                if lw["status"] == VerifyStatus.PROVED.value and lw["rhs_size"] < lw["lhs_size"]
            ]
            snap_teids = [int(e) for e in lres["tool_eids"]]
        elif src_mode == "endogenous":
            eres = self.extract_endogenous_knowledge(
                max_tree_leaves=int(self.cfg.endo_max_tree_leaves),
                max_pat_size=int(self.cfg.endo_max_pat_size),
                min_shared_support=int(self.cfg.endo_min_shared_support),
                min_erase_support=int(self.cfg.endo_min_erase_support),
                lgg_bucket_cap=int(self.cfg.endo_lgg_bucket_cap),
                min_lgg_support=int(self.cfg.endo_min_lgg_support),
                max_lift_vars=int(self.cfg.endo_max_lift_vars),
                subsumption_max_steps=int(self.cfg.endo_subsumption_max_steps),
                verify_direct_mult_all=False,
                verify_ground_sample_count=0,
                classify_weak=False,
                accumulate_ledger=True,
            )
            sr_laws = [
                lw for lw in eres["tier2a_reducing_min"]
                if lw["status"] == VerifyStatus.PROVED.value and lw["rhs_size"] < lw["lhs_size"]
            ]
            snap_teids = [int(e) for e in eres["tool_eids"]]
        elif src_mode in ("endogenous_incremental", "endogenous_unified"):
            if self._online_endo_state is None:
                self._online_endo_state = PersistentEndoState(
                    max_tree_leaves=int(self.cfg.endo_max_tree_leaves),
                    max_pat_size=int(self.cfg.endo_max_pat_size),
                    min_shared_support=int(self.cfg.endo_min_shared_support),
                    min_erase_support=int(self.cfg.endo_min_erase_support),
                    lgg_bucket_cap=int(self.cfg.endo_lgg_bucket_cap),
                    min_lgg_support=int(self.cfg.endo_min_lgg_support),
                    max_lift_vars=int(self.cfg.endo_max_lift_vars),
                    subsumption_max_steps=int(self.cfg.endo_subsumption_max_steps),
                    propagate_old_edges=True,
                    compact_storage=True,
                )
            eres = self._online_endo_state.update(
                self,
                verify_direct_mult_all=False,
                verify_ground_sample_count=0,
                classify_weak=False,
                accumulate_ledger=True,
                measure_state_bytes=True,
            )
            snap_teids = [int(e) for e in eres["tool_eids"]]
            prev_carried_n = 0
            if src_mode == "endogenous_unified":
                sr_laws, theory_cycle = self.online_theory.refresh(
                    self, self._online_endo_state, eres, period_num, audit_sink=self.audit_sink
                )
                prev_carried_n = int(theory_cycle["carried_in_count"])
                if self.online_theory.mode == "coherent":
                    th = self.online_theory
                    held = {eq_key_str(lw["lhs"], lw["rhs"]) for lw in (th.active_red + th.active_bal + th.dormant_red + th.dormant_bal)}
                    self.online_law_hit_counts = {k: v for k, v in self.online_law_hit_counts.items() if k in held}
            else:
                sr_laws = [
                    lw for lw in eres["tier2a_reducing_min"]
                    if lw["status"] == VerifyStatus.PROVED.value and lw["rhs_size"] < lw["lhs_size"]
                ]
        else:
            raise ValueError(f"Unknown law_feedback_source: {src_mode!r}")
        self.theory_wall_sec += time.perf_counter() - tt0
        _post_5 = (
            int(self.endo_conjectures_tested),
            int(self.endo_conjectures_proved),
            int(self.endo_conjectures_refuted),
            int(self.endo_conjectures_invalid),
            int(self.endo_conjectures_unresolved),
        )
        _d_p = _post_5[1] - _pre_5[1]
        _d_r = _post_5[2] - _pre_5[2]
        _d_i = _post_5[3] - _pre_5[3]
        _d_u = _post_5[4] - _pre_5[4]
        _otl = self.online_theory.ledger
        _post_th_5 = tuple(int(_otl["theory_" + f]) for f in ("tested", "proved", "refuted", "invalid", "unresolved"))
        _post_rev_5 = tuple(int(_otl["revision_" + f]) for f in ("tested", "proved", "refuted", "invalid", "unresolved"))
        _ot = self.online_theory
        self.online_law_snapshot = {
            "period": int(period_num),
            "source": src_mode,
            "theory_mode": str(self.cfg.online_theory_mode),
            "tool_eids": snap_teids,
            "laws": sr_laws,
            "carried_laws_in_count": int(prev_carried_n) if src_mode in ("endogenous_incremental", "endogenous_unified") else 0,
            "carried_laws_out_count": int(len(_ot.active_red) + len(_ot.active_bal)),
            "carried_laws_out_red_count": int(len(_ot.active_red)),
            "carried_laws_out_bal_count": int(len(_ot.active_bal)),
            "dormant_laws_out_count": int(len(_ot.dormant_red) + len(_ot.dormant_bal)),
            "theory_5key_cum": {
                "tested": _post_th_5[0],
                "proved": _post_th_5[1],
                "refuted": _post_th_5[2],
                "invalid": _post_th_5[3],
                "unresolved": _post_th_5[4],
            },
            "theory_5key_delta": {
                "tested": _post_th_5[0] - _pre_th_5[0],
                "proved": _post_th_5[1] - _pre_th_5[1],
                "refuted": _post_th_5[2] - _pre_th_5[2],
                "invalid": _post_th_5[3] - _pre_th_5[3],
                "unresolved": _post_th_5[4] - _pre_th_5[4],
            },
            "status_5key_cum": {
                "tested": _post_5[0],
                "proved": _post_5[1],
                "refuted": _post_5[2],
                "invalid": _post_5[3],
                "unresolved": _post_5[4],
            },
            "status_5key_delta": {
                "tested": _post_5[0] - _pre_5[0],
                "proved": _d_p,
                "refuted": _d_r,
                "invalid": _d_i,
                "unresolved": _d_u,
            },
            "revision_5key_cum": {
                "tested": _post_rev_5[0],
                "proved": _post_rev_5[1],
                "refuted": _post_rev_5[2],
                "invalid": _post_rev_5[3],
                "unresolved": _post_rev_5[4],
            },
            "revision_5key_delta": {
                "tested": _post_rev_5[0] - _pre_rev_5[0],
                "proved": _post_rev_5[1] - _pre_rev_5[1],
                "refuted": _post_rev_5[2] - _pre_rev_5[2],
                "invalid": _post_rev_5[3] - _pre_rev_5[3],
                "unresolved": _post_rev_5[4] - _pre_rev_5[4],
            },
        }
        self.online_law_snapshot_count += 1
        emit_snapshot = True
        laws_refreshed_count = len(sr_laws)

    dt = time.perf_counter() - t0
    self.wall_sec += dt
    self.completed_periods += 1

    rec = {
        "period": period_num,
        "stop_reason": stop_reason,
        "period_target_cap": cap,
        "exec_allocs_cum": self.exec_allocs,
        "exec_allocs_delta": self.exec_allocs - allocs_start,
        "theory_allocs_cum": self.theory_allocs,
        "theory_allocs_delta": self.theory_allocs - theory_start,
        "total_allocs_cum": self.exec_allocs + self.theory_allocs,
        "unique_eval_calls_cum": self.unique_eval_calls,
        "unique_eval_calls_delta": self.unique_eval_calls - evals_start,
        "cache_hits_cum": self.cache_hits,
        "cache_hits_delta": self.cache_hits - hits_start,
        "alternative_constructions_cum": self.alternative_constructions,
        "alternative_constructions_delta": self.alternative_constructions - alt_start,
        "episodes_cum": self.total_episodes,
        "episodes_delta": self.total_episodes - eps_start,
        "stack_steps_cum": self.total_steps,
        "stack_steps_delta": self.total_steps - steps_start,
        "discovered_unique_cum": len(self.discovered),
        "discovered_unique_delta": len(self.discovered) - disc_start,
        "bank_size_cum": len(self.id_key),
        "bank_size_delta": len(self.id_key) - bank_start,
        "new_bank_derived_mediated": new_derived_mediated,
        "derived_mediated_frac": (
            round(new_derived_mediated / new_bank_total, 6) if new_bank_total > 0 else None
        ),
        "promoted_count_delta": len(promoted),
        "promoted_count_cum": len(self.promoted_tool_eids),
        "max_reuse_depth": max((m["reuse_depth"] for m in self.promoted_meta), default=0),
        "max_prim_leaves": max((m["prim_leaves"] for m in self.promoted_meta), default=1),
        "dangling_or_cyclic_errors_cum": self.dangling_or_cyclic_errors,
        "mean_reprov": round(gen_hits / gen_eps, 6) if (use_goal and gen_eps > 0) else None,
        "online_law_hits_delta": self.online_law_hits - law_hits_start,
        "online_law_evals_saved_delta": self.online_law_evals_saved - law_saved_start,
        "online_laws_active": laws_refreshed_count if laws_refreshed_count else (
            len(self.online_law_snapshot["laws"]) if self.online_law_snapshot is not None else 0
        ),
        "wall_sec": round(dt, 4),
    }
    self.period_logs.append(rec)
    if self.audit_sink is not None:
        if emit_snapshot:
            self.audit_sink("snapshot", period_num, dumps_strict_json(self.online_law_snapshot, separators=(",", ":")).encode("utf-8"))
        if self._period_trace_records:
            self.audit_sink("trace", period_num, dumps_strict_json(self._period_trace_records, separators=(",", ":")).encode("utf-8"))
    self._period_trace_records = []
    return rec
