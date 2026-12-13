"""Proof process only. Stock 1.9.0 expansion with one explicit independent scope callback."""
from types import FunctionType
from protomind_core.core import ProtoMindCore

original=ProtoMindCore.expand_equational_knowledge


def expand_equational_knowledge(
    self,
    base_tier2a,
    base_tier2b,
    ground_eqs=None,
    refuted_cands=None,
    conditional_horns=None,
    bounded_domains=None,
    enable_law_ops=True,
    enable_ground_overlap=True,
    enable_refutation_spec=True,
    cond_detach_max_ground=200,
    cond_detach_max_open=120,
    cond_detach_feed_ground=False,
    max_rounds=3,
    max_pool_size_for_next_round=600,
    max_lift_vars=4,
    max_pat_size=11,
    lgg_bucket_cap=80,
    crit_pair_max_lhs_size=7,
    crit_pair_max_out_size=10,
    ground_overlap_size_unit="leaves",
    ground_overlap_max_lhs_size=2,
    ground_overlap_max_rhs_size=1,
    ground_overlap_max_out_size=11,
    ground_overlap_direction="reduce",
    ground_overlap_reduce_max_cands_per_round=300,
    ground_overlap_expand_max_cands_per_round=120,
    refutation_spec_min_support=4,
    refutation_spec_max_pat_sum=5,
    refutation_spec_top_k=40,
    refutation_spec_max_out_size=9,
    join_check_max_steps=6,
    subsumption_max_steps=4,
    verify_max_steps=6000,
    verify_max_depth=512,
    verify_max_ops=500000,
    dag_max_steps=8000,
    dag_max_depth=512,
    dag_max_ops=8000000,
    classify_weak=True,
    accumulate_ledger=False,
    delta_processed_keys=None,
    delta_processed_ground_keys=None,
    delta_processed_ref_keys=None,
    delta_processed_n_tools=0,
    admission_gate_cfg=None,
    gate_witness_sample=0,
):
    """Uniform iterated equational knowledge expansion (Core v1.9.0, non-staged).

    `ground_overlap_size_unit` defaults to `"leaves"` (`_pleaves`,
    counting constants and variables rather than AST nodes). Supports reducing
    (`ground_law_overlap_reduce`: `gl -> gr`), expanding (`ground_law_overlap_expand`:
    `gr -> gl`), or `"both"` overlap directions, optional verified conditional Horn
    detachment (`cond_detach_ground`, `cond_detach_open`), and complete `parent_laws`
    provenance on every derived law record. Zero sk_engine.eval_demand calls.

    Semi-naive construction (`delta_processed_keys` not None): in round 1 only premise
    tuples containing an unprocessed law, a ground relation outside
    `delta_processed_ground_keys`, or a (refuted conjecture, tool) pair outside
    (`delta_processed_ref_keys`, `delta_processed_n_tools`) are combined. `cond_detach_open`
    keeps its own rule of combining conditions only with laws new in the round (in round 1 of
    semi-naive construction these are the unprocessed laws); `cond_detach_ground` is not restricted.

    Admission gate (`admission_gate_cfg` not None): every candidate is classified by an
    `AccessibilityGate` over the round-start pool before semantic verification; classes in
    `GATE_NOT_MATERIALISED` are neither verified nor materialised.
    """
    if ground_overlap_size_unit not in ("leaves", "nodes"):
        raise ValueError(f"Invalid ground_overlap_size_unit: {ground_overlap_size_unit!r}")
    if ground_overlap_direction not in ("reduce", "expand", "both"):
        raise ValueError(f"Invalid ground_overlap_direction: {ground_overlap_direction!r}")
    _gsize = _pleaves if ground_overlap_size_unit == "leaves" else _psize
    do_gl_reduce = bool(enable_ground_overlap) and ground_overlap_direction in ("reduce", "both")
    do_gl_expand = bool(enable_ground_overlap) and ground_overlap_direction in ("expand", "both")
    _epistemic = {
        "crit_pair": "deductive_from_laws",
        "ground_law_overlap_reduce": "deductive_ground_x_law_reduce",
        "ground_law_overlap_expand": "deductive_ground_x_law_expand",
        "refutation_spec": "inductive_refutation_spec",
        "erase_lift": "inductive_generalization",
        "law_lgg": "inductive_generalization",
        "cond_detach_ground": "deductive_conditional_ground",
        "cond_detach_open": "deductive_conditional_open",
    }
    allocs_before = int(self.exec_allocs + self.theory_allocs)
    evals_before = int(self.unique_eval_calls)
    t_all0 = time.perf_counter()

    tool_eids = [int(e) for e in self.promoted_tool_eids]
    n_tools = len(tool_eids)
    vstats_dag = {"calls": 0, "db_steps": 0, "db_ops": 0}
    dag = self.export_minimal_dag(tool_eids)
    db_map, dag_ref, dag_inv, dag_unr = verify_sk_dag_nodes(
        dag, max_steps=int(dag_max_steps), max_depth=int(dag_max_depth), max_ops=int(dag_max_ops), stats=vstats_dag
    )
    if dag_ref or dag_inv or dag_unr:
        raise RuntimeError(
            f"Tool DAG failed independent verification: ref={dag_ref} inv={dag_inv} unr={dag_unr}"
        )
    lemma_db = [db_map[e] for e in tool_eids]
    lemma_sk = expand_dag_to_sk(dag, tool_eids, max_leaves=4096) if classify_weak else None

    cur_sr = [dict(d) for d in base_tier2a]
    cur_eq = [dict(d) for d in base_tier2b]
    base_keys = {_eq_key_pair(d["lhs"], d["rhs"]) for d in (cur_sr + cur_eq)}
    seen = set(base_keys)
    delta_on = delta_processed_keys is not None
    if delta_on:
        new_in_prev = set(base_keys) - set(delta_processed_keys)
        proc_ground = set(delta_processed_ground_keys or ())
        proc_ref = set(delta_processed_ref_keys or ())
        proc_n_tools = int(delta_processed_n_tools)
    else:
        new_in_prev = set(base_keys)
        proc_ground = set()
        proc_ref = set()
        proc_n_tools = 0
    delta_new_round1 = len(new_in_prev)

    g_by_h = {}
    g_exp_by_r = {}
    g_by_h_new = {}
    g_exp_by_r_new = {}
    g_seen = set()
    ground_passed = len(ground_eqs) if ground_eqs else 0
    ground_eligible = 0
    if enable_ground_overlap and ground_eqs:
        for gl, gr in ground_eqs:
            if (
                isinstance(gl, list)
                and _gsize(gl) <= int(ground_overlap_max_lhs_size)
                and _gsize(gr) <= int(ground_overlap_max_rhs_size)
            ):
                hk = _leftmost_head(gl)
                if hk is not None:
                    gk_e = _eq_key_pair(gl, gr)
                    g_new = delta_on and gk_e not in proc_ground
                    g_seen.add(gk_e)
                    g_by_h.setdefault(hk, []).append((gl, gr))
                    if g_new:
                        g_by_h_new.setdefault(hk, []).append((gl, gr))
                    ground_eligible += 1
                    if do_gl_expand and _psize(gl) > _psize(gr):
                        rk_exp = gr if isinstance(gr, int) else _leftmost_head(gr)
                        if rk_exp is not None:
                            g_exp_by_r.setdefault(rk_exp, []).append((gl, gr))
                            if g_new:
                                g_exp_by_r_new.setdefault(rk_exp, []).append((gl, gr))

    cond_pool = []
    if conditional_horns:
        for ch in conditional_horns:
            al, ar = ch["antecedent"]
            cl, cr = ch["consequent"]
            if (
                pat_has_primitive_ks(al, tool_eids)
                or pat_has_primitive_ks(ar, tool_eids)
                or pat_has_primitive_ks(cl, tool_eids)
                or pat_has_primitive_ks(cr, tool_eids)
            ):
                continue
            cond_pool.append((al, ar, cl, cr, str(ch.get("kind", ""))))
    bd_dom_map = {}
    if bounded_domains:
        for bd in bounded_domains:
            bk_d = _eq_key_pair(bd["lhs"], bd["rhs"])
            bd_dom_map[bk_d] = [int(g) for g in bd.get("domain_proved", ())]

    ref_pool = []
    if enable_refutation_spec and refuted_cands:
        for rc in refuted_cands:
            rl, rr = rc["lhs"], rc["rhs"]
            nv = int(rc.get("nvars", len(pat_vars(rl) | pat_vars(rr))))
            sup = int(rc.get("support", 0))
            if nv == 1 and sup >= int(refutation_spec_min_support) and (_psize(rl) + _psize(rr)) <= int(refutation_spec_max_pat_sum):
                rk = _eq_key_pair(rl, rr)
                ref_pool.append((sup, rk, rl, rr))
        ref_pool.sort(key=lambda x: (-x[0], x[1][0], x[1][1]))
        ref_pool = ref_pool[: int(refutation_spec_top_k)]

    ops_order = (
        "erase_lift",
        "law_lgg",
        "crit_pair",
        "ground_law_overlap_reduce",
        "ground_law_overlap_expand",
        "refutation_spec",
        "cond_detach_ground",
        "cond_detach_open",
    )
    gl_reduce_raw_total = 0
    gl_expand_raw_total = 0
    expanding_proved_records = []
    derivation_dag_all = {}
    detached_ground_records = []
    detached_ground_fed = 0
    seen_detached_g = set()
    vstats = {"tool_dag": vstats_dag}
    for op in ops_order:
        vstats[op] = {"calls": 0, "db_steps": 0, "db_ops": 0}
    op_counts_total = {op: _blank_vcounts() for op in ops_order}
    gate_counts = {op: Counter() for op in ops_order}
    gate_balanced_short = Counter()
    gate_wits = []
    gate_exp = []
    gate_wall = 0.0
    gate_on = admission_gate_cfg is not None
    gate_experience = gate_on and admission_gate_cfg.get("experience") is not None
    last_round_premise_keys = set()
    rounds_log = []
    stop_reason = "max_rounds"
    weak_cache = {}
    t_prune_total = 0.0
    t_weak_total = 0.0

    def _compose_sub(s1, s2):
        out_s = {vk: _apply_sub(vv, s2) for vk, vv in s1.items()}
        out_s.update(s2)
        return out_s

    if cond_pool and int(cond_detach_max_ground) > 0:
        dg_cands = {}
        for al, ar, cl, cr, ckind in cond_pool:
            ak = _eq_key_pair(al, ar)
            for g in bd_dom_map.get(ak, ()):
                il = _subst_pat_int(cl, {0: g})
                ir = _subst_pat_int(cr, {0: g})
                ori = _orient_law(il, ir)
                if ori is None or ori[2] != 0:
                    continue
                ol, or_, _ = ori
                if _psize(ol) > int(max_pat_size) or _psize(or_) > int(max_pat_size):
                    continue
                if pat_has_primitive_ks(ol, tool_eids) or pat_has_primitive_ks(or_, tool_eids):
                    continue
                gk = _eq_key_pair(ol, or_)
                if gk not in dg_cands:
                    dg_cands[gk] = (
                        ol, or_,
                        {"antecedent": [al, ar], "consequent": [cl, cr], "kind": ckind},
                        int(g),
                        [_subst_pat_int(al, {0: g}), _subst_pat_int(ar, {0: g})],
                    )
            if ground_eqs:
                for gl, gr in ground_eqs:
                    for a1, a2 in ((al, ar), (ar, al)):
                        s1 = _unify_pats(a1, gl)
                        if s1 is None:
                            continue
                        s2 = _unify_pats(_apply_sub(a2, s1), gr)
                        if s2 is None:
                            continue
                        sub = _compose_sub(s1, s2)
                        il = _apply_sub(cl, sub)
                        ir = _apply_sub(cr, sub)
                        ori = _orient_law(il, ir)
                        if ori is None or ori[2] != 0:
                            continue
                        ol, or_, _ = ori
                        if _psize(ol) > int(max_pat_size) or _psize(or_) > int(max_pat_size):
                            continue
                        if pat_has_primitive_ks(ol, tool_eids) or pat_has_primitive_ks(or_, tool_eids):
                            continue
                        gk = _eq_key_pair(ol, or_)
                        if gk not in dg_cands:
                            b_val = sub.get(0) if isinstance(sub.get(0), int) else None
                            dg_cands[gk] = (
                                ol, or_,
                                {"antecedent": [al, ar], "consequent": [cl, cr], "kind": ckind},
                                b_val,
                                [gl, gr],
                            )
        ordered_dg = sorted(
            dg_cands.items(),
            key=lambda kv: (_psize(kv[1][0]) + _psize(kv[1][1]), kv[0][0], kv[0][1]),
        )[: int(cond_detach_max_ground)]
        for gk, (ol, or_, pcond, btool, ant_g) in ordered_dg:
            if gk in seen_detached_g:
                continue
            seen_detached_g.add(gk)
            st_dg, _ = verify_open_equiv_db(
                ol, or_, lemma_db,
                max_steps=int(verify_max_steps),
                max_depth=int(verify_max_depth),
                max_ops=int(verify_max_ops),
                stats=vstats["cond_detach_ground"],
            )
            op_counts_total["cond_detach_ground"][st_dg.value] += 1
            if st_dg == VerifyStatus.PROVED:
                fed = False
                if (
                    cond_detach_feed_ground
                    and enable_ground_overlap
                    and gk not in g_seen
                    and isinstance(ol, list)
                    and _gsize(ol) <= int(ground_overlap_max_lhs_size)
                    and _gsize(or_) <= int(ground_overlap_max_rhs_size)
                ):
                    hk = _leftmost_head(ol)
                    if hk is not None:
                        g_seen.add(gk)
                        g_by_h.setdefault(hk, []).append((ol, or_))
                        ground_eligible += 1
                        detached_ground_fed += 1
                        fed = True
                        if do_gl_expand and _psize(ol) > _psize(or_):
                            rk_exp = or_ if isinstance(or_, int) else _leftmost_head(or_)
                            if rk_exp is not None:
                                g_exp_by_r.setdefault(rk_exp, []).append((ol, or_))
                detached_ground_records.append({
                    "lhs": ol,
                    "rhs": or_,
                    "nvars": 0,
                    "lhs_size": int(_psize(ol)),
                    "rhs_size": int(_psize(or_)),
                    "source": "cond_detach_ground",
                    "epistemic_class": _epistemic["cond_detach_ground"],
                    "status": VerifyStatus.PROVED.value,
                    "parent_cond": pcond,
                    "binding_tool": btool,
                    "antecedent_ground": ant_g,
                    "fed_to_ground_overlap": bool(fed),
                })

    for rd in range(1, max(1, int(max_rounds)) + 1):
        t_rd0 = time.perf_counter()
        rd_counts = {op: _blank_vcounts() for op in ops_order}
        rd_ops_before = sum(v["db_ops"] for v in vstats.values())
        sr_pairs = [(d["lhs"], d["rhs"]) for d in cur_sr]
        _rw_nf = _make_rw_nf(sr_pairs) if sr_pairs else None
        _joinable_seen = set()

        def _is_joinable(l, r):
            if _rw_nf is None:
                return l == r
            jsteps = int(join_check_max_steps)
            return _rw_nf(l, jsteps) == _rw_nf(r, jsteps)

        pool_tagged = [
            (d["lhs"], d["rhs"], "red", _eq_key_pair(d["lhs"], d["rhs"]) in new_in_prev)
            for d in cur_sr
        ] + [
            (d["lhs"], d["rhs"], "bal", _eq_key_pair(d["lhs"], d["rhs"]) in new_in_prev)
            for d in cur_eq
        ]
        last_round_premise_keys = {_eq_key_pair(d["lhs"], d["rhs"]) for d in (cur_sr + cur_eq)}
        pair_needs_new = rd > 1 or delta_on
        raw_proved = {}
        gate = None
        if gate_on:
            t_g0 = time.perf_counter()
            gate = AccessibilityGate(
                cur_sr,
                cur_eq,
                base_keys=admission_gate_cfg.get("base_keys", ()),
                dormant_keys=admission_gate_cfg.get("dormant_keys", ()),
                rw_steps=int(admission_gate_cfg["rw_steps"]),
                max_nodes=int(admission_gate_cfg["max_nodes"]),
                max_term_size=int(admission_gate_cfg["max_term_size"]),
                short_steps=int(admission_gate_cfg["short_steps"]),
                experience=admission_gate_cfg["experience"],
            )
            gate_wall += time.perf_counter() - t_g0

        def _test_cand(ol, or_, onv, src, extra):
            k = _eq_key_pair(ol, or_)
            if k in seen:
                return False
            seen.add(k)
            if gate is not None:
                gcls, gwit = gate.classify(ol, or_, with_witness=len(gate_wits) < int(gate_witness_sample))
                gate_counts[src][gcls] += 1
                if gate_experience and gcls in ("S", "U"):
                    if _psize(or_) < _psize(ol):
                        gate_exp.append({"op": src, "round": int(rd), "lhs": ol, "rhs": or_, "class": gcls,
                                         "witness": gwit if gcls == "U" else None})
                    elif gcls == "S":
                        gate_balanced_short[src] += 1
                if gcls in GATE_NOT_MATERIALISED:
                    if gwit is not None:
                        gate_wits.append({"op": src, "round": int(rd), "lhs": ol, "rhs": or_, "class": gcls, "witness": gwit})
                    return False
            st, _ = verify_open_equiv_db(
                ol, or_, lemma_db,
                max_steps=int(verify_max_steps),
                max_depth=int(verify_max_depth),
                max_ops=int(verify_max_ops),
                stats=vstats[src],
            )
            sv = st.value
            rd_counts[src][sv] += 1
            op_counts_total[src][sv] += 1
            if st == VerifyStatus.PROVED:
                raw_proved[k] = (ol, or_, int(onv), src, rd, extra)
                return True
            return False

        if enable_law_ops:
            # erase_lift (only seeded by laws newly present for this round)
            el_front = [(l, r, tg) for l, r, tg, is_new in pool_tagged if is_new]
            while el_front:
                nxt = []
                for l, r, tg in el_front:
                    vs = pat_vars(l) | pat_vars(r)
                    nv = (max(vs) + 1) if vs else 0
                    if nv >= int(max_lift_vars):
                        continue
                    for pth, _sub in _const_paths(l):
                        nl = _rep_path(l, pth, ["V", nv])
                        ori = _orient_law(nl, r)
                        if ori is None or ori[2] <= 0:
                            continue
                        gl, gr, gnv = ori
                        if _psize(gl) > int(max_pat_size) or _psize(gr) > int(max_pat_size):
                            continue
                        if pat_has_primitive_ks(gl, tool_eids) or pat_has_primitive_ks(gr, tool_eids):
                            continue
                        if _test_cand(gl, gr, gnv, "erase_lift", {"parent_laws": [[l, r]]}):
                            nxt.append((gl, gr, tg))
                el_front = nxt

            # law_lgg
            lgg_buckets = {}
            for l, r, tg, is_new in pool_tagged:
                lgg_buckets.setdefault((_skel(l, 2), _skel(r, 2)), []).append((l, r, tg, is_new))
            lgg_cands = {}
            for bk in sorted(lgg_buckets):
                items = lgg_buckets[bk][: int(lgg_bucket_cap)]
                m = len(items)
                for i in range(m):
                    l1, r1, _t1, n1 = items[i]
                    for j in range(i + 1, m):
                        l2, r2, _t2, n2 = items[j]
                        if pair_needs_new and not (n1 or n2):
                            continue
                        gen = _lgg_pair([l1, r1], [l2, r2])
                        gl, gr = gen[0], gen[1]
                        if not _has_var(gl) or (isinstance(gl, list) and gl[0] == "V"):
                            continue
                        if not pat_vars(gr).issubset(pat_vars(gl)):
                            continue
                        ori = _orient_law(gl, gr)
                        if ori is None or ori[2] <= 0:
                            continue
                        ol, or_, onv = ori
                        if _psize(ol) > int(max_pat_size) or _psize(or_) > int(max_pat_size):
                            continue
                        if pat_has_primitive_ks(ol, tool_eids) or pat_has_primitive_ks(or_, tool_eids):
                            continue
                        k = _eq_key_pair(ol, or_)
                        if k not in seen and k not in lgg_cands:
                            lgg_cands[k] = (ol, or_, int(onv), [[l1, r1], [l2, r2]])
            for k in sorted(lgg_cands):
                ol, or_, onv, plaws = lgg_cands[k]
                _test_cand(ol, or_, onv, "law_lgg", {"parent_laws": plaws})

            # crit_pair (head-indexed in exact (i, j, path) order; filter orientation/seen before joinability)
            small_laws = [(l, r, tg, is_new) for l, r, tg, is_new in pool_tagged if _psize(l) <= int(crit_pair_max_lhs_size)]
            _cp_sub_by_hk = {}
            _cp_sub_wild = []
            for _j, (_l2, _r2, _t2, _n2) in enumerate(small_laws):
                for _pi, (_pth, _sub) in enumerate(_nonvar_paths(_l2)):
                    _hk2 = _leftmost_head(_sub)
                    if _hk2 is None:
                        _cp_sub_wild.append((_j, _pi))
                    else:
                        _cp_sub_by_hk.setdefault(_hk2, []).append((_j, _pi))
            _cp_cand_cache = {}
            _cp_shift_cache = {}
            _cp_all_subs = None
            for i, (l1, r1, _t1, n1) in enumerate(small_laws):
                vs1 = pat_vars(l1) | pat_vars(r1)
                off = (max(vs1) + 1) if vs1 else 0
                sh_map = _cp_shift_cache.get(off)
                if sh_map is None:
                    sh_map = {}
                    _cp_shift_cache[off] = sh_map
                hk1 = _leftmost_head(l1)
                if hk1 is None:
                    if _cp_all_subs is None:
                        _cp_all_subs = sorted(
                            [x for lst in _cp_sub_by_hk.values() for x in lst] + _cp_sub_wild
                        )
                    cand_locs = _cp_all_subs
                else:
                    cand_locs = _cp_cand_cache.get(hk1)
                    if cand_locs is None:
                        base_lst = _cp_sub_by_hk.get(hk1, ())
                        cand_locs = sorted(list(base_lst) + _cp_sub_wild) if _cp_sub_wild else base_lst
                        _cp_cand_cache[hk1] = cand_locs
                l1_is_list = isinstance(l1, list)
                for j, pi in cand_locs:
                    l2, r2, _t2, n2 = small_laws[j]
                    if pair_needs_new and not (n1 or n2):
                        continue
                    sh_entry = sh_map.get(j)
                    if sh_entry is None:
                        l2s = _shift_vars(l2, off)
                        r2s = _shift_vars(r2, off)
                        sh_entry = (l2s, r2s, list(_nonvar_paths(l2s)))
                        sh_map[j] = sh_entry
                    l2s, r2s, pths2 = sh_entry
                    pth, sub = pths2[pi]
                    if i == j and pth == ():
                        continue
                    if type(sub) is int and l1_is_list:
                        continue
                    sigma = _unify_pats(l1, sub)
                    if sigma is None:
                        continue
                    cp1 = _apply_sub(r2s, sigma)
                    cp2 = _apply_sub(_rep_path(l2s, pth, r1), sigma)
                    if cp1 == cp2:
                        continue
                    if _psize(cp1) > int(crit_pair_max_out_size) or _psize(cp2) > int(crit_pair_max_out_size):
                        continue
                    ori = _orient_law(cp1, cp2)
                    if ori is None or ori[2] <= 0:
                        continue
                    ol, or_, onv = ori
                    k = _eq_key_pair(ol, or_)
                    if k in seen or k in _joinable_seen:
                        continue
                    if pat_has_primitive_ks(ol, tool_eids) or pat_has_primitive_ks(or_, tool_eids):
                        continue
                    if _is_joinable(ol, or_):
                        _joinable_seen.add(k)
                        continue
                    _test_cand(ol, or_, onv, "crit_pair", {"parent_laws": [[l1, r1], [l2, r2]]})

        if do_gl_reduce and g_by_h:
            gl_cands = {}
            for ll, lr, _tg, is_new in pool_tagged:
                g_map = g_by_h if is_new else (g_by_h_new if rd == 1 else {})
                if not g_map:
                    continue
                parent_sum = int(_psize(ll) + _psize(lr))
                for s_pat, o_pat in ((ll, lr), (lr, ll)):
                    for pth, sub in _nonvar_paths(s_pat):
                        if isinstance(sub, int):
                            continue
                        hk = _leftmost_head(sub)
                        if hk is None:
                            continue
                        for gl, gr in g_map.get(hk, ()):
                            sigma = _unify_pats(gl, sub)
                            if sigma is None:
                                continue
                            ns = _rep_path(_apply_sub(s_pat, sigma), pth, gr)
                            no = _apply_sub(o_pat, sigma)
                            if ns == no:
                                continue
                            ori = _orient_law(ns, no)
                            if ori is None or ori[2] <= 0:
                                continue
                            ol, or_, onv = ori
                            out_sum = int(_psize(ol) + _psize(or_))
                            if out_sum > int(ground_overlap_max_out_size):
                                continue
                            if pat_has_primitive_ks(ol, tool_eids) or pat_has_primitive_ks(or_, tool_eids):
                                continue
                            if _is_joinable(ol, or_):
                                continue
                            k = _eq_key_pair(ol, or_)
                            if k not in seen and k not in gl_cands:
                                gl_cands[k] = (ol, or_, int(onv), [gl, gr], [ll, lr], [ns, no], out_sum - parent_sum)
            gl_reduce_raw_total += len(gl_cands)
            ordered_red = sorted(
                gl_cands.items(),
                key=lambda kv: (_psize(kv[1][0]) + _psize(kv[1][1]), kv[0][0], kv[0][1]),
            )[: int(ground_overlap_reduce_max_cands_per_round)]
            for _k, (ol, or_, onv, gpar, lpar, unori, sdelta) in ordered_red:
                _test_cand(
                    ol, or_, onv, "ground_law_overlap_reduce",
                    {
                        "parent_ground": gpar,
                        "parent_laws": [lpar],
                        "unoriented_pair": unori,
                        "derivation_direction": "reduce_gl_to_gr",
                        "size_delta": int(sdelta),
                    },
                )

        if do_gl_expand and g_exp_by_r:
            gle_cands = {}
            for ll, lr, _tg, is_new in pool_tagged:
                ge_map = g_exp_by_r if is_new else (g_exp_by_r_new if rd == 1 else {})
                if not ge_map:
                    continue
                parent_sum = int(_psize(ll) + _psize(lr))
                for s_pat, o_pat in ((ll, lr), (lr, ll)):
                    for pth, sub in _nonvar_paths(s_pat):
                        rk_exp = sub if isinstance(sub, int) else _leftmost_head(sub)
                        if rk_exp is None:
                            continue
                        for gl, gr in ge_map.get(rk_exp, ()):
                            if isinstance(gr, int):
                                if sub != gr:
                                    continue
                                sigma = {}
                            else:
                                if isinstance(sub, int):
                                    continue
                                sigma = _unify_pats(gr, sub)
                                if sigma is None:
                                    continue
                            ns = _rep_path(_apply_sub(s_pat, sigma), pth, gl)
                            no = _apply_sub(o_pat, sigma)
                            if ns == no:
                                continue
                            ori = _orient_law(ns, no)
                            if ori is None or ori[2] <= 0:
                                continue
                            ol, or_, onv = ori
                            out_sum = int(_psize(ol) + _psize(or_))
                            if out_sum > int(ground_overlap_max_out_size):
                                continue
                            if pat_has_primitive_ks(ol, tool_eids) or pat_has_primitive_ks(or_, tool_eids):
                                continue
                            k = _eq_key_pair(ol, or_)
                            if k not in seen and k not in gle_cands:
                                gle_cands[k] = (
                                    ol, or_, int(onv), [gl, gr], [ll, lr], [ns, no],
                                    out_sum - parent_sum, bool(_is_joinable(ol, or_)),
                                )
            gl_expand_raw_total += len(gle_cands)
            ordered_exp = sorted(
                gle_cands.items(),
                key=lambda kv: (_psize(kv[1][0]) + _psize(kv[1][1]), -kv[1][6], kv[0][0], kv[0][1]),
            )[: int(ground_overlap_expand_max_cands_per_round)]
            for _k, (ol, or_, onv, gpar, lpar, unori, sdelta, j_sr) in ordered_exp:
                extra_e = {
                    "parent_ground": gpar,
                    "parent_laws": [lpar],
                    "unoriented_pair": unori,
                    "derivation_direction": "expand_gr_to_gl",
                    "size_delta": int(sdelta),
                    "joinable_by_round_sr": bool(j_sr),
                }
                if _test_cand(ol, or_, onv, "ground_law_overlap_expand", extra_e):
                    expanding_proved_records.append({
                        "lhs": ol,
                        "rhs": or_,
                        "nvars": int(onv),
                        "lhs_size": int(_psize(ol)),
                        "rhs_size": int(_psize(or_)),
                        "source": "ground_law_overlap_expand",
                        "epistemic_class": _epistemic["ground_law_overlap_expand"],
                        "round_discovered": int(rd),
                        "status": VerifyStatus.PROVED.value,
                        **extra_e,
                    })

        if enable_refutation_spec and rd == 1 and ref_pool:
            for sup, _rk, rl, rr in ref_pool:
                rl_s = _shift_vars(rl, 1)
                rr_s = _shift_vars(rr, 1)
                ref_done = delta_on and _rk in proc_ref
                for f in range(n_tools):
                    if ref_done and f < proc_n_tools:
                        continue
                    sub_t = [f, ["V", 0]]
                    nl = _apply_sub(rl_s, {1: sub_t})
                    nr = _apply_sub(rr_s, {1: sub_t})
                    if nl == nr:
                        continue
                    ori = _orient_law(nl, nr)
                    if ori is None or ori[2] <= 0:
                        continue
                    ol, or_, onv = ori
                    if _psize(ol) + _psize(or_) > int(refutation_spec_max_out_size):
                        continue
                    if pat_has_primitive_ks(ol, tool_eids) or pat_has_primitive_ks(or_, tool_eids):
                        continue
                    k = _eq_key_pair(ol, or_)
                    if k in seen:
                        continue
                    if _is_joinable(ol, or_):
                        continue
                    _test_cand(
                        ol, or_, onv, "refutation_spec",
                        {"parent_laws": [], "parent_refuted": [rl, rr], "parent_refuted_support": int(sup), "spec_tool_idx": int(f)},
                    )

        if enable_refutation_spec and rd == 1:
            self._execution_replay.restrict(
                refuted_cands, tool_eids, max_pat_size, seen, _is_joinable,
                _test_cand, gate_counts["refutation_spec"], rd_counts["refutation_spec"],
            )

        if cond_pool and int(cond_detach_max_open) > 0:
            do_cands = {}
            for al, ar, cl, cr, ckind in cond_pool:
                cvs = pat_vars(al) | pat_vars(ar) | pat_vars(cl) | pat_vars(cr)
                off_c = (max(cvs) + 1) if cvs else 0
                for ll, lr, _tg, is_new in pool_tagged:
                    if not is_new:
                        continue
                    ll_s = _shift_vars(ll, off_c)
                    lr_s = _shift_vars(lr, off_c)
                    for a1, a2 in ((al, ar), (ar, al)):
                        s1 = _unify_pats(a1, ll_s)
                        if s1 is None:
                            continue
                        s2 = _unify_pats(_apply_sub(a2, s1), _apply_sub(lr_s, s1))
                        if s2 is None:
                            continue
                        sub = _compose_sub(s1, s2)
                        il = _apply_sub(cl, sub)
                        ir = _apply_sub(cr, sub)
                        if il == ir:
                            continue
                        ori = _orient_law(il, ir)
                        if ori is None or ori[2] <= 0:
                            continue
                        ol, or_, onv = ori
                        if _psize(ol) > int(max_pat_size) or _psize(or_) > int(max_pat_size):
                            continue
                        if pat_has_primitive_ks(ol, tool_eids) or pat_has_primitive_ks(or_, tool_eids):
                            continue
                        if _is_joinable(ol, or_):
                            continue
                        k = _eq_key_pair(ol, or_)
                        if k not in seen and k not in do_cands:
                            do_cands[k] = (
                                ol, or_, int(onv),
                                [[ll, lr]],
                                {"antecedent": [al, ar], "consequent": [cl, cr], "kind": ckind},
                            )
            ordered_do = sorted(
                do_cands.items(),
                key=lambda kv: (_psize(kv[1][0]) + _psize(kv[1][1]), kv[0][0], kv[0][1]),
            )[: int(cond_detach_max_open)]
            for _k, (ol, or_, onv, plaws, pcond) in ordered_do:
                _test_cand(ol, or_, onv, "cond_detach_open", {"parent_laws": plaws, "parent_cond": pcond})

        t_p0 = time.perf_counter()
        new_sr_raw = []
        new_eq_raw = []
        for k in sorted(raw_proved):
            fl, fr, nv, src, rdisc, extra = raw_proved[k]
            lsz = int(_psize(fl))
            rsz = int(_psize(fr))
            lvars = pat_vars(fl)
            rvars = pat_vars(fr)
            rec = {
                "lhs": fl,
                "rhs": fr,
                "nvars": int(nv),
                "tier": "unified_reducing" if rsz < lsz else ("unified_balanced" if rsz == lsz else "unified_expanding"),
                "source": src,
                "epistemic_class": _epistemic[src],
                "round_discovered": int(rdisc),
                "weak_class": "weak_unresolved",
                "all_vars_retained": bool(lvars == rvars),
                "is_nonlinear": bool(_is_nonlinear(fl)),
                "var_headed_lhs": bool(_leftmost_head(fl) is None),
                "lhs_size": lsz,
                "rhs_size": rsz,
                "status": VerifyStatus.PROVED.value,
                **extra,
            }
            dkey = eq_key_str(fl, fr)
            if dkey not in derivation_dag_all:
                dag_entry = {
                    "lhs": fl,
                    "rhs": fr,
                    "tier": rec["tier"],
                    "source": src,
                    "round_discovered": int(rdisc),
                    "parent_laws": list(extra.get("parent_laws", ())),
                }
                if "parent_ground" in extra:
                    dag_entry["parent_ground"] = extra["parent_ground"]
                if "parent_refuted" in extra:
                    dag_entry["parent_refuted"] = extra["parent_refuted"]
                if "parent_cond" in extra:
                    dag_entry["parent_cond"] = extra["parent_cond"]
                derivation_dag_all[dkey] = dag_entry
            if rsz < lsz:
                new_sr_raw.append(rec)
            elif rsz == lsz:
                new_eq_raw.append(rec)

        prev_keys = {_eq_key_pair(d["lhs"], d["rhs"]) for d in (cur_sr + cur_eq)}
        joint_sr = list(cur_sr) + new_sr_raw
        joint_sr.sort(
            key=lambda d: (
                d["lhs_size"],
                d["rhs_size"],
                0 if _eq_key_pair(d["lhs"], d["rhs"]) in prev_keys else 1,
                _stable_pat_key(d["lhs"]),
                _stable_pat_key(d["rhs"]),
            )
        )
        cur_sr = lossless_backward_subsumption(joint_sr, max_steps=int(subsumption_max_steps))
        c_sr_pairs = [(d["lhs"], d["rhs"]) for d in cur_sr]
        c_sr_nf = _make_rw_nf(c_sr_pairs) if c_sr_pairs else None
        joint_eq = []
        eq_seen = set()
        for d in sorted(
            list(cur_eq) + new_eq_raw,
            key=lambda d: (
                d["lhs_size"],
                d["rhs_size"],
                0 if _eq_key_pair(d["lhs"], d["rhs"]) in prev_keys else 1,
                _stable_pat_key(d["lhs"]),
                _stable_pat_key(d["rhs"]),
            ),
        ):
            ek = _eq_key_pair(d["lhs"], d["rhs"])
            if ek in eq_seen:
                continue
            if c_sr_nf is not None:
                ssteps = int(subsumption_max_steps)
                if c_sr_nf(d["lhs"], ssteps) == c_sr_nf(d["rhs"], ssteps):
                    continue
            eq_seen.add(ek)
            joint_eq.append(d)
        cur_eq = joint_eq
        t_prune_total += time.perf_counter() - t_p0

        cur_keys = {_eq_key_pair(d["lhs"], d["rhs"]) for d in (cur_sr + cur_eq)}
        new_in_prev = cur_keys - prev_keys
        added_red = sum(1 for d in cur_sr if _eq_key_pair(d["lhs"], d["rhs"]) in new_in_prev)
        added_bal = sum(1 for d in cur_eq if _eq_key_pair(d["lhs"], d["rhs"]) in new_in_prev)
        rd_tot_vc = _blank_vcounts()
        for op in ops_order:
            for sk_v in rd_tot_vc:
                rd_tot_vc[sk_v] += rd_counts[op][sk_v]
        if gate is not None:
            gate_wall += gate.wall_sec
        rounds_log.append({
            "round": int(rd),
            "raw_proved": len(raw_proved),
            "admitted_min_reducing": int(added_red),
            "admitted_min_balanced": int(added_bal),
            "pool_size_after": len(cur_sr) + len(cur_eq),
            "by_operator": {op: _status_5key(rd_counts[op]) for op in ops_order},
            "status_5key": _status_5key(rd_tot_vc),
            "verifier_db_ops_delta": int(sum(v["db_ops"] for v in vstats.values()) - rd_ops_before),
            "wall_sec": round(time.perf_counter() - t_rd0, 4),
        })
        if not new_in_prev:
            stop_reason = "fixpoint"
            break
        if rd < int(max_rounds) and (len(cur_sr) + len(cur_eq)) > int(max_pool_size_for_next_round):
            stop_reason = "pool_cap"
            break

    new_red_min = [d for d in cur_sr if _eq_key_pair(d["lhs"], d["rhs"]) not in base_keys]
    new_bal_min = [d for d in cur_eq if _eq_key_pair(d["lhs"], d["rhs"]) not in base_keys]
    t_w0 = time.perf_counter()
    if classify_weak and lemma_sk is not None and all(s is not None for s in lemma_sk):
        for d in new_red_min + new_bal_min:
            wk = _eq_key_pair(d["lhs"], d["rhs"])
            wc = weak_cache.get(wk)
            if wc is None:
                wc = classify_law_weak_vs_ext(d["lhs"], d["rhs"], lemma_sk)
                weak_cache[wk] = wc
            d["weak_class"] = wc
    t_weak_total = time.perf_counter() - t_w0

    tot_vc = _blank_vcounts()
    for op in ops_order:
        for sk_v in tot_vc:
            tot_vc[sk_v] += op_counts_total[op][sk_v]
    tot_5 = _status_5key(tot_vc)
    tot_calls = sum(v["calls"] for v in vstats.values())
    tot_steps = sum(v["db_steps"] for v in vstats.values())
    tot_ops = sum(v["db_ops"] for v in vstats.values())
    repr_bytes = len(
        dumps_strict_json({"new_red": new_red_min, "new_bal": new_bal_min}, separators=(",", ":")).encode("utf-8")
    )
    t_total = time.perf_counter() - t_all0

    if accumulate_ledger:
        self.endo_verifier_calls += int(tot_calls)
        self.endo_verifier_db_steps += int(tot_steps)
        self.endo_verifier_db_ops += int(tot_ops)
        self.endo_verify_wall_sec += float(t_total - t_prune_total - t_weak_total)
        self.endo_prune_wall_sec += float(t_prune_total)
        self.endo_weak_wall_sec += float(t_weak_total)
        self.endo_conjectures_tested += int(tot_5["tested"])
        self.endo_conjectures_proved += int(tot_5["proved"])
        self.endo_conjectures_refuted += int(tot_5["refuted"])
        self.endo_conjectures_invalid += int(tot_5["invalid"])
        self.endo_conjectures_unresolved += int(tot_5["unresolved"])

    new_all = new_red_min + new_bal_min
    final_min_str_keys = {eq_key_str(d["lhs"], d["rhs"]) for d in (cur_sr + cur_eq)}
    derivation_dag_out = {}
    for dkey in sorted(derivation_dag_all):
        ent = dict(derivation_dag_all[dkey])
        ent["subsumed_in_final"] = bool(dkey not in final_min_str_keys)
        derivation_dag_out[dkey] = ent
    by_op_5 = {op: _status_5key(op_counts_total[op]) for op in ops_order}
    return {
        "n_tools": n_tools,
        "tool_eids": tool_eids,
        "ground_eqs_passed": int(ground_passed),
        "ground_eqs_eligible": int(ground_eligible),
        "ground_overlap_size_unit": str(ground_overlap_size_unit),
        "ground_overlap_direction": str(ground_overlap_direction),
        "refuted_cands_eligible": len(ref_pool),
        "manipulation_checks": {
            "ground_overlap_size_unit": str(ground_overlap_size_unit),
            "ground_overlap_direction": str(ground_overlap_direction),
            "ground_eqs_passed": int(ground_passed),
            "ground_eqs_eligible": int(ground_eligible),
            "gl_reduce_raw_candidates": int(gl_reduce_raw_total),
            "gl_reduce_tested": int(by_op_5["ground_law_overlap_reduce"]["tested"]),
            "gl_expand_raw_candidates": int(gl_expand_raw_total),
            "gl_expand_tested": int(by_op_5["ground_law_overlap_expand"]["tested"]),
            "refutation_spec_eligible": len(ref_pool),
            "refutation_spec_round_policy": "round_1_only_fixed_ref_pool_and_tools",
        },
        "rounds_executed": len(rounds_log),
        "stop_reason": stop_reason,
        "rounds": rounds_log,
        "by_operator": by_op_5,
        "status_5key": tot_5,
        "base_min_total": len(base_tier2a) + len(base_tier2b),
        "new_reducing_min_count": len(new_red_min),
        "new_balanced_min_count": len(new_bal_min),
        "new_min_total": len(new_all),
        "new_min_by_source": {str(k): int(v) for k, v in sorted(Counter(d["source"] for d in new_all).items())},
        "new_min_by_epistemic_class": {
            str(k): int(v) for k, v in sorted(Counter(d["epistemic_class"] for d in new_all).items())
        },
        "new_min_by_round": {
            str(k): int(v) for k, v in sorted(Counter(d["round_discovered"] for d in new_all).items())
        },
        "new_min_by_nvars": {str(k): int(v) for k, v in sorted(Counter(d["nvars"] for d in new_all).items())},
        "new_min_multivar": sum(1 for d in new_all if d["nvars"] >= 2),
        "combined_min_reducing_count": len(cur_sr),
        "combined_min_balanced_count": len(cur_eq),
        "new_reducing_min": new_red_min,
        "new_balanced_min": new_bal_min,
        "combined_min_reducing": cur_sr,
        "combined_min_balanced": cur_eq,
        "expanding_proved_count": len(expanding_proved_records),
        "expanding_proved_records": expanding_proved_records,
        "derivation_dag_all_proved_count": len(derivation_dag_out),
        "derivation_dag_all_proved": derivation_dag_out,
        "detached_ground_count": len(detached_ground_records),
        "detached_ground_fed_count": int(detached_ground_fed),
        "detached_ground_records": detached_ground_records,
        "delta": {
            "enabled": bool(delta_on),
            "new_premises_round1": int(delta_new_round1),
            "processed_premises_round1": int(len(base_keys) - delta_new_round1),
            "premise_keys_last_round": sorted(f"{a}=={b}" for a, b in last_round_premise_keys),
            "ground_keys_eligible": sorted(f"{a}=={b}" for a, b in g_seen),
            "ref_keys_eligible": sorted(f"{rk[0]}=={rk[1]}" for _s, rk, _l, _r in ref_pool),
            "n_tools": int(n_tools),
        },
        "gate": {
            "enabled": bool(gate_on),
            "counts_by_op": {op: {str(c): int(v) for c, v in sorted(gate_counts[op].items())} for op in ops_order},
            "not_materialised_total": int(
                sum(v for op in ops_order for c, v in gate_counts[op].items() if c in GATE_NOT_MATERIALISED)
            ),
            "passed_to_verification_total": int(
                sum(v for op in ops_order for c, v in gate_counts[op].items() if c in GATE_MATERIALISE)
            ),
            "witness_samples": gate_wits,
            "experience_decisions": gate_exp,
            **({"balanced_short_by_op": {op: gate_balanced_short[op] for op in ops_order}} if gate_experience else {}),
        },
        "verification_budget": {
            "dag_max_steps": int(dag_max_steps),
            "dag_max_depth": int(dag_max_depth),
            "dag_max_ops": int(dag_max_ops),
            "law_max_steps": int(verify_max_steps),
            "law_max_depth": int(verify_max_depth),
            "law_max_ops": int(verify_max_ops),
        },
        "cost_ledger": {
            "sk_eval_allocs": int((self.exec_allocs + self.theory_allocs) - allocs_before),
            "sk_unique_evals_delta": int(self.unique_eval_calls - evals_before),
            "verifier_calls_total": int(tot_calls),
            "verifier_db_steps_total": int(tot_steps),
            "verifier_db_ops_total": int(tot_ops),
            "verifier_breakdown": vstats,
            "prune_wall_sec": round(t_prune_total, 4),
            "weak_class_wall_sec": round(t_weak_total, 4),
            "gate_checks_total": int(sum(sum(gate_counts[op].values()) for op in ops_order)),
            "gate_wall_sec": round(gate_wall, 4),
            "total_wall_sec": round(t_total, 4),
            "representation_json_bytes": int(repr_bytes),
            "accounting_boundary": _accounting_boundary(self.cfg.charge_theory_to_budget),
        },
    }


alternate=FunctionType(expand_equational_knowledge.__code__,original.__globals__,
                       original.__name__,original.__defaults__,original.__closure__)
alternate.__kwdefaults__=original.__kwdefaults__
