"""Curry-Howard {K, S, MP} stack-machine theorem discovery engine for FKC-035 (E1 & E3b).

PROVENANCE:
- TYPE_K, TYPE_S, mp_unify, subsumes, filter_most_general, hierarchical backoff
  hindsight policy, Beta(1, 1) reprovability prior: HUMAN_SPECIFIED_PRIOR.
- Self-generated stack rollouts, hindsight goal buffer, discovered theorems,
  extracted lemma libraries and primitive proof DAGs: PROTOMIND_CORE_GENERATED.
- build_ipc_panels (RawIPC_{<=7}, IPC_HARD_NS, IPC_BENCH_NS): EVALUATOR_ONLY
  (never exposed to any autonomous learner or extractor).
"""

from collections import Counter, defaultdict
import random
import time

TYPE_K = (0, (1, 0))
TYPE_S = ((0, (1, 2)), ((0, 1), (0, 2)))


def type_size(t):
    if isinstance(t, int):
        return 1
    return 1 + type_size(t[0]) + type_size(t[1])


def type_nvars(t):
    seen = set()
    st = [t]
    while st:
        cur = st.pop()
        if isinstance(cur, int):
            seen.add(cur)
        else:
            st.append(cur[0])
            st.append(cur[1])
    return len(seen)


def type_arity(t):
    a = 0
    while isinstance(t, tuple):
        a += 1
        t = t[1]
    return a


def stable_type_key(t):
    """Total deterministic ordering key for nested type ASTs (int < tuple)."""
    if isinstance(t, int):
        return (0, t)
    return (1, stable_type_key(t[0]), stable_type_key(t[1]))


def type_to_json(t):
    if isinstance(t, int):
        return t
    return [type_to_json(t[0]), type_to_json(t[1])]


def type_from_json(j):
    if isinstance(j, int):
        return j
    return (type_from_json(j[0]), type_from_json(j[1]))


def format_type(t):
    """Human-readable post-hoc arrow notation (EVALUATOR_ONLY / logging)."""
    def vname(i):
        return chr(65 + i) if i < 26 else f"T{i}"
    if isinstance(t, int):
        return vname(t)
    lf = format_type(t[0])
    if isinstance(t[0], tuple):
        lf = f"({lf})"
    return f"{lf} -> {format_type(t[1])}"


def norm_type(t):
    mp = {}
    def go(x):
        if isinstance(x, int):
            v = mp.get(x)
            if v is None:
                v = len(mp)
                mp[x] = v
            return v
        return (go(x[0]), go(x[1]))
    return go(t)


def _shift_type(t, off):
    if isinstance(t, int):
        return t + off
    return (_shift_type(t[0], off), _shift_type(t[1], off))


def _max_var(t):
    if isinstance(t, int):
        return t
    return max(_max_var(t[0]), _max_var(t[1]))


def mp_unify(fn_t, arg_t, max_nodes=45):
    """Modus Ponens via Hindley-Milner first-order unification: apply fn_t to arg_t."""
    off = _max_var(fn_t) + 1
    arg_s = _shift_type(arg_t, off)
    ret_v = _max_var(arg_s) + 1
    parent = {}

    def find(x):
        while isinstance(x, int) and x in parent:
            x = parent[x]
        return x

    def occurs(v, x):
        st = [x]
        while st:
            c = find(st.pop())
            if isinstance(c, int):
                if c == v:
                    return True
            else:
                st.append(c[0])
                st.append(c[1])
        return False

    work = [(fn_t, (arg_s, ret_v))]
    while work:
        a, b = work.pop()
        a, b = find(a), find(b)
        if a == b:
            continue
        if isinstance(a, int):
            if occurs(a, b):
                return None
            parent[a] = b
        elif isinstance(b, int):
            if occurs(b, a):
                return None
            parent[b] = a
        else:
            work.append((a[0], b[0]))
            work.append((a[1], b[1]))

    mp = {}
    cnt = [0]

    def mat(x):
        x = find(x)
        cnt[0] += 1
        if cnt[0] > max_nodes:
            raise OverflowError()
        if isinstance(x, int):
            v = mp.get(x)
            if v is None:
                v = len(mp)
                mp[x] = v
            return v
        return (mat(x[0]), mat(x[1]))

    try:
        return mat(ret_v)
    except OverflowError:
        return None


def subsumes(gen_t, spec_t):
    """True iff exists substitution sigma with sigma(gen_t) == spec_t."""
    env = {}
    st = [(gen_t, spec_t)]
    while st:
        a, b = st.pop()
        if isinstance(a, int):
            prev = env.get(a)
            if prev is None:
                env[a] = b
            elif prev != b:
                return False
        else:
            if isinstance(b, int):
                return False
            st.append((a[0], b[0]))
            st.append((a[1], b[1]))
    return True


def filter_most_general(cands):
    """Retain minimal (most-general) elements under type-variable substitution order."""
    ordered = sorted(set(cands), key=lambda t: (type_size(t), -type_nvars(t), stable_type_key(t)))
    kept = []
    kept_sizes = []
    for c in ordered:
        cs = type_size(c)
        redundant = False
        for k, ks in zip(kept, kept_sizes):
            if ks > cs:
                break
            if subsumes(k, c):
                redundant = True
                break
        if not redundant:
            kept.append(c)
            kept_sizes.append(cs)
    return kept


def hm_infer_canon_key(key):
    """EVALUATOR_ONLY: Infer principal simple type of canonical (arity, body) combinator key.

    Returns normalized type AST or None if not simply typable.
    """
    arity, body = key
    parent = {}
    nxt = [0]

    def fresh():
        v = nxt[0]
        nxt[0] += 1
        return v

    def find(t):
        while isinstance(t, int) and t in parent:
            t = parent[t]
        return t

    def occurs(v, t):
        t = find(t)
        if isinstance(t, int):
            return t == v
        return occurs(v, t[0]) or occurs(v, t[1])

    def unify(a, b):
        a, b = find(a), find(b)
        if a == b:
            return True
        if isinstance(a, int):
            if occurs(a, b):
                return False
            parent[a] = b
            return True
        if isinstance(b, int):
            if occurs(b, a):
                return False
            parent[b] = a
            return True
        return unify(a[0], b[0]) and unify(a[1], b[1])

    def infer(expr, env, depth):
        if isinstance(expr, int):
            return env.get(expr)
        if isinstance(expr, tuple):
            if expr[0] == "L":
                _, sub_a, sub = expr
                tvs = [fresh() for _ in range(sub_a)]
                env2 = dict(env)
                for off, tv in enumerate(tvs):
                    env2[depth + off] = tv
                rb = infer(sub, env2, depth + sub_a)
                if rb is None:
                    return None
                out_t = rb
                for tv in reversed(tvs):
                    out_t = (tv, out_t)
                return out_t
            lf = infer(expr[0], env, depth)
            if lf is None:
                return None
            rg = infer(expr[1], env, depth)
            if rg is None:
                return None
            ret = fresh()
            return ret if unify(lf, (rg, ret)) else None
        return None

    arg_ts = [fresh() for _ in range(arity)]
    res = infer(body, {i: arg_ts[i] for i in range(arity)}, arity)
    if res is None:
        return None
    full = res
    for at in reversed(arg_ts):
        full = (at, full)
    mp = {}

    def nm(t):
        t = find(t)
        if isinstance(t, int):
            v = mp.get(t)
            if v is None:
                v = len(mp)
                mp[t] = v
            return v
        return (nm(t[0]), nm(t[1]))

    return nm(full)


def build_ipc_panels(sk_panels, max_nodes=45, max_bfs_leaves=7):
    """EVALUATOR_ONLY: Exact RawIPC_{<=7} BFS and unbiased non-subsumed benchmark sets."""
    t0 = time.perf_counter()
    by_l = {1: {TYPE_K, TYPE_S}}
    raw_ipc = {TYPE_K, TYPE_S}
    bfs_counts = {1: 2}
    for L in range(2, max_bfs_leaves + 1):
        cur = set()
        for l1 in range(1, L):
            l2 = L - l1
            for f in by_l[l1]:
                for a in by_l[l2]:
                    r = mp_unify(f, a, max_nodes=max_nodes)
                    if r is not None and r not in raw_ipc:
                        raw_ipc.add(r)
                        cur.add(r)
        by_l[L] = cur
        bfs_counts[L] = len(raw_ipc)
    mg_raw = filter_most_general(raw_ipc)
    mg_raw_sized = [(m, type_size(m)) for m in mg_raw]

    def not_subsumed_by_raw(t):
        ts = type_size(t)
        for m, ms in mg_raw_sized:
            if ms > ts:
                break
            if subsumes(m, t):
                return False
        return True

    u_ext_types = {t for k in sk_panels["u_ext"] if (t := hm_infer_canon_key(k)) is not None}
    u_hard_types = {t for k in sk_panels["u_hard"] if (t := hm_infer_canon_key(k)) is not None}
    u5_a3_types = {t for k in sk_panels["u5_a3"] if (t := hm_infer_canon_key(k)) is not None}
    ipc_hard_ns = {t for t in u_hard_types if not_subsumed_by_raw(t)}
    ipc_u5_ns = {t for t in u5_a3_types if not_subsumed_by_raw(t)}
    ipc_bench_ns = ipc_hard_ns | ipc_u5_ns
    return {
        "raw_ipc_7": raw_ipc,
        "mg_raw_ipc_7": mg_raw,
        "u_ext_types": u_ext_types,
        "u_hard_types": u_hard_types,
        "ipc_hard_ns": ipc_hard_ns,
        "ipc_u5_ns": ipc_u5_ns,
        "ipc_bench_ns": ipc_bench_ns,
        "meta": {
            "raw_ipc_7_count": len(raw_ipc),
            "mg_raw_ipc_7_count": len(mg_raw),
            "bfs_by_leaves": bfs_counts,
            "u_ext_types_count": len(u_ext_types),
            "u_hard_types_count": len(u_hard_types),
            "ipc_hard_ns_count": len(ipc_hard_ns),
            "ipc_u5_ns_count": len(ipc_u5_ns),
            "ipc_bench_ns_count": len(ipc_bench_ns),
            "build_sec": round(time.perf_counter() - t0, 4),
        },
    }


def _type_sig(t):
    if isinstance(t, int):
        return (0, 0, 0, 0)
    la = type_arity(t[0])
    cur = t
    a = 0
    while isinstance(cur, tuple):
        a += 1
        cur = cur[1]
    lcur = t[0]
    while isinstance(lcur, tuple):
        lcur = lcur[1]
    return (min(a, 5), min(la, 4), int(lcur == cur), min(type_size(t) // 4, 6))


def _stack_sig(stack, rem):
    n = len(stack)
    if n == 0:
        return (0, None, None, min(rem, 4))
    top = _type_sig(stack[-1])
    sec = _type_sig(stack[-2]) if n >= 2 else None
    return (min(n, 4), top, sec, min(rem, 4))


def _expand_to_prim_rpn(dag_actions, lemma_prim_map, max_tokens=2048):
    """Expand lemma-DAG action tokens to flat primitive {'K','S','MP'} list if <= max_tokens."""
    out = []
    for tok in dag_actions:
        if tok in ("K", "S", "MP"):
            out.append(tok)
        else:
            sub = lemma_prim_map.get(tok)
            if sub is None:
                return None
            out.extend(sub)
        if len(out) > max_tokens:
            return None
    return out


def _count_bench_subsumed(mg_list, bench_set):
    sized = [(m, type_size(m)) for m in mg_list]
    hits = 0
    for tp in bench_set:
        ts = type_size(tp)
        for m, ms in sized:
            if ms > ts:
                break
            if subsumes(m, tp):
                hits += 1
                break
    return hits


def run_ipc_arm(arm_cfg, seed, cfg, ipc_panels, scale=1.0):
    """Run one arm of E1 (Curry-Howard {K, S, MP} stack machine).

    Returns (record_dict, extracted_action_types_list).
    Zero evaluator panel info is ever read during discovery or lemma extraction.
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    max_nodes = int(cfg["max_type_nodes"])
    gens = int(cfg["generations"])
    iters_per_gen = int(cfg["iters_per_gen"])
    horizon = int(arm_cfg["horizon"])
    base_eps = int(cfg["eps_per_iter_long_no_reuse"]) if horizon == int(cfg["horizon_long_no_reuse"]) else int(cfg["eps_per_iter_short"])
    eps_per_iter = max(8, int(round(base_eps * scale)))
    add_sched = list(cfg["lemma_add_schedule"])
    if scale < 1.0:
        add_sched = [max(1, int(round(x * max(0.4, scale)))) if x > 0 else 0 for x in add_sched]
    eps_explore = float(cfg["policy_epsilon_explore"])
    decay = float(cfg["policy_iter_decay"])
    bw = cfg["policy_backoff_weights"]
    w_stk = float(bw["stack_sig"])
    w_goal = float(bw["goal_sig"])
    w_sg = float(bw["stack_x_goal_sig"])
    w_exact = float(bw["stack_x_exact_goal"])

    use_pol = bool(arm_cfg["use_policy"])
    shuf_goal = bool(arm_cfg["shuffle_goal"])
    do_expand = bool(arm_cfg["expand"])
    extract_mode = str(arm_cfg["extract_mode"])

    # Action index mapping: 0 = MP, 1 = K, 2 = S, 3.. = L0, L1, ...
    actions = [TYPE_K, TYPE_S]
    action_labels = ["K", "S"]
    action_leaves = [1, 1]
    action_depth = [0, 0]

    gbuf = [TYPE_K, TYPE_S]
    gset = {TYPE_K, TYPE_S}
    g_proof_dag = {TYPE_K: ["K"], TYPE_S: ["S"]}
    g_min_leaves = {TYPE_K: 1, TYPE_S: 1}
    g_depth = {TYPE_K: 0, TYPE_S: 0}
    g_first_gen = {TYPE_K: 0, TYPE_S: 0}

    extracted_records = []
    lemma_prim_map = {}

    mp_cache = {}
    unique_mp_calls = 0
    total_stack_steps = 0
    total_episodes = 0

    def cached_mp(ft, at):
        nonlocal unique_mp_calls
        k = (ft, at)
        if k in mp_cache:
            return mp_cache[k]
        unique_mp_calls += 1
        r = mp_unify(ft, at, max_nodes=max_nodes)
        mp_cache[k] = r
        return r

    raw7 = ipc_panels["raw_ipc_7"]
    ipc_hard_ns = ipc_panels["ipc_hard_ns"]
    ipc_bench_ns = ipc_panels["ipc_bench_ns"]

    gen_logs = []
    for gi in range(gens):
        na = 1 + len(actions)
        c_exact = defaultdict(lambda: [0.0] * na)
        c_full = defaultdict(lambda: [0.0] * na)
        c_goal = defaultdict(lambda: [0.0] * na)
        c_stk = defaultdict(lambda: [0.0] * na)
        c_marg = [0.5] * na

        att = Counter()
        suc = Counter()
        gen_hits = 0
        gen_eps = 0

        for it in range(iters_per_gen):
            obs = []
            for _ in range(eps_per_iter):
                goal = gbuf[rng.randrange(len(gbuf))]
                cond_goal = gbuf[rng.randrange(len(gbuf))] if shuf_goal else goal
                gsig = _type_sig(cond_goal)
                att[goal] += 1
                gen_eps += 1
                total_episodes += 1

                stk = []
                lstk = []
                dstk = []
                tok_seq = []
                traj = []
                hit = False

                for t in range(horizon):
                    rem = horizon - t
                    legal = []
                    mpr = cached_mp(stk[-1], stk[-2]) if len(stk) >= 2 else None
                    if mpr is not None:
                        legal.append(0)
                    if len(stk) + 1 <= rem:
                        legal.extend(range(1, na))
                    if not legal:
                        break
                    ss = _stack_sig(stk, rem)
                    if (not use_pol) or (gi == 0 and it == 0) or (rng.random() < eps_explore):
                        act = legal[rng.randrange(len(legal))]
                    else:
                        ve = c_exact.get((ss, cond_goal))
                        vf = c_full.get((ss, gsig))
                        vg = c_goal.get(gsig)
                        vs = c_stk.get(ss)
                        ws = []
                        tw = 0.0
                        for a in legal:
                            w = c_marg[a]
                            if vs is not None:
                                w += w_stk * vs[a]
                            if vg is not None:
                                w += w_goal * vg[a]
                            if vf is not None:
                                w += w_sg * vf[a]
                            if ve is not None:
                                w += w_exact * ve[a]
                            ws.append(w)
                            tw += w
                        u = rng.random() * tw
                        acc = 0.0
                        act = legal[-1]
                        for a, w in zip(legal, ws):
                            acc += w
                            if u <= acc:
                                act = a
                                break

                    total_stack_steps += 1
                    traj.append((ss, act))
                    if act == 0:
                        stk.pop()
                        stk.pop()
                        stk.append(mpr)
                        la = lstk.pop()
                        lb = lstk.pop()
                        lstk.append(la + lb)
                        da = dstk.pop()
                        db = dstk.pop()
                        dstk.append(max(da, db))
                        tok_seq.append("MP")
                    else:
                        idx_a = act - 1
                        stk.append(actions[idx_a])
                        lstk.append(action_leaves[idx_a])
                        dstk.append(action_depth[idx_a] + (1 if act >= 3 else 0))
                        tok_seq.append(action_labels[idx_a])

                    if len(stk) == 1:
                        ft = stk[0]
                        fl = lstk[0]
                        fd = dstk[0]
                        if ft == goal and not hit:
                            hit = True
                            suc[goal] += 1
                            gen_hits += 1
                        if ft not in gset:
                            gset.add(ft)
                            gbuf.append(ft)
                            g_proof_dag[ft] = list(tok_seq)
                            g_min_leaves[ft] = fl
                            g_depth[ft] = fd
                            g_first_gen[ft] = gi + 1
                        elif fl < g_min_leaves[ft]:
                            g_min_leaves[ft] = fl
                            g_proof_dag[ft] = list(tok_seq)
                            g_depth[ft] = fd
                        if use_pol and t >= 1:
                            obs.append((ft, _type_sig(ft), list(traj)))

            if use_pol:
                for dct in (c_exact, c_full, c_goal, c_stk):
                    for arr_c in dct.values():
                        for i in range(na):
                            arr_c[i] *= decay
                for ft, fs, tr in obs:
                    for ss, a in tr:
                        c_exact[(ss, ft)][a] += 1.0
                        c_full[(ss, fs)][a] += 1.0
                        c_goal[fs][a] += 1.0
                        c_stk[ss][a] += 1.0
                        c_marg[a] += 0.05

        mg_now = filter_most_general(gset)
        # Autonomous extraction (uses ONLY gset, mg_now, suc, att, type_size — ZERO evaluator panels!)
        k_add = add_sched[gi] if do_expand and gi < len(add_sched) else 0
        added_this_gen = 0
        if k_add > 0:
            existing = set(actions)
            if extract_mode == "random_any":
                pool = [t for t in gbuf if t not in existing]
                rng.shuffle(pool)
                chosen = pool[:k_add]
            else:
                pool = [t for t in mg_now if t not in existing]
                if extract_mode == "low_reprov_mg":
                    pool.sort(key=lambda t: ((suc[t] + 1.0) / (att[t] + 2.0), type_size(t), stable_type_key(t)))
                elif extract_mode == "high_reprov_mg":
                    pool.sort(key=lambda t: (-(suc[t] + 1.0) / (att[t] + 2.0), type_size(t), stable_type_key(t)))
                elif extract_mode == "compact_mg":
                    pool.sort(key=lambda t: (type_size(t), -type_nvars(t), stable_type_key(t)))
                else:
                    raise ValueError(f"Unknown extract_mode: {extract_mode}")
                chosen = pool[:k_add]

            for ch in chosen:
                lbl = f"L{len(extracted_records)}"
                dag_act = list(g_proof_dag[ch])
                prim_rpn = _expand_to_prim_rpn(dag_act, lemma_prim_map, max_tokens=2048)
                if prim_rpn is not None:
                    lemma_prim_map[lbl] = prim_rpn
                extracted_records.append({
                    "label": lbl,
                    "gen_added": gi + 1,
                    "type": type_to_json(ch),
                    "type_pretty_eval_only": format_type(ch),
                    "type_size": type_size(ch),
                    "type_nvars": type_nvars(ch),
                    "prim_leaves": g_min_leaves[ch],
                    "reuse_depth": g_depth[ch],
                    "reprov_post": round((suc[ch] + 1.0) / (att[ch] + 2.0), 6),
                    "reprov_attempts": int(att[ch]),
                    "reprov_successes": int(suc[ch]),
                    "dag_actions": dag_act,
                    "prim_rpn": prim_rpn,
                })
                actions.append(ch)
                action_labels.append(lbl)
                action_leaves.append(g_min_leaves[ch])
                action_depth.append(g_depth[ch] + 1)
                added_this_gen += 1

        # EVALUATOR_ONLY logging after extraction
        b7_total = sum(1 for t in gset if t not in raw7)
        mg_b7 = sum(1 for t in mg_now if t not in raw7)
        gen_logs.append({
            "gen": gi + 1,
            "total_theorems": len(gset),
            "mg_theorems": len(mg_now),
            "beyond_raw7": b7_total,
            "mg_beyond_raw7": mg_b7,
            "reprov_rate": gen_hits / float(max(1, gen_eps)),
            "gen_hits": gen_hits,
            "gen_eps": gen_eps,
            "added_lemmas": added_this_gen,
            "action_space_size": 1 + len(actions),
            "unique_mp_calls": unique_mp_calls,
            "total_stack_steps": total_stack_steps,
        })

    mg_final = filter_most_general(gset)
    mg_b7_seq = [g["mg_beyond_raw7"] for g in gen_logs]
    mono_transitions = sum(1 for i in range(len(mg_b7_seq) - 1) if mg_b7_seq[i + 1] > mg_b7_seq[i])
    mean_reprov = sum(g["reprov_rate"] for g in gen_logs) / float(len(gen_logs))

    rec = {
        "arm": arm_cfg["name"],
        "seed": seed,
        "horizon": horizon,
        "wall_sec": round(time.perf_counter() - t0, 4),
        "total_episodes": total_episodes,
        "total_stack_steps": total_stack_steps,
        "unique_mp_calls": unique_mp_calls,
        "final": {
            "total_theorems": len(gset),
            "mg_theorems": len(mg_final),
            "beyond_raw7": sum(1 for t in gset if t not in raw7),
            "mg_beyond_raw7": sum(1 for t in mg_final if t not in raw7),
            "max_prim_leaves": max(g_min_leaves.values()),
            "max_reuse_depth": max(g_depth.values()),
            "mean_reprov_rate": mean_reprov,
            "monotone_mg_b7_transitions": mono_transitions,
            "extracted_lemma_count": len(extracted_records),
            "prim_rpn_expanded_count": sum(1 for r in extracted_records if r["prim_rpn"] is not None),
            "ipc_hard_ns_exact": len(gset & ipc_hard_ns),
            "ipc_hard_ns_subsumed": _count_bench_subsumed(mg_final, ipc_hard_ns),
            "ipc_bench_ns_exact": len(gset & ipc_bench_ns),
            "ipc_bench_ns_subsumed": _count_bench_subsumed(mg_final, ipc_bench_ns),
        },
        "generations": gen_logs,
        "extracted_lemmas": extracted_records,
    }
    return rec, list(actions)


def run_ipc_external_solver(action_types, rng_seed, solver_cfg, ipc_panels, scale=1.0):
    """E3b: Unguided uniform-legal random-stack IPC(->) solver with zero policy access."""
    t0 = time.perf_counter()
    rng = random.Random(rng_seed)
    horizon = int(solver_cfg["horizon"])
    max_mp = max(100, int(round(int(solver_cfg["max_unique_mp_calls"]) * scale)))
    max_eps = max(100, int(round(int(solver_cfg["max_episodes"]) * scale)))
    max_nodes = int(solver_cfg["max_type_nodes"])
    na = 1 + len(action_types)

    found = set(action_types)
    mp_cache = {}
    unique_mp = 0
    eps_done = 0
    steps_done = 0

    for _ in range(max_eps):
        if unique_mp >= max_mp:
            break
        eps_done += 1
        stk = []
        for t in range(horizon):
            rem = horizon - t
            legal = []
            mpr = None
            if len(stk) >= 2:
                pk = (stk[-1], stk[-2])
                if pk in mp_cache:
                    mpr = mp_cache[pk]
                else:
                    if unique_mp >= max_mp:
                        break
                    unique_mp += 1
                    mpr = mp_unify(pk[0], pk[1], max_nodes=max_nodes)
                    mp_cache[pk] = mpr
                if mpr is not None:
                    legal.append(0)
            if len(stk) + 1 <= rem:
                legal.extend(range(1, na))
            if not legal:
                break
            act = legal[rng.randrange(len(legal))]
            steps_done += 1
            if act == 0:
                stk.pop()
                stk.pop()
                stk.append(mpr)
            else:
                stk.append(action_types[act - 1])
            if len(stk) == 1:
                found.add(stk[0])

    raw7 = ipc_panels["raw_ipc_7"]
    init_set = set(action_types)
    mg_f = filter_most_general(found)
    mg_b7_total = sum(1 for t in mg_f if t not in raw7)
    mg_b7_new = sum(1 for t in mg_f if t not in raw7 and t not in init_set)
    return {
        "rng_seed": rng_seed,
        "action_count": len(action_types),
        "episodes_done": eps_done,
        "steps_done": steps_done,
        "unique_mp_calls": unique_mp,
        "wall_sec": round(time.perf_counter() - t0, 4),
        "total_theorems": len(found),
        "mg_theorems": len(mg_f),
        "beyond_raw7": sum(1 for t in found if t not in raw7),
        "mg_beyond_raw7": mg_b7_total,
        "mg_b7_in_lemmas": sum(1 for t in init_set if t not in raw7),
        "mg_b7_newly_composed": mg_b7_new,
        "ipc_bench_ns_exact": len(found & ipc_panels["ipc_bench_ns"]),
        "ipc_bench_ns_subsumed": _count_bench_subsumed(mg_f, ipc_panels["ipc_bench_ns"]),
        "ipc_hard_ns_exact": len(found & ipc_panels["ipc_hard_ns"]),
        "ipc_hard_ns_subsumed": _count_bench_subsumed(mg_f, ipc_panels["ipc_hard_ns"]),
    }
