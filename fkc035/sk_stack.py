"""Untyped pure {K, S, APP} stack-machine executable discovery engine for FKC-035 (E2 & E3b).

PROVENANCE:
- Re-exports audited demand-driven normal-order beta-eta reducer (`eval_demand`)
  and canonical helpers from `fkc034.sk_core` (originally `fkc031.sk_core`):
  HUMAN_SPECIFIED_PRIOR.
- Permanent compiled DAG execution (`('D', eid)` never evicted), hierarchical
  backoff hindsight policy, intrinsic relevance check, DL compactness ranking,
  Beta(1, 1) reprovability prior: HUMAN_SPECIFIED_PRIOR.
- Discovered combinators, extracted combinator tool libraries, and proof DAGs:
  PROTOMIND_CORE_GENERATED.
- `build_panels`, `CLASSIC_20_KEYS`, `hm_infer_canon_key` typability counts:
  EVALUATOR_ONLY (never exposed to any autonomous learner or extractor).
"""

from collections import Counter, defaultdict
import random
import time

from fkc034.sk_core import (
    CLASSIC_20_KEYS,
    DEFAULT_LIMITS,
    build_panels,
    count_dangling_in_term,
    description_length,
    eval_demand,
    expr_to_json,
    is_proper_canon,
    proper_leaves,
)
from fkc035.ipc_stack import hm_infer_canon_key

K_KEY = (2, 0)
S_KEY = (3, ((0, 2), (1, 2)))


def is_intrinsic_relevant_tool(key):
    """Domain-free intrinsic structural check: non-identity and all args 0..arity-1 occur in body."""
    ar, body = key
    if key == (1, 0) or ar <= 0:
        return False
    used = set()
    st = [body]
    while st:
        cur = st.pop()
        if isinstance(cur, int):
            if 0 <= cur < ar:
                used.add(cur)
        elif isinstance(cur, tuple):
            tag = cur[0]
            if tag == "L":
                st.append(cur[2])
            elif tag != "D":
                st.append(cur[0])
                st.append(cur[1])
    return len(used) == ar


def _canon_sig(key):
    ar, body = key
    dl = description_length(ar, body)
    is_p = is_proper_canon(body)
    lv = proper_leaves(body) if is_p else 9
    return (min(ar, 5), min(lv, 6), min(dl // 3, 6), int(is_p))


def _stack_sig(stk, id_key, rem):
    n = len(stk)
    if n == 0:
        return (0, None, None, min(rem, 4))
    top = _canon_sig(id_key[stk[-1]])
    sec = _canon_sig(id_key[stk[-2]]) if n >= 2 else None
    return (min(n, 4), top, sec, min(rem, 4))


def _export_minimal_dag(target_ids, id_pair, id_key):
    """Collect minimal transitive {K, S} parent DAG covering target_ids."""
    needed = set()
    st = [int(i) for i in target_ids if i >= 2]
    while st:
        u = st.pop()
        if u < 2 or u in needed:
            continue
        needed.add(u)
        lf, rg = id_pair[u]
        if lf >= 2:
            st.append(lf)
        if rg >= 2:
            st.append(rg)
    out = {}
    for u in sorted(needed):
        lf, rg = id_pair[u]
        ar, body = id_key[u]
        out[str(u)] = {
            "left": int(lf),
            "right": int(rg),
            "key": [int(ar), expr_to_json(body)],
        }
    return out


def run_sk_arm(arm_cfg, seed, cfg, limits, sk_panels, scale=1.0):
    """Run one arm of E2 (untyped pure {K, S, APP} stack machine).

    Returns (record_dict, runtime_bundle_dict) where runtime_bundle_dict holds
    the permanent compiled DAG and full discovered bank for E3 (strictly in-memory).
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    gens = int(cfg["generations"])
    allocs_per_gen = max(5000, int(round(int(cfg["allocs_per_gen"]) * scale)))
    max_eps_per_gen = max(40, int(round(2500 * scale)))
    horizon = int(arm_cfg["horizon"])
    add_sched = list(cfg["lemma_add_schedule"])
    if scale < 1.0:
        add_sched = [max(1, int(round(x * max(0.4, scale)))) if x > 0 else 0 for x in add_sched]
    upd_every = max(16, int(round(int(cfg["policy_update_every_eps"]) * max(0.25, scale))))
    decay = float(cfg["policy_iter_decay"])
    eps_explore = float(cfg["policy_epsilon_explore"])
    bw = cfg["policy_backoff_weights"]
    w_stk = float(bw["stack_sig"])
    w_goal = float(bw["goal_sig"])
    w_sg = float(bw["stack_x_goal_sig"])
    w_exact = float(bw["stack_x_exact_goal"])
    max_allocs = int(limits["max_allocs"])

    use_pol = bool(arm_cfg["use_policy"])
    shuf_goal = bool(arm_cfg["shuffle_goal"])
    do_expand = bool(arm_cfg["expand"])
    extract_mode = str(arm_cfg["extract_mode"])

    # Permanent compiled DAG: eid 0 = K, eid 1 = S, eid >= 2 compiled ('D', eid)
    id_key = [K_KEY, S_KEY]
    id_dl = [description_length(*K_KEY), description_length(*S_KEY)]
    id_rel = [False, True]
    id_rules = [None, None]
    id_pair = [None, None]
    id_leaves = [1, 1]
    id_depth = [0, 0]
    key_id = {K_KEY: 0, S_KEY: 1}

    app_cache = {}
    exec_allocs = 0
    eval_calls = 0
    abstains = 0
    abstain_reasons = Counter()
    dangling_hits = 0
    total_episodes = 0
    total_steps = 0

    def atom(eid):
        if eid == 0:
            return "K"
        if eid == 1:
            return "S"
        return ("D", eid)

    def apply_ids(fi, ai, df, da, cap):
        nonlocal exec_allocs, eval_calls, abstains, dangling_hits
        pk = (fi, ai)
        if pk in app_cache:
            return app_cache[pk], True
        if exec_allocs + max_allocs > cap:
            return None, False
        expr = (atom(fi), atom(ai))
        dangling_hits += count_dangling_in_term(expr, id_rules)
        eval_calls += 1
        ok, rsn, ca, raw_pair, cb, _ps, _ms, ea, cal = eval_demand(
            expr, rules=id_rules, need_raw=True, **limits
        )
        exec_allocs += ea + cal
        if not ok:
            abstains += 1
            abstain_reasons[rsn] += 1
            app_cache[pk] = None
            return None, True
        key = (ca, cb)
        eid = key_id.get(key)
        lf = id_leaves[fi] + id_leaves[ai]
        dp = max(df, da)
        if eid is None:
            eid = len(id_key)
            key_id[key] = eid
            id_key.append(key)
            id_dl.append(description_length(ca, cb))
            id_rel.append(is_intrinsic_relevant_tool(key))
            id_rules.append(raw_pair)
            id_pair.append((fi, ai))
            id_leaves.append(lf)
            id_depth.append(dp)
        elif lf < id_leaves[eid]:
            id_leaves[eid] = lf
        app_cache[pk] = eid
        return eid, True

    actions = [0, 1]
    action_depth = [0, 0]
    gbuf = [0, 1]
    gset = {0, 1}
    extracted_meta = []

    raw7 = sk_panels["raw_sk_7"]
    u_core = sk_panels["u_core"]
    u_ext = sk_panels["u_ext"]
    u_hard = sk_panels["u_hard"]
    u5_a3 = sk_panels["u5_a3"]

    gen_logs = []
    for gi in range(gens):
        cap = (gi + 1) * allocs_per_gen
        na = 1 + len(actions)
        c_exact = defaultdict(lambda: [0.0] * na)
        c_full = defaultdict(lambda: [0.0] * na)
        c_goal = defaultdict(lambda: [0.0] * na)
        c_stk = defaultdict(lambda: [0.0] * na)
        c_marg = [0.5] * na

        att = Counter()
        suc = Counter()
        batch_obs = []
        gen_eps = 0
        gen_hits = 0

        while exec_allocs + max_allocs <= cap and gen_eps < max_eps_per_gen:
            gen_eps += 1
            total_episodes += 1
            goal = gbuf[rng.randrange(len(gbuf))]
            cond_goal = gbuf[rng.randrange(len(gbuf))] if shuf_goal else goal
            gsig = _canon_sig(id_key[cond_goal])
            att[goal] += 1

            stk = []
            dstk = []
            traj = []
            hit = False
            out_of_budget = False

            for t in range(horizon):
                rem = horizon - t
                legal = []
                if len(stk) >= 2:
                    legal.append(0)
                if len(stk) + 1 <= rem:
                    legal.extend(range(1, na))
                if not legal:
                    break
                ss = _stack_sig(stk, id_key, rem)
                if (not use_pol) or (gi == 0 and gen_eps <= upd_every) or (rng.random() < eps_explore):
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

                if act == 0:
                    ri, ok_b = apply_ids(stk[-1], stk[-2], dstk[-1], dstk[-2], cap)
                    if not ok_b:
                        out_of_budget = True
                        break
                    total_steps += 1
                    if ri is None:
                        break
                    stk.pop()
                    stk.pop()
                    stk.append(ri)
                    df = dstk.pop()
                    da = dstk.pop()
                    dstk.append(max(df, da))
                else:
                    total_steps += 1
                    idx_a = act - 1
                    stk.append(actions[idx_a])
                    dstk.append(action_depth[idx_a] + (1 if act >= 3 else 0))

                traj.append((ss, act))
                if len(stk) == 1:
                    oid = stk[0]
                    if oid == goal and not hit:
                        hit = True
                        suc[goal] += 1
                        gen_hits += 1
                    if oid not in gset:
                        gset.add(oid)
                        gbuf.append(oid)
                    if use_pol and t >= 1:
                        batch_obs.append((oid, _canon_sig(id_key[oid]), list(traj)))

            if out_of_budget:
                break
            if use_pol and gen_eps % upd_every == 0:
                for dct in (c_exact, c_full, c_goal, c_stk):
                    for arr_c in dct.values():
                        for i in range(na):
                            arr_c[i] *= decay
                for oid, fs, tr in batch_obs:
                    for ss, a in tr:
                        c_exact[(ss, oid)][a] += 1.0
                        c_full[(ss, fs)][a] += 1.0
                        c_goal[fs][a] += 1.0
                        c_stk[ss][a] += 1.0
                        c_marg[a] += 0.05
                batch_obs.clear()

        # Autonomous lemma extraction (ZERO evaluator panels exposed!)
        k_add = add_sched[gi] if do_expand and gi < len(add_sched) else 0
        added = 0
        if k_add > 0:
            existing = set(actions)
            if extract_mode == "random_any":
                pool = [i for i in gbuf if i not in existing]
                rng.shuffle(pool)
                chosen = pool[:k_add]
            else:
                pool = [i for i in gbuf if i not in existing and id_rel[i]]
                if extract_mode == "compact_rel":
                    pool.sort(key=lambda i: (id_dl[i], i))
                elif extract_mode == "low_reprov_rel":
                    pool.sort(key=lambda i: ((suc[i] + 1.0) / (att[i] + 2.0), id_dl[i], i))
                else:
                    raise ValueError(f"Unknown extract_mode: {extract_mode}")
                chosen = pool[:k_add]
            for ch in chosen:
                actions.append(ch)
                action_depth.append(id_depth[ch] + 1)
                extracted_meta.append({
                    "lemma_idx": len(extracted_meta),
                    "eid": int(ch),
                    "gen_added": gi + 1,
                    "arity": int(id_key[ch][0]),
                    "dl": int(id_dl[ch]),
                    "prim_leaves_ub": int(id_leaves[ch]),
                    "reuse_depth": int(id_depth[ch]),
                    "reprov_post": round((suc[ch] + 1.0) / (att[ch] + 2.0), 6),
                    "classic_name_eval_only": CLASSIC_20_KEYS.get(id_key[ch]),
                    "simply_typable_eval_only": hm_infer_canon_key(id_key[ch]) is not None,
                })
                added += 1

        # EVALUATOR_ONLY generation metrics
        fkeys = {id_key[i] for i in gset}
        gen_logs.append({
            "gen": gi + 1,
            "exec_allocs": exec_allocs,
            "eval_calls": eval_calls,
            "abstains": abstains,
            "gen_eps": gen_eps,
            "gen_hits": gen_hits,
            "reprov_rate": gen_hits / float(max(1, gen_eps)),
            "total_discovered": len(gset),
            "beyond_sk7": len(fkeys - raw7),
            "u_core": len(fkeys & u_core),
            "u_ext": len(fkeys & u_ext),
            "u_hard": len(fkeys & u_hard),
            "u5_a3": len(fkeys & u5_a3),
            "added_lemmas": added,
            "action_space_size": 1 + len(actions),
        })

    final_keys = {id_key[i] for i in gset}
    uh_keys = final_keys & u_hard
    uh_typ = sum(1 for k in uh_keys if hm_infer_canon_key(k) is not None)
    uh_untyp = len(uh_keys) - uh_typ
    mean_reprov = sum(g["reprov_rate"] for g in gen_logs) / float(len(gen_logs))
    extracted_eids = [m["eid"] for m in extracted_meta]
    minimal_dag = _export_minimal_dag(extracted_eids, id_pair, id_key)

    rec = {
        "arm": arm_cfg["name"],
        "seed": seed,
        "horizon": horizon,
        "wall_sec": round(time.perf_counter() - t0, 4),
        "exec_allocs": exec_allocs,
        "eval_calls": eval_calls,
        "total_episodes": total_episodes,
        "total_steps": total_steps,
        "abstains": abstains,
        "abstain_reasons": dict(sorted(abstain_reasons.items())),
        "dangling_rule_hits": dangling_hits,
        "final": {
            "total_discovered": len(gset),
            "bank_size_including_intermediates": len(id_key),
            "beyond_sk7": len(final_keys - raw7),
            "u_core": len(final_keys & u_core),
            "u_ext": len(final_keys & u_ext),
            "u_hard": len(uh_keys),
            "u_hard_typable": uh_typ,
            "u_hard_untypable": uh_untyp,
            "u5_a3": len(final_keys & u5_a3),
            "max_reuse_depth": max(id_depth),
            "mean_reprov_rate": mean_reprov,
            "extracted_lemma_count": len(extracted_meta),
            "minimal_dag_node_count": len(minimal_dag),
            "classic_20_in_extracted_eval_only": [
                m["classic_name_eval_only"] for m in extracted_meta if m["classic_name_eval_only"]
            ],
        },
        "generations": gen_logs,
        "extracted_lemmas": extracted_meta,
        "extracted_dag": minimal_dag,
    }
    bundle = {
        "arm": arm_cfg["name"],
        "seed": seed,
        "id_key": id_key,
        "id_rules": id_rules,
        "id_pair": id_pair,
        "extracted_eids": extracted_eids,
        "extracted_meta": extracted_meta,
        "extracted_dag": minimal_dag,
        "discovered_ids": sorted(gset),
    }
    return rec, bundle


def run_sk_external_solver(bundle_or_none, rng_seed, solver_cfg, limits, sk_panels, scale=1.0):
    """E3b: Unguided uniform-legal random-stack untyped {K, S, APP} solver.

    Receives ONLY {K, S} (if bundle_or_none is None) or {K, S} + the 28 extracted
    lemma DAGs rebuilt into a fresh isolated solver state (zero access to the
    agent's learned policy, goal buffer, or intermediate non-ancestor bank).
    """
    t0 = time.perf_counter()
    rng = random.Random(rng_seed)
    horizon = int(solver_cfg["horizon"])
    max_exec_allocs = max(5000, int(round(int(solver_cfg["max_exec_allocs"]) * scale)))
    max_eps = max(100, int(round(int(solver_cfg["max_episodes"]) * scale)))
    max_allocs = int(limits["max_allocs"])

    # Fresh isolated compiled rule table: 0=K, 1=S, then minimal DAG of extracted lemmas
    id_key = [K_KEY, S_KEY]
    id_rules = [None, None]
    key_id = {K_KEY: 0, S_KEY: 1}
    actions = [0, 1]

    if bundle_or_none is not None:
        src_dag = bundle_or_none["extracted_dag"]
        old_to_new = {0: 0, 1: 1}
        for old_eid in sorted(int(k) for k in src_dag.keys()):
            rec = src_dag[str(old_eid)]
            lf = old_to_new[int(rec["left"])]
            rg = old_to_new[int(rec["right"])]
            ta = "K" if lf == 0 else ("S" if lf == 1 else ("D", lf))
            tb = "K" if rg == 0 else ("S" if rg == 1 else ("D", rg))
            ok, _rsn, ca, raw_pair, cb, *_ = eval_demand(
                (ta, tb), rules=id_rules, need_raw=True, **limits
            )
            if not ok:
                raise RuntimeError(f"Failed to load verified lemma DAG node {old_eid}")
            key = (ca, cb)
            nid = key_id.get(key)
            if nid is None:
                nid = len(id_key)
                key_id[key] = nid
                id_key.append(key)
                id_rules.append(raw_pair)
            old_to_new[old_eid] = nid
        for old_eid in bundle_or_none["extracted_eids"]:
            actions.append(old_to_new[int(old_eid)])

    init_keys = {id_key[a] for a in actions}
    found_keys = set(init_keys)
    app_cache = {}
    exec_allocs = 0
    eval_calls = 0
    abstains = 0
    eps_done = 0
    steps_done = 0
    na = 1 + len(actions)

    def atom(i):
        return "K" if i == 0 else ("S" if i == 1 else ("D", i))

    while exec_allocs + max_allocs <= max_exec_allocs and eps_done < max_eps:
        eps_done += 1
        stk = []
        out_of_b = False
        for t in range(horizon):
            rem = horizon - t
            legal = []
            if len(stk) >= 2:
                legal.append(0)
            if len(stk) + 1 <= rem:
                legal.extend(range(1, na))
            if not legal:
                break
            act = legal[rng.randrange(len(legal))]
            if act == 0:
                pk = (stk[-1], stk[-2])
                if pk in app_cache:
                    ri = app_cache[pk]
                else:
                    if exec_allocs + max_allocs > max_exec_allocs:
                        out_of_b = True
                        break
                    eval_calls += 1
                    ok, _rsn, ca, raw_pair, cb, _ps, _ms, ea, cal = eval_demand(
                        (atom(pk[0]), atom(pk[1])), rules=id_rules, need_raw=True, **limits
                    )
                    exec_allocs += ea + cal
                    if not ok:
                        abstains += 1
                        app_cache[pk] = None
                        ri = None
                    else:
                        key = (ca, cb)
                        nid = key_id.get(key)
                        if nid is None:
                            nid = len(id_key)
                            key_id[key] = nid
                            id_key.append(key)
                            id_rules.append(raw_pair)
                        app_cache[pk] = nid
                        ri = nid
                steps_done += 1
                if ri is None:
                    break
                stk.pop()
                stk.pop()
                stk.append(ri)
            else:
                steps_done += 1
                stk.append(actions[act - 1])
            if len(stk) == 1:
                found_keys.add(id_key[stk[0]])
        if out_of_b:
            break

    uh = found_keys & sk_panels["u_hard"]
    uh_init = init_keys & sk_panels["u_hard"]
    return {
        "rng_seed": rng_seed,
        "action_count": len(actions),
        "episodes_done": eps_done,
        "steps_done": steps_done,
        "exec_allocs": exec_allocs,
        "eval_calls": eval_calls,
        "abstains": abstains,
        "wall_sec": round(time.perf_counter() - t0, 4),
        "total_discovered": len(found_keys),
        "beyond_sk7": len(found_keys - sk_panels["raw_sk_7"]),
        "u_core": len(found_keys & sk_panels["u_core"]),
        "u_ext": len(found_keys & sk_panels["u_ext"]),
        "u_hard": len(uh),
        "u_hard_in_lemmas": len(uh_init),
        "u_hard_newly_composed": len(uh - uh_init),
        "u_hard_untypable": sum(1 for k in uh if hm_infer_canon_key(k) is None),
    }
