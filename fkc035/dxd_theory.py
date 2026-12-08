"""Strict derived x derived equational law discovery, consolidation, and
decoupled open-expression simplification for FKC-035 (E3a & E3c).

CRITICAL INVARIANT:
  Every constant atom `c` (int) in a pattern is a local lemma index `0 <= c < n_lemmas`
  pointing strictly to an autonomously extracted derived combinator (`eid >= 2`).
  Zero primitive `K` (`eid=0`) or `S` (`eid=1`) atoms can appear in any law or
  E3c composite test expression.

PROVENANCE:
- Pattern matching, orientation, lossless backward subsumption, schematic
  candidate generators: HUMAN_SPECIFIED_PRIOR.
- Certified equational laws (`T_full`, `T_min`), bank-wide ground-substitution
  checks, and expression simplifications: PROTOMIND_CORE_GENERATED.
- Human-readable `pretty_eval_only` strings (`CLASSIC_20_KEYS`): EVALUATOR_ONLY.
"""

import random
import time

from fkc034.sk_core import CLASSIC_20_KEYS, eval_demand
from fkc035.indep_verify import classify_law_weak_vs_ext


# Pattern AST (internal tuple form):
#   int c          -> local derived lemma index (0 <= c < len(lemma_eids), lemma_eids[c] >= 2)
#   ("V", i)       -> free pattern variable i >= 0
#   (lhs, rhs)     -> binary application

def psize(p):
    if isinstance(p, int):
        return 1
    if p[0] == "V":
        return 1
    return 1 + psize(p[0]) + psize(p[1])


def pleaves(p):
    if isinstance(p, int):
        return 1
    if p[0] == "V":
        return 1
    return pleaves(p[0]) + pleaves(p[1])


def collect_vars(p, out=None):
    if out is None:
        out = set()
    if isinstance(p, tuple):
        if p[0] == "V":
            out.add(p[1])
        else:
            collect_vars(p[0], out)
            collect_vars(p[1], out)
    return out


def stable_pat_key(p):
    if isinstance(p, int):
        return (0, p)
    if p[0] == "V":
        return (1, p[1])
    return (2, stable_pat_key(p[0]), stable_pat_key(p[1]))


def norm_law(lhs, rhs):
    """Alpha-normalize variable indices in left-to-right order of LHS then RHS."""
    mp = {}

    def ren(t):
        if isinstance(t, int):
            return t
        if t[0] == "V":
            v = t[1]
            nv = mp.get(v)
            if nv is None:
                nv = len(mp)
                mp[v] = nv
            return ("V", nv)
        return (ren(t[0]), ren(t[1]))

    nl = ren(lhs)
    nr = ren(rhs)
    return nl, nr, len(mp)


def orient_law(lhs, rhs):
    """Orient an equality into a terminating rewrite rule (lhs -> rhs) or return None."""
    if lhs == rhs:
        return None
    sl, sr = psize(lhs), psize(rhs)
    vl, vr = collect_vars(lhs), collect_vars(rhs)
    if sl > sr and vr.issubset(vl):
        return norm_law(lhs, rhs)
    if sr > sl and vl.issubset(vr):
        return norm_law(rhs, lhs)
    if sl == sr:
        if vr.issubset(vl) and (not vl.issubset(vr) or stable_pat_key(rhs) < stable_pat_key(lhs)):
            return norm_law(lhs, rhs)
        if vl.issubset(vr) and stable_pat_key(lhs) < stable_pat_key(rhs):
            return norm_law(rhs, lhs)
    return None


def pat_to_json(p):
    if isinstance(p, int):
        return p
    if p[0] == "V":
        return ["V", int(p[1])]
    return [pat_to_json(p[0]), pat_to_json(p[1])]


def pat_from_json(j):
    if isinstance(j, int):
        return j
    if isinstance(j, list) and len(j) == 2 and j[0] == "V":
        return ("V", int(j[1]))
    return (pat_from_json(j[0]), pat_from_json(j[1]))


def match_pat(pat, term, env):
    if isinstance(pat, int):
        return term == pat
    if pat[0] == "V":
        vid = pat[1]
        prev = env.get(vid)
        if prev is None:
            env[vid] = term
            return True
        return prev == term
    if isinstance(term, int) or term[0] == "V":
        return False
    return match_pat(pat[0], term[0], env) and match_pat(pat[1], term[1], env)


def subst_pat(pat, env):
    if isinstance(pat, int):
        return pat
    if pat[0] == "V":
        return env[pat[1]]
    return (subst_pat(pat[0], env), subst_pat(pat[1], env))


def _rewrite_once(term, rules, skip_idx=-1):
    """Leftmost-outermost single rewrite step over list of (lhs, rhs) rules."""
    for idx, (lhs, rhs) in enumerate(rules):
        if idx == skip_idx:
            continue
        env = {}
        if match_pat(lhs, term, env):
            return subst_pat(rhs, env), True
    if isinstance(term, tuple) and term[0] != "V":
        nl, changed = _rewrite_once(term[0], rules, skip_idx=skip_idx)
        if changed:
            return (nl, term[1]), True
        nr, changed = _rewrite_once(term[1], rules, skip_idx=skip_idx)
        if changed:
            return (term[0], nr), True
    return term, False


def rewrite_term(term, rules, max_steps=6, skip_idx=-1):
    """Apply up to max_steps leftmost-outermost rewrites. Returns (final_term, steps_used)."""
    cur = term
    used = 0
    for _ in range(max_steps):
        nxt, ch = _rewrite_once(cur, rules, skip_idx=skip_idx)
        if not ch:
            break
        cur = nxt
        used += 1
    return cur, used


def lossless_backward_subsumption(laws, max_steps=6):
    """Prune redundant rules only when the remaining active set proves BOTH the
    dropped rule AND every previously dropped rule within max_steps rewrites.

    Deterministic order: process from largest LHS (most specific) to smallest so
    more general / compact rules are kept first.
    Returns (t_min_laws, subsumed_count).
    """
    ordered = sorted(
        laws,
        key=lambda d: (psize(d["lhs"]), psize(d["rhs"]), d["nvars"], stable_pat_key(d["lhs"]), stable_pat_key(d["rhs"])),
    )
    active = list(ordered)
    dropped = []
    # Try dropping from back (largest/most specific) to front
    i = len(active) - 1
    while i >= 0:
        cand = active[i]
        pairs = [(d["lhs"], d["rhs"]) for j, d in enumerate(active) if j != i]
        rw, _ = rewrite_term(cand["lhs"], pairs, max_steps=max_steps)
        if rw == cand["rhs"]:
            # Also confirm all previously dropped rules remain derivable in <= max_steps
            all_ok = True
            for prev in dropped:
                prw, _ = rewrite_term(prev["lhs"], pairs, max_steps=max_steps)
                if prw != prev["rhs"]:
                    all_ok = False
                    break
            if all_ok:
                dropped.append(active.pop(i))
        i -= 1
    return active, len(dropped)


def _expand_dag_sk_bounded(eid, id_pair, memo, max_leaves=4096):
    """Expand eid to pure ('K','S') binary tuple if leaf count <= max_leaves; else None."""
    if eid == 0:
        return "K", 1
    if eid == 1:
        return "S", 1
    if eid in memo:
        return memo[eid]
    lf, rg = id_pair[eid]
    tl, cl = _expand_dag_sk_bounded(lf, id_pair, memo, max_leaves=max_leaves)
    if tl is None:
        memo[eid] = (None, max_leaves + 1)
        return memo[eid]
    tr, cr = _expand_dag_sk_bounded(rg, id_pair, memo, max_leaves=max_leaves)
    if tr is None or cl + cr > max_leaves:
        memo[eid] = (None, max_leaves + 1)
        return memo[eid]
    memo[eid] = ((tl, tr), cl + cr)
    return memo[eid]


def _format_pat_eval_only(pat, lemma_eids, id_key):
    if isinstance(pat, int):
        eid = lemma_eids[pat]
        key = id_key[eid]
        cname = CLASSIC_20_KEYS.get(key)
        if cname:
            return f"L{pat}/{cname}[a={key[0]}]"
        return f"L{pat}/e{eid}[a={key[0]}]"
    if pat[0] == "V":
        return f"x{pat[1]}"
    return f"({_format_pat_eval_only(pat[0], lemma_eids, id_key)} {_format_pat_eval_only(pat[1], lemma_eids, id_key)})"


def synthesize_dxd_laws(bundle, e3a_cfg, limits, rng_seed, run_shuffled_ctrl=False):
    """Synthesize strict derived x derived multi-variable laws for one seed/arm bundle.

    Uses the learner's own demand-driven reducer (`eval_demand` with compiled rules
    and `base_level=nvars`). Independent de Bruijn verification is run separately.
    """
    t0 = time.perf_counter()
    lemma_eids = [int(e) for e in bundle["extracted_eids"]]
    assert all(e >= 2 for e in lemma_eids), "Primitive K/S forbidden in strict d x d lemmas"
    n_lem = len(lemma_eids)
    id_rules = bundle["id_rules"]
    id_key = bundle["id_key"]
    id_pair = bundle["id_pair"]
    discovered_ids = bundle["discovered_ids"]

    cert_allocs = 0
    eval_memo = {}

    def pat_to_exec(p):
        if isinstance(p, int):
            return ("D", lemma_eids[p])
        if p[0] == "V":
            return p[1]
        return (pat_to_exec(p[0]), pat_to_exec(p[1]))

    def eval_open(pat, nv):
        nonlocal cert_allocs
        mk = (pat, nv)
        if mk in eval_memo:
            return eval_memo[mk]
        ok, _rsn, ca, _rp, cb, _ps, _ms, ea, cal = eval_demand(
            pat_to_exec(pat), rules=id_rules, base_level=nv, need_raw=False, **limits
        )
        cert_allocs += ea + cal
        res = (ca, cb) if ok else None
        eval_memo[mk] = res
        return res

    found_map = {}  # (nl, nr) -> meta dict
    schema_counts_raw = {"1var": 0, "2var": 0, "3var": 0}
    candidates_for_shuffle = []  # list of (lhs, rhs, nv, schema)
    cand_evals_tried = 0
    cand_evals_undecided = 0

    def register_eq(lhs, rhs, schema):
        ori = orient_law(lhs, rhs)
        if ori is None:
            return
        nl, nr, nv = ori
        if nv == 0:
            return
        if (nl, nr) not in found_map:
            found_map[(nl, nr)] = {
                "lhs": nl,
                "rhs": nr,
                "nvars": nv,
                "schema": schema,
            }
            schema_counts_raw[schema] += 1

    V0 = ("V", 0)
    V1 = ("V", 1)
    V2 = ("V", 2)

    # 1-var unary composition schema: (a (b x0)) vs x0, (c x0), or earlier (a' (b' x0))
    nf_1v = {}
    k_v0 = eval_open(V0, 1)
    if k_v0 is not None:
        nf_1v[k_v0] = V0
    for c in range(n_lem):
        p = (c, V0)
        kc = eval_open(p, 1)
        if kc is not None:
            if kc in nf_1v:
                register_eq(p, nf_1v[kc], "1var")
            else:
                nf_1v[kc] = p
    for a in range(n_lem):
        for b in range(n_lem):
            p = (a, (b, V0))
            cand_evals_tried += 1
            kp = eval_open(p, 1)
            if kp is None:
                cand_evals_undecided += 1
                continue
            if kp in nf_1v:
                tgt = nf_1v[kp]
                register_eq(p, tgt, "1var")
                candidates_for_shuffle.append((p, tgt, 1, "1var"))
            else:
                nf_1v[kp] = p

    # 2-var binary interaction schema over first min(18, n_lem) lemmas
    n2 = min(18, n_lem)
    nf_2v = {}
    for base in (V0, V1):
        kb = eval_open(base, 2)
        if kb is not None:
            nf_2v.setdefault(kb, base)
    for c in range(n_lem):
        for p in ((c, V0), (c, V1), ((c, V0), V1), ((c, V1), V0)):
            kc = eval_open(p, 2)
            if kc is not None:
                if kc in nf_2v:
                    # Only record strictly size-reducing or distinct-var matches
                    if psize(p) > psize(nf_2v[kc]):
                        register_eq(p, nf_2v[kc], "2var")
                else:
                    nf_2v[kc] = p
    for a in range(n2):
        for b in range(n2):
            for p in (((a, V0), (b, V1)), (a, ((b, V0), V1))):
                cand_evals_tried += 1
                kp = eval_open(p, 2)
                if kp is None:
                    cand_evals_undecided += 1
                    continue
                if kp in nf_2v:
                    tgt = nf_2v[kp]
                    register_eq(p, tgt, "2var")
                    candidates_for_shuffle.append((p, tgt, 2, "2var"))

    # 3-var higher-order / associativity / composition schema over first min(12, n_lem) lemmas
    n3 = min(12, n_lem)
    nf_3v = {}
    for c in range(n_lem):
        p = (((c, V0), V1), V2)
        kc = eval_open(p, 3)
        if kc is not None:
            nf_3v.setdefault(kc, p)
    for a in range(n3):
        for b in range(n3):
            # Associativity probe: ((a ((b x0) x1)) x2) == ((a x0) ((b x1) x2))
            p_l = ((a, ((b, V0), V1)), V2)
            p_r = ((a, V0), ((b, V1), V2))
            cand_evals_tried += 1
            kl = eval_open(p_l, 3)
            kr = eval_open(p_r, 3)
            if kl is None or kr is None:
                cand_evals_undecided += 1
            elif kl == kr:
                register_eq(p_l, p_r, "3var")
                candidates_for_shuffle.append((p_l, p_r, 3, "3var"))
            # 3-var unary-lifted probe: (((a (b x0)) x1) x2) == (((c x0) x1) x2)
            p_u = (((a, (b, V0)), V1), V2)
            cand_evals_tried += 1
            ku = eval_open(p_u, 3)
            if ku is None:
                cand_evals_undecided += 1
            elif ku in nf_3v:
                tgt = nf_3v[ku]
                register_eq(p_u, tgt, "3var")
                candidates_for_shuffle.append((p_u, tgt, 3, "3var"))

    t_full = list(found_map.values())
    max_rw = int(e3a_cfg["consolidation"]["rewrite_max_steps"])
    t_min, subsumed_cnt = lossless_backward_subsumption(t_full, max_steps=max_rw)

    # Bank-wide random ground-substitution verification across ENTIRE discovered bank!
    g_rng = random.Random(rng_seed + 17)
    samples_per_law = int(e3a_cfg["bank_wide_ground_substitution"]["samples_per_law"])
    pool = list(discovered_ids)
    gsub_checked = 0
    gsub_undecided = 0
    gsub_mismatches = 0
    gsub_max_eid_sampled = 0

    def pat_to_ground_exec(p, var_eids):
        if isinstance(p, int):
            return ("D", lemma_eids[p])
        if p[0] == "V":
            ve = var_eids[p[1]]
            return "K" if ve == 0 else ("S" if ve == 1 else ("D", ve))
        return (pat_to_ground_exec(p[0], var_eids), pat_to_ground_exec(p[1], var_eids))

    for d in t_min:
        nv = d["nvars"]
        for _ in range(samples_per_law):
            veids = [pool[g_rng.randrange(len(pool))] for _ in range(nv)]
            if veids and max(veids) > gsub_max_eid_sampled:
                gsub_max_eid_sampled = max(veids)
            o1, _, a1, _, c1, *_ = eval_demand(
                pat_to_ground_exec(d["lhs"], veids), rules=id_rules, need_raw=False, **limits
            )
            o2, _, a2, _, c2, *_ = eval_demand(
                pat_to_ground_exec(d["rhs"], veids), rules=id_rules, need_raw=False, **limits
            )
            if not (o1 and o2):
                gsub_undecided += 1
                continue
            gsub_checked += 1
            if (a1, c1) != (a2, c2):
                gsub_mismatches += 1

    # Classify weak vs extensional_eta via bounded pure SK expansion
    sk_memo = {}
    lemma_sk = []
    for eid in lemma_eids:
        t_sk, _ = _expand_dag_sk_bounded(eid, id_pair, sk_memo, max_leaves=4096)
        lemma_sk.append(t_sk)

    t_min_json = []
    nvars_dist = {"1": 0, "2": 0, "3": 0}
    weak_dist = {"weak": 0, "extensional_eta": 0, "weak_undecided": 0}
    active_var_min_count = 0
    for d in t_min:
        lj = pat_to_json(d["lhs"])
        rj = pat_to_json(d["rhs"])
        lv_set = collect_vars(d["lhs"])
        rv_set = collect_vars(d["rhs"])
        all_vars_retained = lv_set == rv_set
        if all_vars_retained:
            active_var_min_count += 1
        # Check if all referenced lemmas have bounded SK expansion
        used_c = set()
        st_c = [d["lhs"], d["rhs"]]
        while st_c:
            cur = st_c.pop()
            if isinstance(cur, int):
                used_c.add(cur)
            elif cur[0] != "V":
                st_c.append(cur[0])
                st_c.append(cur[1])
        if all(lemma_sk[c] is not None for c in used_c):
            wc = classify_law_weak_vs_ext(lj, rj, lemma_sk)
        else:
            wc = "weak_undecided"
        weak_dist[wc] += 1
        nvars_dist[str(d["nvars"])] = nvars_dist.get(str(d["nvars"]), 0) + 1
        t_min_json.append({
            "lhs": lj,
            "rhs": rj,
            "nvars": int(d["nvars"]),
            "schema": d["schema"],
            "weak_class": wc,
            "all_vars_retained": all_vars_retained,
            "lhs_size": psize(d["lhs"]),
            "rhs_size": psize(d["rhs"]),
            "pretty_eval_only": (
                f"{_format_pat_eval_only(d['lhs'], lemma_eids, id_key)} -> "
                f"{_format_pat_eval_only(d['rhs'], lemma_eids, id_key)}"
            ),
        })

    # Optional SHUFFLED_RHS_CONTROL
    shuf_rules = []
    shuf_summary = None
    if run_shuffled_ctrl:
        srng = random.Random(rng_seed + 313)
        # Build matched pool of (lhs, permuted_rhs) with same nvars where possible
        shuf_tried = 0
        shuf_proved_map = {}
        shuf_undec = 0
        # Also sample up to 400 random derived pairs if candidates_for_shuffle is small
        by_nv = {1: [], 2: [], 3: []}
        for l, r, nv, sc in candidates_for_shuffle:
            by_nv[nv].append((l, r, sc))
        for nv, lst in by_nv.items():
            if len(lst) < 2:
                continue
            rhss = [x[1] for x in lst]
            perm = list(rhss)
            srng.shuffle(perm)
            for idx_i, (l, orig_r, sc) in enumerate(lst):
                pr = perm[idx_i]
                if pr == orig_r:
                    pr = perm[(idx_i + 1) % len(perm)]
                if pr == orig_r:
                    continue
                shuf_tried += 1
                kl = eval_open(l, nv)
                kr = eval_open(pr, nv)
                if kl is None or kr is None:
                    shuf_undec += 1
                    continue
                if kl == kr:
                    ori = orient_law(l, pr)
                    if ori is not None and ori[2] > 0:
                        shuf_proved_map[(ori[0], ori[1])] = {
                            "lhs": ori[0],
                            "rhs": ori[1],
                            "nvars": ori[2],
                            "schema": sc,
                        }
        shuf_list = list(shuf_proved_map.values())
        shuf_min, _ = lossless_backward_subsumption(shuf_list, max_steps=max_rw)
        shuf_rules = [(d["lhs"], d["rhs"]) for d in shuf_min]
        shuf_summary = {
            "tried": shuf_tried,
            "undecided": shuf_undec,
            "proved_full": len(shuf_list),
            "t_min_count": len(shuf_min),
            "t_min_laws": [
                {"lhs": pat_to_json(d["lhs"]), "rhs": pat_to_json(d["rhs"]), "nvars": int(d["nvars"]), "schema": d["schema"]}
                for d in shuf_min
            ],
        }

    t_full_pairs = [(d["lhs"], d["rhs"]) for d in t_full]
    t_min_pairs = [(d["lhs"], d["rhs"]) for d in t_min]
    comp_ratio = (len(t_full) / float(len(t_min))) if len(t_min) > 0 else None

    summary = {
        "arm": bundle["arm"],
        "seed": bundle["seed"],
        "n_lemmas": n_lem,
        "lemma_eids": lemma_eids,
        "wall_sec": round(time.perf_counter() - t0, 4),
        "cert_allocs": cert_allocs,
        "cand_evals_tried": cand_evals_tried,
        "cand_evals_undecided": cand_evals_undecided,
        "schema_counts_full": schema_counts_raw,
        "t_full_count": len(t_full),
        "t_min_count": len(t_min),
        "subsumed_count": subsumed_cnt,
        "compression_ratio_diag": round(comp_ratio, 4) if comp_ratio is not None else None,
        "t_min_ge2var_count": nvars_dist.get("2", 0) + nvars_dist.get("3", 0),
        "t_min_all_vars_retained_diag": active_var_min_count,
        "t_min_var_dropping_diag": len(t_min) - active_var_min_count,
        "nvars_dist_min": nvars_dist,
        "weak_dist_min": weak_dist,
        "bank_wide_ground_sub": {
            "bank_pool_size": len(pool),
            "max_bank_eid": max(pool) if pool else 0,
            "max_eid_sampled": gsub_max_eid_sampled,
            "samples_per_law": samples_per_law,
            "checked": gsub_checked,
            "undecided": gsub_undecided,
            "mismatches": gsub_mismatches,
        },
        "t_min_laws": t_min_json,
    }
    if shuf_summary is not None:
        summary["shuffled_rhs_control"] = shuf_summary
    return summary, t_full_pairs, t_min_pairs, shuf_rules


def _random_binary_tree(leaves, rng):
    if len(leaves) == 1:
        return leaves[0]
    split = rng.randrange(1, len(leaves))
    return (
        _random_binary_tree(leaves[:split], rng),
        _random_binary_tree(leaves[split:], rng),
    )


def evaluate_decoupled_e3c(n_lemmas, t_min_pairs, t_full_pairs, shuf_pairs, e3c_cfg, rng_seed, scale=1.0):
    """E3c: Evaluate strict AST-size simplification on fresh novel composite open
    derived x derived expressions (4..7 leaves, free vars x0, x1; zero K/S; NOT collision-only).
    """
    t0 = time.perf_counter()
    rng = random.Random(rng_seed)
    corpus_size = max(25, int(round(int(e3c_cfg["corpus_size"]) * scale)))
    lo, hi = int(e3c_cfg["expression_leaf_count_range"][0]), int(e3c_cfg["expression_leaf_count_range"][1])
    max_steps = int(e3c_cfg["rewrite_max_steps"])

    # Generate distinct composite open expressions with >= 2 derived lemma leaves and >= 1 variable
    corpus = []
    seen = set()
    guard = 0
    while len(corpus) < corpus_size and guard < corpus_size * 30:
        guard += 1
        k = rng.randint(lo, hi)
        n_vars_here = rng.randint(1, max(1, k - 2))
        n_lems_here = k - n_vars_here
        leaves = [rng.randrange(n_lemmas) for _ in range(n_lems_here)]
        leaves += [("V", rng.randrange(2)) for _ in range(n_vars_here)]
        rng.shuffle(leaves)
        expr = _random_binary_tree(leaves, rng)
        if expr in seen:
            continue
        seen.add(expr)
        corpus.append(expr)

    t_min_simp = 0
    t_full_simp = 0
    shuf_simp = 0
    leaves_saved_min = 0
    nodes_saved_min = 0
    simplified_pairs_json = []  # Archive ALL simplified pairs for 100% independent de Bruijn check!

    for expr in corpus:
        sz0 = psize(expr)
        lv0 = pleaves(expr)
        rm, sm = rewrite_term(expr, t_min_pairs, max_steps=max_steps)
        rf, _ = rewrite_term(expr, t_full_pairs, max_steps=max_steps)
        rs, _ = rewrite_term(expr, shuf_pairs, max_steps=max_steps)
        if psize(rf) < sz0:
            t_full_simp += 1
        if psize(rs) < sz0:
            shuf_simp += 1
        if psize(rm) < sz0:
            t_min_simp += 1
            nodes_saved_min += sz0 - psize(rm)
            leaves_saved_min += lv0 - pleaves(rm)
            simplified_pairs_json.append({
                "orig": pat_to_json(expr),
                "rewritten": pat_to_json(rm),
                "steps": sm,
                "nodes_saved": sz0 - psize(rm),
            })

    retention = (t_min_simp / float(t_full_simp)) if t_full_simp > 0 else (1.0 if t_min_simp == 0 else 0.0)
    return {
        "rng_seed": rng_seed,
        "corpus_size": len(corpus),
        "wall_sec": round(time.perf_counter() - t0, 4),
        "prim_only_simplified": 0,
        "t_min_simplified": t_min_simp,
        "t_full_simplified": t_full_simp,
        "shuffled_ctrl_simplified": shuf_simp,
        "t_min_frac": round(t_min_simp / float(max(1, len(corpus))), 6),
        "t_min_over_t_full_retention": round(retention, 6),
        "total_nodes_saved_min": nodes_saved_min,
        "total_leaves_saved_min": leaves_saved_min,
        "simplified_pairs": simplified_pairs_json,
    }
