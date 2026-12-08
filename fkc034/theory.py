"""Domain-free autonomous equational theory discovery, revision, and consolidation (FKC-034).

PROVENANCE:
- HUMAN_SPECIFIED_PRIOR: syntactic leaf abstraction (equivalent to Plotkin lgg across >= 2
  ground witness tuples), 1-step witness unfolding on refuted conjectures, second-order
  law-to-law anti-unification (meta2), first-order pattern matching/rewriting, backward
  subsumption consolidation, and deductive law-to-law chaining. ZERO combinator names,
  ZERO desired target identities, ZERO classical inventories.
- PROTOMIND_CORE_GENERATED: discovered laws, falsification records, revised conditional laws,
  meta2 multi-variable laws, minimal theory T_min, deductive chains, and behavioral concept
  classes C_phi.
"""

from collections import Counter, defaultdict
from random import Random
import time

from fkc034.sk_core import (
    CLASSIC_20_KEYS,
    WEAK_NF_LIMITS,
    eval_demand,
    weak_nf,
)

PRIM_K_LAW = (((0, ("V", 0)), ("V", 1)), ("V", 0), 2)
PRIM_S_LAW = (
    (((1, ("V", 0)), ("V", 1)), ("V", 2)),
    ((("V", 0), ("V", 2)), (("V", 1), ("V", 2))),
    3,
)
PRIM_AXIOM_SET = {PRIM_K_LAW, PRIM_S_LAW}


def psize(t):
    if isinstance(t, tuple) and t[0] != "V":
        return 1 + psize(t[0]) + psize(t[1])
    return 1


def head_sym(t):
    while isinstance(t, tuple) and t[0] != "V":
        t = t[0]
    return t if isinstance(t, int) else -1


def collect_vars(t, out=None):
    if out is None:
        out = set()
    if isinstance(t, tuple):
        if t[0] == "V":
            out.add(t[1])
        else:
            collect_vars(t[0], out)
            collect_vars(t[1], out)
    return out


def collect_consts(t, out=None):
    if out is None:
        out = set()
    if isinstance(t, tuple):
        if t[0] != "V":
            collect_consts(t[0], out)
            collect_consts(t[1], out)
    else:
        out.add(t)
    return out


def norm_law(lhs, rhs):
    """Canonical alpha-renaming of ('V', i) indices left-to-right."""
    mp = {}

    def ren(t):
        if isinstance(t, tuple):
            if t[0] == "V":
                idx = t[1]
                nv = mp.get(idx)
                if nv is None:
                    nv = ("V", len(mp))
                    mp[idx] = nv
                return nv
            return (ren(t[0]), ren(t[1]))
        return t

    return ren(lhs), ren(rhs), len(mp)


def stable_pat_key(t):
    """Deterministic comparable encoding of a pattern term (no raw Python mixed-type compare)."""
    if isinstance(t, tuple):
        if t[0] == "V":
            return f"v{t[1]}"
        return f"({stable_pat_key(t[0])} {stable_pat_key(t[1])})"
    return f"c{t}"


def pat_to_json(t):
    if isinstance(t, tuple):
        if t[0] == "V":
            return ["V", t[1]]
        return [pat_to_json(t[0]), pat_to_json(t[1])]
    return t


def pat_from_json(j):
    if isinstance(j, list):
        if len(j) == 2 and j[0] == "V":
            return ("V", j[1])
        return (pat_from_json(j[0]), pat_from_json(j[1]))
    return j


def match_pat(pat, term, env):
    if isinstance(pat, tuple) and pat[0] == "V":
        i = pat[1]
        if i in env:
            return env[i] == term
        env[i] = term
        return True
    if isinstance(pat, tuple) and isinstance(term, tuple) and pat[0] != "V" and term[0] != "V":
        return match_pat(pat[0], term[0], env) and match_pat(pat[1], term[1], env)
    return pat == term


def subst_pat(pat, env):
    if isinstance(pat, tuple):
        if pat[0] == "V":
            return env[pat[1]]
        return (subst_pat(pat[0], env), subst_pat(pat[1], env))
    return pat


def shift_vars(pat, offset):
    if isinstance(pat, tuple):
        if pat[0] == "V":
            return ("V", pat[1] + offset)
        return (shift_vars(pat[0], offset), shift_vars(pat[1], offset))
    return pat


def replace_const(pat, target_c, repl):
    if isinstance(pat, tuple):
        if pat[0] == "V":
            return pat
        return (replace_const(pat[0], target_c, repl), replace_const(pat[1], target_c, repl))
    return repl if pat == target_c else pat


def _can_orient(nl, nr):
    sl, sr = psize(nl), psize(nr)
    return sr < sl or (sr == sl and stable_pat_key(nr) < stable_pat_key(nl))


def is_prim_axiom(k):
    return k in PRIM_AXIOM_SET


def is_active_derived(k):
    """Non-primitive law whose RHS references at least one universal variable."""
    return (k not in PRIM_AXIOM_SET) and (len(collect_vars(k[1])) >= 1)


def is_const_derived(k):
    """Non-primitive law whose RHS is ground (0 variables)."""
    return (k not in PRIM_AXIOM_SET) and (len(collect_vars(k[1])) == 0)


class RewriteTheory:
    """Head-indexed first-order equational rewrite engine with bounded 1-step def unfolding."""

    def __init__(self, eq_defs, max_term_size=32):
        self.rules = {}  # (lhs, rhs, nvars) -> meta dict
        self.by_head = defaultdict(list)
        self.eq_defs = eq_defs
        self.max_term_size = max_term_size

    def _rebuild_idx(self):
        bh = defaultdict(list)
        for k in self.rules:
            bh[head_sym(k[0])].append(k)
        self.by_head = bh

    def add(self, lhs, rhs, nv, meta=None):
        k = (lhs, rhs, nv)
        if k in self.rules:
            return False
        self.rules[k] = meta if meta is not None else {}
        self.by_head[head_sym(lhs)].append(k)
        return True

    def clone(self, eq_defs_override=None):
        eqd = self.eq_defs if eq_defs_override is None else eq_defs_override
        nt = RewriteTheory(eqd, max_term_size=self.max_term_size)
        for k, m in self.rules.items():
            nt.add(k[0], k[1], k[2], dict(m) if isinstance(m, dict) else m)
        return nt

    def step_once(self, t, allow_unfold=True):
        hs = head_sym(t)
        for cand_list in (self.by_head.get(hs, ()), self.by_head.get(-1, ())):
            for l, r, _nv in cand_list:
                env = {}
                if match_pat(l, t, env):
                    return True, subst_pat(r, env)
        if isinstance(t, tuple) and t[0] != "V":
            ch, l2 = self.step_once(t[0], allow_unfold=False)
            if ch:
                return True, (l2, t[1])
            ch, r2 = self.step_once(t[1], allow_unfold=False)
            if ch:
                return True, (t[0], r2)
            if allow_unfold:
                t0, t1 = t[0], t[1]
                if isinstance(t0, int) and t0 >= 2:
                    for dl, dr in self.eq_defs.get(t0, ()):
                        tu = ((dl, dr), t1)
                        for l, r, _nv in self.by_head.get(head_sym(tu), ()):
                            env = {}
                            if match_pat(l, tu, env):
                                return True, subst_pat(r, env)
                if isinstance(t1, int) and t1 >= 2:
                    for dl, dr in self.eq_defs.get(t1, ()):
                        tu = (t0, (dl, dr))
                        for l, r, _nv in self.by_head.get(hs, ()):
                            env = {}
                            if match_pat(l, tu, env):
                                return True, subst_pat(r, env)
        return False, t

    def rewrite(self, t, max_steps=6, allow_unfold=True):
        cur = t
        steps = 0
        msz = self.max_term_size
        for _ in range(max_steps):
            ch, nxt = self.step_once(cur, allow_unfold=allow_unfold)
            if not ch or psize(nxt) > msz:
                break
            cur = nxt
            steps += 1
        return cur, steps

    def proves(self, lhs, rhs, max_steps=6, allow_unfold=True):
        nl, _sl = self.rewrite(lhs, max_steps=max_steps, allow_unfold=allow_unfold)
        nr, _sr = self.rewrite(rhs, max_steps=max_steps, allow_unfold=allow_unfold)
        if nl == nr:
            return True
        if allow_unfold:
            if isinstance(nl, int) and nl >= 2 and nr in self.eq_defs.get(nl, ()):
                return True
            if isinstance(nr, int) and nr >= 2 and nl in self.eq_defs.get(nr, ()):
                return True
        return False

    def backward_subsume(self, new_l, new_r, new_nv):
        """Remove older rules strictly implied by the newly proved rule."""
        target = (new_l, new_r, new_nv)
        tmp = RewriteTheory(self.eq_defs, max_term_size=self.max_term_size)
        tmp.add(new_l, new_r, new_nv, {})
        removed = []
        for k in list(self.rules.keys()):
            if k == target:
                continue
            if k[2] > new_nv:
                continue
            if tmp.proves(k[0], k[1], max_steps=3, allow_unfold=True):
                removed.append(k)
        if removed:
            for k in removed:
                del self.rules[k]
            self._rebuild_idx()
        return len(removed)


def make_prim_theory(eq_defs):
    th = RewriteTheory(eq_defs)
    th.add(*PRIM_K_LAW, {"source": "prim_axiom"})
    th.add(*PRIM_S_LAW, {"source": "prim_axiom"})
    return th


def _abstract_ground_eq(L, R):
    """Domain-free 1-var and 2-var syntactic leaf abstractions of a ground equation L = R."""
    leaves = []
    stack = [L]
    while stack:
        x = stack.pop()
        if isinstance(x, tuple):
            stack.append(x[1])
            stack.append(x[0])
        else:
            leaves.append(x)
    uniq = list(dict.fromkeys(leaves))

    def sb(t, mp):
        if isinstance(t, tuple):
            return (sb(t[0], mp), sb(t[1], mp))
        return mp.get(t, t)

    out = []
    for v in uniq:
        pL = sb(L, {v: ("V", 0)})
        pR = sb(R, {v: ("V", 0)})
        if pL != pR and psize(pR) <= psize(pL):
            out.append((pL, pR, (v,)))
    if len(uniq) >= 2:
        hl = head_sym(L)
        cand = [u for u in uniq if u != hl]
        nc = len(cand)
        for i in range(nc):
            u = cand[i]
            for j in range(i + 1, nc):
                v = cand[j]
                mp = {u: ("V", 0), v: ("V", 1)}
                pL = sb(L, mp)
                pR = sb(R, mp)
                if pL != pR and psize(pR) <= psize(pL):
                    out.append((pL, pR, (u, v)))
    return out


class TheoryBuilder:
    """Strictly incremental window-by-window autonomous equational theory engine."""

    def __init__(self, pure_sk_fn, key_fn, bsk7_fn, pl_fn, limits, max_defs=3, max_wits=12):
        self.pure_sk_fn = pure_sk_fn
        self.key_fn = key_fn
        self.bsk7_fn = bsk7_fn
        self.pl_fn = pl_fn
        self.limits = dict(limits)
        self.max_a = limits["max_allocs"]
        self.max_defs = max_defs
        self.max_wits = max_wits

        self.eq_defs = defaultdict(list)
        self.wits = defaultdict(set)
        self.seen_ground_dups = set()
        self.tested_set = set()
        self.theory = RewriteTheory(self.eq_defs)
        self.direct_only_rules = {}
        self.all_certified = {}  # (l, r, nv) -> meta
        self.chains = {}         # (l, r, nv) -> meta (deductive law-to-law compositions)
        self.sk_memo = {}

        # Cumulative ledgers
        self.theory_allocs = 0
        self.chain_allocs = 0
        self.theory_wall_sec = 0.0
        self.direct_tried = 0
        self.direct_proved = 0
        self.direct_refuted = 0
        self.direct_undecided = 0
        self.skipped_subsumed = 0
        self.rev_tried = 0
        self.rev_proved = 0
        self.rev_proved_active = 0
        self.rev_refuted = 0
        self.rev_undecided = 0
        self.meta2_tried = 0
        self.meta2_proved = 0
        self.meta2_proved_derived = 0
        self.meta2_refuted = 0
        self.meta2_subsumed = 0
        self.back_subsumed_total = 0
        self.chain_tried = 0
        self.chain_proved = 0
        self.window_logs = []
        self.sample_refuted_and_revised = []

    def _add_def(self, cid, pair):
        lst = self.eq_defs[cid]
        if pair not in lst and len(lst) < self.max_defs:
            lst.append(pair)

    def _pat_to_sk(self, pat):
        if isinstance(pat, tuple):
            if pat[0] == "V":
                return pat[1]
            return (self._pat_to_sk(pat[0]), self._pat_to_sk(pat[1]))
        return self.pure_sk_fn(pat, self.sk_memo)

    def _certify_pair(self, nl, nr, nv):
        tl = self._pat_to_sk(nl)
        tr = self._pat_to_sk(nr)
        o1, r1, a1, _rp1, c1, _p1, _m1, e1, ca1 = eval_demand(
            tl, rules=None, base_level=nv, **self.limits
        )
        o2, r2, a2, _rp2, c2, _p2, _m2, e2, ca2 = eval_demand(
            tr, rules=None, base_level=nv, **self.limits
        )
        cost = e1 + ca1 + e2 + ca2
        if not (o1 and o2):
            return "undecided", cost, (r1, r2)
        if (a1, c1) == (a2, c2):
            return "proved", cost, None
        return "refuted", cost, None

    def _record_ground_eq(self, ac, bc, cc):
        forms = [((ac, bc), cc)]
        if ac >= 2 and self.eq_defs.get(ac):
            forms.append((self.eq_defs[ac][0], bc))
            forms[-1] = (((self.eq_defs[ac][0][0], self.eq_defs[ac][0][1]), bc), cc)
        if bc >= 2 and self.eq_defs.get(bc):
            bd = self.eq_defs[bc][0]
            forms.append(((ac, bd), cc))
            if self.eq_defs.get(cc):
                forms.append(((ac, bd), self.eq_defs[cc][0]))
        mw = self.max_wits
        for L, R in forms:
            for pL, pR, wt in _abstract_ground_eq(L, R):
                k = norm_law(pL, pR)
                s = self.wits[k]
                if len(s) < mw:
                    s.add(wt)

    def _run_meta2_pass(self, window_idx, win_target):
        buckets_const = defaultdict(list)   # (h, arg, r) -> list of u
        buckets_shared = defaultdict(list)  # (h, arg, r_with_V1) -> list of u
        buckets_right = defaultdict(list)   # (a, h, r) -> list of u
        for (l, r, nv) in list(self.theory.rules.keys()):
            if nv != 1 or not (isinstance(l, tuple) and l[0] != "V"):
                continue
            l0, l1 = l
            if isinstance(l0, int) and l0 >= 2 and self.eq_defs.get(l0):
                hl, hu = self.eq_defs[l0][0]
                if hu in collect_consts(r):
                    r_abs = replace_const(r, hu, ("V", 1))
                    buckets_shared[(hl, l1, r_abs)].append(hu)
                else:
                    buckets_const[(hl, l1, r)].append(hu)
            if isinstance(l1, int) and l1 >= 2 and self.eq_defs.get(l1):
                hr_l, hr_u = self.eq_defs[l1][0]
                if hr_u not in collect_consts(r):
                    buckets_right[(l0, hr_l, r)].append(hr_u)

        cands = []
        for (hl, arg, r), us in buckets_const.items():
            su = len(set(us))
            if su >= 2:
                cands.append((su, "meta2_lhead", ((hl, ("V", 1)), arg), r))
        for (hl, arg, r_abs), us in buckets_shared.items():
            su = len(set(us))
            if su >= 2:
                cands.append((su, "meta2_shared", ((hl, ("V", 1)), arg), r_abs))
        for (a, hrl, r), us in buckets_right.items():
            su = len(set(us))
            if su >= 2:
                cands.append((su, "meta2_rhead", (a, (hrl, ("V", 1))), r))

        cands.sort(key=lambda x: (-x[0], psize(x[2]), psize(x[3]), stable_pat_key(x[2]), stable_pat_key(x[3])))
        w_proved = 0
        w_sub = 0
        for _su, kind, ml, mr in cands:
            if self.theory_allocs + 2 * self.max_a > win_target:
                break
            mnl, mnr, mnv = norm_law(ml, mr)
            if mnl == mnr or mnv < 2 or not collect_vars(mnr).issubset(collect_vars(mnl)):
                continue
            if (mnl, mnr, mnv) in self.tested_set or self.theory.proves(mnl, mnr):
                continue
            self.tested_set.add((mnl, mnr, mnv))
            self.meta2_tried += 1
            st, cost, _ = self._certify_pair(mnl, mnr, mnv)
            self.theory_allocs += cost
            if st == "proved":
                self.meta2_proved += 1
                w_proved += 1
                if (mnl, mnr, mnv) not in PRIM_AXIOM_SET:
                    self.meta2_proved_derived += 1
                meta = {"source": kind, "window": window_idx}
                self.all_certified[(mnl, mnr, mnv)] = meta
                if _can_orient(mnl, mnr):
                    self.theory.add(mnl, mnr, mnv, meta)
                    sub_n = self.theory.backward_subsume(mnl, mnr, mnv)
                    self.meta2_subsumed += sub_n
                    self.back_subsumed_total += sub_n
                    w_sub += sub_n
            elif st == "refuted":
                self.meta2_refuted += 1
        return w_proved, w_sub

    def _run_chain_pass(self, window_idx, chain_budget):
        """Deductive law-to-law composition pass (separate diagnostic ledger)."""
        target = self.chain_allocs + chain_budget
        rules_list = sorted(
            (k for k in self.theory.rules if k not in PRIM_AXIOM_SET and psize(k[0]) <= 6),
            key=lambda k: (-k[2], psize(k[0]), stable_pat_key(k[0])),
        )
        # Try replacing a non-variable proper subterm s of l2 where r1 matches s!
        w_proved = 0
        for l1, r1, nv1 in rules_list[:80]:
            if isinstance(r1, tuple) and r1[0] == "V":
                continue
            if self.chain_allocs + 2 * self.max_a > target:
                break
            for l2, r2, nv2 in rules_list[:80]:
                if (l1, r1, nv1) == (l2, r2, nv2):
                    continue
                if self.chain_allocs + 2 * self.max_a > target:
                    break
                # Shift l1/r1 vars to avoid capture with l2/r2
                l1s = shift_vars(l1, nv2)
                r1s = shift_vars(r1, nv2)
                # Try matching r1s against direct children l2[0] and l2[1]
                if not (isinstance(l2, tuple) and l2[0] != "V"):
                    continue
                for side in (0, 1):
                    sub = l2[side]
                    if isinstance(sub, tuple) and sub[0] == "V":
                        continue
                    env = {}
                    if match_pat(r1s, sub, env):
                        # Only instantiate vars of r1s; keep extra vars of l1s free!
                        l1_vars = collect_vars(l1s)
                        for vi in l1_vars:
                            if vi not in env:
                                env[vi] = ("V", vi)
                        new_sub = subst_pat(l1s, env)
                        new_l = (new_sub, l2[1]) if side == 0 else (l2[0], new_sub)
                        if psize(new_l) > 9:
                            continue
                        cl, cr, cnv = norm_law(new_l, r2)
                        if cnv > 3 or cnv < 2 or cl == cr:
                            continue
                        if (cl, cr, cnv) in self.chains or (cl, cr, cnv) in self.theory.rules:
                            continue
                        # Non-trivial: NOT already provable in a SINGLE rewrite step of T_min!
                        single_ok = False
                        for rl, rr, _ in self.theory.by_head.get(head_sym(cl), ()):
                            e_chk = {}
                            if match_pat(rl, cl, e_chk) and subst_pat(rr, e_chk) == cr:
                                single_ok = True
                                break
                        if single_ok:
                            continue
                        if self.chain_allocs + 2 * self.max_a > target:
                            break
                        self.chain_tried += 1
                        st, cost, _ = self._certify_pair(cl, cr, cnv)
                        self.chain_allocs += cost
                        if st == "proved":
                            self.chain_proved += 1
                            w_proved += 1
                            self.chains[(cl, cr, cnv)] = {
                                "window": window_idx,
                                "parent1": [pat_to_json(l1), pat_to_json(r1)],
                                "parent2": [pat_to_json(l2), pat_to_json(r2)],
                            }
        return w_proved

    def ingest_window(
        self,
        window_idx,
        new_admits,
        new_dups,
        direct_cap=50000,
        total_win_cap=60000,
        chain_cap=5000,
        shuffle_rng=None,
    ):
        t0 = time.perf_counter()
        for cid, a, b, _k, _pl in new_admits:
            if cid >= 2:
                self._add_def(cid, (a, b))

        uniq_new = []
        for ac, bc, cc in new_dups:
            if (ac, bc, cc) not in self.seen_ground_dups:
                self.seen_ground_dups.add((ac, bc, cc))
                uniq_new.append((ac, bc, cc))
                if shuffle_rng is None:
                    self._add_def(cc, (ac, bc))

        if shuffle_rng is not None and len(uniq_new) >= 2:
            rhs_perm = [t[2] for t in uniq_new]
            shuffle_rng.shuffle(rhs_perm)
            stream = [(uniq_new[i][0], uniq_new[i][1], rhs_perm[i]) for i in range(len(uniq_new))]
        else:
            stream = uniq_new

        for ac, bc, cc in stream:
            self._record_ground_eq(ac, bc, cc)

        win_start = self.theory_allocs
        direct_target = win_start + direct_cap
        win_target = win_start + total_win_cap

        cands = [
            (len(s), k[0], k[1], k[2], tuple(sorted(s)))
            for k, s in self.wits.items()
            if len(s) >= 2 and k not in self.tested_set
        ]
        cands.sort(
            key=lambda x: (-x[0], psize(x[1]), psize(x[2]), -x[3], stable_pat_key(x[1]), stable_pat_key(x[2]))
        )

        w_dp = w_dr = w_rp = w_rt = w_bs = w_skip = 0
        for _sup, nl, nr, nv, wt_tup in cands:
            if self.theory_allocs + 2 * self.max_a > direct_target:
                break
            k = (nl, nr, nv)
            if k in self.tested_set:
                continue
            self.tested_set.add(k)
            if self.theory.proves(nl, nr):
                self.skipped_subsumed += 1
                w_skip += 1
                continue
            self.direct_tried += 1
            st, cost, _ = self._certify_pair(nl, nr, nv)
            self.theory_allocs += cost
            if st == "proved":
                self.direct_proved += 1
                w_dp += 1
                meta = {"source": "direct", "window": window_idx}
                self.all_certified[k] = meta
                if _can_orient(nl, nr):
                    self.direct_only_rules[k] = meta
                    self.theory.add(nl, nr, nv, meta)
                    sn = self.theory.backward_subsume(nl, nr, nv)
                    self.back_subsumed_total += sn
                    w_bs += sn
            elif st == "refuted":
                self.direct_refuted += 1
                w_dr += 1
                # Falsification-driven 1-step witness unfolding revision on 1-var conjectures
                if nv == 1 and len(wt_tup) >= 2 and self.theory_allocs + 2 * self.max_a <= direct_target:
                    by_h = defaultdict(list)
                    for (w0,) in wt_tup:
                        if w0 >= 2 and self.eq_defs.get(w0):
                            wl, wr = self.eq_defs[w0][0]
                            by_h[wl].append(wr)
                    for h in sorted(by_h.keys()):
                        args = by_h[h]
                        if len(set(args)) >= 2:
                            rl = subst_pat(nl, {0: (h, ("V", 0))})
                            rr = subst_pat(nr, {0: (h, ("V", 0))})
                            rnl, rnr, rnv = norm_law(rl, rr)
                            rk = (rnl, rnr, rnv)
                            if rk in self.tested_set or self.theory.proves(rnl, rnr):
                                continue
                            if self.theory_allocs + 2 * self.max_a > direct_target:
                                break
                            self.tested_set.add(rk)
                            self.rev_tried += 1
                            w_rt += 1
                            rst, rcost, _ = self._certify_pair(rnl, rnr, rnv)
                            self.theory_allocs += rcost
                            if rst == "proved":
                                self.rev_proved += 1
                                w_rp += 1
                                if is_active_derived(rk):
                                    self.rev_proved_active += 1
                                meta = {"source": "revised", "window": window_idx}
                                self.all_certified[rk] = meta
                                if len(self.sample_refuted_and_revised) < 12:
                                    self.sample_refuted_and_revised.append({
                                        "window": window_idx,
                                        "refuted": [pat_to_json(nl), pat_to_json(nr)],
                                        "revised": [pat_to_json(rnl), pat_to_json(rnr)],
                                        "unfolded_head": h,
                                    })
                                if _can_orient(rnl, rnr):
                                    self.theory.add(rnl, rnr, rnv, meta)
                                    sn = self.theory.backward_subsume(rnl, rnr, rnv)
                                    self.back_subsumed_total += sn
                                    w_bs += sn
                            elif rst == "refuted":
                                self.rev_refuted += 1
                            else:
                                self.rev_undecided += 1
                            break
            else:
                self.direct_undecided += 1

        w_mp, w_ms = self._run_meta2_pass(window_idx, win_target)
        w_cp = self._run_chain_pass(window_idx, chain_cap) if (chain_cap > 0 and shuffle_rng is None) else 0
        self.theory_wall_sec += time.perf_counter() - t0

        n_min = len(self.theory.rules)
        n_act = sum(1 for k in self.theory.rules if is_active_derived(k))
        n_b7 = sum(1 for k in self.theory.rules if k not in PRIM_AXIOM_SET and self._law_has_bsk7(k))
        tot_cert = self.direct_proved + self.rev_proved + self.meta2_proved
        log = {
            "window": window_idx,
            "unique_new_dups": len(uniq_new),
            "theory_allocs_cum": self.theory_allocs,
            "theory_allocs_win": self.theory_allocs - win_start,
            "win_budget_cap": total_win_cap,
            "chain_allocs_cum": self.chain_allocs,
            "direct_proved_win": w_dp,
            "direct_refuted_win": w_dr,
            "skipped_subsumed_win": w_skip,
            "rev_tried_win": w_rt,
            "rev_proved_win": w_rp,
            "meta2_proved_win": w_mp,
            "meta2_subsumed_win": w_ms,
            "back_subsumed_win": w_bs + w_ms,
            "chain_proved_win": w_cp,
            "t_min_size": n_min,
            "n_active_derived_min": n_act,
            "n_beyond_sk7_laws_min": n_b7,
            "total_certified_cum": tot_cert,
            "compression_ratio": round(tot_cert / n_min, 4) if n_min else 0.0,
        }
        self.window_logs.append(log)
        return log

    def _law_has_bsk7(self, k):
        for c in collect_consts(k[0]) | collect_consts(k[1]):
            if c >= 2 and self.bsk7_fn(c):
                return True
        return False

    def snapshot_frozen(self):
        eq_copy = {cid: list(v) for cid, v in self.eq_defs.items()}
        full_min = self.theory.clone(eq_defs_override=eq_copy)
        direct_th = RewriteTheory(eq_copy)
        for k, m in self.direct_only_rules.items():
            direct_th.add(k[0], k[1], k[2], dict(m))
        return {
            "eq_defs": eq_copy,
            "t_min": full_min,
            "direct_only": direct_th,
            "seen_ground_pairs": {(a, b) for (a, b, _c) in self.seen_ground_dups},
            "theory_allocs": self.theory_allocs,
        }

    def extract_concept_classes(self, min_members=3):
        """Autonomous behavioral concepts C_phi: combinators sharing identical 1-hole law templates."""
        classes = defaultdict(set)
        for (l, r, nv) in self.all_certified:
            if (l, r, nv) in PRIM_AXIOM_SET or nv != 1:
                continue
            if isinstance(l, tuple) and isinstance(l[0], int) and l[0] >= 2:
                h = l[0]
                if h not in collect_consts(l[1]) and h not in collect_consts(r):
                    tmpl = (stable_pat_key(l[1]), stable_pat_key(r))
                    classes[tmpl].add(h)
        out = []
        for (arg_s, r_s), members in sorted(classes.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            if len(members) >= min_members:
                out.append({
                    "template": f"(?H {arg_s}) = {r_s}",
                    "member_count": len(members),
                    "sample_members": sorted(members)[:8],
                })
        return out

    def verify_and_summarize(self, pool_ids, rng_seed, include_catalog=False):
        """Independent pure-{K, S} proof check, weak-vs-ext classification, and ground substitution checks."""
        rng = Random(rng_seed)
        sample_pool = [u for u in pool_ids if u >= 0][:64]
        if not sample_pool:
            sample_pool = [0, 1]

        sound_fail = 0
        ground_checks = 0
        ground_mismatches = 0

        weak_n = ext_n = weak_undec_n = 0
        ext_act_min = weak_act_min = undec_act_min = 0
        ext_b7_min = 0
        n_act_min = 0
        n_const_min = 0
        n_prim_min = 0
        n_b7_min = 0
        nv_dist_min = Counter()
        src_dist_min = Counter()

        # Verify ALL rules in T_min + meta2 + chains!
        verifiable_catalog = []
        for k, meta in sorted(self.theory.rules.items(), key=lambda kv: (-kv[0][2], psize(kv[0][0]), stable_pat_key(kv[0][0]))):
            nl, nr, nv = k
            tl = self._pat_to_sk(nl)
            tr = self._pat_to_sk(nr)
            o1, _r1, a1, _rp1, c1, *_ = eval_demand(tl, rules=None, base_level=nv, **self.limits)
            o2, _r2, a2, _rp2, c2, *_ = eval_demand(tr, rules=None, base_level=nv, **self.limits)
            if not (o1 and o2 and (a1, c1) == (a2, c2)):
                sound_fail += 1
                continue

            # 5 randomized ground substitutions
            for _ in range(5):
                env = {vi: self.pure_sk_fn(sample_pool[rng.randrange(len(sample_pool))], self.sk_memo) for vi in range(nv)}
                gl = _subst_free_int(tl, env)
                gr = _subst_free_int(tr, env)
                go1, _, ga1, _, gc1, *_ = eval_demand(gl, rules=None, **self.limits)
                go2, _, ga2, _, gc2, *_ = eval_demand(gr, rules=None, **self.limits)
                if go1 and go2:
                    ground_checks += 1
                    if (ga1, gc1) != (ga2, gc2):
                        ground_mismatches += 1

            # Weak vs strictly extensional (eta) — timeouts NEVER counted as extensional!
            w1_ok, w1 = weak_nf(tl, **WEAK_NF_LIMITS)
            w2_ok, w2 = weak_nf(tr, **WEAK_NF_LIMITS)
            if w1_ok and w2_ok:
                if w1 == w2:
                    wcls = "weak"
                    weak_n += 1
                else:
                    wcls = "extensional_eta"
                    ext_n += 1
            else:
                wcls = "weak_undecided"
                weak_undec_n += 1

            nv_dist_min[str(nv)] += 1
            src_dist_min[meta.get("source", "direct")] += 1
            has_b7 = (k not in PRIM_AXIOM_SET) and self._law_has_bsk7(k)
            if has_b7:
                n_b7_min += 1
                if wcls == "extensional_eta":
                    ext_b7_min += 1
            if k in PRIM_AXIOM_SET:
                n_prim_min += 1
            elif is_active_derived(k):
                n_act_min += 1
                if wcls == "extensional_eta":
                    ext_act_min += 1
                elif wcls == "weak":
                    weak_act_min += 1
                else:
                    undec_act_min += 1
            else:
                n_const_min += 1

            if include_catalog and k not in PRIM_AXIOM_SET:
                if (nv >= 2 or wcls == "extensional_eta" or has_b7) and len(verifiable_catalog) < 60:
                    verifiable_catalog.append({
                        "lhs": pat_to_json(nl),
                        "rhs": pat_to_json(nr),
                        "nvars": nv,
                        "source": meta.get("source", "direct"),
                        "window": meta.get("window"),
                        "active_var": is_active_derived(k),
                        "weak_class": wcls,
                        "has_beyond_sk7": has_b7,
                        "pretty": self.format_pat_eval_only(nl) + " -> " + self.format_pat_eval_only(nr),
                        "lhs_sk": _sk_to_json(tl),
                        "rhs_sk": _sk_to_json(tr),
                    })

        # Also independently verify chains
        for k in self.chains:
            nl, nr, nv = k
            tl = self._pat_to_sk(nl)
            tr = self._pat_to_sk(nr)
            o1, _, a1, _, c1, *_ = eval_demand(tl, rules=None, base_level=nv, **self.limits)
            o2, _, a2, _, c2, *_ = eval_demand(tr, rules=None, base_level=nv, **self.limits)
            if not (o1 and o2 and (a1, c1) == (a2, c2)):
                sound_fail += 1

        n_min = len(self.theory.rules)
        tot_cert = self.direct_proved + self.rev_proved + self.meta2_proved
        concepts = self.extract_concept_classes(min_members=3)
        summary = {
            "theory_allocs": self.theory_allocs,
            "chain_allocs": self.chain_allocs,
            "theory_wall_sec": round(self.theory_wall_sec, 4),
            "unique_ground_dups": len(self.seen_ground_dups),
            "direct_tried": self.direct_tried,
            "direct_proved": self.direct_proved,
            "direct_refuted": self.direct_refuted,
            "direct_undecided": self.direct_undecided,
            "skipped_subsumed": self.skipped_subsumed,
            "rev_tried": self.rev_tried,
            "rev_proved": self.rev_proved,
            "rev_proved_active": self.rev_proved_active,
            "rev_refuted": self.rev_refuted,
            "rev_undecided": self.rev_undecided,
            "rev_precision": round(self.rev_proved / self.rev_tried, 6) if self.rev_tried else 0.0,
            "meta2_tried": self.meta2_tried,
            "meta2_proved": self.meta2_proved,
            "meta2_proved_derived": self.meta2_proved_derived,
            "meta2_refuted": self.meta2_refuted,
            "meta2_subsumed": self.meta2_subsumed,
            "back_subsumed_total": self.back_subsumed_total,
            "chain_tried": self.chain_tried,
            "chain_proved": self.chain_proved,
            "total_certified": tot_cert,
            "t_min_size": n_min,
            "compression_ratio": round(tot_cert / n_min, 4) if n_min else 0.0,
            "n_prim_min": n_prim_min,
            "n_const_derived_min": n_const_min,
            "n_active_derived_min": n_act_min,
            "n_weak_min": weak_n,
            "n_ext_min": ext_n,
            "n_weak_undec_min": weak_undec_n,
            "n_weak_active_derived_min": weak_act_min,
            "n_ext_active_derived_min": ext_act_min,
            "n_undec_active_derived_min": undec_act_min,
            "n_beyond_sk7_laws_min": n_b7_min,
            "n_ext_beyond_sk7_laws_min": ext_b7_min,
            "nvars_dist_min": dict(nv_dist_min),
            "source_dist_min": dict(src_dist_min),
            "concept_class_count": len(concepts),
            "top_concept_classes": concepts[:10],
            "soundness_failures": sound_fail,
            "ground_sub_checks": ground_checks,
            "ground_sub_mismatches": ground_mismatches,
            "windows": self.window_logs,
        }
        if include_catalog:
            summary["verifiable_law_catalog"] = verifiable_catalog
            summary["sample_refuted_and_revised"] = self.sample_refuted_and_revised[:8]
            summary["sample_chains"] = [
                {
                    "lhs": pat_to_json(k[0]),
                    "rhs": pat_to_json(k[1]),
                    "nvars": k[2],
                    "pretty": self.format_pat_eval_only(k[0]) + " -> " + self.format_pat_eval_only(k[1]),
                }
                for k in sorted(self.chains.keys(), key=lambda x: (-x[2], psize(x[0]), stable_pat_key(x[0])))[:8]
            ]
        return summary

    def format_pat_eval_only(self, t):
        """Read-only EVALUATOR_ONLY pretty printer annotating CLASSIC_20 names if known."""
        if isinstance(t, tuple):
            if t[0] == "V":
                return f"x{t[1]}"
            return f"({self.format_pat_eval_only(t[0])} {self.format_pat_eval_only(t[1])})"
        if t == 0:
            return "K"
        if t == 1:
            return "S"
        k = self.key_fn(t)
        nm = CLASSIC_20_KEYS.get(k)
        tag = f"/{nm}" if nm else ""
        b7 = "*" if self.bsk7_fn(t) else ""
        return f"e{t}{tag}{b7}[a={k[0]}]"


def _subst_free_int(term, env):
    stack = [(0, term)]
    res = []
    while stack:
        m, c = stack.pop()
        if m == 0:
            if isinstance(c, int):
                res.append(env[c])
            elif isinstance(c, tuple):
                stack.append((1, None))
                stack.append((0, c[1]))
                stack.append((0, c[0]))
            else:
                res.append(c)
        else:
            r = res.pop()
            l = res.pop()
            res.append((l, r))
    return res[0]


def _sk_to_json(term):
    if isinstance(term, tuple):
        return [_sk_to_json(term[0]), _sk_to_json(term[1])]
    return term


def sk_from_json(j):
    if isinstance(j, list):
        return (sk_from_json(j[0]), sk_from_json(j[1]))
    return j


def term_prim_leaves(t, pl_fn):
    if isinstance(t, tuple):
        if t[0] == "V":
            return 1
        return term_prim_leaves(t[0], pl_fn) + term_prim_leaves(t[1], pl_fn)
    return pl_fn(t)


def evaluate_prospective_e3a_e3b(
    frozen_snap,
    eval_dups,
    eval_novs,
    key_fn,
    pl_fn,
    pure_sk_fn,
    limits,
    check_simplification=True,
):
    """Evaluate frozen W1-W4 theory on strictly unseen W5-W6 (or strict dxd) events."""
    eqd = frozen_snap["eq_defs"]
    t_min = frozen_snap["t_min"]
    direct_only = frozen_snap["direct_only"]
    seen_pairs = frozen_snap["seen_ground_pairs"]

    prim_th = make_prim_theory(eqd)
    const_th = make_prim_theory(eqd)
    for k, m in t_min.rules.items():
        if is_const_derived(k):
            const_th.add(*k, m)
    dir_th = make_prim_theory(eqd)
    for k, m in direct_only.rules.items():
        dir_th.add(*k, m)
    full_th = make_prim_theory(eqd)
    for k, m in t_min.rules.items():
        full_th.add(*k, m)
    act_only = RewriteTheory(eqd)
    for k, m in t_min.rules.items():
        if is_active_derived(k):
            act_only.add(*k, m)

    unseen_dups = [(a, b, c) for (a, b, c) in eval_dups if (a, b) not in seen_pairs]
    n_tot = len(unseen_dups)
    c_ground = 0
    c_prim = c_const = c_dir = c_full = c_act = c_beyond_const = 0
    for a, b, c in unseen_dups:
        p_ok = prim_th.proves((a, b), c)
        co_ok = p_ok or const_th.proves((a, b), c)
        d_ok = p_ok or dir_th.proves((a, b), c)
        f_ok = co_ok or full_th.proves((a, b), c)
        a_ok = act_only.proves((a, b), c)
        if p_ok:
            c_prim += 1
        if co_ok:
            c_const += 1
        if d_ok:
            c_dir += 1
        if f_ok:
            c_full += 1
        if a_ok:
            c_act += 1
        if f_ok and not co_ok:
            c_beyond_const += 1

    # Soundness check across ALL unseen novel terms (must NEVER falsely rewrite to different behavior!)
    fp = 0
    unseen_novs = [x for x in eval_novs if (x[0], x[1]) not in seen_pairs]
    for item in unseen_novs:
        a, b, key = item[0], item[1], item[2]
        rew, st = full_th.rewrite((a, b), max_steps=6, allow_unfold=True)
        if st > 0 and isinstance(rew, int) and key_fn(rew) != key:
            fp += 1

    out = {
        "total_eval_dups": len(eval_dups),
        "unseen_dups": n_tot,
        "unseen_novs_checked": len(unseen_novs),
        "false_positives": fp,
        "ground_lookup": c_ground,
        "prim_rewrite": c_prim,
        "prim_plus_const": c_const,
        "direct_only": c_dir,
        "full_theory": c_full,
        "active_derived_only": c_act,
        "full_minus_prim_count": c_full - c_prim,
        "full_minus_prim_frac": round((c_full - c_prim) / n_tot, 6) if n_tot else 0.0,
        "full_minus_prim_plus_const_count": c_beyond_const,
        "prim_frac": round(c_prim / n_tot, 6) if n_tot else 0.0,
        "prim_plus_const_frac": round(c_const / n_tot, 6) if n_tot else 0.0,
        "direct_only_frac": round(c_dir / n_tot, 6) if n_tot else 0.0,
        "full_frac": round(c_full / n_tot, 6) if n_tot else 0.0,
    }

    if check_simplification:
        # Evaluate representation simplification (strict prim_leaves reduction) on unique unseen compositions
        seen_comp = set()
        prim_simp = 0
        full_simp = 0
        extra_beyond_prim = 0
        total_leaves_saved_extra = 0
        sem_checked = 0
        sem_mismatch = 0
        sk_memo = {}

        def _pat_sk(t):
            if isinstance(t, tuple):
                return (_pat_sk(t[0]), _pat_sk(t[1]))
            return pure_sk_fn(t, sk_memo)

        for a, b, _c in unseen_dups:
            if (a, b) in seen_comp:
                continue
            seen_comp.add((a, b))
            orig_pl = pl_fn(a) + pl_fn(b)
            rp, sp = prim_th.rewrite((a, b), max_steps=6, allow_unfold=True)
            rf, sf = full_th.rewrite((a, b), max_steps=6, allow_unfold=True)
            pl_p = term_prim_leaves(rp, pl_fn) if sp > 0 else orig_pl
            pl_f = term_prim_leaves(rf, pl_fn) if sf > 0 else orig_pl
            if pl_p < orig_pl:
                prim_simp += 1
            if pl_f < orig_pl:
                full_simp += 1
            if pl_f < orig_pl and pl_f < pl_p:
                extra_beyond_prim += 1
                total_leaves_saved_extra += (pl_p - pl_f)
                sem_checked += 1
                o1, _, a1, _, c1, *_ = eval_demand((_pat_sk(a), _pat_sk(b)), rules=None, **limits)
                o2, _, a2, _, c2, *_ = eval_demand(_pat_sk(rf), rules=None, **limits)
                if not (o1 and o2 and (a1, c1) == (a2, c2)):
                    sem_mismatch += 1

        out["simplification"] = {
            "unique_unseen_compositions": len(seen_comp),
            "prim_strictly_simplified": prim_simp,
            "full_strictly_simplified": full_simp,
            "extra_strictly_simplified_beyond_prim": extra_beyond_prim,
            "extra_prim_leaves_saved": total_leaves_saved_extra,
            "semantic_checks": sem_checked,
            "semantic_mismatches": sem_mismatch,
        }
    return out


def translate_and_eval_shared_corpus(frozen_snap, key_fn, shared_key_dups):
    """Evaluate a frozen local-ID theory on a shared canonical key-indexed W5-W6 collision corpus."""
    key_to_local = {}
    def _reg_key(cid):
        k = key_fn(cid)
        if k not in key_to_local:
            key_to_local[k] = cid
    for cid, defs in frozen_snap["eq_defs"].items():
        _reg_key(cid)
        for dl, dr in defs:
            _reg_key(dl)
            _reg_key(dr)
    for (l, r, _nv) in frozen_snap["t_min"].rules:
        for c in collect_consts(l) | collect_consts(r):
            _reg_key(c)
    _reg_key(0)
    _reg_key(1)

    eqd = frozen_snap["eq_defs"]
    prim_th = make_prim_theory(eqd)
    full_th = make_prim_theory(eqd)
    for k, m in frozen_snap["t_min"].rules.items():
        full_th.add(*k, m)

    known_eqs = 0
    prim_ok = 0
    full_ok = 0
    for ka, kb, kc in shared_key_dups:
        la = key_to_local.get(ka)
        lb = key_to_local.get(kb)
        lc = key_to_local.get(kc)
        if la is None or lb is None or lc is None:
            continue
        known_eqs += 1
        p = prim_th.proves((la, lb), lc)
        f = p or full_th.proves((la, lb), lc)
        if p:
            prim_ok += 1
        if f:
            full_ok += 1
    return {
        "shared_corpus_total": len(shared_key_dups),
        "vocabulary_covered": known_eqs,
        "prim_explained": prim_ok,
        "full_explained": full_ok,
        "extra_over_prim": full_ok - prim_ok,
        "full_frac_of_total": round(full_ok / len(shared_key_dups), 6) if shared_key_dups else 0.0,
        "full_frac_of_covered": round(full_ok / known_eqs, 6) if known_eqs else 0.0,
    }
