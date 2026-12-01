"""NOUS-LCN-0 cells and library (CORE; never imports world / evaluator code).

A CELL is a learner, not a stored constant (PR003-02 def. 3):
  * type (computational tool, HUMAN_SPECIFIED_PRIOR) and identity cid (CORE_GENERATED)
  * BRANCHES = applicability scopes. A branch b holds the pooled OWN evidence of the contexts assigned to it:
      mean mu_b, posterior cov V_b (information-form sum over lineage-disjoint contexts), within-branch context variance psi_b.
    Delay cells: integer d_b and per-context log-likelihood profiles.
  * LEDGER of own evidence: one entry per context (life): estimate, information, functions, lineage (data id, episodes).
    Borrowed beliefs (transferred / injected / other learners) are kept apart as PRIOR ONLY, never as evidence.
  * TENSION e-process per branch (Gaussian mixture e-value per context, product over contexts; PR003 prop. 8, approximate
    when the reference itself is estimated: the reference variance V_b + psi_b is added).
  * status: hold (formed, not independently verified) | live (verified on lineage-disjoint data) | retired.
Library also holds UNITS (compiled co-used cell groups = learned sub-learners), the STRUCTURE SCHEMA (unit usage counts, the
phi-level structure prior) and TYPE TEMPLATES (hyper-priors over cell values of one type, phi-level parameter prior)."""
import copy
import numpy as np
from rkl3.algebra import NPAR, WIDTH

ALPHA = 0.01
RELAX_W = 0.2                     # prior weight of "this cell, re-estimated in this context" (scope / value change)
V_FLOOR = {"pole": 1e-5, "pair": 1e-5, "zero": 4e-5, "zpair": 4e-5}


def _arr(x):
    return np.atleast_1d(np.asarray(x, float))


def gauss_logpdf(x, mu, C):
    d = _arr(x) - _arr(mu); C = np.atleast_2d(C); sign, ld = np.linalg.slogdet(C)
    if sign <= 0:
        return -1e9
    return float(-0.5 * (d @ np.linalg.solve(C, d)) - 0.5 * ld - 0.5 * len(d) * np.log(2 * np.pi))


class Library:
    def __init__(self):
        self.cells = {}; self.units = {}; self.schema = {}; self.templates = {}; self.n_ctx = 0; self.events = []; self._n = 0
        self.cur_shift = {}; self.utemplates = {}; self.shifts = {}

    # ------------------------------------------------------------------ cells
    def new_cell(self, t, value, ctx, how, provenance="CORE_GENERATED", borrowed=None):
        cid = f"c{self._n}"; self._n += 1
        c = dict(cid=cid, type=t, born=ctx, how=how, provenance=provenance, status="hold", branches=[], ledger=[], borrowed=borrowed,
                 e_log={}, credit=0.0, credits=[], uses=0, last_used=None, fresh_value=list(map(float, value)) if t != "delay" else [int(value[0])],
                 history=[], scope="universal", merged_into=None)
        self.cells[cid] = c; return cid

    def live_cells(self, include_hold=True):
        return [c for c in self.cells.values() if c["status"] == "live" or (include_hold and c["status"] == "hold")]

    def has_own(self, cid):
        return any(e["own"] for e in self.cells[cid]["ledger"])

    # ------------------------------------------------------------------ priors for a new context
    def components(self, cid, ablation=()):
        """prior mixture components for the next context: list of (log weight, kind, branch id, mu, cov) ; delay: mu = int d."""
        c = self.cells[cid]; t = c["type"]; out = []
        brs = [b for b in c["branches"] if b["status"] != "retired"]
        if brs:
            n = np.array([len(b["ctxs"]) + 0.5 for b in brs]); w = np.log(n / n.sum() * (1 - RELAX_W))
            for lw, b in zip(w, brs):
                if t == "delay":
                    out.append((float(lw), "branch", b["bid"], int(b["d"]), None))
                else:
                    C = np.atleast_2d(b["V"]) + np.diag(_arr(b["psi"])) + np.diag([V_FLOOR[t]] * NPAR[t])
                    out.append((float(lw), "branch", b["bid"], _arr(b["mu"]) + self.shift_of(t), C))
        elif c["borrowed"] is not None:
            bw = c["borrowed"]
            if t == "delay":
                out.append((float(np.log(1 - RELAX_W)), "borrowed", None, int(bw["mu"][0]), None))
            else:
                out.append((float(np.log(1 - RELAX_W)), "borrowed", None, _arr(bw["mu"]), np.atleast_2d(bw["V"])))
        else:                                       # formed in this context only (no committed evidence yet)
            v = c["fresh_value"]
            if t == "delay":
                out.append((float(np.log(1 - RELAX_W)), "fresh", None, int(v[0]), None))
            else:
                out.append((float(np.log(1 - RELAX_W)), "fresh", None, _arr(v), np.diag([1e-3] * NPAR[t])))
        out.append((float(np.log(RELAX_W)), "relax", None, None, None))
        return out

    def shift_of(self, t):
        return _arr(self.cur_shift.get(t, np.zeros(NPAR.get(t, 1))))

    def base_est(self, e, t):
        """ledger estimate with the context shift that was in force when it was committed removed (base coordinates)."""
        return _arr(e["est"]) - _arr(e.get("shift") or np.zeros(len(e["est"])))

    def ref_value(self, cid):
        comps = self.components(cid)
        best = max([x for x in comps if x[1] != "relax"], key=lambda x: x[0], default=None)
        return best

    # ------------------------------------------------------------------ evidence commit (end of context)
    def commit(self, cid, ctx, branch_bid, est, info, funcs, lineage, own=True, ll=None):
        """own evidence of this context. est: theta_own (continuous) or d (delay); info: J (k x k) ; ll: delay profile dict."""
        c = self.cells[cid]
        t = c["type"]
        e = dict(ctx=ctx, branch=branch_bid, est=[float(v) for v in _arr(est)], J=np.atleast_2d(info).tolist() if info is not None else None,
                 funcs=sorted(funcs), lineage=lineage, own=own, ll=ll,
                 shift=None if t == "delay" or t not in self.cur_shift else [float(x) for x in self.shift_of(t)])
        c["ledger"] = [x for x in c["ledger"] if x["ctx"] != ctx] + [e]
        self.rebuild(cid)

    def rebuild(self, cid):
        """branches from the ledger: information-form pooling of lineage-disjoint own evidence; psi by marginal likelihood."""
        c = self.cells[cid]; t = c["type"]; old = {b["bid"]: b for b in c["branches"]}
        groups = {}
        for e in c["ledger"]:
            if e["own"]:
                groups.setdefault(e["branch"], []).append(e)
        brs = []
        for bid, es in groups.items():
            st = old.get(bid, {}).get("status", "active")
            if t == "delay":
                tot = {}
                for e in es:
                    for d, v in (e["ll"] or {str(int(e["est"][0])): 0.0}).items():
                        tot[d] = tot.get(d, 0.0) + v
                # only d values profiled in every context are comparable
                common = [d for d in tot if all(d in (e["ll"] or {}) for e in es)] or list(tot)
                d = int(max(common, key=lambda k: tot[k])); brs.append(dict(bid=bid, d=d, ctxs=[e["ctx"] for e in es], status=st))
            else:
                k = NPAR[t]; ests = [self.base_est(e, t) for e in es]; Js = [np.atleast_2d(e["J"]) for e in es]
                psi = np.zeros(k)
                if len(es) >= 2:
                    psi = _psi_ml(ests, Js)
                P = np.zeros((k, k)); h = np.zeros(k)
                for x, J in zip(ests, Js):
                    S = np.linalg.inv(J + 1e-9 * np.eye(k)) + np.diag(psi); Pi = np.linalg.inv(S); P += Pi; h += Pi @ x
                V = np.linalg.inv(P); mu = V @ h
                brs.append(dict(bid=bid, mu=mu.tolist(), V=V.tolist(), psi=psi.tolist(), ctxs=[e["ctx"] for e in es], status=st))
        for bid, b in old.items():             # keep branch records that lost their evidence as historical shells
            if bid not in groups and b.get("status") != "retired":
                pass
        c["branches"] = sorted(brs, key=lambda b: b["bid"])

    # ------------------------------------------------------------------ tension e-process
    def tension(self, cid, branch_bid, est, info, ll=None):
        """log e-value of this context's own estimate against the branch reference (not yet including this context)."""
        c = self.cells[cid]; t = c["type"]
        b = [x for x in c["branches"] if x["bid"] == branch_bid]
        if not b:
            return 0.0
        b = b[0]
        if t == "delay":
            if not ll:
                return 0.0
            ref = str(int(b["d"]))
            if ref not in ll:
                return 10.0
            alt = [v for d, v in ll.items() if d != ref]
            if not alt:
                return 0.0
            m = max(alt); return hedge(float(m + np.log(np.mean(np.exp(np.array(alt) - m))) - ll[ref]))
        k = NPAR[t]; S = np.linalg.inv(np.atleast_2d(info) + 1e-9 * np.eye(k)); est = _arr(est) - self.shift_of(t)
        R = S + np.atleast_2d(b["V"]) + np.diag(_arr(b["psi"])) + np.diag([V_FLOOR[t]] * k)
        from .fitting import TAU_ALT
        T = np.diag(np.array(TAU_ALT[t]) ** 2)
        return hedge(gauss_logpdf(est, b["mu"], R + T) - gauss_logpdf(est, b["mu"], R))

    # ------------------------------------------------------------------ units (compiled sub-learners) and schema
    def unit_key(self, members):
        return tuple(sorted(members))

    def add_unit(self, members, ctx, how):
        k = self.unit_key(members)
        for u in self.units.values():
            if self.unit_key(u["members"]) == k:
                return u["uid"]
        uid = f"u{len(self.units)}"; self.units[uid] = dict(uid=uid, members=list(members), born=ctx, how=how, uses=0, status="active")
        return uid

    def snapshot(self):
        return copy.deepcopy(self)


def hedge(log_e, lam=0.5):
    """hedged e-value: (1 - lam) + lam * E is an e-value whenever E is (E[.] = 1 under H0); its log is bounded below by
    log(1 - lam), so long confirmation does not bankrupt later detection (betting with a fixed fraction)."""
    return float(np.logaddexp(np.log(1 - lam), np.log(lam) + log_e))


def _psi_ml(ests, Js, grid=(0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)):
    """within-branch context variance (diagonal, isotropic per type) by marginal likelihood over a grid."""
    k = len(ests[0]); best = (-1e18, 0.0)
    for g in grid:
        Ss = [np.linalg.inv(J + 1e-9 * np.eye(k)) + g * np.eye(k) for J in Js]
        P = sum(np.linalg.inv(S) for S in Ss); mu = np.linalg.solve(P, sum(np.linalg.inv(S) @ x for S, x in zip(Ss, ests)))
        ll = sum(gauss_logpdf(x, mu, S) for S, x in zip(Ss, ests))
        if ll > best[0] + 1e-9:
            best = (ll, g)
    return np.full(k, best[1])
