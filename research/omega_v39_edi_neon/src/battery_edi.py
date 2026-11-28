"""Phases C/D/G battery: passive vs active experience x no-parent vs parent, true and autonomous boundaries.
Usage: python battery_edi.py <stage> <run> [roots]"""
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time

from common_edi import dump, roots, run_path, seed, sha
import numpy as np

from battery_akt import construct, fit_context
from core_edi import Core, Env
from core_mdi import features, ridge
from learn_akt import Cusum, centred
from world_akt import D, Laws, PANEL, POLICY, block

V38 = ("recurrence", "variantCommon", "variantRare", "decoy", "noRelated", "outOfScope")
EXT = ("decoyCommon", "twinWrong", "decoyPerm", "unidentifiable")
PROBLEMS = V38 + EXT
PRE_N, NEW_N, SEL = 96, 64, 16
BUDGETS = (16, 32, 64)
ACTIVE = {"Random4": ("Random", 4), "Uniform4": ("Uniform", 4), "Least4": ("Least", 4), "Info4": ("Info", 4),
          "Disagree4": ("Disagree", 4), "DisagreeFixed4": ("DisagreeFixed", 4), "EDI4": ("EDI", 4),
          "EDI8": ("EDI", 8), "EDIPlan8": ("EDIPlan", 8), "EDIA": ("EDIA", 8)}
PASSIVE_S = {"Probe16_P": 16, "Probe20_P": 20, "Probe24_P": 24}
AUTO = {"Passive": ("Passive", 0), "EDI4": ("EDI", 4), "EDIA": ("EDIA", 8)}


def construct_ext(laws, problem, g):
    others = [laws.member(f, [(int(g.integers(5)), float(g.choice([-.3, .3])))]) for f in (1, 2, 3)]
    policy, interface = POLICY.copy(), tuple(range(5))
    sh = float(g.choice([-.35, .35]))
    if problem == "decoyCommon":
        new = laws.member(0, [(1, .30)]); sib = laws.member(0, [])
        dec = new.copy(); dec[block(0)] += [sh, 0, 0]
        rel = [("parent", sib), ("decoy", dec)]
    elif problem == "twinWrong":
        sib = laws.member(0, [(0, .30)]); sib2 = sib.copy(); sib2[block(1)] += [.10, 0, 0]
        new = sib.copy(); new[block(4)] += [-.35, 0, 0]
        rel = [("parent", sib), ("parent2", sib2)]
    elif problem == "decoyPerm":
        r = int(g.integers(4))                          # rare action is not 4
        policy[[r, 4]] = policy[[4, r]]
        c = int(g.choice([a for a in range(5) if a != r]))
        new = laws.member(0, [(c, .30)]); sib = laws.member(0, [])
        dec = new.copy(); dec[block(r)] += [sh, 0, 0]
        rel = [("parent", sib), ("decoy", dec)]
    elif problem == "unidentifiable":
        new = laws.member(0, [(1, .30)]); sib = laws.member(0, [])
        dec = laws.alias(new, np.array([sh, 0, 0]))     # differs only on action 4, which is not accessible
        rel = [("parent", sib), ("decoy", dec)]
        policy[4] = 0.; interface = (0, 1, 2, 3)
    entries = (rel + [("unrelated", w) for w in others])[:5]
    return new, entries, others[0], policy, interface


def build(root, problem, laws):
    g = np.random.default_rng(seed("edi-construct", root, problem))
    if problem in V38:
        new, entries, pre = construct(laws, problem, g)
        policy, interface = POLICY.copy(), tuple(range(5))
    else:
        new, entries, pre, policy, interface = construct_ext(laws, problem, g)
    assert laws.check(new) and laws.check(pre) and all(laws.check(w) for _, w in entries)
    bank = []
    for j, (role, w) in enumerate(entries):
        fit, _, _ = fit_context(w, ("edi-src", root, problem, j))
        bank.append({"role": role, "law": w, "fit": fit})
    order = np.random.default_rng(seed("edi-bank-order", root, problem)).permutation(len(bank))
    bank = [bank[i] for i in order]
    for j, e in enumerate(bank):
        e["id"] = sha(repr(("edi-opaque", root, problem, j)).encode())[:10]
    return new, bank, pre, policy, interface


def simulate(env, core, kind, Q, t0, t1, auto=None, state=None):
    """Run steps t0..t1-1. Question slots are the Core's context rows 17..16+Q. auto = (detector, all_rows) for
    autonomous boundaries: on alarm the context restarts at the detector's change estimate."""
    cpu = 0
    for t in range(t0, t1):
        s = env.sensors(t); a0 = env.default(t)
        slot = core.n - SEL
        tk = time.process_time_ns()
        ready = auto is None or auto["alarm"] is not None
        if ready and 0 <= slot < Q and kind != "Passive":
            a, asked = core.choose(kind, s, a0, slot, Q)
        else:
            a, asked = a0, False
        cpu += time.process_time_ns() - tk
        y = env.act(t, a)
        core.observe(t, a, s, y, asked)
        core.asks += asked
        if auto is not None:
            auto["log"].append(core.rows[-1])
            if auto["alarm"] is None:
                al = auto["det"].update(phi_rows([core.rows[-1]]), np.array([y]))
                if al is not None:
                    auto["alarm"] = al
                    keep = [r for r in auto["log"] if r[0] >= al[1]]
                    core.reset_context()
                    for r in keep:
                        core.observe(r[0], r[1], (r[2], r[3]), r[4], r[5])
    return cpu


def phi_rows(rows):
    r = np.array(rows, float).reshape(-1, 6)
    return features(r[:, 1:4])


def deploy(core, b_rows, S, parent):
    """Model the Core deploys after its context holds b_rows rows (selection at S, Probe before S)."""
    c = core.rows[:b_rows]
    sub = Core.__new__(Core); sub.C = core.C; sub.lam = core.lam; sub.rows = c
    if not parent:
        return sub.model(None), None
    centre = sub.probe_select(min(len(c), S))
    return sub.model(centre), centre


def job(stage, root, out):
    laws = Laws(root, tag="edi-laws")
    res = {"root": root, "stage": stage, "problems": {}}
    arrays = {}
    for problem in PROBLEMS:
        new, bank, pre, policy, interface = build(root, problem, laws)
        cands = [None] + [e["fit"] for e in bank]
        roles = ["none"] + [e["role"] for e in bank]
        P = features(PANEL[np.isin(PANEL[:, 0], interface)])
        mse = lambda w: float(np.mean((np.clip(P @ w, -1, 1) - P @ new) ** 2))
        key = ("edi-life", root, problem)
        law_at = lambda t: pre if t < PRE_N else new
        m, info = {}, {}

        def run_true(kind, Q):
            env = Env(key, PRE_N + NEW_N, law_at, policy, interface)
            core = Core(cands, interface, (root, problem, kind, Q))
            cpu = simulate(env, core, kind, Q, PRE_N, PRE_N + NEW_N)
            assert core.n == NEW_N and env.n_acts == NEW_N and core.asks <= Q   # equal observations in every arm
            return core, cpu

        def evaluate(core, S, parent, offset=0):
            vals, ch = {}, {}
            for b in BUDGETS:
                n_ctx = sum(1 for r in core.rows if r[0] < PRE_N + b)
                w, c = deploy(core, n_ctx, S, parent)
                vals[b] = mse(w); ch[b] = roles[c] if c is not None else "none"
            return vals, ch

        def oracle(core):
            best = None
            for j in range(len(cands)):
                v = {}
                for b in BUDGETS:
                    sub = Core.__new__(Core); sub.C = core.C; sub.lam = core.lam; sub.rows = [r for r in core.rows if r[0] < PRE_N + b]
                    v[b] = mse(sub.model(j))
                if best is None or np.mean(list(v.values())) < np.mean(list(best[0].values())):
                    best = (v, roles[j])
            return best

        # passive transcripts (identical default behaviour for every passive arm)
        core, cpu = run_true("Passive", 0)
        m["NoParent_P"], _ = evaluate(core, 99, False)
        for arm, S in PASSIVE_S.items():
            tk = time.process_time_ns()
            m[arm], info[arm + "_choice"] = evaluate(core, S, True)
            info[arm + "_cpu_select_ns"] = time.process_time_ns() - tk
        m["Oracle_P"], info["Oracle_P_role"] = oracle(core)
        arrays[f"{problem}/passive_rows"] = np.array(core.rows, float)
        # active arms
        for arm, (kind, Q) in ACTIVE.items():
            core, cpu = run_true(kind, Q)
            m[arm], info[arm + "_choice"] = evaluate(core, SEL + Q, True)
            qs = [r for r in core.rows if r[5]]
            info[arm + "_asks"] = len(qs)
            info[arm + "_ask_actions"] = [r[1] for r in qs]
            info[arm + "_cpu_acquire_ns"] = cpu
            if arm in ("EDI4", "Info4", "EDIA"):
                arrays[f"{problem}/{arm}_rows"] = np.array(core.rows, float)
            if arm == "EDI4":
                m["EDI4_Yoked0"], _ = evaluate(core, 99, False)
                m["EDI4_Oracle"], info["EDI4_Oracle_role"] = oracle(core)
                sub = Core(cands, interface, (root, problem, "probe"))
                for r in core.rows[:SEL + Q]:
                    sub.observe(r[0], r[1], (r[2], r[3]), r[4], r[5])
                e = sub.epistemic()
                info["EDI4_epistemic_at_S"] = {"R": e["R"], "V": e["V"], "Dis": e["Dis"], "pi": e["pi"].tolist(), "lead": roles[e["lead"]]}
            if arm == "Info4":
                m["Info4_NoParent"], _ = evaluate(core, 99, False)
        # autonomous boundary arms (v3.8 detector on the preceding context, held-out-third scale)
        pre_fit_j = [j for j, e in enumerate(bank) if np.array_equal(e["law"], pre)]
        for arm, (kind, Q) in AUTO.items():
            env = Env(key, PRE_N + NEW_N, law_at, policy, interface)
            core = Core(cands, interface, (root, problem, "auto", kind, Q))
            if pre_fit_j:
                pfit = bank[pre_fit_j[0]]["fit"]
                _, hx, hy = fit_context(pre, ("edi-src", root, problem, "holdout"))
            else:   # preceding context not in the bank: the Core's own model of it from a fresh source context
                pfit, hx, hy = fit_context(pre, ("edi-src", root, problem, "pre"))
            tr = ridge(hx[:160], hy[:160]); scale = float(np.mean((hy[160:] - hx[160:] @ tr) ** 2))
            auto = {"det": Cusum(pfit, scale), "alarm": None, "log": []}
            cpu = simulate(env, core, kind, Q, 0, PRE_N + NEW_N, auto=auto)
            parent = True
            vals, ch = {}, {}
            for b in BUDGETS:
                t = PRE_N + b
                if auto["alarm"] is None or auto["alarm"][0] >= t:
                    rows = [r for r in auto["log"] if r[0] < t]
                    sub = Core.__new__(Core); sub.C = core.C; sub.lam = core.lam; sub.rows = rows
                    vals[b] = mse(sub.model(None)); ch[b] = "no-alarm"
                    continue
                n_ctx = sum(1 for r in core.rows if r[0] < t)
                w, c = deploy(core, n_ctx, SEL + Q if kind != "Passive" else 20, True)
                vals[b] = mse(w); ch[b] = roles[c] if c is not None else "none"
            name = {"Passive": "Probe20_P_a", "EDI4": "EDI4_a", "EDIA": "EDIA_a"}[arm]
            m[name], info[name + "_choice"] = vals, ch
            if kind == "Passive":
                v16 = {}
                for b in BUDGETS:
                    t = PRE_N + b
                    if auto["alarm"] is None or auto["alarm"][0] >= t:
                        v16[b] = vals[b]
                        continue
                    n_ctx = sum(1 for r in core.rows if r[0] < t)
                    v16[b] = mse(deploy(core, n_ctx, 16, True)[0])
                m["Probe16_P_a"] = v16
                v0 = {}
                for b in BUDGETS:
                    t = PRE_N + b
                    rows = [r for r in auto["log"] if r[0] < t] if (auto["alarm"] is None or auto["alarm"][0] >= t) else [r for r in core.rows if r[0] < t]
                    sub = Core.__new__(Core); sub.C = core.C; sub.lam = core.lam; sub.rows = rows
                    v0[b] = mse(sub.model(None))
                m["NoParent_P_a"] = v0
            if kind == "EDI":
                v0 = {}
                for b in BUDGETS:
                    t = PRE_N + b
                    rows = [r for r in auto["log"] if r[0] < t] if (auto["alarm"] is None or auto["alarm"][0] >= t) else [r for r in core.rows if r[0] < t]
                    sub = Core.__new__(Core); sub.C = core.C; sub.lam = core.lam; sub.rows = rows
                    v0[b] = mse(sub.model(None))
                m["EDI4_Yoked0_a"] = v0
            info[name + "_alarm"] = auto["alarm"]
            info[name + "_asks"] = core.asks
        res["problems"][problem] = {"metrics": m, "info": info, "roles": roles, "bank_ids": [e["id"] for e in bank],
                                    "interface": list(interface), "policy": policy.tolist()}
        arrays[f"{problem}/new_law"] = new
        for j, e in enumerate(bank):
            arrays[f"{problem}/bank{j}"] = e["fit"]
    ck = out / f"root_{root}.npz"
    np.savez_compressed(ck, **arrays)
    res["checkpoint"] = {"file": ck.name, "sha256": sha(ck.read_bytes()), "content": "evaluator arrays (laws, bank fits) and operational transcripts"}
    dump(out / f"root_{root}.json", res)
    return root


if __name__ == "__main__":
    stage, run = sys.argv[1], sys.argv[2]
    rr = [int(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else list(roots(stage))
    out = run_path(run, f"EDI battery ({stage})", ["common_edi.py", "core_edi.py", "battery_edi.py"])
    t = time.perf_counter()
    with ProcessPoolExecutor(2) as ex:
        done = list(ex.map(job, [stage] * len(rr), rr, [out] * len(rr)))
    dump(out / "completion.json", {"roots": done, "elapsed": time.perf_counter() - t})
