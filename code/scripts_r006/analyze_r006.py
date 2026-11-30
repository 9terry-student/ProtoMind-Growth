"""R006 analysis: every registered experiment -> analysis_r006/R006_ANALYSIS.json (+ digest tables).
Unit = independent root or lifeline. Comparison = per-unit log ratio, t-interval 95% (kcloom.common.paired_log_ratio).
Prequential metrics use the Core-side losses recorded before each episode was used.
Usage: python analyze_r006.py [RUNS_DIR] [OUT_DIR]"""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..")]
from kcloom.common import paired_log_ratio, gmean

RUNS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "runs_r006")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "..", "analysis_r006")


def load(exp):
    R = []
    for f in sorted(glob.glob(os.path.join(RUNS, exp, "*.json"))):
        if f.endswith(".FAILED.json"):
            continue
        d = json.load(open(f, encoding="utf-8")); R.append(d)
    return R


def cmp(rows, a, b):
    x = [r.get(a) for r in rows]; c = [r.get(b) for r in rows]
    ok = [(u, v) for u, v in zip(x, c) if u is not None and v is not None and np.isfinite(u) and np.isfinite(v) and u > 0 and v > 0]
    if len(ok) < 2:
        return dict(n=len(ok))
    r = paired_log_ratio([u for u, _ in ok], [v for _, v in ok])
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}


def gm(rows, k):
    return round(gmean([r.get(k) for r in rows if r.get(k) is not None]), 5)


# ---------------------------------------------------------------------------------------------------- E1
def e1():
    R = load("E1"); out = dict(n_jobs=len(R), groups={})
    for d in R:
        d["_g"] = "_".join(d["job"]["id"].split("_")[:2])
    for g in sorted({d["_g"] for d in R}):
        D = [d for d in R if d["_g"] == g]; blocked = g.startswith("E1b")
        lo = 21 if not blocked else 11
        rows = []
        for d in D:
            res = d["result"]; row = {}
            acc = {}
            for rec in res["prequential"]:
                if rec["n"] < lo or not rec.get("kc"):
                    continue
                for k, v in rec["kc"]["rules"].items():
                    acc.setdefault("kc:" + k, []).append(v)
                for k, v in rec["kc"]["experts"].items():
                    acc.setdefault("kc:e:" + k, []).append(v)
                if rec.get("all"):
                    for k, v in rec["all"]["rules"].items():
                        acc.setdefault("all:" + k, []).append(v)
                    if "GRU" in rec["all"]["experts"]:
                        acc.setdefault("all:e:GRU", []).append(rec["all"]["experts"]["GRU"])
            for k, v in acc.items():
                row["pq:" + k] = float(np.exp(np.mean(v)))           # geometric mean MSE over the window
            ek = [k for k in row if k.startswith("pq:kc:e:")]
            if ek:
                row["pq:kc:best_expert_hindsight"] = min(row[k] for k in ek)
            ck = res["checkpoints"]; last = str(max(int(n) for n in ck))
            for n, c in ck.items():
                for k, v in c.items():
                    if isinstance(v, dict) and "mean" in v:
                        row[f"ev@{n}:{k}"] = v["mean"]
            for ev in ("u", "shift", "alt"):
                kk = [f"ev@{last}:LOOM_full_{ev}", f"ev@{last}:GRU_{ev}"]
                if all(k in row for k in kk):
                    row[f"ev@{last}:minLOOMGRU_{ev}"] = min(row[k] for k in kk)
                kk2 = [f"ev@{last}:ESN_L_{ev}", f"ev@{last}:GRU_{ev}"]
                if all(k in row for k in kk2):
                    row[f"ev@{last}:minESNGRU_{ev}"] = min(row[k] for k in kk2)
            row["_last"] = last; rows.append(row)
        last = rows[0]["_last"]
        pq = {k: gm(rows, k) for k in rows[0] if k.startswith("pq:")}
        C = {}
        for b in ("pq:kc:R005_sel", "pq:kc:R005_bma", "pq:kc:best_expert_hindsight", "pq:kc:hedge", "pq:kc:fs", "pq:kc:ftl", "pq:kc:e:Mfull", "pq:kc:e:K", "pq:all:e:GRU"):
            C[f"pq kc:mpp vs {b[3:]}"] = cmp(rows, "pq:kc:mpp", b)
        C["pq kc:pa vs kc:mpp"] = cmp(rows, "pq:kc:pa", "pq:kc:mpp")
        C["pq all:mpp vs all:e:GRU"] = cmp(rows, "pq:all:mpp", "pq:all:e:GRU")
        C["pq all:mpp vs kc:mpp"] = cmp(rows, "pq:all:mpp", "pq:kc:mpp")
        evs = ("alt", "u") if g.startswith("E1b") else ("u", "shift")
        for ev in evs:
            for b in ("R005_sel", "R005_bma", "GRU", "ESN_L", "LOOM_full", "minLOOMGRU", "minESNGRU", "kc:Mfull", "kc:K"):
                C[f"ev@{last} {ev}: kc:mpp vs {b}"] = cmp(rows, f"ev@{last}:kc:mpp_{ev}", f"ev@{last}:{b}_{ev}")
            for b in ("GRU", "minLOOMGRU"):
                C[f"ev@{last} {ev}: all:mpp vs {b}"] = cmp(rows, f"ev@{last}:all:mpp_{ev}", f"ev@{last}:{b}_{ev}")
            C[f"ev@{last} {ev}: kc:pa vs kc:mpp"] = cmp(rows, f"ev@{last}:kc:pa_{ev}", f"ev@{last}:kc:mpp_{ev}")
        evtab = {k: gm(rows, k) for k in rows[0] if k.startswith(f"ev@{last}:") and any(k.endswith("_" + e) for e in evs)}
        out["groups"][g] = dict(n=len(rows), prequential_gmean=pq, eval_gmean=evtab, comparisons=C)
    return out


# ---------------------------------------------------------------------------------------------------- E3
def e3():
    R = load("E3"); out = dict(n_jobs=len(R), groups={})
    for d in R:
        j = d["job"]; d["_g"] = f"{j['scen']}_{j['world']}"
    for g in sorted({d["_g"] for d in R}):
        D = [d for d in R if d["_g"] == g]; scen = g.split("_")[0]
        windows = dict(A1=(5, 20), B_first5=(21, 25), B_late=(26, 40), ret_first5=(41, 45), ret_late=(46, 60)) if scen != "drift" else \
            dict(pre=(5, 15), drift=(16, 45), post=(46, 60))
        rows = []
        for d in D:
            pq = d["result"]["prequential"]; row = {}
            keys = [k for k in pq[-1] if k not in ("n", "label")]
            for wn, (a, b) in windows.items():
                for k in keys:
                    v = [r.get(k) for r in pq if a <= r["n"] <= b and r.get(k) is not None]
                    if v:
                        row[f"pq:{wn}:{k}"] = float(np.exp(np.mean(np.log(np.maximum(v, 1e-12)))))
            for n, c in d["result"]["checkpoints"].items():
                for k, v in c.items():
                    if isinstance(v, dict) and "mean" in v:
                        row[f"ev@{n}:{k}"] = v["mean"]
            s = d["result"]["systems"]
            row["births_library"] = s["library"]["n_birth"]; row["births_restart"] = s["restart"]["n_birth"]
            row["reactivations"] = sum(1 for e in s["library"]["log"] if e["ev"] == "REACTIVATE")
            rows.append(row)
        C = {}
        for wn in windows:
            for b in ("restart", "pool1", "window10", "library", "library_fs:inf", "GRU_all"):
                C[f"pq {wn}: library:inf vs {b}"] = cmp(rows, f"pq:{wn}:library:inf", f"pq:{wn}:{b}")
            C[f"pq {wn}: restart vs pool1"] = cmp(rows, f"pq:{wn}:restart", f"pq:{wn}:pool1")
            if scen != "drift":
                C[f"pq {wn}: library:inf vs oracle_ctx"] = cmp(rows, f"pq:{wn}:library:inf", f"pq:{wn}:oracle_ctx")
        for n in (("41", "42", "45", "60") if scen != "drift" else ("30", "45", "60")):
            for b in ("restart:active", "pool1:active", "window10:active", "library:mix", "GRU_all"):
                C[f"ev@{n}: library:inf vs {b}"] = cmp(rows, f"ev@{n}:library:inf", f"ev@{n}:{b}")
        tab = {k: gm(rows, k) for k in rows[0] if k.startswith("pq:")}
        evt = {k: gm(rows, k) for k in rows[0] if k.startswith("ev@")}
        out["groups"][g] = dict(n=len(rows), prequential_gmean=tab, eval_gmean=evt, comparisons=C,
                                births=dict(library=float(np.mean([r["births_library"] for r in rows])), restart=float(np.mean([r["births_restart"] for r in rows])),
                                            reactivations=float(np.mean([r["reactivations"] for r in rows]))))
    return out


# ---------------------------------------------------------------------------------------------------- E2
def e2():
    R = load("E2"); out = dict(n_jobs=len(R), worlds={})
    for d in R:
        j = d["job"]; d["_w"], d["_r"], d["_p"] = j["world"], j["root"], j["policy"]
    for w in sorted({d["_w"] for d in R}):
        D = {(d["_r"], d["_p"]): d["result"] for d in R if d["_w"] == w}
        roots = sorted({r for r, _ in D}); pols = sorted({p for _, p in D})
        rows = []
        for r in roots:
            row = {}
            for p in pols:
                x = D.get((r, p))
                if x is None:
                    continue
                for lab in ("KCon", "KCy"):
                    m = x["models"][lab]
                    for k, v in m.items():
                        if isinstance(v, dict) and "mean" in v:
                            row[f"{p}:{lab}:{k}"] = v["mean"]
                    if "state_id" in m:
                        row[f"{p}:{lab}:state_acc"] = m["state_id"]["acc"]
                for k, v in x["models"]["GRUy"].items():
                    row[f"{p}:GRUy:{k}"] = v["mean"]
                for lab in ("KCon", "KCy"):
                    L = [z["mpp"] for z in x["later"][lab] if z.get("mpp") is not None]
                    if L:
                        row[f"{p}:{lab}:later_pq"] = float(np.exp(np.mean(L)))
                row[f"{p}:alarms"] = x["acquisition"]["agent"].get("alarms")
                row[f"{p}:questions"] = x["acquisition"]["agent"]["questions"]
                if "regime_frac_EVALUATOR_ONLY" in x["acquisition"]:
                    row[f"{p}:regime_frac"] = x["acquisition"]["regime_frac_EVALUATOR_ONLY"]
            rows.append(row)
        C = {}
        evs = ("u", "shift") + (("charge",) if w == "gate" else ())
        for ev in evs:
            for p in ("info", "r005", "hcd_op", "uniform"):
                C[f"{ev}: hcd vs {p} (KCon mpp)"] = cmp(rows, f"hcd:KCon:mpp_{ev}", f"{p}:KCon:mpp_{ev}")
            for p in pols:
                C[f"{ev}: A experience {p} (GRUy vs GRUy uniform)"] = cmp(rows, f"{p}:GRUy:full_{ev}", f"uniform:GRUy:full_{ev}")
                C[f"{ev}: B structure {p} (KCy mpp vs GRUy)"] = cmp(rows, f"{p}:KCy:mpp_{ev}", f"{p}:GRUy:full_{ev}")
                C[f"{ev}: C interaction {p} (KCon vs KCy)"] = cmp(rows, f"{p}:KCon:mpp_{ev}", f"{p}:KCy:mpp_{ev}")
        for p in pols:
            C[f"ctrl: {p} vs uniform"] = cmp(rows, f"{p}:KCon:ctrl_mpp", "uniform:KCon:ctrl_mpp")
            C[f"D later pq: {p} KCon vs uniform KCon"] = cmp(rows, f"{p}:KCon:later_pq", "uniform:KCon:later_pq")
            C[f"D later pq: {p} KCon vs KCy"] = cmp(rows, f"{p}:KCon:later_pq", f"{p}:KCy:later_pq")
        tab = {k: gm(rows, k) for k in sorted({k for r in rows for k in r}) if not k.endswith(("questions", "alarms")) and "state_acc" not in k}
        acc = {p: float(np.mean([r[f"{p}:KCon:state_acc"] for r in rows if f"{p}:KCon:state_acc" in r])) if any(f"{p}:KCon:state_acc" in r for r in rows) else None for p in pols}
        q = {p: [r.get(f"{p}:questions") for r in rows] for p in pols}
        out["worlds"][w] = dict(n_roots=len(rows), gmean=tab, comparisons=C, state_acc_KCon=acc, questions=q,
                                alarms={p: [r.get(f"{p}:alarms") for r in rows] for p in pols},
                                regime_frac={p: [r.get(f"{p}:regime_frac") for r in rows] for p in pols} if w == "gate" else None)
    return out


# ---------------------------------------------------------------------------------------------------- E4
def e4():
    R = load("E4"); out = dict(n_jobs=len(R), families={})
    MODES = ("fresh", "replay", "template", "functional", "functional_noperm")
    for fam in sorted({d["job"]["fam"] for d in R}):
        D = [d for d in R if d["job"]["fam"] == fam]
        rows_f, rows_p = [], []
        for d in D:
            lives = d["result"]["lives"]
            for li, L in enumerate(lives):
                if li == 0:
                    continue
                row = {}
                for md in MODES:
                    v = [x for n, x in L["prequential"][md] if 2 <= n <= 5]
                    if v:
                        row[f"pq2-5:{md}"] = float(np.exp(np.mean(v)))
                    v = [x for n, x in L["prequential"][md] if n >= 2]
                    if v:
                        row[f"pqall:{md}"] = float(np.exp(np.mean(v)))
                    for n, c in L["ck"].items():
                        if md in c and isinstance(c[md], dict):
                            row[f"ev@{n}:{md}"] = c[md]["mean"]
                    fl = L["events"][md]["first_live"]
                    row[f"first_live:{md}"] = fl
                row["life"] = li
                (rows_p if li == len(lives) - 1 else rows_f).append(row)
        # unit = lifeline: average the family lives (2-4) inside a lifeline first
        def per_line(rows, nper):
            out_rows = []
            for i in range(0, len(rows), nper):
                blk = rows[i:i + nper]; r = {}
                for k in blk[0]:
                    vals = [b.get(k) for b in blk if isinstance(b.get(k), (int, float)) and b.get(k) is not None]
                    if vals and k != "life" and not k.startswith("first_live"):
                        r[k] = float(np.exp(np.mean(np.log(np.maximum(vals, 1e-12)))))
                out_rows.append(r)
            return out_rows
        fam_lines = per_line(rows_f, 3)
        C = {}
        for b in ("fresh", "replay", "template", "functional_noperm"):
            for met in ("pq2-5", "pqall", "ev@3", "ev@5", "ev@20"):
                C[f"family {met}: functional vs {b}"] = cmp(fam_lines, f"{met}:functional", f"{met}:{b}")
        for met in ("pq2-5", "ev@3", "ev@5", "ev@20"):
            C[f"family {met}: template vs fresh"] = cmp(fam_lines, f"{met}:template", f"{met}:fresh")
            C[f"family {met}: replay vs fresh"] = cmp(fam_lines, f"{met}:replay", f"{met}:fresh")
            C[f"probe {met}: functional vs fresh"] = cmp(rows_p, f"{met}:functional", f"{met}:fresh")
            C[f"probe {met}: replay vs fresh"] = cmp(rows_p, f"{met}:replay", f"{met}:fresh")
            C[f"probe {met}: template vs fresh"] = cmp(rows_p, f"{met}:template", f"{met}:fresh")
        fl = {md: [r[f"first_live:{md}"] for r in rows_f] for md in MODES}
        lam = []
        for d in D:
            for li, L in enumerate(d["result"]["lives"]):
                if li:
                    lam.append(dict(life=li, lam={n: c.get("functional_lambda") for n, c in L["ck"].items()}, perm=L["events"].get("perm")))
        out["families"][fam] = dict(n_lifelines=len(D), comparisons=C, first_live=fl,
                                    gmean_family={k: gm(fam_lines, k) for k in fam_lines[0]}, gmean_probe={k: gm(rows_p, k) for k in rows_p[0] if not k.startswith("first") and k != "life"},
                                    lambda_perm=lam[:40])
    return out


# ---------------------------------------------------------------------------------------------------- E5
def e5():
    R = load("E5"); out = dict(n_jobs=len(R), a={}, b={})
    A = [d for d in R if d["job"]["part"] == "a"]; B = [d for d in R if d["job"]["part"] == "b"]
    for w in sorted({d["job"]["world"] for d in A}):
        D = [d for d in A if d["job"]["world"] == w]; rows = []
        for d in D:
            r = {}
            for k, v in d["result"]["prequential"].items():
                vals = [x for n, x in v if n >= 21]
                r[f"pq21-40:{k}"] = float(np.exp(np.mean(vals)))
            for n, c in d["result"]["checkpoints"].items():
                for k, v in c.items():
                    r[f"ev@{n}:{k}"] = v["mean"]
            comps = d["result"]["composites"]
            r["n_comp_live"] = sum(1 for c in comps if c["state"] in ("LIVE", "CERTIFIED"))
            r["max_depth_live"] = max([c["depth"] or 0 for c in comps if c["state"] in ("LIVE", "CERTIFIED")] or [0])
            r["live_sigs"] = [c["sig"] for c in comps if c["state"] in ("LIVE", "CERTIFIED")]
            rows.append(r)
        C = {f"{m}: compose vs base": cmp(rows, f"{m}:compose", f"{m}:base") for m in ("pq21-40", "ev@10", "ev@20", "ev@40")}
        out["a"][w] = dict(n=len(rows), comparisons=C, n_comp_live=[r["n_comp_live"] for r in rows], max_depth=[r["max_depth_live"] for r in rows],
                           live_composites=[r["live_sigs"] for r in rows], gmean={k: gm(rows, k) for k in rows[0] if k.startswith(("pq", "ev"))})
    for w in sorted({d["job"]["world"] for d in B}):
        D = [d for d in B if d["job"]["world"] == w]; t = {}
        for p in sorted({d["job"]["policy"] for d in D}):
            X = [d["result"] for d in D if d["job"]["policy"] == p]
            t[p] = dict(n=len(X), correct=float(np.mean([x["correct"] for x in X])), false_common=float(np.mean([x["false_common"] for x in X])),
                        S=[x["S"] for x in X], action_counts=[x["action_counts"] for x in X])
        out["b"][w] = t
    return out


# ---------------------------------------------------------------------------------------------------- E6
def e6():
    R = load("E6"); out = dict(n_jobs=len(R), worlds={})
    W = dict(all=(5, 30), A1=(5, 10), B_first3=(11, 13), B=(14, 20), A2_first3=(21, 23), A2=(24, 30))
    for w in sorted({d["job"]["world"] for d in R}):
        D = {(d["job"]["root"], d["job"]["variant"]): d["result"] for d in R if d["job"]["world"] == w}
        roots = sorted({r for r, _ in D}); vs = sorted({v for _, v in D}); rows = []
        for r in roots:
            row = {}
            for v in vs:
                x = D.get((r, v))
                if x is None:
                    continue
                for wn, (a, b) in W.items():
                    vals = [p["inf"] for p in x["prequential"] if a <= p["n"] <= b]
                    if vals:
                        row[f"{v}:pq:{wn}"] = float(np.exp(np.mean(np.log(np.maximum(vals, 1e-12)))))
                for n, c in x["checkpoints"].items():
                    row[f"{v}:ev@{n}"] = c["inf"]["mean"]
                    if "state_acc" in c:
                        row[f"{v}:state_acc@{n}"] = c["state_acc"]
                row[f"{v}:n_ctx"] = len(x["contexts"]["contexts"])
                row[f"{v}:rounds_conflict"] = sum(1 for e in x["events"] if e.get("ev") == "ROUND" and e.get("trigger") == "conflict")
                row[f"{v}:reactivations"] = sum(1 for e in x["contexts"]["log"] if e["ev"] == "REACTIVATE")
                row[f"{v}:injected"] = x.get("injected")
            rows.append(row)
        C = {}
        for other in ("parent_off", "wrong", "passive"):
            for wn in W:
                C[f"pq {wn}: full vs {other}"] = cmp(rows, f"full:pq:{wn}", f"{other}:pq:{wn}")
            for n in ("10", "13", "20", "23", "30"):
                C[f"ev@{n}: full vs {other}"] = cmp(rows, f"full:ev@{n}", f"{other}:ev@{n}")
        acc = {v: {n: float(np.mean([r[f"{v}:state_acc@{n}"] for r in rows if f"{v}:state_acc@{n}" in r])) for n in ("10", "20", "30")
                   if any(f"{v}:state_acc@{n}" in r for r in rows)} for v in vs}
        out["worlds"][w] = dict(n_roots=len(rows), comparisons=C, state_acc=acc,
                                gmean={k: gm(rows, k) for k in sorted({k for r in rows for k in r}) if ":pq:" in k or ":ev@" in k},
                                means={k: float(np.mean([r[k] for r in rows if k in r])) for k in sorted({k for r in rows for k in r})
                                       if k.endswith(("n_ctx", "rounds_conflict", "reactivations"))})
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    res = {}
    for name, fn in (("E1", e1), ("E3", e3), ("E2", e2), ("E4", e4), ("E5", e5), ("E6", e6)):
        try:
            if glob.glob(os.path.join(RUNS, name, "*.json")):
                res[name] = fn()
        except Exception as ex:
            import traceback
            res[name] = dict(error=repr(ex), tb=traceback.format_exc())
    with open(os.path.join(OUT, "R006_ANALYSIS.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("written", {k: v.get("n_jobs", v.get("error")) for k, v in res.items()})


if __name__ == "__main__":
    main()
