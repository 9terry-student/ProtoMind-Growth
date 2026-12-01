"""PR003 analysis -> results/PR003_ANALYSIS.json + PR003_SUMMARY.txt. Units: universe root (P1, paired log ratios with
95% t-intervals), chain (P2 rates with Wilson 95% intervals), trial (P3), seed (P4, P5)."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(os.path.dirname(HERE), "results")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "code", "scripts_r013"))
from common13 import verdict, tci


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return dict(rate=p, lo=max(c - h, 0.0), hi=min(c + h, 1.0), k=k, n=n)


def geo4(d):
    return float(np.exp(np.mean(np.log(np.maximum(list(d.values()), 1e-12)))))


def p1():
    R = json.load(open(os.path.join(RES, "P1_joint.json")))["results"]; out = {}
    for n in (1, 2):
        rs = [r for r in R if r["n"] == n]; o = {}
        for k in ("p", "c", "r", "th"):
            o[f"err_{k}"] = {a: float(np.median([r[a][k] for r in rs])) for a in ("err_pool", "err_joint", "err_joint_pfix")}
            o[f"err_{k}"]["err_sep_mean"] = float(np.median([r["err_sep_mean"][k] for r in rs]))
            o[f"joint_vs_pool_{k}"] = verdict([np.log(max(r["err_joint"][k], 1e-6)) - np.log(max(r["err_pool"][k], 1e-6)) for r in rs])
        o["delay_wrong_rate"] = {a: float(np.mean([r[a]["d"] for r in rs])) for a in ("err_pool", "err_joint")}
        o["nmse_joint/sep"] = verdict([np.log(geo4(r["nmse_joint"])) - np.log(geo4(r["nmse_sep"])) for r in rs])
        o["nmse_joint/pool"] = verdict([np.log(geo4(r["nmse_joint"])) - np.log(geo4(r["nmse_pool"])) for r in rs])
        o["nmse_pfix/joint"] = verdict([np.log(geo4(r["nmse_joint_pfix"])) - np.log(geo4(r["nmse_joint"])) for r in rs])
        o["nmse_joint/sep KR"] = verdict([np.log(r["nmse_joint"]["KR"]) - np.log(r["nmse_sep"]["KR"]) for r in rs])
        o["spread_c_pfix_median"] = float(np.median([r["err_joint_pfix"]["c"] for r in rs]))
        o["cpu_joint_over_sep"] = float(np.mean([r["cpu_joint"] for r in rs]) / np.mean([r["cpu_sep"] for r in rs]))
        out[f"n{n}"] = o
    return out


def p2():
    R = json.load(open(os.path.join(RES, "P2_contam.json")))["results"]; out = {}
    pols = ("lenient", "strict", "fuse", "lcn")
    for mag in (0.0, 0.01, 0.02, 0.05, 0.10):
        rs = [r for r in R if abs(abs(r["delta"]) - mag) < 1e-9]
        if not rs:
            continue
        o = dict(chains=len(rs))
        o["final_err_median"] = {p: float(np.median([r["traj"][-1]["err"][p] for r in rs])) for p in pols}
        o["final_err_gt_0.005"] = {p: wilson(sum(r["traj"][-1]["err"][p] > 0.005 for r in rs), len(rs)) for p in pols}
        def lcn_pred(r):
            mu0 = float(np.clip(r["parent_mu"] + r["delta"], -0.97, 0.97)); p0 = 1 / r["parent_sd"] ** 2
            J = sum(1 / t["sd"] ** 2 for t in r["traj"]); h = sum(t["est"] / t["sd"] ** 2 for t in r["traj"])
            pred = h / J if r["lcn_replaced_at"] is not None else (p0 * mu0 + h) / (p0 + J)
            return abs(pred - r["truth"])
        o["final_err_median"]["lcn_predictive"] = float(np.median([lcn_pred(r) for r in rs]))
        o["final_err_gt_0.005"]["lcn_predictive"] = wilson(sum(lcn_pred(r) > 0.005 for r in rs), len(rs))
        o["lcn_replaced"] = wilson(sum(r["lcn_replaced_at"] is not None for r in rs), len(rs))
        o["lcn_replaced_life_median"] = float(np.median([r["lcn_replaced_at"] for r in rs if r["lcn_replaced_at"] is not None])) if any(r["lcn_replaced_at"] is not None for r in rs) else None
        o["strict_retired"] = wilson(sum(r["strict_retired"] for r in rs), len(rs))
        out[f"mag_{mag}"] = o
    return out


def main():
    A = dict(P1=p1(), P2=p2()); P = json.load(open(os.path.join(RES, "P345.json")))
    A["P5_open_v2"] = json.load(open(os.path.join(RES, "P5_open_v2.json")))["P5_open_v2"]
    A["P3"] = P["P3"]; A["P4"] = {k: v for k, v in P["P4"].items() if k != "rows"}; A["P5"] = P["P5"]
    json.dump(A, open(os.path.join(RES, "PR003_ANALYSIS.json"), "w"), indent=1, default=float)
    L = []
    for n, o in A["P1"].items():
        L.append(f"P1 {n}: median |err| p {o['err_p']}  c {o['err_c']}")
        for k in ("joint_vs_pool_p", "joint_vs_pool_c", "nmse_joint/sep", "nmse_joint/pool", "nmse_joint/sep KR", "nmse_pfix/joint"):
            v = o[k]; L.append(f"   {k:22s} {v['ratio']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}] {v['wins']}/{v['n']} {v['label']}")
        L.append(f"   delay wrong {o['delay_wrong_rate']}  spread c (pfix) {o['spread_c_pfix_median']:.3f}  cpu joint/sep {o['cpu_joint_over_sep']:.2f}")
    for m, o in A["P2"].items():
        L.append(f"P2 {m} (n={o['chains']}): final median err {json.dumps({k: round(v, 4) for k, v in o['final_err_median'].items()})}")
        L.append(f"   err>0.005 rate {json.dumps({k: round(v['rate'], 2) for k, v in o['final_err_gt_0.005'].items()})}  lcn replaced {o['lcn_replaced']['rate']:.2f} "
                 f"[{o['lcn_replaced']['lo']:.2f},{o['lcn_replaced']['hi']:.2f}] at life {o['lcn_replaced_life_median']}  strict retired {o['strict_retired']['rate']:.2f}")
    L.append("P3 " + json.dumps(A["P3"])); L.append("P4 mean R2 " + json.dumps({k: {s: round(x, 3) for s, x in v.items()} for k, v in A["P4"]["mean_r2"].items()}))
    L.append("P4 loops " + json.dumps({k: {s: round(x, 3) for s, x in v.items()} for k, v in A["P4"]["loops"].items()}) + " refit " + json.dumps({k: round(v, 3) for k, v in A["P4"]["cell_pole_refit_mean"].items()}))
    for mode, d in A["P5"].items():
        for T, v in d.items():
            L.append(f"P5 {mode} T={T}: " + " ".join(f"{k} {x:.3f}" for k, x in v.items()))
    for T, v in A["P5_open_v2"].items():
        L.append(f"P5 open_v2 T={T}: " + " ".join(f"{k} {x:.3f}" for k, x in v.items()))
    open(os.path.join(RES, "PR003_SUMMARY.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
