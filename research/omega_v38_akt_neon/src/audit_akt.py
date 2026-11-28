"""Phase A0/A2 audit of the v3.7 parent-based continual revision (mdiFollow001, already-used DEV roots
113401-113440, audit only). (1) linux reproduction of the registered estimands; (2) decomposition of the
+0.02511 gain into change-time knowledge (window) and parent information, with unrelated / matched random
parents, an autonomous change estimate, pooled and replay learners."""
from concurrent.futures import ProcessPoolExecutor
import json
import sys

from common_akt import MDI, STUDY, dump, holm, paired, run_path, seed, sha
import numpy as np

import followup_mdi as F
from core_mdi import WindowDirect, features, pred, ridge
from world_mdi import PANEL, World
from learn_akt import Cusum, centred, eb_lambda, residual_scale

FAMS = ("partial", "partialReturn")


def true_coef(w, t):
    P = features(PANEL)
    return np.linalg.lstsq(P, w.expected(t, PANEL), rcond=None)[0]


def job(root):
    out = {"root": root, "reproduction": {}, "decomposition": {}}
    for fam in FAMS:
        r = F.revision(fam, root)
        p = [d["risk"] for d in r["records"] if r["change"] + 32 <= d["at"] < r["change"] + 96]
        ch = np.mean([d["changed"] for d in p], axis=0)
        un = np.mean([d["unchanged"] for d in p], axis=0)
        out["reproduction"][fam] = {"changed": ch.tolist(), "unchanged": un.tolist(), "order": list(r["order"])}
        # decomposition on the identical transcript
        w = World(fam, root)
        rows, y = map(np.asarray, w.transcript())
        xx = features(rows); panel = features(PANEL)
        start = w.change
        src = slice(0, 96) if fam == "partialReturn" else slice(192, 272)
        other = slice(192, 272) if fam == "partialReturn" else slice(0, 96)
        parent = ridge(xx[src], y[src]); unrelated = ridge(xx[other], y[other])
        rng = np.random.default_rng(seed("akt-audit-random-parent", root, fam))
        wd = WindowDirect(xx.shape[1])
        det = Cusum(parent, residual_scale(xx[src], y[src], parent))
        alarm = None
        recs = []
        for t in range(0, len(y), 8):
            new = slice(t, t + 8)
            wd_panel = wd.predict(panel)
            wd.observe(xx[new], y[new], xx[:t + 8], y[:t + 8])
            if t >= 272 and alarm is None:
                a = det.update(xx[t:t + 8], y[t:t + 8])
                if a is not None:
                    alarm = (272 + a[0], 272 + a[1])
            if t < start + 32 or t >= start + 96:
                continue
            truth = w.expected(t, PANEL)
            prior_truth = w.expected(95 if fam == "partialReturn" else start - 1, PANEL)
            changed = np.abs(w.expected(start + 32, PANEL) - prior_truth) > 1e-8
            wstar = true_coef(w, t)
            rnd = wstar + np.linalg.norm(parent - wstar) * (lambda u: u / np.linalg.norm(u))(rng.normal(size=len(wstar)))
            tw = slice(max(start, t - 96), t)
            # autonomous window: since the estimated change once alarmed, else the most recent 96 rows
            aw = slice(max(alarm[1], t - 96), t) if (alarm is not None and alarm[0] <= t) else slice(max(192, t - 96), t)
            lam_eb, _ = eb_lambda(xx[tw], y[tw], parent)
            arms = {"WindowDirect": None,
                    "Zero_true": centred(xx[tw], y[tw], None), "Parent_true": centred(xx[tw], y[tw], parent),
                    "Unrelated_true": centred(xx[tw], y[tw], unrelated), "Random_true": centred(xx[tw], y[tw], rnd),
                    "ParentEB_true": centred(xx[tw], y[tw], parent, lam_eb),
                    "Zero_auto": centred(xx[aw], y[aw], None), "Parent_auto": centred(xx[aw], y[aw], parent),
                    "Pooled_all": ridge(xx[:t], y[:t]),
                    "Replay_true": ridge(np.vstack((xx[src], xx[tw])), np.r_[y[src], y[tw]])}
            m = {}
            for k, b in arms.items():
                pp = wd_panel if b is None else pred(panel, b)
                e = (pp - truth) ** 2
                m[k] = {"changed": float(e[changed].mean()), "unchanged": float(e[~changed].mean()), "all": float(e.mean())}
            recs.append({"t": t, "arms": m, "eb_lambda": lam_eb})
        arm_names = list(recs[0]["arms"])
        out["decomposition"][fam] = {
            "alarm": alarm, "true_change": start,
            "mean": {k: {v: float(np.mean([r_["arms"][k][v] for r_ in recs])) for v in ("changed", "unchanged", "all")} for k in arm_names},
            "eb_lambda": [r_["eb_lambda"] for r_ in recs]}
    return out


def summarise(rows, ref):
    s = {"reproduction": {}, "decomposition": {}}
    vs_direct = {r["root"]: np.mean([r["reproduction"][f]["changed"][1] - r["reproduction"][f]["changed"][3] for f in FAMS]) for r in rows}
    vs_pool = {r["root"]: np.mean([r["reproduction"][f]["changed"][2] - r["reproduction"][f]["changed"][3] for f in FAMS]) for r in rows}
    s["reproduction"] = {"vs_direct_linux": float(np.mean(list(vs_direct.values()))), "vs_direct_win32": ref["vs_direct"]["mean"],
                         "vs_pool_linux": float(np.mean(list(vs_pool.values()))), "vs_pool_win32": ref["vs_pool"]["mean"],
                         "abs_diff_direct": abs(float(np.mean(list(vs_direct.values()))) - ref["vs_direct"]["mean"]),
                         "abs_diff_pool": abs(float(np.mean(list(vs_pool.values()))) - ref["vs_pool"]["mean"])}
    M = lambda r, k, v="changed": np.mean([r["decomposition"][f]["mean"][k][v] for f in FAMS])
    contr = {"WindowDirect-Parent_true (v3.7 estimand, all-group)": ("WindowDirect", "Parent_true"),
             "WindowDirect-Zero_true (boundary knowledge alone)": ("WindowDirect", "Zero_true"),
             "Zero_true-Parent_true (parent information, same window)": ("Zero_true", "Parent_true"),
             "Unrelated_true-Parent_true": ("Unrelated_true", "Parent_true"),
             "Random_true-Parent_true": ("Random_true", "Parent_true"),
             "Zero_auto-Parent_auto (parent, autonomous window)": ("Zero_auto", "Parent_auto"),
             "WindowDirect-Parent_auto": ("WindowDirect", "Parent_auto"),
             "Parent_auto-Parent_true (cost of autonomous change time)": ("Parent_auto", "Parent_true"),
             "Pooled_all-Parent_true": ("Pooled_all", "Parent_true"),
             "Replay_true-Parent_true": ("Replay_true", "Parent_true"),
             "Parent_true-ParentEB_true": ("Parent_true", "ParentEB_true")}
    for name, (a, b) in contr.items():
        s["decomposition"][name] = paired({r["root"]: float(M(r, a) - M(r, b)) for r in rows})
        s["decomposition"][name]["unchanged"] = paired({r["root"]: float(M(r, a, "unchanged") - M(r, b, "unchanged")) for r in rows})["mean"]
    s["arm_means_changed"] = {k: float(np.mean([M(r, k) for r in rows])) for k in rows[0]["decomposition"]["partial"]["mean"]}
    al = [(r["decomposition"][f]["alarm"], r["decomposition"][f]["true_change"]) for r in rows for f in FAMS]
    s["autonomous_change"] = {"lives": len(al), "alarmed": sum(a is not None for a, _ in al),
                              "false_before_change": sum(a is not None and a[0] < c for a, c in al),
                              "delay_median": float(np.median([a[0] - c for a, c in al if a is not None and a[0] >= c])),
                              "estimate_error_median": float(np.median([abs(a[1] - c) for a, c in al if a is not None]))}
    return s


if __name__ == "__main__":
    out = run_path("aktAudit001", "v3.7 follow-up reproduction and parent/boundary decomposition (used DEV roots, audit only)",
                   ["common_akt.py", "learn_akt.py", "audit_akt.py"])
    rr = list(range(113401, 113441))
    with ProcessPoolExecutor(2) as ex:
        rows = list(ex.map(job, rr))
    dump(out / "raw.json", rows)
    ref = json.loads((MDI / "reports/mdiFollow001_summary.json").read_bytes())["Revision"]
    s = summarise(rows, ref)
    dump(STUDY / "reports/audit_v37.json", s)
    print(json.dumps(s["reproduction"], indent=1)); print(json.dumps(s["autonomous_change"]))
    for k, v in s["decomposition"].items():
        print(f"{k:60s} {v['mean']:+.5f} [{v['ci95'][0]:+.5f},{v['ci95'][1]:+.5f}] p={v['sign_p']:.4f} {v['positive']}/{v['n']} unchanged {v['unchanged']:+.5f}")
    print({k: round(v, 5) for k, v in s["arm_means_changed"].items()})
