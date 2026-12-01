"""R013 verdicts from analysis_r013/R013_ANALYSIS.json against the pre-registered criteria (HYPOTHESES_PREREGISTERED_R013.json and
design-log addendum 1). python scripts_r013/build_verdicts_r013.py -> R013_HYPOTHESES_AND_VERDICTS.json"""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
A = json.load(open(os.path.join(REPO, "analysis_r013", "R013_ANALYSIS.json"), encoding="utf-8"))
H = json.load(open(os.path.join(REPO, "registry_r013", "HYPOTHESES_PREREGISTERED_R013.json"), encoding="utf-8"))["hypotheses"]
H.update(json.load(open(os.path.join(REPO, "registry_r013", "R013_DESIGN_LOG_ADDENDUM_1.json"), encoding="utf-8"))["hypotheses"])


def c(ex, k):
    return (A.get(ex, {}).get("comparisons") or {}).get(k)


def s(v):
    return None if v is None else f"{v['ratio']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}] {v['wins']}/{v['n']} {v['label']}"


def lab(v):
    return None if v is None else v["label"]


def both(*conds):
    if any(x is None for x in conds):
        return "NOT_RUN"
    return "SUPPORTED" if all(conds) else ("PARTIAL" if any(conds) else "NOT_SUPPORTED")


V = {}
m = A.get("M", {})
V["H13-1"] = dict(evidence={"kal/fresh": s(c("M", "kal/fresh")), "kal/rkl2": s(c("M", "kal/rkl2"))},
                  verdict=both(lab(c("M", "kal/fresh")) == "SUPPORT", lab(c("M", "kal/rkl2")) == "SUPPORT") if m else "NOT_RUN")
v = c("M", "kal/fresh_n4 (2-5)")
V["H13-2"] = dict(evidence={"kal/fresh_n4 (2-5)": s(v)}, verdict=None if v is None else ("SUPPORTED" if v["label"] in ("NONINFERIOR", "SUPPORT", "SUPERIOR_SMALL") else "NOT_SUPPORTED"))
V["H13-3"] = dict(evidence={"kal/kal_rand": s(c("M", "kal/kal_rand")), "kal_rand/fresh": s(c("M", "kal_rand/fresh"))},
                  verdict=both(lab(c("M", "kal/kal_rand")) == "SUPPORT", lab(c("M", "kal_rand/fresh")) != "SUPPORT") if m else "NOT_RUN")
v = c("M", "kal/kal_flat")
V["H13-4"] = dict(evidence={"kal/kal_flat": s(v)}, verdict=None if v is None else ("SUPPORTED (direction)" if v["ratio"] < 1 else "NOT_SUPPORTED"))
au = m.get("audit_kal_life5", {})
V["H13-5"] = dict(evidence=dict(chains=au.get("chains"), ge3_true_active=au.get("ge3_true_active"), true_active_counts=au.get("true_active_counts"),
                                restructure_chains=au.get("restructure_chains"), false_live_revs_mean=au.get("false_live_revs_mean"),
                                n_live_revs_mean=au.get("n_live_revs_mean"), events=au.get("events")),
                  verdict=None if not au else both(au["ge3_true_active"] >= 9, au["restructure_chains"] == au["chains"]))
nv = (m.get("novel") or {}).get("kal_fresh")
V["H13-6"] = dict(evidence={"novel kal/fresh": s(nv), "repeat kal/fresh": s((m.get("novel") or {}).get("kal_fresh_repeat"))},
                  verdict=None if nv is None else ("SUPPORTED" if nv["label"] == "SUPPORT" else "NOT_SUPPORTED"))
l2 = A.get("L2", {})
V["H13-7"] = dict(evidence={"kal/fresh": s(c("L2", "kal/fresh")), "kal/rkl2": s(c("L2", "kal/rkl2"))},
                  verdict=both(lab(c("L2", "kal/fresh")) == "SUPPORT", lab(c("L2", "kal/rkl2")) == "SUPPORT") if l2 else "NOT_RUN")
v = c("N", "kal/fresh")
V["H13-8"] = dict(evidence={"kal/fresh": s(v), "audit": {k: (A.get("N", {}).get("audit_kal_life5") or {}).get(k) for k in ("false_live_revs_mean", "n_live_revs_mean", "events")}},
                  verdict=None if v is None else ("SUPPORTED" if v["label"] in ("NONINFERIOR", "SUPPORT", "SUPERIOR_SMALL") else "NOT_SUPPORTED"))
t = A.get("T", {})
if t:
    r1, k1, rn = c("T", "n1 kal_rand/kal_fresh"), c("T", "n1 kal_know/kal_fresh"), c("T", "n1 kal_rand_noincl/kal_fresh")
    ut = (t.get("utilisation") or {}).get("n1 kal_know")
    V["H13-9"] = dict(evidence={"n1 kal_rand/kal_fresh": s(r1), "n1 kal_know/kal_fresh": s(k1), "n1 kal_rand_noincl/kal_fresh": s(rn),
                                "n1 kal_rand/kal_rand_noincl": s(c("T", "n1 kal_rand/kal_rand_noincl")), "utilisation n1 kal_know": ut,
                                "utilisation n1 kal_rand": (t.get("utilisation") or {}).get("n1 kal_rand")},
                      verdict=both(r1 is not None and r1["hi"] < 1.10, lab(k1) == "SUPPORT", rn is not None and r1 is not None and rn["ratio"] > r1["ratio"], ut is not None and ut >= 0.5))
r = A.get("R", {})
if r:
    rv, inj = r.get("revision", {}), r.get("injection", {})
    a_ = rv.get("delay_revision_chains", 0) >= 6 and rv.get("other_revision_chains", 99) <= rv.get("delay_revision_chains", 0) // 2
    b_ = lab(c("R", "kal/kal_norev (5-6)")) in ("SUPPORT", "SUPERIOR_SMALL") and rv.get("reactivate_chains", 0) >= 5
    c_ = lab(c("R", "kal/fresh (3-4)")) in ("SUPPORT", "SUPERIOR_SMALL")
    V["H13-10"] = dict(evidence={"delay_revision_chains": rv.get("delay_revision_chains"), "other_revision_chains": rv.get("other_revision_chains"),
                                 "reactivate_chains": rv.get("reactivate_chains"), "kal/kal_norev (5-6)": s(c("R", "kal/kal_norev (5-6)")),
                                 "kal/fresh (3-4)": s(c("R", "kal/fresh (3-4)")), "events": rv.get("events")},
                       verdict=both(a_, b_, c_), parts=dict(a_locality=a_, b_recovery=b_, c_partial_change=c_))
    used_frac = inj.get("used_lives", 0) / max(inj.get("inj_lives", 1), 1)
    V["H13-11"] = dict(evidence={"retired_within2": inj.get("retired_within2"), "chains": inj.get("chains"), "used_fraction": used_frac,
                                 "kal_inj/kal (1-3)": s(c("R", "kal_inj/kal (1-3)")), "rkl2_inj/rkl2 (1-3)": s(c("R", "rkl2_inj/rkl2 (1-3)"))},
                       verdict=both(inj.get("retired_within2", 0) >= 8, used_frac <= 0.2,
                                    lab(c("R", "kal_inj/kal (1-3)")) in ("NONINFERIOR", "SUPPORT", "SUPERIOR_SMALL")))
ff = A.get("FF", {})
if ff:
    k_, r_ = c("FF", "kal_know/kal_fresh (next-episode, e=2..5)"), c("FF", "kal_rand/kal_fresh (next-episode, e=2..5)")
    V["H13-12"] = dict(evidence={"kal_know/kal_fresh": s(k_), "kal_rand/kal_fresh": s(r_), "ff_code_mean_nats": ff.get("ff_code_mean")},
                       verdict=both(lab(k_) == "SUPPORT", lab(r_) in ("NONINFERIOR", "SUPPORT", "SUPERIOR_SMALL")))
x = A.get("X", {})
if x:
    e = {k: s(c("X", f"n2 {k}")) for k in ("kalx_know/kal_know y3", "kalx_know/kal_know y5", "kalx_know/kalx_fresh", "kalx_rand/kalx_fresh",
                                            "kalx_know/kal_know y4", "kalx_know/kal_know")}
    V["H13-13"] = dict(evidence=dict(e, constructs=x.get("constructs")),
                       verdict=both(lab(c("X", "n2 kalx_know/kal_know y3")) == "SUPPORT" and lab(c("X", "n2 kalx_know/kal_know y5")) == "SUPPORT",
                                    lab(c("X", "n2 kalx_know/kalx_fresh")) == "SUPPORT", lab(c("X", "n2 kalx_rand/kalx_fresh")) != "SUPPORT"))
out = dict(study="NOUS-JEPA-FOUNDATION-013 (independent DEV)", statistics="unit = chain / universe root; per-unit log ratio, 95% t-interval",
           hypotheses={k: dict(text=H.get(k), **V.get(k, dict(verdict="NOT_RUN"))) for k in sorted(H, key=lambda z: int(z.split("-")[1]))})
json.dump(out, open(os.path.join(REPO, "R013_HYPOTHESES_AND_VERDICTS.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
for k, v in out["hypotheses"].items():
    print(k, v.get("verdict"))
