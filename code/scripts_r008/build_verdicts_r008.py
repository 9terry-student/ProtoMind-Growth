"""R008 hypotheses and verdicts from analysis_r008/R008_ANALYSIS.json -> R008_HYPOTHESES_AND_VERDICTS.json.
Rule: per-unit paired log ratio, t95 (kcloom.common.verdict). A test 'expect' = 'lt' means the first system should
have the lower error (ratio < 1); 'gt' means the first should be worse (control / ratio > 1, reported as the label of
the reversed comparison: INFERIOR of the control = SUPPORT of the hypothesis is NOT relabelled, the raw label is kept)."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
A = json.load(open(os.path.join(HERE, "..", "..", "analysis_r008", "R008_ANALYSIS.json"), encoding="utf-8"))


def get(path):
    d = A
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return None
        d = d[p]
    return d


H = []


def hyp(hid, statement, tests):
    out = []
    for exp, path in tests:
        v = get([exp] + list(path))
        lab = v.get("verdict") if isinstance(v, dict) and "verdict" in v else ("MISSING" if v is None else "VALUE")
        out.append(dict(exp=exp, path=list(path), value=v, label=lab))
    cnt = {}
    for t in out:
        cnt[t["label"]] = cnt.get(t["label"], 0) + 1
    H.append(dict(id=hid, statement=statement, label_counts=cnt, tests=out))


C = "comparisons"
hyp("H8-1", "Experience chosen by KFV beats passive experience at a fixed generator (E1, final NMSE after later learning)",
    [("E1", (C, f"{d}:{c}/P:{c}", "final")) for d, c in (("Dkn", "kn"), ("Dleaf", "leaf"), ("Dg", "g"))])
hyp("H8-2", "Knowledge-conditioned generators beat the leaf generator on IDENTICAL data (E1, final)",
    [("E1", (C, f"{s}:{c}/{s}:leaf", "final")) for s in ("P", "Dkn", "Dg") for c in ("kn", "g")])
hyp("H8-3", "Interaction: a Core learns more from data chosen by its own (knowledge-guided) inquiry than from another Core's choice (self vs yoked, E1 final)",
    [("E1", (C, p, "final")) for p in ("Dkn:kn/Dleaf:kn", "Dkn:kn/Dg:kn", "Dg:g/Dkn:g", "Dg:g/Dleaf:g", "Dleaf:leaf/Dkn:leaf")])
hyp("H8-4", "The value of KFV experience is carried by the ACTION ORDER: replaying the Dkn actions in fresh noise is as good as the original (expect NONINFERIOR) and better than passive",
    [("E1", (C, "replayDkn:kn/Dkn:kn", "final")), ("E1", (C, "replayDkn:kn/P:kn", "final"))])
hyp("H8-5", "In a large candidate space the GKC functional generator beats leaf-built search at equal screening budget (E2 NMSE@64)",
    [("E2", (w, C, "kfunc_gkc:normal/enum_resid:normal", "nmse64")) for w in ("comp8", "comp8h")] +
    [("E2", (w, C, f"{g}:normal/kfunc_gkc:normal", "nmse64")) for w in ("comp8", "comp8h") for g in ("random_resid", "beam")])
hyp("H8-6", "The CONTENT of parent knowledge matters in a large space: parent controls are worse than the real parents (expect ratio > 1)",
    [("E2", (w, C, f"kfunc_gkc:{c}/kfunc_gkc:normal", "nmse64")) for w in ("comp8", "comp8h") for c in ("none", "wrongbind", "unrelated", "random_deep")])
hyp("H8-7", "GKC-prioritised proposals beat residual-only (kfunc) and predictive-credit (kfunc_cpred) proposals",
    [("E2", (w, C, f"{g}:normal/kfunc_gkc:normal", "nmse64")) for w in ("comp8", "comp8h") for g in ("kfunc", "kfunc_cpred")])
hyp("H8-8", "Intermediate (SHADOW) knowledge as parents helps when intermediates have no target of their own (kfunc_shadow vs kfunc)",
    [("E2", (w, C, "kfunc_shadow:normal/kfunc:normal", "nmse64")) for w in ("comp8", "comp8h")])
hyp("H8-9", "The Core's GKC ranks the measured generative contribution better than predictive credit (E3 Spearman rho)",
    [("E3", ("all", k)) for k in ("spearman(C_pred_t0,C_gen_true)", "spearman(GKC_t0,C_gen_true)", "spearman(GKC_64_base,C_gen_true)", "spearman(Cg_64_base,C_gen_true)")])
hyp("H8-10", "Predictive and generative credit differ: items with low C_pred and high C_gen exist (E3)",
    [("E3", ("all", "low_pred_high_gen")), ("E3", ("all", "high_pred_low_gen")), ("E3", ("all", "C_gen_by_role"))])
hyp("H8-11", "Hidden-mode worlds: belief-aware or adaptive inquiry is no worse than uniform (R7-E3 modek failure)",
    [("E4", (f"a_{w}", C, f"{p}/uniform", m)) for w in ("modek", "gate") for p in ("kfv_adapt", "kfv_belief", "kfv_mix", "kfv_op") for m in ("u", "final_u")])
hyp("H8-12", "ASTRA K2 (official LC) vs the independent EM mode model on W2 support/query (MSE)",
    [("E4", ("b_w2", "uniform", k)) for k in ("K2_meta/EM2", "K2_init/EM2", "K2_meta/K2_init", "K2_meta/POLY")])
hyp("H8-13", "K2-guided inquiry (mode-discriminating actions) improves the query fit over uniform support actions",
    [("E4", ("b_w2", f"k2_inquiry/uniform:{m}")) for m in ("K2_meta", "K2_init", "EM2")])
hyp("H8-14", "Temporal trees close the R7-GC representation gap: vs OMEGA Compact (risk)",
    [("E5", (f, "risk:TT_temporal_knowledge/learned")) for f in ("markov", "short", "delay", "integrator", "variable", "impossible")])
hyp("H8-15", "Representation gain vs generator gain (E5 2 x 2, risk)",
    [("E5", (f, k)) for f in ("delay", "integrator", "variable") for k in ("risk:TT_temporal_knowledge/TT_r7_knowledge", "risk:TT_temporal_knowledge/TT_temporal_enum", "risk:TT_temporal_knowledge/TK_direct")])
hyp("H8-16", "Modifiable schemas beat fixed schemas when knowledge must change (timescale / partial lives, NMSE@48)",
    [("E6", (l, C, "schema_mod/schema", "nmse48")) for l in ("perm+rename+timescale", "perm+rename+partial")] +
    [("E6", (l, C, "schema_mod/fresh", "nmse48")) for l in ("perm+rename+timescale", "perm+rename+partial")])
hyp("H8-17", "Schemas transfer with action renaming and coefficient change; generative credit carried across lives (NMSE@16 / @48)",
    [("E6", ("perm+rename", C, f"{v}/fresh", m)) for v in ("schema", "schema_gkc") for m in ("nmse16", "nmse48")] + [("E6", ("probe", C, "schema/fresh", "nmse48"))])
hyp("H8-18", "The Core picks the right context structure from its own loss: select is no worse than the best fixed structure",
    [("E7", (k, "best_fixed_per_root")) for k in ("ABA_noncomm", "ABC_noncomm", "drift_noncomm", "rdrift_noncomm", "partial_noncomm", "mixed_noncomm",
                                                  "ABA_poly", "ABC_poly", "drift_poly", "rdrift_poly", "partial_poly", "mixed_poly")])
hyp("H8-19", "KC-LOOM-G (generative inquiry + GKC generator) beats the R007 integrated cycle (E8)",
    [("E8", (C, "kfvgen_g/kfv_r7", m)) for m in ("nmse64", "final", "final_alt", "later_preq")])
hyp("H8-20", "Generative inquiry beats KFV alone with the same generator; active beats passive (E8)",
    [("E8", (C, "kfvgen_g/kfv_g", m)) for m in ("nmse64", "final")] + [("E8", (C, "kfvgen_g/passive_g", m)) for m in ("nmse64", "final")])

json.dump(dict(study="NOUS-JEPA-FOUNDATION-008", scope="DEV only; no confirmation", rule="per-unit paired log ratio, t95; ratio < 1 favours the first system",
               hypotheses=H), open(os.path.join(HERE, "..", "..", "R008_HYPOTHESES_AND_VERDICTS.json"), "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1, default=float)
for h in H:
    print(h["id"], h["label_counts"])
