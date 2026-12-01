"""R010_HYPOTHESES_AND_VERDICTS.json from analysis_r010/*.json (numbers pulled from the analyses; verdict text is the
study's judgement, DEV level)."""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE)); A = os.path.join(REPO, "analysis_r010")
ld = lambda n: json.load(open(os.path.join(A, n)))
X0, AB, C, D, E, F, I = (ld(n) for n in ("X0.json", "AB.json", "C.json", "D.json", "E.json", "F.json", "I.json"))
E4 = ld("E4.json") if os.path.exists(os.path.join(A, "E4.json")) else None
c = lambda cell, k: {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in AB["cells"][cell]["contrasts"][k].items()} if k in AB["cells"][cell]["contrasts"] else None
V = {
 "H10-X0": dict(verdict="SUPPORTED (comp8) - R009 attribution CORRECTED", evidence=dict(
     capacity=X0["comp8"]["contrasts"]["capacity (jd24/jd3)"], definition=X0["comp8"]["contrasts"]["definition (jl24/jd24)"],
     pooled=X0["comp8"]["contrasts"]["pooled scoring (pt/jl24)"]),
     note="the joint failure is shared-feature capacity (3 features for 8 targets); with 24 shared features the joint difference objective equals per-target; comp8h incomplete (cost)"),
 "H10-1": dict(verdict="SUPPORTED on tw (all ne); NOT SUPPORTED on comp8h (NONINFERIOR, gen1 formation 6/7 vs 3/7 at ne 64 only)",
     evidence={k: c(k, "rkl/cps0") for k in AB["cells"]}),
 "H10-2": dict(verdict="SUPPORTED at ne 64 (Core-created operators beat human lag/win primitives), NONINFERIOR/UNRESOLVED at ne 16/8",
     evidence={k: c(k, "rkl/cps0T") for k in ("tw_ne64", "tw_ne16", "tw_ne8")}),
 "H10-3": dict(verdict="SUPPORTED (all worlds, all ne; also vs GRU world model where run)",
     evidence={k: dict(direct=c(k, "rkl/direct"), gru=c(k, "rkl/gru")) for k in AB["cells"]}),
 "H10-4": dict(verdict="NOT SUPPORTED (knowledge-conditioned lift indistinguishable from raw lift)",
     evidence={k: c(k, "rkl/rkl_raw") for k in AB["cells"]}),
 "H10-5": dict(verdict="SUPPORTED on tw (distilled explicit knowledge beats continuous latents at ne 64/16); no difference on comp8h",
     evidence={k: c(k, "rkl/rkl_nod") for k in AB["cells"]}),
 "H10-6": dict(verdict="SUPPORTED (latent growth admitted mostly where the generating structure is outside the grammar)", evidence=AB["H10_6_selectivity"]),
 "H10-7": dict(verdict="SUPPORTED (cost-aware units keep the formation gain without CPU increase; R009 units killed at the 600-s cap on large-unit lineages)",
     evidence={k: {kk: C["cells"][k]["contrasts"].get(kk) for kk in ("u_cost/cps0", "u_cost/cps0 CPU", "u_cost/shuf_cost", "u_r009/u_cost CPU")} for k in C["cells"]}),
 "H10-8": dict(verdict="NOT SUPPORTED (no representation formed on OMEGA packets; R008 TT wins short/delay/variable)",
     evidence={fam: dict(rkl_vs_tt=D[fam]["contrasts"]["rkl/tt"], admits=D[fam]["rkl_admits"]) for fam in D}),
 "H10-9": dict(verdict="NOT SUPPORTED for accuracy (16 episodes: carry/fresh 1.05 UNRES, = random kernels; exploratory 4 episodes: 1.08 INFERIOR); compute saved 12 % / 20 % (chain CPU incl. parents)",
     evidence={k: E["contrasts"].get(k) for k in ("carry/fresh lives1-3", "carry/rand lives1-3", "carry/human lives1-3", "carry/fresh chain CPU", "human/fresh lives1-3")},
     exploratory_E4=E4),
 "H10-10": dict(verdict="PARTIAL: insufficiency inquiry improves the persistent-policy test vs uniform without hurting the uniform test much; NOT distinguishable from cross-yoked replay (adaptivity not shown)",
     evidence={k: F["contrasts"].get(k) for k in ("insuff/uniform blocked y", "insuff/uniform uniform y", "insuff/persist uniform y", "insuff/xyoked blocked y", "insuff/diversity blocked y")}),
 "Q6-identity": dict(verdict="see I.json: explicit operators keep identity and role across re-learning; continuous latents are compared on signature and role",
     evidence=I["summary"]),
}
out = dict(study="NOUS-JEPA-FOUNDATION-010", level="independent DEV (not confirmatory)", verdicts=V,
           provenance_note="Core-created operators / latents / structures are CORE_GENERATED in an independent prototype, not official ProtoMind Core")
json.dump(out, open(os.path.join(REPO, "R010_HYPOTHESES_AND_VERDICTS.json"), "w"), indent=1, ensure_ascii=False, default=float)
print("written", len(V))
