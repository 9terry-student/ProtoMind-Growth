"""Build R012_HYPOTHESES_AND_VERDICTS.json from analysis_r012/R012_ANALYSIS.json (K2, Q, Q2, L, F) and R012_ANALYSIS_K.json (K v1)."""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
A = json.load(open(os.path.join(REPO, "analysis_r012", "R012_ANALYSIS.json")))
A1 = json.load(open(os.path.join(REPO, "analysis_r012", "R012_ANALYSIS_K.json")))
H = json.load(open(os.path.join(REPO, "registry_r012", "HYPOTHESES_PREREGISTERED_R012.json"), encoding="utf-8"))["hypotheses"]
K, K1, Q, L, F, Q2 = A["K"]["tables"], A1["K"]["tables"], A["Q"], A["L"]["tables"], A["F"]["tables"], (A.get("Q2") or {})


def g(T, k):
    v = T.get(k)
    return None if v is None else dict(ratio=round(v["ratio"], 3), ci=[round(v["lo"], 3), round(v["hi"], 3)], wins=f'{v["wins"]}/{v["n"]}', label=v["label"])


V = {}
V["H12-1"] = dict(verdict="SUPPORTED (know > fresh and > rand at n <= 2; effect vanishes by n = 8-32)",
                  evidence={k: g(K, k) for k in ("know/fresh n1", "know/fresh n2", "know/fresh n4", "know/fresh n8", "know/fresh n32", "rand/know n1", "rand/know n2", "rand/fresh n1")},
                  replication_K_v1={k: g(K1, k) for k in ("know/fresh n1", "know/fresh n2", "know/fresh n32", "rand/know n1")},
                  episodes_to_criterion=A["K"]["episodes_to_criterion"],
                  note="random reach-matched content is WORSE than no knowledge at n = 1 (negative transfer, F12-10)")
V["H12-2"] = dict(verdict="SUPPORTED for D, R, K (effects only on targets containing the mechanism; 0 INFERIOR cells off-prediction); latch: no effect (the SEL grid already contains the latch column)",
                  evidence={f"{a}/know n1 y{j}": g(K, f"{a}/know n1 y{j}") for a in ("abl_D", "abl_R", "abl_K", "abl_latch") for j in "3456"})
V["H12-3"] = dict(verdict="PARTLY: corrupt is worse than know (INFERIOR n1-n4) but NONINFERIORITY to fresh is not established (UNRESOLVED)",
                  evidence={k: g(K, k) for k in ("corrupt/know n1", "corrupt/fresh n1", "corrupt/fresh n2", "corrupt/fresh n4")})
V["H12-4"] = dict(verdict="SUPPORTED for the advantage (approx library INFERIOR to exact, indistinguishable from fresh); NOT for 'largest on y6' (largest on y4/y5)",
                  evidence={k: g(K, k) for k in ("approx/know n1", "approx/fresh n1", "approx/know n1 y4", "approx/know n1 y5", "approx/know n1 y6")})
V["H12-5"] = dict(verdict="SUPPORTED: prior path and quantisation path both needed (noprior 2.57x, nosnap 6.11x INFERIOR); knowledge gates small (UNRESOLVED)",
                  evidence={k: g(K, k) for k in ("noprior/know n1", "nogate/know n1", "nosnap/know n1", "noprior/know n1 y3", "nosnap/know n1 y5")})
V["H12-6"] = dict(verdict="partial: delta+2 SUPPORTED at n1 (shift edits); irrelevant physics: no negative transfer detected but NONINFERIORITY not established at n <= 2",
                  evidence={k: g(K, k) for k in ("irr_know/irr_fresh n1", "irr_know/irr_fresh n2", "irr_know/irr_fresh n4", "part_know/part_fresh n1", "part_know/part_fresh n2")})
V["H12-7"] = dict(verdict="SUPPORTED (wide fixed FIR model far worse than fresh RKL-2 at every n)",
                  evidence={k: g(K, k) for k in ("fresh/direct n1", "fresh/direct n4", "fresh/direct n32")})
V["H12-8"] = dict(verdict="NOT SUPPORTED in natural chains (carry vs fresh UNRESOLVED, no CPU gain, learned rule no effect); content still matters (carry > rand, rand < fresh); after a universe switch no negative transfer detected",
                  evidence={k: g(L, k) for k in ("carry/fresh lives1-4", "carry/fresh CPU lives1-4", "rand/fresh lives2-4", "carry/rand lives2-4", "carry/carry_nometa lives1-4",
                                                 "carry/carry_nometa CPU lives1-4", "switch_carry/switch_fresh lives1-4")},
                  diagnosis="ldiag: stored library ~63-71 % true compositions, primitives almost never stored (monolithic composites) -> D12-07 refactoring")
V["H12-9"] = dict(verdict="SUPPORTED: exact snaps when identified (n8: delay 12/12, delay+leak structured 12/12, noisy delay 12/12); false exact delay on the smooth kernel 3/48 (6 %); cost: 2-pole compression of the smooth kernel 7.7 % worse than continuous at n8",
                  evidence={k: Q["forms"].get(k) for k in ("normal_n8_snap y3", "normal_n8_snap y4", "normal_n8_snap y5", "normal_n8_snap y6", "normal_n2_snap y4", "slow_n2_snap y3")},
                  tables={k: g(Q["tables"], k) for k in ("snap/nosnap normal n8", "snap/nosnap normal n8 y4", "snap/nosnap normal n2", "snap/nosnap slow n2")})
V["F (inquiry, not pre-registered as H)"] = dict(verdict="adaptive inquiry effect NOT demonstrated (vs uniform / habit / cycle / yoked all UNRESOLVED or equal)",
                                                 evidence={k: g(F, k) for k in ("know_adapt/know_uniform", "know_adapt/know_habit", "know_adapt/know_cycle", "know_adapt/know_yoked", "fresh_adapt/fresh_uniform")})
if Q2:
    V["Q2 (extension D12-05)"] = dict(tables={k: g(Q2["tables"], k) for k in Q2["tables"] if " y" not in k}, forms_y4={k: v for k, v in Q2["forms"].items() if k.endswith("y4")})
LRF = json.load(open(os.path.join(REPO, "analysis_r012", "R012_LRF_ANALYSIS.json")))["tables"]
V["LRF (post-hoc extension D12-07, exploratory)"] = dict(verdict="refactoring beats plain carry (SUPERIOR_SMALL lives 1-4; with realisation SUPPORT at life 4) but does not yet beat fresh (UNRESOLVED)",
                                                        evidence={k: dict(ratio=round(v["ratio"], 3), ci=[round(v["lo"], 3), round(v["hi"], 3)], wins=f'{v["wins"]}/{v["n"]}', label=v["label"]) for k, v in LRF.items()})
out = dict(study="NOUS-JEPA-FOUNDATION-012 (independent DEV)", hypotheses=H, verdicts=V,
           provenance="statistics over independent roots / chains; worlds and formation EVALUATOR_ONLY; knowledge CORE_GENERATED; design EXTERNAL_RESEARCH_AGENT")
json.dump(out, open(os.path.join(REPO, "R012_HYPOTHESES_AND_VERDICTS.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("verdicts:", len(V))
