"""F015-O hypotheses and verdicts -> F015O_HYPOTHESES_AND_VERDICTS.json (numbers from analysis_f015o/*.json; labels assigned
against the pre-registered criteria; EXPLORATORY items are marked)."""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
V = []


def add(hid, study, claim, verdict, evidence, note=""):
    V.append(dict(id=hid, study=study, claim=claim, verdict=verdict, evidence=evidence, note=note))


# ---------------- G-PR3-1
add("G1-H1", "G-PR3-1", "state-cell knowledge alone does not identify the cause in a nonlinear representation (prediction D-07)", "SUPPORTED",
    "S_core state fibre R2(s1) 0.079 [0.033, 0.126]; registered coordinate form 0.057 [-0.001, 0.115]")
add("G1-H2", "G-PR3-1", "state + function knowledge identifies the passive cause and beats the passive JEPA read with the same knowledge", "SUPPORTED",
    "SF_core function fibre R2(s1) 0.865 [0.838, 0.893]; minus passive post hoc 0.349 [0.272, 0.426]")
add("G1-H3", "G-PR3-1", "gradient path vs closed-form direct baseline (F1 direction on quadratic-lifted sensors)", "NONINFERIOR",
    "SF_core minus direct -0.003 [-0.015, 0.009] (margin 0.05)", "no advantage of the neural path in this world: quadratic features linearise the mixing")
add("G1-H4", "G-PR3-1", "new function y2 few-shot (n=1) better than passive / raw", "PARTIAL",
    "log NMSE SF_core - none -1.049 [-1.249, -0.849] SUPPORT; - raw -2.331 [-2.643, -2.020] SUPPORT; - direct quadratic +0.100 [-0.123, 0.323]")
add("G1-H5", "G-PR3-1", "coexistence: knowledge does not erase other sources (s0, s2, s3)", "NOT_SUPPORTED",
    "probe R2 mean(s0,s2,s3) SF_core - none -0.208 [-0.340, -0.077] INFERIOR; F_core (function cell only) keeps them (0.63/0.67/0.55 vs 0.51/0.66/0.53)",
    "the state-cell eigen term, not the function cell, compresses the representation")
add("G1-H6", "G-PR3-1", "window W=16 fails (manufactured poles, D-02)", "PARTIAL",
    "W16 - W1 function fibre (SF) -0.254 [-0.356, -0.152]; state fibre (S) -0.020 [-0.091, 0.052] (both fail); W16 passive probe s1 0.07")
add("G1-H7", "G-PR3-1", "wrong state knowledge is visible to the Core", "PARTIAL",
    "(a) state fibre 0.032 / function fibre 0.791 yes; (b) fibre agreement -0.470 [-0.710, -0.229] yes; (c) representation-side tension fired 10/12 (NOT blind, unlike closed-form L8); (d) function-level relaxation fired 12/12 wrong BUT also 12/12 SF_core, 11/12 SF_oracle: not specific")
add("G1-H8", "G-PR3-1", "selective revision of the wrong state cell", "PARTIAL",
    "revised 12/12, p_new closer to p1 than p2 12/12; state fibre after 0.407 [0.235, 0.580] (< 0.5); probe s0/s2/s3 after-before -0.127 [-0.206, -0.047]")
add("G1-H9", "G-PR3-1", "wrong function cell -> Mfunc / Mboth", "PARTIAL", "fired 10/12, Mfunc or Mboth 7/10; Mboth dominates in every arm (low specificity)")
add("G1-H10", "G-PR3-1", "representation -> new cell C2 -> better learning in a new context", "NOT_SUPPORTED",
    "C2 formed in 9/12 (mostly the action-driven source s0); K1C2 - K1 fibre R2 -0.015 [-0.045, 0.015]; y2 log NMSE +0.229 [-0.042, 0.500]; random C2 -0.022 [-0.043, -0.001]")
add("G1-H11", "G-PR3-1", "revised knowledge holds on independent experience", "PARTIAL", "K1rev not fired 9/12; function fibre K1rev - K1 -0.140 [-0.212, -0.068] (> 0.1 loss)")
add("G1-H12", "G-PR3-1", "Core-formed knowledge noninferior to oracle knowledge", "SUPPORTED", "SF_core - SF_oracle +0.043 [0.015, 0.070]")
add("G1-H13", "G-PR3-1", "gradient ownership: knowledge losses called and carry gradient", "SUPPORTED",
    "234/234 models (+51 continuations) k_calls = steps, min grad norm > 0; 486,000 optimizer steps; max 3000 per model")
# ---------------- G-PR3-2
add("G2-H1", "G-PR3-2", "structural residual spawns a neural cell only when needed", "PARTIAL",
    "spawn on f4 9/10; false spawn on f4c 10/10", "exploratory X-G2: a joint polish of the greedy closed-form fit removes all false spawns (0/10) and keeps 9/10 on f4 -> optimisation failure, not inexpressible structure")
add("G2-H2", "G-PR3-2", "counterfactual forward credit promotes the right cell, not the contaminated one", "PARTIAL", "EV cell 10/10; contaminated 6/10 (> 3); related-content PROD 10/10")
add("G2-H3", "G-PR3-2", "composition closed-form + neural cell", "SUPPORTED", "log NMSE composition - closed-form -0.601 [-0.671, -0.530]; - neural only -1.147 [-1.246, -1.048]")
add("G2-H4", "G-PR3-2", "learned structure vs module activation", "PARTIAL",
    "frozen reuse of the cell - fresh head -1.152 [-1.344, -0.961], - module -1.124 [-1.383, -0.865], - closed form -0.688 [-0.797, -0.579] (SUPPORT); FLM receiver - fresh head -0.633 [-1.219, -0.047] SUPPORT, - module -0.605 [-1.240, 0.030], - closed form -0.168 [-0.789, 0.453] UNRESOLVED")
add("G2-H5", "G-PR3-2", "content matters (contaminated message)", "UNRESOLVED", "FLM - contaminated -0.441 [-0.955, 0.073]; contaminated ungated - closed form +0.273 [0.059, 0.486] (harm)")
add("G2-H6", "G-PR3-2", "FLM noninferior to FKP", "UNRESOLVED", "FLM - FKP +0.145 [-0.098, 0.389] (margin log 1.1 not met)")
add("G2-H7", "G-PR3-2", "probe support", "SUPPORTED", "1024 - 128 probes -0.743 [-1.281, -0.205]; 128 probes - closed form +0.574 [0.455, 0.693] (harmful)")
add("G2-H8", "G-PR3-2", "selective rejection by receiver gates at n=1", "NOT_SUPPORTED", "accept EV cell 2/20, contaminated 1/20; output tension fired 80-85% for every sender: the n=1 receiver cannot verify (status stays D)")
add("G2-H9", "G-PR3-2", "calibration C -> B", "SUPPORTED", "95% coverage before 0.593 [0.563, 0.622] -> after 0.942 [0.935, 0.949]; kappa 8.5")
add("G2-H10", "G-PR3-2", "specialised child cell", "NOT_SUPPORTED", "child - frozen parent +0.611 [0.325, 0.897] (worse); child - fresh cell -0.232 [-0.464, 0.000]")
# ---------------- A
add("A-H1", "A", "S4a2 (98%) generalises without truth-centred initialisation", "NOT_SUPPORTED",
    "s1 delta 0.10 neighbourhood exact 13/40 = 0.33 [0.20, 0.48]; exhaustive 0.47; S4a2-style truth-list with Core init 0.55; single cell 0.05",
    "F014-O S4a2 98% depended on truth-centred initial values; see exploratory X-A")
add("A-H2", "A", "cross-cell search beats single-cell diagnosis", "SUPPORTED", "s1 delta >= .05 and s3: discordant 43 vs 1 (p 5e-12)")
add("A-H3", "A", "false alarms <= 0.10", "NOT_SUPPORTED", "17/80 = 0.21 (s1 delta 0: 16/40; s5: 1/40)")
add("A-H4", "A", "multiple simultaneous causes", "PARTIAL", "exact s2 0.60, s3 0.42, s6 0.82 (exhaustive s2 0.80)")
add("A-H5", "A", "wrong prior removal", "NOT_SUPPORTED", "s4 neighbourhood 0.72 (single cell 1.00)")
add("A-H6", "A", "independent functions preserved", "SUPPORTED", "innocent within 5% of truth fit: s1 .10 0.97, s4 1.00, s6 0.95 (s3 0.88)")
add("A-H7", "A", "abstention and inquiry", "NOT_SUPPORTED", "s1 delta .02: abstain-or-keep 13/40 = 0.33; inquiry rarely triggered (n <= 6 per scenario), exact after inquiry 1/6, 2/4, 3/6")
add("A-H8", "A", "cost: fewer fits at equal exact rate", "PARTIAL", "fits neighbourhood - exhaustive -5.2 [-5.8, -4.7]; exact rate lower in s1 (.05: 0.40 vs 0.60; .10: 0.33 vs 0.47) and s2")
add("A-H9", "A", "re-verification clean after exact choices", "PARTIAL", "160/200 clean; prior scenarios leave strain (s4 14/29, s6 21/33 still fired)")
# ---------------- B
add("B-H1", "B", "no wrong ties for a common driver", "SUPPORTED", "value-aware 0/120 (F014-O covariation-only: 0.99)")
add("B-H2", "B", "value-aware beats passive", "SUPPORTED", "correct decisions discordant 240 vs 26 (p 1e-44)")
add("B-H3", "B", "value-aware cheaper than EIG at equal accuracy", "SUPPORTED", "total cost value - EIG -6.17 [-6.93, -5.42]; correct 86 vs 93 discordant (p 0.65), mean correct 0.73 vs 0.74")
add("B-H4", "B", "no ties when unidentifiable", "SUPPORTED", "unident: tie 0/120; BUT abstain only 24/120 ('partial' 80/120)", "honest abstention is weak: model misspecification pushes the posterior to 'partial'")
add("B-H5", "B", "downstream consequence not worse", "SUPPORTED", "future-context log MSE value - passive -0.021 [-0.134, 0.091]")
add("B-H6", "B", "self-revising cell graph", "SUPPORTED", "accuracy value_global 0.61 vs uniform EIG 0.37 vs accept_user 0.25; user-wrong edges corrected 58/130 = 0.45; wrong ties 6/360 both")
add("B-H7", "B", "interventions chosen when needed", "PARTIAL", "do_a/do_b used 0.99 (same), 0.98 (common), but also 0.96 (coinc)")
# ---------------- C
add("C-H1", "C", "learning-to-learn growth with a fixed shared structure", "SUPPORTED",
    "fixed: (phi_mix - fresh) late minus early -0.281 [-0.489, -0.073]; fresh trend 0.044 [-0.003, 0.091]", "gain saturates by era 2-3 (F014-O L10 pattern); phi_single ~ reuse")
add("C-H2", "C", "the law is learned, not given", "SUPPORTED", "fixed 20/20 by era 3; none 3/20 at era 7")
add("C-H3", "C", "no forced growth without structure", "SUPPORTED", "none: phi_mix - fresh -0.267 [-0.362, -0.172] (marginal learning, not harm); growth -0.139 [-0.371, 0.093]")
add("C-H4", "C", "recurring new principles: new phi-cells and benefit of the mixture", "NOT_SUPPORTED",
    "recurring >= 2 cells 20/20, but fixed 10/20 and none 15/20 too (spurious cells); phi_mix - phi_single late +0.191 [0.041, 0.340] (mixture WORSE); recurring growth +0.028 [-0.211, 0.267]")
add("C-H5", "C", "experience to target", "SUPPORTED", "n* phi_mix - fresh late: fixed -0.58 [-0.75, -0.41], recurring -0.27 [-0.42, -0.12], none -0.04 [-0.16, 0.08]")
add("C-H7", "C", "evaluation cost within 1.5x of fresh", "NOT_SUPPORTED", "phi_mix / fresh evaluations 1.95 [1.89, 2.02]")
# ---------------- D
add("D-H1", "D", "multi-direction keeps other sources (closed form, linear)", "PARTIAL", "multi - knowledge-only +0.768; multi - raw -0.278 [-0.314, -0.242] (INFERIOR); y2 n4 multi -4.40 vs knowledge -4.58")
add("D-H2", "D", "function-level falsification specific", "NOT_SUPPORTED", "correct knowledge fired 23-27/30; wrong state 30/30", "exploratory X-D tension gate: correct 9-10/30, wrong state 27/30")
add("D-H3", "D", "FLM = exact known transform; parameter message in a foreign chart fails", "SUPPORTED", "log error FLM - known 0.000 (full, lowfreq); wrong-chart param - FLM +4.22 [4.11, 4.32]")
add("D-H4", "D", "dropping uncertainty (FKP) is overconfident", "SUPPORTED", "coverage FKP 0.01 vs FLM 0.89 (full)")
add("D-H5", "D", "overlapping senders", "SUPPORTED", "coverage product 0.76 < GLS (atoms) 0.84 <= CI 0.88; GLS - CI error -0.062 [-0.143, 0.019]")
add("D-H6", "D", "status B prior removal", "NOT_SUPPORTED", "removed - naive -0.030 [-0.075, 0.016] (declared prior too weak relative to the sender's data to matter)")
add("D-H7", "D", "status C calibration", "PARTIAL", "uncalibrated coverage 0.20; receiver calibration 0.48 (kappa median 1: scale not identifiable from one episode)")
add("D-H8", "D", "lineage without evaluator sources", "SUPPORTED", "common index: score-corr 0.59 vs naive 0.41; no index: CI fallback 0.74 vs 0.47; traceable reuse: atom GLS 0.92")
add("D-H9", "D", "e-value merging validity", "SUPPORTED", "type-I grouped / mean 0.000 in all scenarios; product 0.0625 / 0.025 under hidden dependence")
add("D-H10", "D", "sequential e-process", "SUPPORTED", "type-I predictable plug-in 0.0175 (MC sd ~0.007), non-predictable 0.87")
# ---------------- exploratory
add("X-G2", "EXPLORATORY", "false spawns are optimisation failures", "SUPPORTED", "f4c false spawn greedy 10/10 -> polished 0/10; f4 spawn 9/10 -> 9/10; residual variance 0.045 -> 0.010 (= noise)")
add("X-D", "EXPLORATORY", "tension-gated falsification separates refinement from falsification", "PARTIAL",
    "correct knowledge 'falsified' 9/30, 9/30, 10/30 (CV rule 23/27/27); wrong state 27/30; wrong function 3-8/30", "the function cell's Laplace J is over-confident (q error 0.03 vs sd 0.017)")
xa = os.path.join(REPO, "analysis_f015o", "AX_ANALYSIS.json")
if os.path.exists(xa):
    X = json.load(open(xa)); add("X-A", "EXPLORATORY", "multistart joint fits reduce A's false alarms and raise exact rates", X["verdict"], X["evidence"])
out = dict(study="NOUS-JEPA-FOUNDATION-015 TRACK O (NOUS-LCN-1)", n=len(V), counts={k: sum(v["verdict"] == k for v in V) for k in sorted({v["verdict"] for v in V})}, verdicts=V)
json.dump(out, open(os.path.join(REPO, "F015O_HYPOTHESES_AND_VERDICTS.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(out["n"], out["counts"])
