"""R007 hypotheses -> verdicts (R007_HYPOTHESES_AND_VERDICTS.json). Every hypothesis names the comparison declared
in its experiment's docstring (committed before the registered runs); the label is kcloom.common.verdict of the
per-unit paired log ratio (ratio < 1 = the first system has the lower error) or a declared proportion rule.
usage: python scripts_r007/build_verdicts_r007.py"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
A = json.load(open(os.path.join(HERE, "..", "..", "analysis_r007", "R007_ANALYSIS.json"), encoding="utf-8"))


def get(path):
    x = A
    for p in path:
        if not isinstance(x, dict) or p not in x:
            return None
        x = x[p]
    return x


def R(exp, *path):
    return dict(kind="ratio", exp=exp, path=list(path))


H = [
    ("H7-1", "Use-horizon lambda (h10) beats R006 one-step lambda in reuse lives where R006 failed",
     [R("E1", f, "reuse_nmse@20", "functional_h10/functional_h1") for f in ("permpoly", "permcomm")]
     + [R("E1", f, "reuse_preq_h10", "functional_h10/functional_h1") for f in ("permpoly", "permcomm")]),
    ("H7-2", "Use-horizon lambda removes R006's negative transfer vs fresh (not INFERIOR)",
     [R("E1", f, "reuse_nmse@20", "functional_h10/fresh") for f in ("permpoly", "permcomm", "pendfam", "polyfam")]),
    ("H7-3", "Adaptive horizon (meta-FTL by use loss) matches the use-horizon rule",
     [R("E1", f, "reuse_nmse@20", "functional_adapt/functional_h1") for f in ("permpoly", "permcomm")]),
    ("H7-4", "Horizon-matched admission: one-step ledger credit (fresh_adm1) is worse than H=10 credit (expect INFERIOR)",
     [R("E1", f, "reuse_preq_h10", "fresh_adm1/fresh") for f in ("pendfam", "polyfam", "permcomm", "permpoly")]),
    ("H7-5", "State-conditioned credit beats global mpp on pendulum extrapolation (shift @40)",
     [R("E2A", "pend", "nmse@40_shift", "kc:support/kc:mpp"), R("E2A", "pend", "nmse@40_shift", "kc:local_win/kc:mpp"),
      R("E2A", "pend", "nmse@40_shift", "kc:local_step/kc:mpp"), R("E2A", "pend", "p90@40_shift", "kc:support/kc:mpp")]),
    ("H7-6", "Local credit does not hurt where global credit works (poly, hidden; u @40)",
     [R("E2A", w, "nmse@40_u", f"{c}/kc:mpp") for w in ("poly", "hidden") for c in ("kc:support", "kc:local_win")]),
    ("H7-7", "Closing the pend gap to ESN (kc:support vs ESN_L)",
     [R("E2A", "pend", "nmse@40_shift", "kc:support/ESN_L"), R("E2A", "pend", "nmse@40_u", "kc:support/ESN_L"),
      R("E2A", "pend", "nmse@40_shift", "kc:mpp/ESN_L")]),
    ("H7-8", "Parameterized operator (embed) beats the discrete library under continuous drift (after change)",
     [R("E2B", f"{s}_{w}", "after_change", "embed:active/library:inf") for s in ("drift", "rdrift") for w in ("noncomm", "poly", "pend")]),
    ("H7-9", "Under discrete switches the library stays best: embed vs library:inf (ABA/ABC, after change)",
     [R("E2B", f"{s}_{w}", "after_change", "embed:active/library:inf") for s in ("ABA", "ABC") for w in ("noncomm", "poly", "pend")]),
    ("H7-10", "Shared + residual contexts exploit partial sharing (partial, after change)",
     [R("E2B", f"partial_{w}", "after_change", "shared_resid:inf/library:inf") for w in ("noncomm", "poly", "pend")]),
    ("H7-11", "Branch-with-inheritance beats from-scratch contexts after a change (ABC, partial)",
     [R("E2B", f"{s}_{w}", "after_change", "branch:inf/library:inf") for s in ("ABC", "partial") for w in ("noncomm", "poly", "pend")]),
    ("H7-12", "Use-weighted KFV beats operator information anywhere (R006 I_op) — EVALUATOR NMSE and later learning",
     [R("E3", f"a_{w}", m, "kfv_op/hcd_op") for w in ("modek", "gate", "pend") for m in ("mpp_u", "later_preq")]),
    ("H7-13", "KFV beats diversity-only inquiry",
     [R("E3", f"a_{w}", m, "kfv_op/diverse") for w in ("modek", "gate", "pend") for m in ("mpp_u", "later_preq")]),
    ("H7-14", "KFV + hypothesis groups beats R006 HCD",
     [R("E3", f"a_{w}", m, "kfv_hcd/hcd") for w in ("modek", "gate", "pend") for m in ("mpp_u", "later_preq")]),
    ("H7-15", "Conditional laws: kfv_joint identifies the condition set at least as often as R005/R006 questions",
     [dict(kind="prop", exp="E3", path=[f"b_{w}"], arm="kfv_joint", refs=["r005_active", "hcd_law", "uniform", "diverse_law"]) for w in ("conserve", "condconserve", "nonconserve")]),
    ("H7-16", "Knowledge generator beats leaf-built / random generators at equal budget (NMSE @64)",
     [R("E4", w, "nmse@64", f"{g}/knowledge") for w in ("chain", "memsq") for g in ("enum", "random", "enum_resid")]),
    ("H7-17", "Depth beyond 2 helps: depth limit 2 (knowledge_d2) is worse than depth 4 (NMSE @64; expect ratio > 1)",
     [R("E4", w, "nmse@64", "knowledge_d2/knowledge") for w in ("chain", "memsq", "poly")]),
    ("H7-18", "The admitted knowledge itself drives later formation: parent controls are worse than 'all' (expect ratio > 1)",
     [R("E6", "nmse@64", f"{p}/all") for p in ("none", "half", "wrongbind", "random_deep")]),
    ("H7-19", "Abstracted knowledge (schemas) transfers across variable permutations better than fresh / template",
     [R("E5", "transfer", "nmse@16", f"{v}/fresh") for v in ("template", "abstract", "abstract_lineage")]
     + [R("E5", "transfer", "prequential", f"{v}/fresh") for v in ("template", "abstract", "abstract_lineage")]),
    ("H7-20", "No negative transfer of schemas into an unrelated probe life",
     [R("E5", "probe", "nmse@48", f"{v}/fresh") for v in ("template", "abstract", "abstract_lineage")]),
    ("H7-21", "The integrated cycle (KFV inquiry + learned proposer) beats the passive human-ordered Core",
     [R("E7", m, "kfv_learned/passive_human") for m in ("nmse@64", "final_after_later", "later_preq")]),
    ("H7-22", "Knowledge-formed proposer order (U_new = M(U,K,e)) beats the human order",
     [R("E7", m, "passive_learned/passive_human") for m in ("nmse@64", "final_after_later")]
     + [R("E7", m, "kfv_learned/kfv_human") for m in ("nmse@64", "final_after_later")]),
    ("H7-23", "GC (OMEGA packets): KC-LOOM-D tree knowledge vs OMEGA Compact and vs leaf-built trees",
     [R("GC", f, "risk", "KCD_knowledge/learned") for f in ("markov", "short", "delay", "integrator", "variable", "impossible")]
     + [R("GC", f, "risk_knowledge/enum") for f in ("markov", "short", "delay", "integrator", "variable", "impossible")]),
]


def judge(t):
    if t["kind"] == "ratio":
        r = get([t["exp"]] + t["path"])
        return dict(t, value=r, label=(r or {}).get("verdict", "MISSING"))
    rec = get([t["exp"]] + t["path"])
    if rec is None:
        return dict(t, value=None, label="MISSING")
    a = rec[t["arm"]]["correct"]; refs = {k: rec[k]["correct"] for k in t["refs"]}
    lab = "SUPPORT" if all(a >= v for v in refs.values()) and a > min(refs.values()) else ("NONINFERIOR" if all(a >= v for v in refs.values()) else "NOT_SUPPORTED")
    return dict(t, value=dict(arm=a, refs=refs, false_common=rec[t["arm"]]["false_common"]), label=lab)


def summary(labels):
    s = {}
    for l in labels:
        s[l] = s.get(l, 0) + 1
    return s


out = dict(study="NOUS-JEPA-FOUNDATION-007", scope="independent DEV research; not confirmatory; no official model, seed, verdict or branch changed",
           rule="per-unit paired log ratio, t95 (kcloom.common.verdict); ratio < 1 favours the first system",
           hypotheses=[])
for hid, text, tests in H:
    J = [judge(t) for t in tests]
    out["hypotheses"].append(dict(id=hid, statement=text, tests=J, label_counts=summary([j["label"] for j in J])))
P = os.path.join(HERE, "..", "..", "R007_HYPOTHESES_AND_VERDICTS.json")
json.dump(out, open(P, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
for h in out["hypotheses"]:
    print(h["id"], h["label_counts"])
