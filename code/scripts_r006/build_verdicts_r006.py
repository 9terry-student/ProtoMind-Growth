"""R006 hypotheses and verdicts from analysis_r006/R006_ANALYSIS.json -> R006_HYPOTHESES_AND_VERDICTS.json.
Each hypothesis lists the primary comparisons declared in registry_r006/R006_DESIGN_LOG.json (or the experiment
docstring) with ratio, 95% t-interval, wins / units and the vocabulary verdict. A summary verdict per hypothesis is
derived mechanically: SUPPORTED (all primary units SUPPORT), PARTIAL (some SUPPORT / SUPERIOR_SMALL, none INFERIOR),
MIXED (SUPPORT and INFERIOR both present), NOT_SUPPORTED (no SUPPORT / SUPERIOR_SMALL), NONINFERIOR (all NONINFERIOR
or better, used for non-inferiority hypotheses)."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
A = json.load(open(os.path.join(REPO, "analysis_r006", "R006_ANALYSIS.json"), encoding="utf-8"))


def pick(sec, group_key, groups, comps):
    out = {}
    for g in groups:
        G = A.get(sec, {}).get(group_key, {}).get(g)
        if not G:
            continue
        for c in comps:
            v = G["comparisons"].get(c)
            if v and v.get("n", 0) >= 2:
                out[f"{g} | {c}"] = dict(ratio=v["ratio"], ci=[round(v["lo"], 3), round(v["hi"], 3)], wins=f"{v['wins']}/{v['n']}", verdict=v["verdict"])
    return out


def summarise(res, kind="superiority"):
    vs = [v["verdict"] for v in res.values()]
    if not vs:
        return "NO_DATA"
    if kind == "recovery":     # claim holds when no significant remaining cost (full better than wrong) is left
        return "NOT_RECOVERED" if any(v in ("SUPPORT", "SUPERIOR_SMALL") for v in vs) else "NO_SIGNIFICANT_REMAINING_COST"
    if kind == "noninferiority":
        return "NONINFERIOR" if all(v in ("SUPPORT", "SUPERIOR_SMALL", "NONINFERIOR") for v in vs) else (
            "NOT_NONINFERIOR" if any(v == "INFERIOR" for v in vs) else "PARTIAL_NONINFERIOR")
    good = [v for v in vs if v in ("SUPPORT", "SUPERIOR_SMALL")]
    bad = [v for v in vs if v == "INFERIOR"]
    if len(good) == len(vs) and all(v == "SUPPORT" for v in vs):
        return "SUPPORTED"
    if good and bad:
        return "MIXED"
    if good:
        return "PARTIAL"
    return "NOT_SUPPORTED" if not bad else "CONTRADICTED"


H = []


def add(hid, exp, claim, res, kind="superiority", note=""):
    H.append(dict(id=hid, experiment=exp, claim=claim, kind=kind, summary=summarise(res, kind), comparisons=res, note=note))


E1U = ["E1_poly", "E1_pend", "E1_hidden", "E1_mode", "E1_gate"]; E1B = ["E1b_noncomm", "E1b_pend"]
add("H6-1a", "E1", "KC-LOOM-P (pool kc, mpp) has lower prequential loss than R005 sel", pick("E1", "groups", E1U + E1B, ["pq kc:mpp vs kc:R005_sel"]))
add("H6-1b", "E1", "KC-LOOM-P has lower evaluator NMSE than R005 sel (final checkpoint, primary eval set)",
    {**pick("E1", "groups", E1U, ["ev@80 u: kc:mpp vs R005_sel", "ev@80 shift: kc:mpp vs R005_sel"]), **pick("E1", "groups", E1B, ["ev@40 alt: kc:mpp vs R005_sel"])})
add("H6-1c", "E1", "KC-LOOM-P vs R005 bma (evaluator)",
    {**pick("E1", "groups", E1U, ["ev@80 u: kc:mpp vs R005_bma", "ev@80 shift: kc:mpp vs R005_bma"]), **pick("E1", "groups", E1B, ["ev@40 alt: kc:mpp vs R005_bma"])})
add("H6-2a", "E1", "KC-LOOM-P beats the GRU world model at equal gradient budget (evaluator)",
    {**pick("E1", "groups", E1U, ["ev@80 u: kc:mpp vs GRU", "ev@80 shift: kc:mpp vs GRU"]), **pick("E1", "groups", E1B, ["ev@40 alt: kc:mpp vs GRU"])})
add("H6-2b", "E1", "KC-LOOM-P vs the better of R003 LOOM_full and GRU, and vs the better of ESN-400 and GRU (strong-baseline generality)",
    {**pick("E1", "groups", E1U, ["ev@80 u: kc:mpp vs minLOOMGRU", "ev@80 u: kc:mpp vs minESNGRU"]), **pick("E1", "groups", E1B, ["ev@40 alt: kc:mpp vs minLOOMGRU", "ev@40 alt: kc:mpp vs minESNGRU"])})
add("H6-3", "E1", "prequential regret of KC-LOOM-P against the best single expert in hindsight is negligible (non-inferiority)",
    pick("E1", "groups", E1U + E1B, ["pq kc:mpp vs kc:best_expert_hindsight"]), kind="noninferiority")
add("H6-4", "E1", "per-action functional composite (pa) improves on whole-model mpp", pick("E1", "groups", E1U + E1B, ["pq kc:pa vs kc:mpp"]))
add("H6-4b", "E1", "pool with a GRU expert (2x gradient budget) vs GRU alone, prequential", pick("E1", "groups", E1U + E1B, ["pq all:mpp vs all:e:GRU"]))
E3A = [f"ABA_{w}" for w in ("hidden", "noncomm", "pend", "poly")]; E3C = [f"ABC_{w}" for w in ("hidden", "noncomm", "pend", "poly")]; E3D = [f"drift_{w}" for w in ("hidden", "noncomm", "pend", "poly")]
add("H6-5", "E3", "preserved contexts with reactivation (library:inf) beat restart on the return to A (first 5 episodes, prequential)", pick("E3", "groups", E3A, ["pq ret_first5: library:inf vs restart"]))
add("H6-5b", "E3", "same, evaluator NMSE one episode after the return", pick("E3", "groups", E3A, ["ev@41: library:inf vs restart:active"]))
add("H6-6", "E3", "library is not worse than restart when the new context is genuinely new (ABC, first 5 episodes of C)",
    pick("E3", "groups", E3C, ["pq ret_first5: library:inf vs restart"]), kind="noninferiority")
add("H6-7", "E3", "library vs restart under gradual drift (prequential, drift window)", pick("E3", "groups", E3D, ["pq drift: library:inf vs restart"]))
add("H6-7b", "E3", "context structures (library) vs one-world pooling under change (prequential after the change)",
    {**pick("E3", "groups", E3A + E3C, ["pq B_first5: library:inf vs pool1"]), **pick("E3", "groups", E3D, ["pq post: library:inf vs pool1"])})
E2W = ["modek", "gate", "pend"]
add("H6-8a", "E2", "HCD beats Info (acting Core, pool mpp, evaluator u and shift)", pick("E2", "worlds", E2W, ["u: hcd vs info (KCon mpp)", "shift: hcd vs info (KCon mpp)"]))
add("H6-8b", "E2", "HCD beats the R005 inquiry policy", pick("E2", "worlds", E2W, ["u: hcd vs r005 (KCon mpp)", "shift: hcd vs r005 (KCon mpp)"]))
add("H6-8c", "E2", "the hypothesis term matters: HCD beats HCD without hypotheses (hcd_op)", pick("E2", "worlds", E2W, ["u: hcd vs hcd_op (KCon mpp)", "shift: hcd vs hcd_op (KCon mpp)"]))
add("H6-8d", "E2", "HCD beats uniform behaviour", pick("E2", "worlds", E2W, ["u: hcd vs uniform (KCon mpp)", "shift: hcd vs uniform (KCon mpp)"]))
add("H6-9", "E2", "decision task: HCD-acquired knowledge plans better than uniform-acquired", pick("E2", "worlds", E2W, ["ctrl: hcd vs uniform"]))
add("H6-10a", "E2", "A: value of the selected experience (Yoked GRU on HCD experience vs on uniform experience)", pick("E2", "worlds", E2W, ["u: A experience hcd (GRUy vs GRUy uniform)", "shift: A experience hcd (GRUy vs GRUy uniform)"]))
add("H6-10b", "E2", "B: knowledge structure on the same experience (Yoked KC vs Yoked GRU, HCD experience)", pick("E2", "worlds", E2W, ["u: B structure hcd (KCy mpp vs GRUy)", "shift: B structure hcd (KCy mpp vs GRUy)"]))
add("H6-10c", "E2", "C: interaction (acting Core with conflict-driven hypothesis formation vs Yoked KC)", pick("E2", "worlds", E2W, ["u: C interaction hcd (KCon vs KCy)", "shift: C interaction hcd (KCon vs KCy)"]))
add("H6-10d", "E2", "D: later learning on identical experience (HCD Core vs uniform Core)", pick("E2", "worlds", E2W, ["D later pq: hcd KCon vs uniform KCon"]))
E4F = ["pendfam", "polyfam", "permcomm", "permpoly"]
add("H6-11a", "E4", "functional reuse speeds early learning in the same family (prequential episodes 2-5, lives 2-4)", pick("E4", "families", E4F, ["family pq2-5: functional vs fresh"]))
add("H6-11b", "E4", "functional reuse vs fresh, evaluator NMSE after 3 and 5 episodes", pick("E4", "families", E4F, ["family ev@3: functional vs fresh", "family ev@5: functional vs fresh"]))
add("H6-11c", "E4", "functional reuse vs replay of old experience", pick("E4", "families", E4F, ["family pqall: functional vs replay"]))
add("H6-11d", "E4", "variable abstraction: functional with action correspondence vs without (relabeled families)", pick("E4", "families", ["permcomm", "permpoly"], ["family pq2-5: functional vs functional_noperm", "family ev@3: functional vs functional_noperm"]))
add("H6-12", "E4", "no negative transfer in the structurally different probe life (non-inferiority vs fresh)",
    pick("E4", "families", E4F, ["probe pq2-5: functional vs fresh", "probe ev@5: functional vs fresh"]), kind="noninferiority")
add("H6-13", "E5a", "composites of admitted knowledge improve prediction where the world needs them", pick("E5", "a", ["cubic", "memsq"], ["pq21-40: compose vs base", "ev@40: compose vs base"]))
add("H6-13b", "E5a", "composition costs nothing where depth 1 suffices (poly, non-inferiority)", pick("E5", "a", ["poly"], ["pq21-40: compose vs base", "ev@40: compose vs base"]), kind="noninferiority")
CONF = ("own-episode prequential loss compares DIFFERENT experience streams when policies or knowledge differ (an inquiring Core "
        "chooses surprising episodes); the declared prequential primary is reported but the evaluator comparisons are the interpretable ones")
add("H6-15", "E6", "knowledge feeds later knowledge formation: full beats Parent-OFF (evaluator @23, @30; declared prequential reported)",
    pick("E6", "worlds", ["modek", "hidden"], ["ev@23: full vs parent_off", "ev@30: full vs parent_off", "pq all: full vs parent_off"]), note=CONF)
add("H6-16a", "E6", "wrong initial knowledge costs early learning: full beats wrong at the start (evaluator @10, @13; prequential A1)",
    pick("E6", "worlds", ["modek", "hidden"], ["ev@10: full vs wrong", "ev@13: full vs wrong", "pq A1: full vs wrong"]), note=CONF)
add("H6-16b", "E6", "a Core started with wrong knowledge recovers by the end of the life (non-inferiority of wrong vs full is the claim; evaluator @30)",
    pick("E6", "worlds", ["modek", "hidden"], ["ev@30: full vs wrong"]), kind="recovery", note="recovery would show as full vs wrong ratio near 1 (UNRESOLVED/NONINFERIOR rather than SUPPORT)")
add("H6-17", "E6", "inquiry inside the integrated cycle beats passive behaviour (evaluator @23, @30)",
    pick("E6", "worlds", ["modek", "hidden"], ["ev@23: full vs passive", "ev@30: full vs passive"]), note=CONF)
E5B = A.get("E5", {}).get("b", {})
H.append(dict(id="H6-14", experiment="E5b", claim="hypothesis-driven law experiments identify the correct condition set more often than the R005 active test and uniform behaviour",
              kind="counts", summary="see counts", comparisons={w: {p: dict(correct=x["correct"], false_common=x["false_common"], n=x["n"]) for p, x in t.items()} for w, t in E5B.items()}))
out = dict(study="NOUS-JEPA-FOUNDATION-006", verdict_level="DEV only (synthetic CPU, independent prototype)",
           vocabulary="per comparison: SUPPORT ratio<=0.8 & CI upper<1; SUPERIOR_SMALL CI upper<1; NONINFERIOR CI upper<1.10; INFERIOR CI lower>1; UNRESOLVED otherwise (unit = root / lifeline, 95% t-interval, no multiplicity correction)",
           hypotheses=H)
with open(os.path.join(REPO, "R006_HYPOTHESES_AND_VERDICTS.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
for h in H:
    print(f"{h['id']:8s} {h['summary']:20s} {h['claim'][:90]}")
