"""R011_HYPOTHESES_AND_VERDICTS.json from analysis_r011/R011_ANALYSIS.json. python scripts_r011/build_verdicts_r011.py"""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
A = json.load(open(os.path.join(REPO, "analysis_r011", "R011_ANALYSIS.json")))
H = json.load(open(os.path.join(REPO, "registry_r011", "HYPOTHESES_PREREGISTERED_R011.json"), encoding="utf-8"))["hypotheses"]
c = lambda cell, k: A["AB"][cell]["contrasts"].get(k)
om = lambda f, k: A["OM"][f]["contrasts"].get(k)
s = lambda v: None if v is None else f"{v['ratio']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}] {v['label']} {v['wins']}/{v['n']}"
F = lambda cell, arm, h: A["AB"][cell]["arms"][arm].get("formation", {}).get(h)
V = {
 "H11-1": dict(verdict="PARTIAL (simple form falsified)",
   evidence={f: dict(rkl0m_vs_rkl0=s(om(f, "rkl0m/rkl0")), rkl1_vs_rkl0m=s(om(f, "rkl1/rkl0m")), rkl1_vs_tt=s(om(f, "rkl1/tt")),
                     rkl1_vs_nob=s(om(f, "rkl1/rkl1_nob")), rkl1_vs_nosel=s(om(f, "rkl1/rkl1_nosel"))) for f in ("delay", "variable", "integrator", "short")},
   note="The mask as an extra RKL-0 channel changes nothing (1.00). RKL-1's boundary-derived onset ('start') with a near-unit pole fixes delay (0.18x RKL-0, = TT) and most of variable; "
        "removing the boundary loses most of it; SEL blocks are NOT what fixed OMEGA (nosel = rkl1). short stays INFERIOR to TT."),
 "H11-2": dict(verdict="SUPPORT for SelWorld latch/charge; NOT SUPPORTED for count and for the OMEGA clause",
   evidence=dict(sw_ne16_rkl1_vs_nosel=s(c("sw_ne16", "rkl1/nosel")), sw_ne32_rkl1_vs_nosel=s(c("sw_ne32", "rkl1/nosel")),
                 formation_rkl1_ne16={h: F("sw_ne16", "rkl1", h) for h in ("latch", "charge", "count", "sign", "signx")},
                 formation_rkl1_ne32={h: F("sw_ne32", "rkl1", h) for h in ("latch", "charge", "count", "sign", "signx")},
                 formation_nosel_ne32={h: F("sw_ne32", "nosel", h) for h in ("latch", "charge", "count")})),
 "H11-3": dict(verdict="SUPPORT (basis growth); content clause NOT SUPPORTED (random twins ~ equal)",
   evidence=dict(lw_ne16_rkl1_vs_fixed=s(c("lw_ne16", "rkl1/fixed")), lw_ne32_rkl1_vs_fixed=s(c("lw_ne32", "rkl1/fixed")),
                 lw_ne16_rkl1_vs_rand=s(c("lw_ne16", "rkl1/rand")), lw_ne32_rkl1_vs_rand=s(c("lw_ne32", "rkl1/rand")),
                 delay_formation=dict(rkl1=[F("lw_ne16", "rkl1", "delay"), F("lw_ne32", "rkl1", "delay")], fixed=[F("lw_ne16", "fixed", "delay"), F("lw_ne32", "fixed", "delay")]),
                 lineage_rkl1=dict(ne16=A["AB"]["lw_ne16"]["arms"]["rkl1"].get("lineage"), ne32=A["AB"]["lw_ne32"]["arms"]["rkl1"].get("lineage")))),
 "H11-4": dict(verdict="UNRESOLVED / NONINFERIOR-leaning (no accuracy difference detected; no false admissions in either)",
   evidence=dict(lw_ne16=s(c("lw_ne16", "rkl1/mix")), lw_ne32=s(c("lw_ne32", "rkl1/mix")), sw_ne16=s(c("sw_ne16", "rkl1/mix")), sw_ne32=s(c("sw_ne32", "rkl1/mix")),
                 om_admissions_markov=A["OM"]["markov"]["representation_admissions"], om_admissions_impossible=A["OM"]["impossible"]["representation_admissions"])),
 "H11-5": dict(verdict="SUPPORT (all four cells)", evidence={k: s(c(k, "rkl1/direct")) for k in ("lw_ne16", "lw_ne32", "sw_ne16", "sw_ne32")}),
 "H11-6": dict(verdict="NOT SUPPORTED for accuracy (UNRESOLVED); SUPPORT for compute (carry 0.84x CPU); learned prior and content NOT SUPPORTED; changed-world: no harm detected (UNRESOLVED)",
   evidence=dict(same={k: s(v) for k, v in A["E"]["same"]["contrasts"].items()}, same_per_life={k: s(v) for k, v in A["E"]["same"]["per_life"].items()},
                 changed={k: s(v) for k, v in A["E"]["changed"]["contrasts"].items()}, changed_per_life={k: s(v) for k, v in A["E"]["changed"]["per_life"].items()},
                 arms=A["E"]["same"]["arms"])),
 "H11-7": dict(verdict="SUPPORT (all four cells)", evidence={k: s(c(k, "rkl1/rkl0")) for k in ("lw_ne16", "lw_ne32", "sw_ne16", "sw_ne32")}),
}
out = dict(study="NOUS-JEPA-FOUNDATION-011 (independent DEV)", statistics="unit = root / chain; per-unit log ratio, 95% t-interval; NONINFERIOR margin 1.10",
           hypotheses={k: dict(text=H[k], **V[k]) for k in H})
json.dump(out, open(os.path.join(REPO, "R011_HYPOTHESES_AND_VERDICTS.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print({k: v["verdict"] for k, v in V.items()})
