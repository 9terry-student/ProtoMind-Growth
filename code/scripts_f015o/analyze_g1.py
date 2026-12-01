"""G-PR3-1 analysis -> analysis_f015o/G1_ANALYSIS.json + G1_SUMMARY.txt (reads run summaries only)."""
import os, sys, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, HERE)
from stats15 import tci, wilson, label_lower_better, label_higher_better  # noqa: E402

R = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(REPO, "runs_f015o", "g1", "g1_*.json")))]
A = {}; L = []


def fib(rec, kind):
    """R^2(s1) of the arm's own fibre: 'func' fibre if present, else 'state'."""
    ev = rec["eval"]
    if kind in ev.get("_", {}):
        pass
    k = f"r2_{kind}_sources"
    return ev[k][1] if k in ev else None


def own(rec):
    return fib(rec, "func") if "r2_func_sources" in rec["eval"] else fib(rec, "state")


arms = list(R[0]["round1"]); A["n_roots"] = len(R)
tab = {}
for a in arms:
    rs = [r["round1"][a] for r in R]
    tab[a] = dict(state=tci([fib(x, "state") for x in rs]), func=tci([fib(x, "func") for x in rs]),
                  y2_n1=tci([np.log(x["eval"]["y2"]["1"]["chosen_nmse"]) for x in rs]), y2_n4=tci([np.log(x["eval"]["y2"]["4"]["chosen_nmse"]) for x in rs]),
                  probe=[tci([x["eval"]["probe_r2"][i] for x in rs])["mean"] for i in range(5)],
                  agreement=tci([x["core"].get("agreement") for x in rs]),
                  relax_fired_n4=wilson(sum(bool(x["core"].get("relax_n4", {}).get("fired")) for x in rs), sum("relax_n4" in x["core"] for x in rs)),
                  relax_fired_n1=wilson(sum(bool(x["core"].get("relax_n1", {}).get("fired")) for x in rs), sum("relax_n1" in x["core"] for x in rs)),
                  repr_fired=wilson(sum(bool(x["core"].get("repr_tension", {}).get("fired")) for x in rs), sum("repr_tension" in x["core"] for x in rs)),
                  revised=sum("revision" in x for x in rs),
                  choices_n4={c: sum(x["core"].get("relax_n4", {}).get("choice") == c for x in rs) for c in ("M0", "Mfunc", "Mcell", "Mboth", "Mfree")},
                  abstain_n4=sum(bool(x["core"].get("relax_n4", {}).get("abstain")) for x in rs))
A["round1_table"] = tab
dq = [r["direct_quadF"] for r in R]; A["direct_quadF"] = dict(r2=tci([d["r2_s1"] for d in dq]), y2_n1=tci([np.log(d["y2"]["1"]) for d in dq]), y2_n4=tci([np.log(d["y2"]["4"]) for d in dq]))
A["oracle_y2"] = dict(n1=tci([np.log(r["oracle_y2"]["1"]) for r in R]), n4=tci([np.log(r["oracle_y2"]["4"]) for r in R]))
g = lambda a, k="func": [fib(r["round1"][a], k) for r in R]
H = {}
H["G1-H1"] = dict(S_core_state=tci(g("S_core", "state")), S_core_coord=tci([r["round1"]["S_core_coord"]["coord_r2_sources"][1] for r in R]),
                  pass_=bool(tci(g("S_core", "state"))["mean"] < 0.3 and tci([r["round1"]["S_core_coord"]["coord_r2_sources"][1] for r in R])["mean"] < 0.3))
d = np.array(g("SF_core")) - np.array(g("none")); H["G1-H2"] = dict(SF_core_func=tci(g("SF_core")), diff_vs_none_posthoc=tci(d), label=label_higher_better(tci(d)),
                                                                    pass_=bool(tci(g("SF_core"))["mean"] >= 0.7 and tci(d)["lo"] > 0))
d = np.array(g("SF_core")) - np.array([x["r2_s1"] for x in dq]); H["G1-H3"] = dict(diff_vs_direct=tci(d), label=label_higher_better(tci(d), 0.05))
y2 = lambda a, n="1": np.array([np.log(r["round1"][a]["eval"]["y2"][n]["chosen_nmse"]) for r in R])
raw1 = np.array([np.log(r["round1"]["SF_core"]["eval"]["y2"]["1"]["test"]["FIR_raw"]) for r in R])
H["G1-H4"] = dict(vs_none=tci(y2("SF_core") - y2("none")), label_none=label_lower_better(tci(y2("SF_core") - y2("none"))),
                  vs_raw=tci(y2("SF_core") - raw1), label_raw=label_lower_better(tci(y2("SF_core") - raw1)),
                  vs_direct_quad=tci(y2("SF_core") - np.array([np.log(x["y2"]["1"]) for x in dq])))
pr = lambda a: np.array([np.mean([r["round1"][a]["eval"]["probe_r2"][i] for i in (0, 2, 3)]) for r in R])
H["G1-H5"] = dict(diff=tci(pr("SF_core") - pr("none")), label=label_higher_better(tci(pr("SF_core") - pr("none")), 0.05))
H["G1-H6"] = dict(S_state=tci(np.array(g("W16_S_core", "state")) - np.array(g("S_core", "state"))), SF_func=tci(np.array(g("W16_SF_core")) - np.array(g("SF_core"))),
                  W16_SF_func=tci(g("W16_SF_core")))
ws = [r["round1"]["SF_wrong_state"] for r in R]; sc = [r["round1"]["SF_core"] for r in R]; so = [r["round1"]["SF_oracle"] for r in R]
H["G1-H7"] = dict(a_state_r2=tci([fib(x, "state") for x in ws]), a_func_r2=tci([fib(x, "func") for x in ws]),
                  b_agreement_diff=tci(np.array([x["core"]["agreement"] for x in ws]) - np.array([x["core"]["agreement"] for x in sc])),
                  c_repr_fired=tab["SF_wrong_state"]["repr_fired"], d_relax_fired_wrong=tab["SF_wrong_state"]["relax_fired_n4"],
                  d_relax_fired_core=tab["SF_core"]["relax_fired_n4"], d_relax_fired_oracle=tab["SF_oracle"]["relax_fired_n4"])
rv = [r["round1"]["SF_wrong_state"]["revision"] for r in R if "revision" in r["round1"]["SF_wrong_state"]]
p1 = {r["root"]: r["world"]["poles"][1] for r in R}; p2 = {r["root"]: r["world"]["poles"][2] for r in R}
closer = [abs(r["round1"]["SF_wrong_state"]["revision"]["p_new"] - p1[r["root"]]) < abs(p2[r["root"]] - p1[r["root"]]) for r in R if "revision" in r["round1"]["SF_wrong_state"]]
H["G1-H8"] = dict(n_revised=len(rv), state_r2_after=tci([x["eval"]["r2_state_sources"][1] for x in rv]), func_r2_after=tci([x["eval"]["r2_func_sources"][1] for x in rv]),
                  closer=wilson(sum(closer), len(closer)),
                  probe_after_minus_before=tci([np.mean([r["round1"]["SF_wrong_state"]["revision"]["eval"]["probe_r2"][i] - r["round1"]["SF_wrong_state"]["eval"]["probe_r2"][i] for i in (0, 2, 3)]) for r in R if "revision" in r["round1"]["SF_wrong_state"]]))
wf = [r["round1"]["SF_wrong_func"]["core"]["relax_n4"] for r in R]
H["G1-H9"] = dict(fired=sum(x["fired"] for x in wf), func_or_both=sum(x["fired"] and x["choice"] in ("Mfunc", "Mboth") for x in wf), choices=[x["choice"] for x in wf])
r2a = lambda a: np.array([fib(r["round2"][a], "func") if a in r["round2"] else np.nan for r in R])
y2b = lambda a, n="1": np.array([np.log(r["round2"][a]["eval"]["y2"][n]["chosen_nmse"]) if a in r["round2"] else np.nan for r in R])
H["G1-H10"] = dict(n_with_C2=int(sum("K1C2" in r["round2"] for r in R)), r2_K1C2_minus_K1=tci(r2a("K1C2") - r2a("K1")), y2_K1C2_minus_K1=tci(y2b("K1C2") - y2b("K1")),
                   r2_rand_minus_K1=tci(r2a("K1C2rand") - r2a("K1")), y2_rand_minus_K1=tci(y2b("K1C2rand") - y2b("K1")),
                   new_cell_sources=[(r["new_cell"], [round(v, 2) for v in r["latent_cells"][0]["eval_r2_sources"]]) if r.get("latent_cells") else None for r in R],
                   round2_func=dict((a, tci(r2a(a))) for a in ("none", "K1", "K1rev", "oracle", "K1C2", "K1C2rand")),
                   round2_y2_n1=dict((a, tci(y2b(a))) for a in ("none", "K1", "K1rev", "oracle", "K1C2", "K1C2rand")))
rr = [r for r in R if "revision" in r["round1"]["SF_wrong_state"]]
H["G1-H11"] = dict(n=len(rr), not_fired=sum(not r["round2"]["K1rev"]["core"]["relax_n4"]["fired"] for r in rr),
                   func_r2_K1rev_minus_K1=tci([fib(r["round2"]["K1rev"], "func") - fib(r["round2"]["K1"], "func") for r in rr]))
H["G1-H12"] = dict(diff=tci(np.array(g("SF_core")) - np.array(g("SF_oracle"))), label=label_higher_better(tci(np.array(g("SF_core")) - np.array(g("SF_oracle"))), 0.1))
own_ok = []
for r in R:
    for part in ("round1", "round2"):
        for a, x in r[part].items():
            gr = x["grad"]; has_k = any("p" in c for c in x.get("cells", [])) if part == "round2" else x.get("p") is not None
            has_f = (x.get("q") is not None) if part == "round1" else (x.get("q") is not None)
            ok = (not has_k or (gr["k_calls"] >= 1 and gr.get("gnorm_K_min", 0) > 0)) and (not has_f or (gr["f_calls"] >= 1 and gr.get("gnorm_F_min", 0) > 0))
            own_ok.append(ok)
H["G1-H13"] = dict(models=len(own_ok), ok=int(sum(own_ok)), steps_total=int(sum(x["grad"]["steps"] for r in R for p in ("round1", "round2") for x in r[p].values())),
                   max_steps_model=int(max(x["grad"]["steps"] for r in R for p in ("round1", "round2") for x in r[p].values())))
A["hypotheses"] = H
os.makedirs(os.path.join(REPO, "analysis_f015o"), exist_ok=True)
json.dump(A, open(os.path.join(REPO, "analysis_f015o", "G1_ANALYSIS.json"), "w", encoding="utf-8"), indent=1, default=float)
f = lambda c: "None" if c is None or c.get("mean") is None else (f"{c['mean']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}]" if c.get("lo") is not None else f"{c['mean']:.3f}")
lines = [f"G-PR3-1 roots {len(R)}"]
for a, v in tab.items():
    lines.append(f"{a:15s} state {f(v['state'])} | func {f(v['func'])} | y2 n1 logNMSE {f(v['y2_n1'])} | probe {[round(x, 2) for x in v['probe']]} | agree {f(v['agreement'])} | relaxFire4 {v['relax_fired_n4']['k']}/{v['relax_fired_n4']['n']} reprFire {v['repr_fired']['k']}/{v['repr_fired']['n']} rev {v['revised']} ch {v['choices_n4']}")
lines.append(f"direct_quadF r2 {f(A['direct_quadF']['r2'])} y2n1 {f(A['direct_quadF']['y2_n1'])}; oracle y2 n1 {f(A['oracle_y2']['n1'])}")
for k, v in H.items():
    lines.append(f"{k}: " + json.dumps(v, default=lambda o: round(o, 3) if isinstance(o, float) else str(o))[:600])
open(os.path.join(REPO, "analysis_f015o", "G1_SUMMARY.txt"), "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines))
