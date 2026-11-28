"""H39-ValidStopping analysis. Usage: python analyze_stop_edi.py <run>"""
import json
import sys

from common_edi import STUDY, dump, paired
import numpy as np

from battery_edi import PROBLEMS
from stop_edi import ARMS


def rm(r, arm, key, probs=PROBLEMS):
    return float(np.mean([float(r["problems"][p][arm][key]) for p in probs]))


def summarise(rows):
    s = {"n": len(rows)}
    met = paired({r["root"]: rm(r, "EDIStop", "met") - rm(r, "PassiveOwn", "met") for r in rows})
    ex_e = np.mean([rm(r, "EDIStop", "experience") for r in rows]); ex_p = np.mean([rm(r, "PassiveOwn", "experience") for r in rows])
    s["ValidStopping"] = {"met_rate_gain": met, "experience_ratio": float(ex_e / ex_p),
                          "pass": bool(met["mean"] >= .15 and met["sign_p"] < .05 and ex_e / ex_p <= 1.5)}
    tab = {}
    for a in ARMS:
        x = [r["problems"][p][a] for r in rows for p in PROBLEMS]
        late = [d["stopped"] - d["first_panel_ok"] for d in x if d["met"] and d["first_panel_ok"] is not None]
        tab[a] = {"met_rate": float(np.mean([d["met"] for d in x])),
                  "early_fail_rate": float(np.mean([d["stopped"] is not None and not d["met"] for d in x])),
                  "censored_rate": float(np.mean([d["stopped"] is None for d in x])),
                  "experience_mean": float(np.mean([d["experience"] for d in x])),
                  "experience_median": float(np.median([d["experience"] for d in x])),
                  "panel_at_stop_mean": float(np.mean([d["panel_at_stop"] for d in x])),
                  "asks_mean": float(np.mean([d["asks"] for d in x])),
                  "late_rows_after_first_ok_median": float(np.median(late)) if late else None,
                  "cpu_ms_mean": float(np.mean([d["cpu_ns"] for d in x]) / 1e6),
                  "met_by_problem": {p: float(np.mean([r["problems"][p][a]["met"] for r in rows])) for p in PROBLEMS},
                  "experience_by_problem": {p: float(np.mean([r["problems"][p][a]["experience"] for r in rows])) for p in PROBLEMS}}
    s["table"] = tab
    s["factorial_met"] = {"acquisition_effect_own_rule (EDIOwn-PassiveOwn)": paired({r["root"]: rm(r, "EDIOwn", "met") - rm(r, "PassiveOwn", "met") for r in rows}),
                          "stop_rule_effect_passive (PassiveEDIStop-PassiveOwn)": paired({r["root"]: rm(r, "PassiveEDIStop", "met") - rm(r, "PassiveOwn", "met") for r in rows}),
                          "stop_rule_effect_active (EDIStop-EDIOwn)": paired({r["root"]: rm(r, "EDIStop", "met") - rm(r, "EDIOwn", "met") for r in rows}),
                          "EDIStop-UniformOwn": paired({r["root"]: rm(r, "EDIStop", "met") - rm(r, "UniformOwn", "met") for r in rows}),
                          "EDIStop-EDIStop_NoParent": paired({r["root"]: rm(r, "EDIStop", "met") - rm(r, "EDIStop_NoParent", "met") for r in rows})}
    s["factorial_experience"] = {"EDIStop-PassiveOwn": paired({r["root"]: rm(r, "EDIStop", "experience") - rm(r, "PassiveOwn", "experience") for r in rows}),
                                 "EDIStop-UniformOwn": paired({r["root"]: rm(r, "EDIStop", "experience") - rm(r, "UniformOwn", "experience") for r in rows}),
                                 "EDIStop_NoParent-EDIStop": paired({r["root"]: rm(r, "EDIStop_NoParent", "experience") - rm(r, "EDIStop", "experience") for r in rows})}
    s["edi_rule_binding_fraction"] = float(np.mean([r["problems"][p]["EDIStop"]["experience"] != r["problems"][p]["EDIOwn"]["experience"] for r in rows for p in PROBLEMS]))
    s["resume_equivalent"] = [sum(bool(r["problems"][p]["EDIStop"]["resume_equivalent"]) for r in rows for p in PROBLEMS), len(rows) * len(PROBLEMS)]
    s["actual_termination"] = all(r["problems"][p][a]["experience"] == r["problems"][p][a]["env_interactions"] for r in rows for p in PROBLEMS for a in ARMS)
    return s


if __name__ == "__main__":
    run = sys.argv[1]
    rows = [json.loads(p.read_bytes()) for p in sorted((STUDY / "runs" / run).glob("root_*.json"))]
    s = summarise(rows)
    dump(STUDY / "reports" / f"stop_{run}.json", s)
    print(json.dumps(s["ValidStopping"]), "\n", json.dumps({k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items() if "by_problem" not in kk} for k, v in s["table"].items()}, indent=0))
    print({k: round(v["mean"], 4) for k, v in s["factorial_met"].items()}, {k: round(v["mean"], 2) for k, v in s["factorial_experience"].items()}, s["edi_rule_binding_fraction"], s["resume_equivalent"], s["actual_termination"])
