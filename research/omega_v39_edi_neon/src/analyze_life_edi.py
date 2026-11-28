"""H39-ContextIntegration analysis. Usage: python analyze_life_edi.py <run>"""
import json
import sys

from common_edi import STUDY, dump, paired
import numpy as np

from life_edi import ARMS

CTXS = [str(k) for k in range(1, 9)]   # contexts 2-9


def pm(r, a):
    return float(np.mean([r["arms"][a]["panel_ctx"][k] for k in CTXS]))


def summarise(rows):
    s = {"n": len(rows)}
    g = paired({r["root"]: pm(r, "Auto_Passive_Plain") - pm(r, "Auto_EDI_PV") for r in rows})
    fa = paired({r["root"]: r["arms"]["Auto_EDI_PV"]["false_alarms"] - r["arms"]["Auto_Passive_Plain"]["false_alarms"] for r in rows})
    s["ContextIntegration"] = {"Auto_Passive_Plain-Auto_EDI_PV": g, "false_alarm_increase": fa,
                               "pass": bool(g["mean"] >= .002 and g["sign_p"] < .05 and fa["mean"] <= .5)}
    s["contrasts"] = {"true: Passive-EDI": paired({r["root"]: pm(r, "True_Passive") - pm(r, "True_EDI") for r in rows}),
                      "auto_plain: Passive-EDI": paired({r["root"]: pm(r, "Auto_Passive_Plain") - pm(r, "Auto_EDI_Plain") for r in rows}),
                      "auto_pv: Passive-EDI": paired({r["root"]: pm(r, "Auto_Passive_PV") - pm(r, "Auto_EDI_PV") for r in rows}),
                      "EDI: auto_pv - true": paired({r["root"]: pm(r, "Auto_EDI_PV") - pm(r, "True_EDI") for r in rows}),
                      "Passive: auto_plain - true": paired({r["root"]: pm(r, "Auto_Passive_Plain") - pm(r, "True_Passive") for r in rows}),
                      "EDI detector plain - pv": paired({r["root"]: pm(r, "Auto_EDI_Plain") - pm(r, "Auto_EDI_PV") for r in rows})}
    s["table"] = {a: {"panel": float(np.mean([pm(r, a) for r in rows])),
                      "false_alarms": float(np.mean([r["arms"][a]["false_alarms"] for r in rows])),
                      "missed": None if ARMS[a][0] == "true" else float(np.mean([r["arms"][a]["missed"] for r in rows])),
                      "stored": float(np.mean([len(r["arms"][a]["stored"]) for r in rows])),
                      "contaminated": float(np.mean([r["arms"][a]["contaminated"] for r in rows])),
                      "asks": float(np.mean([r["arms"][a]["asks"] for r in rows])),
                      "asks_outside_estimated_context": float(np.mean([r["arms"][a]["asks_outside_estimated_context"] for r in rows])),
                      "cpu_ms": float(np.mean([r["arms"][a]["cpu_ns"] for r in rows]) / 1e6)} for a in ARMS}
    return s


if __name__ == "__main__":
    run = sys.argv[1]
    rows = [json.loads(p.read_bytes()) for p in sorted((STUDY / "runs" / run).glob("root_*.json"))]
    s = summarise(rows)
    dump(STUDY / "reports" / f"life_{run}.json", s)
    print(json.dumps({k: (v if not isinstance(v, dict) or "mean" not in v else {kk: v[kk] for kk in ("mean", "ci95", "sign_p", "positive", "n")}) for k, v in s["ContextIntegration"].items()}))
    for k, v in s["contrasts"].items():
        print(k, round(v["mean"], 5), [round(x, 5) for x in v["ci95"]], v["sign_p"])
    for a, v in s["table"].items():
        print(a, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items()})
