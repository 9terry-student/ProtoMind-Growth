"""python analyze_followup_kro.py > ../reports/followup_v29.json"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

from analyze_kro import STUDY, summary


def load(run, kind):
    out = {}
    for f in sorted((STUDY / "runs" / run).glob(f"{kind}__*.json.gz")):
        with gzip.open(f, "rt") as fh:
            d = json.load(fh)
        out[d["root"]] = d
    return out


def m18(ar):
    cv = ar["curve"]
    return float(np.mean([cv[str(u)]["focal"] for u in range(1, 9) if str(u) in cv]))


def fu1():
    data = load("kroFU1001", "fu1")
    res = {"errors": [r for r, d in data.items() if "error" in d]}
    for cond in ("K1X_related", "K1X_unrelated"):
        rows = {}
        for mode in ("frozen", "free"):
            per = {}
            for r, d in data.items():
                c = d.get("conditions", {}).get(cond)
                if not c:
                    continue
                normal = m18(c[mode]["Normal"])
                for arm, ar in c[mode].items():
                    if not isinstance(ar, dict) or "curve" not in ar:
                        continue
                    per.setdefault(arm, []).append(m18(ar) - normal)
            rows[mode] = {a: summary(v) for a, v in per.items()}
        share = {}
        for mode in ("frozen", "free"):
            vals = [d["conditions"][cond][mode]["end_knockout_normal"] for d in data.values() if cond in d.get("conditions", {})]
            starts = [d["conditions"][cond]["start_knockout"] for d in data.values() if cond in d.get("conditions", {})]
            share[mode] = {"revision_share_nats_end": float(np.mean([v["revision_share_nats"] for v in vals])),
                           "revision_share_nats_start": float(np.mean([v["revision_share_nats"] for v in starts])),
                           "full_end": float(np.mean([v["full"] for v in vals])),
                           "full_start": float(np.mean([v["full"] for v in starts])),
                           "post_births": float(np.mean([d["conditions"][cond][mode]["post_births"] for d in data.values() if cond in d.get("conditions", {})])),
                           "cert32_normal": float(np.mean([d["conditions"][cond][mode]["Normal"]["certified_32"] for d in data.values() if cond in d.get("conditions", {})]))}
        frozen_normal_abs = [m18(d["conditions"][cond]["frozen"]["Normal"]) - d["conditions"][cond]["frozen"]["Normal"]["curve"]["0"]["focal"]
                             for d in data.values() if cond in d.get("conditions", {})]
        free_normal_abs = [m18(d["conditions"][cond]["free"]["Normal"]) - d["conditions"][cond]["free"]["Normal"]["curve"]["0"]["focal"]
                           for d in data.values() if cond in d.get("conditions", {})]
        res[cond] = {"n": sum(1 for d in data.values() if cond in d.get("conditions", {})),
                     "arm_minus_normal_focal_u1_8": rows, "knowledge_share": share,
                     "normal_focal_change_u1_8_vs_u0": {"frozen": summary(frozen_normal_abs), "free": summary(free_normal_abs)}}
    return res


def fu2():
    data = load("kroFU2001", "fu2")
    res = {"errors": [r for r, d in data.items() if "error" in d],
           "regression_ok": all(d.get("regression_block48_state_ok") for d in data.values() if "error" not in d)}
    for cond in ("K1_recursive_chain_matched", "K1X_null", "K1X_related"):
        out = {}
        for gate in ("residual", "audit"):
            rows = [d["conditions"][cond][gate] for d in data.values() if "error" not in d]
            gains = [g["gain"] for r in rows for g in r["post_cert_gains"]]
            out[gate] = {"births": float(np.mean([r["births"] for r in rows])),
                         "comp_births": float(np.mean([r["comp_births"] for r in rows])),
                         "certs": float(np.mean([r["certs"] for r in rows])),
                         "roots_with_cert": int(sum(r["certs"] > 0 for r in rows)),
                         "depth2plus_certs": int(sum(sum(x >= 2 for x in r["cert_depths"]) for r in rows)),
                         "eval_end": float(np.mean([r["eval_end"]["fixed_nll"] for r in rows])),
                         "old_end": float(np.mean([r["old_end"]["fixed_nll"] for r in rows])),
                         "cpu": float(np.mean([r["cpu"] for r in rows])),
                         "probe_updates": float(np.mean([r["probe_updates"] for r in rows])),
                         "post_cert_knockout_gain": summary(gains),
                         "nonpositive_gain_certs": int(sum(g <= 0 for g in gains)),
                         "probe_pass_rate": float(np.mean([p["pass"] for r in rows for p in r["probes"]])) if any(r["probes"] for r in rows) else None}
            if cond != "K1_recursive_chain_matched":
                out[gate]["intervention_mse"] = float(np.mean([r["intervention_mse"] for r in rows]))
        keys = list(data)
        diff_eval = [data[k]["conditions"][cond]["residual"]["eval_end"]["fixed_nll"] - data[k]["conditions"][cond]["audit"]["eval_end"]["fixed_nll"]
                     for k in keys if "error" not in data[k]]
        diff_cert = [data[k]["conditions"][cond]["audit"]["certs"] - data[k]["conditions"][cond]["residual"]["certs"]
                     for k in keys if "error" not in data[k]]
        out["residual_minus_audit_eval_end"] = summary(diff_eval)
        out["audit_minus_residual_certs"] = summary(diff_cert)
        res[cond] = out
    return res


if __name__ == "__main__":
    json.dump({"FU1": fu1(), "FU2": fu2()}, sys.stdout, indent=1, default=float)
