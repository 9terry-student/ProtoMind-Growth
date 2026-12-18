"""Apply the preregistered dev-only selection rules (RESEARCH_PLAN section 7) to stage2 results.

python scripts/select_stage3.py <stage2_run_dir>  -> configs/selection.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from exp2.analysis import load_run  # noqa: E402


def best(cands):
    """cands: list of (acc, K, id). Highest acc, then smaller K, then id."""
    return sorted(cands, key=lambda c: (-c[0], c[1], c[2]))[0]


def main():
    res = load_run(sys.argv[1])
    acc = {}
    conds = {}
    for (cid, split), v in res.items():
        if split != "dev":
            continue
        conds[cid] = v["summary"]["cond"]
        for K, a in v["summary"]["acc_by_K"].items():
            acc[(cid, int(K))] = a["acc"]

    def eligible(cid):
        c = conds[cid]
        return (not c.get("mask") and c.get("mode", "thinking") == "thinking"
                and c.get("final", "think_answer") == "think_answer")

    def family(prefixes):
        return [(a, K, cid) for (cid, K), a in acc.items() if K > 0 and cid.startswith(prefixes) and eligible(cid)]

    vf = best(family(("B1_", "B2_", "B3_", "B4_", "B4i_", "B5_", "B8lin_", "B9_")))
    cal = best(family(("B8cal_",)))
    voc = best(family(("B6_", "B7_")))
    K = vf[1]
    pauses = [c for c in conds if c.startswith("A6_") and eligible(c)]
    missing = [c for c in pauses if (c, K) not in acc]
    if missing:
        raise SystemExit(f"A6* rule needs every pause control at K*={K}; run them on dev first: {missing}")
    a6 = best([(acc[(c, K)], K, c) for c in pauses])
    vf_pol = conds[vf[2]]["policy"]
    sel = {"rule": "RESEARCH_PLAN.md section 7", "source_run": str(sys.argv[1]),
           "vf": {"id": vf[2], "K": K, "dev_acc": vf[0], "policy": vf_pol},
           "cal": {"id": cal[2], "K": cal[1], "dev_acc": cal[0], "policy": conds[cal[2]]["policy"]},
           "voc": {"id": voc[2], "K": voc[1], "dev_acc": voc[0], "policy": conds[voc[2]]["policy"]},
           "a6": {"id": a6[2], "dev_acc_at_K": a6[0], "policy": conds[a6[2]]["policy"]},
           "dev_k0_acc": acc.get((vf[2], 0))}
    # P4: raw counterpart of the same source when VF* is a normalized single-source method
    src = vf_pol.get("source")
    if vf_pol["type"] == "inject":
        # alignment for depth-matched injection = norm matching of the injected residual vs none
        if vf_pol.get("scale", "match") == "match":
            sel["p4_raw"] = {"id": "B4i_rawscale", "policy": dict(vf_pol, scale="raw")}
    elif vf_pol["type"] == "linsoft":
        sel["p4_raw"] = {"id": "B1_post_raw", "policy": conds["B1_post_raw"]["policy"]}
    elif vf_pol.get("transform") != "raw" and src in ("post", "pre"):
        sel["p4_raw"] = {"id": f"B1_{src}_raw", "policy": conds[f"B1_{src}_raw"]["policy"]}
    elif vf_pol.get("transform") != "raw" and not isinstance(src, list):
        sel["p4_raw"] = {"id": f"B1raw_L{src}", "policy": {"type": "hidden", "source": src, "transform": "raw"}}
    # P5 (H4: intermediate / distributed > final layer); oriented as intermediate minus final
    final_layer = (vf_pol["type"] == "hidden" and src in ("post", "pre")) or vf_pol["type"] == "linsoft"
    if final_layer:
        layer = best(family(("B4_", "B4i_", "B5_")))
        sel["p5"] = {"id": layer[2], "K": layer[1], "dev_acc": layer[0], "policy": conds[layer[2]]["policy"],
                     "role": "intermediate"}
    else:
        sel["p5"] = {"id": "B2_post_mean", "K": K, "policy": conds["B2_post_mean"]["policy"], "role": "final"}
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "configs" / "selection.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(sel, indent=1), encoding="utf-8")
    print(json.dumps(sel, indent=1))


if __name__ == "__main__":
    main()
