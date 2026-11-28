"""Phase E/F summary: questions, decisions, assignments, recovery, replayed information efficiency."""
from collections import Counter
import json
import sys

from common_sri import STUDY, dump, paired
import numpy as np

POL = ("Inquiry", "Disagreement", "Random", "Passive", "CommitEarly", "NoStructure", "Guard", "Oracle")
REP = ("Inquiry", "Disagreement", "Random", "Fixed", "InquiryNoSpend")


def life_metrics(v):
    seg = v["segments"]
    rec = [s for s in seg if s["recurrent"]]
    non = [s for s in seg if not s["recurrent"]]
    out = {"held": float(np.mean([h["mse"] for h in v["held"]])), "held_ordinary": float(np.mean([h["ordinary"] for h in v["held"]])),
           "post_change": float(np.mean([s["post_change_loss"] for s in seg])),
           "post_change_recurrent": float(np.mean([s["post_change_loss"] for s in rec])) if rec else None,
           "post_change_nonrecurrent": float(np.mean([s["post_change_loss"] for s in non])) if non else None,
           "extreme": v["extreme_actions"], "cpu": v["cpu"]}
    if "questions" in v:
        q = v["questions"]
        dec = [r for r in q if r.get("outcome") == "decided"]
        out.update({"opened": len(q), "decided": len(dec), "undecided": sum(r.get("outcome") == "undecided" for r in q),
                    "interrupted": sum(r.get("outcome") == "interrupted_by_boundary" for r in q),
                    "abstained": len(v.get("abstained", [])),
                    "correct": sum(r["true_risk_kept"] < r["true_risk_rejected"] for r in dec),
                    "question_obs": sum(r.get("observations", 0) or 0 for r in q),
                    "recovered": sum(bool(s.get("recovered")) for s in rec), "recurrent": len(rec),
                    "events": dict(Counter(c["event"] for c in v["chain"])),
                    "assign_kinds": dict(Counter((c.get("kept") or c.get("explanation") or "?")[0] for c in v["chain"]
                                                  if c["event"] in ("question_decided", "assign_by_evidence", "commit_early"))),
                    "bank_commits": sum(e["event"] == "commit" for e in v.get("bank_commits", [])),
                    "structure_after_question_rejection": sum(1 for c in v["chain"] if c["event"] == "structure_committed"
                                                              and c.get("question_rejections_in_window", 0) > 0)})
    return out


def summarise(rows):
    out = {}
    for fam in sorted({r["family"] for r in rows}):
        g = [r for r in rows if r["family"] == fam]
        M = {p: [life_metrics(r["policies"][p]) for r in g] for p in POL}
        cell = {"n": len(g), "policies": {}}
        for p in POL:
            keys = [k for k in M[p][0] if isinstance(M[p][0][k], (int, float)) and M[p][0][k] is not None]
            cell["policies"][p] = {k: float(np.mean([m[k] for m in M[p] if m.get(k) is not None])) for k in keys}
            if "events" in M[p][0]:
                cell["policies"][p]["events"] = dict(sum((Counter(m["events"]) for m in M[p]), Counter()))
                cell["policies"][p]["assign_kinds"] = dict(sum((Counter(m["assign_kinds"]) for m in M[p]), Counter()))
                d = sum(m["decided"] for m in M[p]); c = sum(m["correct"] for m in M[p])
                cell["policies"][p]["decided_total"], cell["policies"][p]["correct_total"] = d, c
                cell["policies"][p]["correct_fraction"] = c / d if d else None
                rr = sum(m["recovered"] for m in M[p]); rt = sum(m["recurrent"] for m in M[p])
                cell["policies"][p]["recovery_fraction"] = rr / rt if rt else None
        roots = [r["root"] for r in g]
        H = lambda p, k: {rt: M[p][i][k] for i, rt in enumerate(roots) if M[p][i][k] is not None}
        diff = lambda a, b, k: paired({rt: H(a, k)[rt] - H(b, k)[rt] for rt in roots if rt in H(a, k) and rt in H(b, k)})
        cell["tests"] = {"held_Passive-Inquiry": diff("Passive", "Inquiry", "held"),
                         "held_NoStructure-Inquiry": diff("NoStructure", "Inquiry", "held"),
                         "held_Guard-Inquiry": diff("Guard", "Inquiry", "held"),
                         "held_NoStructure-Passive": diff("NoStructure", "Passive", "held"),
                         "postrec_NoStructure-Inquiry": diff("NoStructure", "Inquiry", "post_change_recurrent"),
                         "postrec_NoStructure-Passive": diff("NoStructure", "Passive", "post_change_recurrent"),
                         "postnon_Guard-Inquiry": diff("Guard", "Inquiry", "post_change_nonrecurrent"),
                         "post_CommitEarly-Inquiry": diff("CommitEarly", "Inquiry", "post_change"),
                         "post_CommitEarly-Passive": diff("CommitEarly", "Passive", "post_change")}
        # replay of identical questions
        rep = [(r["root"], x) for r in g for x in r.get("replay", [])]
        asked = [(rt, x) for rt, x in rep if not x["abstain"]]
        R = {}
        for p in REP:
            runs = [x["runs"][p] for _, x in asked]
            dec = [z for z in runs if z["decision"]]
            R[p] = {"questions": len(runs), "mean_obs": float(np.mean([z["observations"] for z in runs])) if runs else None,
                    "decided": len(dec), "correct": sum(z["true_risk_kept"] < z["true_risk_rejected"] for z in dec),
                    "censored_change": sum(z["censored_by_change"] for z in runs), "extreme": float(np.mean([z["extreme"] for z in runs])) if runs else None}
        per_root = lambda p: {rt: float(np.mean([x["runs"][p]["observations"] for r2, x in asked if r2 == rt])) for rt in {a for a, _ in asked}}
        for p in ("Random", "Fixed", "Disagreement"):
            a, b = per_root(p), per_root("Inquiry")
            R["saving_vs_" + p] = paired({rt: (a[rt] - b[rt]) / a[rt] for rt in a if a[rt] > 0})
        ab = [x for _, x in rep if x["abstain"]]
        R["abstained_replayed"] = {"n": len(ab), "decided_if_asked": sum(x["runs"]["Inquiry"]["decision"] != 0 for x in ab),
                                   "correct_if_asked": sum(x["runs"]["Inquiry"]["decision"] != 0 and
                                                           x["runs"]["Inquiry"]["true_risk_kept"] < x["runs"]["Inquiry"]["true_risk_rejected"] for x in ab),
                                   "mean_true_risk_gap": float(np.mean([abs(x["true_risk_pair"][0] - x["true_risk_pair"][1]) for x in ab])) if ab else None}
        R["asked_mean_true_risk_gap"] = float(np.mean([abs(x["true_risk_pair"][0] - x["true_risk_pair"][1]) for _, x in asked])) if asked else None
        cell["replay"] = R
        out[fam] = cell
    return out


if __name__ == "__main__":
    run = sys.argv[1]
    rows = [json.loads(p.read_bytes()) for p in sorted((STUDY / "runs" / run).glob("*__*.json"))]
    s = summarise(rows)
    dump(STUDY / "reports" / f"active_{run}.json", s)
    for fam, c in s.items():
        print(fam, c["n"])
        for p, v in c["policies"].items():
            print(f"  {p:13s}", {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items() if k not in ("events",)})
        print("  events(Inquiry)", c["policies"]["Inquiry"].get("events"))
        print("  tests", {k: (round(v["mean"], 4), round(v["sign_p"], 4), f'{v["positive"]}/{v["n"]}') for k, v in c["tests"].items() if v.get("n")})
        print("  replay", {k: v for k, v in c["replay"].items() if not k.startswith("saving")})
        print("  savings", {k: (round(v["mean"], 3), round(v["sign_p"], 4)) for k, v in c["replay"].items() if k.startswith("saving") and v.get("n")})
