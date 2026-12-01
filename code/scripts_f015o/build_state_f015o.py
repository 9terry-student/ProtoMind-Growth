"""F015O_EXECUTION_STATE.json from the ledger, P0 and verdicts (checkpoint)."""
import os, sys, json, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, HERE)
import budget15 as B  # noqa: E402
lines = ("g1", "g2", "a", "b", "c", "d")
used = {l: round(B.used_s(l) / 3600, 3) for l in lines}
V = json.load(open(os.path.join(REPO, "F015O_HYPOTHESES_AND_VERDICTS.json"), encoding="utf-8"))
P0 = json.load(open(os.path.join(REPO, "registry_f015o", "P0_F015O.json")))
st = dict(study="NOUS-JEPA-FOUNDATION-015 TRACK O (NOUS-LCN-1)", status="CLOSED_DEV", date="2026-12-02",
          workspace="C:/Users/Home1/NOUS_F015_TRACK_O/repo", branch="research/nous-jepa-f015-learner-cell", base="6120655 (F014-O final)",
          drive="G:/내 드라이브/Claude outputs/FOUNDATION_015/TRACK_O_LCN/",
          seeds=dict(new="990101-991999 (collision PASS, 13214 files, 0 hits; 990001-990100 excluded)", registered_reserve="G-PR3-1 988901-988912, G-PR3-2 988921-988930"),
          cpu_h=dict(by_line_used=used, total_used=round(B.used_s() / 3600, 3), approved_cap=21.0, off_ledger_dev_upper=0.5,
                     line_caps=dict(g1=4.0, g2=3.0, a=4.0, b=3.0, c=5.0, d=2.0)),
          gradient=dict(g_pr3_1_steps=P0["step_caps"]["g1_total_steps"], g_pr3_1_max_per_model=P0["step_caps"]["g1_max"], g_pr3_2_cell_max=P0["step_caps"]["g2_cell_max"],
                        g_pr3_2_note="neural cells <= 2000 steps (3 per root + child 1000 + fresh cell 2000); receiver heads <= 1000"),
          experiments=dict(G1="12 roots", G2="10 roots", A="40 roots x 9 scenarios", B="B1 120 roots x 5 x 5, B2 60 roots", C="60 worlds (3 regimes x 20)",
                           D="d1 30 roots, d2 6 conditions x 200, d3 400 trials", X="A-X 20 roots, G2-X 10, D-X 30 (exploratory)"),
          p0=P0["verdict"], verdicts=V["counts"],
          next="F016-O proposal in doc 05 (needs user approval); no official confirmation / merge")
json.dump(st, open(os.path.join(REPO, "F015O_EXECUTION_STATE.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps(st["cpu_h"]), st["verdicts"])
