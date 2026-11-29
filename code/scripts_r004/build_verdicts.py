"""Collect R004 hypotheses and verdicts (from analysis_r004/R004_ANALYSIS.json, B4b_SUMMARY.json) into one JSON."""
import json, os, sys
ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", ".."))
_load = lambda n: json.load(open(os.path.join(ROOT, "analysis_r004", n), encoding="utf-8"))
A = _load("R004_ANALYSIS.json")
B4b = _load("B4b_SUMMARY.json")
RA = _load("R004_RECOVERY_ANALYSIS.json")


def c(sec, key):
    try:
        return {env: dict(ratio=round(x["ratio"], 4) if x.get("ratio") is not None else None, ci=[round(v, 3) for v in x["ci"]] if x.get("ci") else None,
                          wins=f"{x['wins']}/{x.get('n_roots', x.get('n'))}", verdict=x["verdict"], comparator=x.get("C", x.get("B")))
                for env, x in A[sec]["cmp"][key].items()}
    except KeyError:
        return "NOT_AVAILABLE"


H = []


def per_env(sec, key):
    return " / ".join(f"{env}: {x['verdict']}" for env, x in A[sec]["cmp"][key].items())
def add(hid, source, claim, result, verdict_summary):
    H.append(dict(id=hid, source=source, claim=claim, result=result, verdict=verdict_summary))

add("B1-J", "directive B-1 / R003-03", "learned coordinates + action-factored closed-form operators (J) beat LOOM_full where LOOM's finite lift does not close",
    {"@20": c("main", "B1_J_vs_LOOMfull@20"), "@80": c("main", "B1_J_vs_LOOMfull@80")}, "지지: pend, mode / 미결: hidden / 열세: poly (closable world)")
add("B1-H0", "directive B-1", "learned blocks admitted into LOOM improve the LOOM system (JEPA->LOOM)",
    {"@20": c("main", "B1_H0_vs_LOOMfull@20"), "@80": c("main", "B1_H0_vs_LOOMfull@80")}, "지지: hidden@20, mode@20/@80 / 미결 or no change elsewhere")
add("B1-H0vsR", "R003-03 B-1", "learned blocks beat LOOM-R random recurrent blocks", {"@20": c("main", "B1_H0_vs_LOOMR@20"), "@80": c("main", "B1_H0_vs_LOOMR@80")},
    "개발 반증(우위): mode, poly / 미결: hidden, pend")
add("B3-J-best", "directive B-3", "J beats best of {ESN_L, GRU}", {"@20": c("main", "B3_J_vs_best(ESN,GRU)@20"), "@80": c("main", "B3_J_vs_best(ESN,GRU)@80")},
    "미입증 (동률권); 열세: pend@20 vs ESN")
add("B3-J-GRU", "directive B-3", "J beats the gradient GRU world model", {"@20": c("main", "B3_J_vs_GRU@20"), "@80": c("main", "B3_J_vs_GRU@80")},
    "지지: mode@20/@80, pend@20 / 미결 elsewhere")
add("B3-H1sel", "directive B-3", "integrated system (H1, Core-selected) beats best of {ESN_L, GRU}",
    {"@20": c("main", "B3_H1sel_vs_best(ESN,GRU)@20"), "@80": c("main", "B3_H1sel_vs_best(ESN,GRU)@80")}, "지지: poly / 미결 or 열세 elsewhere")
add("B2-F1", "directive B-2", "LOOM->JEPA knowledge conditioning improves the learned model at equal schedule and steps",
    {"@20": c("main", "B2_H1model_vs_H0model@20"), "@80": c("main", "B2_H1model_vs_H0model@80")}, "지지: poly, hidden@20 / 효과 없음: mode / 해로움: pend (extrapolation inherited)")
add("B2-F1-vsJ", "directive B-2", "knowledge-conditioned model beats JEPA alone (J sees more recent data)",
    {"@20": c("main", "B2_H1model_vs_J@20"), "@80": c("main", "B2_H1model_vs_J@80")}, "지지: poly / 미결 elsewhere")
add("B2-system", "directive B-2", "integrated system beats LOOM_full", {"@20": c("main", "B2_H1sel_vs_LOOMfull@20"), "@80": c("main", "B2_H1sel_vs_LOOMfull@80")},
    "지지: hidden@20, mode / 열세: poly (selection errors)")
if "b2x" in A:
    for k in A["b2x"]["cmp"]:
        add(f"B2x-{k}", "pre-registered B2x (comparison)", k, c("b2x", k), per_env("b2x", k))
if "hl4" in A:
    for k in A["hl4"]["cmp"]:
        add(f"HL4-{k}", "pre-registered HL4 (comparison)", k, c("hl4", k), per_env("hl4", k))
if "guard" in A:
    for k in A["guard"]["cmp"]:
        add(f"GUARD-{k}", "pre-registered GUARD (comparison)", k, c("guard", k), per_env("guard", k))
if "b4" in A:
    add("B4", "pre-registered B4", "law discovery counts and precision per world", A["b4"]["by_env"],
        "B4-detect 지지; B4-false 개발 반증 (7/24); B4-precision 비다항 세계 지지 / conserve 반증; B4-predlaw 부분; B4-joint 2/3; B4-feedback 지지 (13/13)")
add("B4b", "pre-registered B4b (new roots)", "per-action invariance test", B4b, "B4b-false 개발 반증 (5/18); B4b-detect 개발 반증 (8/18); quadratic approximations rejected 12/12 in energy worlds, exact quadratic passes 6/6")
if "b6" in A:
    add("B6", "pre-registered B6", "reuse of formed knowledge across lives", A["b6"]["cmp"],
        "B6-Hlib-early 지지; B6-Jwarm-early 지지; B6-late J 지지 / H 미입증; B6-negative 개발 반증 (negative transfer on probe)")
if "b5" in A:
    add("B5", "pre-registered B5", "candidate structures C/D, JEPA terms, common generator", A["b5"]["by_env"], "; ".join(f"{h['id']}: {h['outcome']}" for h in RA["registered"] if h["id"].startswith("B5")))
out = dict(study="NOUS-JEPA-FOUNDATION-004", status="DEV verdicts only (synthetic CPU); no confirmation", rule="R003 FROZEN_THRESHOLDS_P1 family",
           preregistrations=["registry/R004_PREREGISTRATION_QUEUE.json (4ed7229f…)", "registry/R004_PREREGISTRATION_QUEUE_AMENDMENT_1.json", "registry/R004_PREREGISTRATION_QUEUE_AMENDMENT_2.json",
                             "registry/R004_PREREGISTRATION_B4b.json (64af1404…)", "registry/R004_RECOVERY_EXECUTION_NOTE_1.json"],
           registered_hypotheses=RA["registered"], comparisons_note="hypotheses = comparison entries; registered_hypotheses = judgement of each registered rule", hypotheses=H)
json.dump(out, open(os.path.join(ROOT, "R004_HYPOTHESES_AND_VERDICTS.json"), "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
print(len(H), "comparison entries;", len(RA["registered"]), "registered hypotheses")
