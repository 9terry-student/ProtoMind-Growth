"""Write NOUS_ARCH_PR001_STATE.json and SHA256SUMS.txt for the pre-research package."""
import json, hashlib, os, glob

ROOT = os.path.join(os.path.dirname(__file__), "..")
os.chdir(ROOT)


def files(exclude):
    out = []
    for f in sorted(glob.glob("**/*", recursive=True)):
        if os.path.isfile(f) and "__pycache__" not in f and not any(e in f for e in exclude):
            out.append(f)
    return out


def sha(f):
    return hashlib.sha256(open(f, "rb").read()).hexdigest()


h = {f.replace(os.sep, "/"): sha(f) for f in files(["STATE.json", "SHA256SUMS"])}
state = {
    "study": "NOUS-JEPA-ARCHITECTURE-PRERESEARCH-001",
    "title": "Next-generation architecture pre-research: knowledge as prior over predictive functions, identity in the task-relevant quotient (NOUS-QPA)",
    "status": "COMPLETE (pre-research submitted; R009 not started; R008 untouched)",
    "date": "2026-11-30", "provenance": "EXTERNAL_RESEARCH_AGENT",
    "verdict_level": "EXPLORATORY (no confirmation, no registered experiment)",
    "branch": "research/nous-jepa-architecture-preresearch-001",
    "base": "e941718e6ab176306f483fb8984a50f42a24c185 (R007 head)",
    "workspace": "C:/Users/Home1/NOUS_ARCHITECTURE_PRERESEARCH_001/repo",
    "drive": "Claude outputs/ARCHITECTURE_PRERESEARCH_001/",
    "seeds_used": [970001, 970999], "seed_collision_check": "PASS (results/SEED_COLLISION_CHECK.json)",
    "r008_interaction": "read-only (doc 01, execution state, analysis E2/E5 interim, seed allocation); no writes, no fetch in R008 repo",
    "recommended_architecture": "NOUS-QPA (Quotient / Predictive-state / Algebraic-prior); QPA-0 closed-form, no gradient",
    "propositions": {
        "P1": "proposal invariance", "P2": "content enters through the prior (risk decomposition)",
        "P2'": "conjugate prior == pooled direct learning; applicability inference is the general route beyond direct learning",
        "P3": "geometry (CKA) neither necessary nor sufficient for functional identity",
        "P4": "JEPA objective == reduced-rank predictive-state regression; EMA target non-identifiable",
        "P5": "Hankel rank growth: wide inputs, grown rank, re-selection",
        "P6": "exact forget/revise on sufficient statistics, dependency propagation"},
    "validation": {
        "V1": "full pool: identical admitted structure 20/20 across generators; truncated B=3: 5.8-58x differences",
        "V2": "Q same 0.14-0.49 SUPPORT 20/20; changed 0.48-0.69 SUPPORT 20/20; unrelated 1.00-1.07; content specificity 2-7x; F 1.07-1.18; D_all best in same world (N4) but 0.95-3.9 in changed",
        "V2a": "algebra prior == relift-equivalent, discarded as content route (0.89-1.03)",
        "V3": "equivalent function with CKA 0.80/0.62/0.55/0.08; broken function with CKA 0.76; witness LS exact, Procrustes 1.2-16.6",
        "V4": "false growth 2/20; chosen-rank prediction == true-rank (ratio ~1.00); first null (row permutation) failed 5/20, fixed",
        "V5": "downdate 1.3e-14; recompute vs frozen 0.78 SUPPORT 18/20; vs scratch 0.70 SUPPORT 20/20"},
    "access_limits": [
        "ContraMamba M8a TRQ and Jacobian path-integral Google Docs not readable (sign-in required)",
        "ASTRA 001-005 and OMEGA mc0-v4.1 via R001 asset map summaries",
        "Charter P01-P18 and master plan v42 not re-opened this session"],
    "next": "After R008 final: fill doc 07 section 1.2; consider R009-0 QPA-0 implementation and minimal experiments M1-M6 (needs user approval, new DEV seeds)",
    "files_sha256": h}
json.dump(state, open("NOUS_ARCH_PR001_STATE.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
lines = [f"{sha(f)}  {f.replace(os.sep, '/')}\n" for f in files(["SHA256SUMS"])]
open("SHA256SUMS.txt", "w", encoding="utf-8", newline="\n").write("".join(lines))
print(len(lines), "files hashed")
