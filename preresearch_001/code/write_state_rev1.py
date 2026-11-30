"""Write NOUS_ARCH_PR001_R1_STATE.json and refresh SHA256SUMS.txt (revision 1).
The first-pass NOUS_ARCH_PR001_STATE.json is kept unchanged."""
import json, hashlib, os, glob

ROOT = os.path.join(os.path.dirname(__file__), "..")
os.chdir(ROOT)


def files(exclude):
    return [f for f in sorted(glob.glob("**/*", recursive=True))
            if os.path.isfile(f) and "__pycache__" not in f and not any(e in f for e in exclude)]


def sha(f):
    return hashlib.sha256(open(f, "rb").read()).hexdigest()


def load(name):
    return json.load(open(os.path.join("results", name), encoding="utf-8"))


h = {f.replace(os.sep, "/"): sha(f) for f in files(["R1_STATE.json", "SHA256SUMS"])}
state = {
    "study": "NOUS-JEPA-ARCHITECTURE-PRERESEARCH-001",
    "revision": "R1 (synthesis with R008 final f96dd4e626ac28ca97bdae8d0067b07fc231c556)",
    "date": "2026-12-01", "provenance": "EXTERNAL_RESEARCH_AGENT",
    "status": "COMPLETE (revision 1 submitted; R009 not started; R008 untouched)",
    "verdict_level": "EXPLORATORY (no confirmation, no registered experiment)",
    "branch": "research/nous-jepa-architecture-preresearch-001",
    "first_pass_head": "9fadbe256e83ef9178866161a9db0d79631a3e39",
    "architecture_decision": "NOUS-CPS (Compositional Predictive-State): knowledge as vocabulary (code) of a "
                             "recurrent action-gated predictive state; formation by evidence/MDL code-length gain; "
                             "CPS-0 closed form, no gradient. Replaces NOUS-QPA as R009 base.",
    "new_propositions": {
        "P2''": "no free knowledge: with true hierarchical prior and unbounded compute/memory/data, direct Bayes is optimal; "
                "knowledge wins only through applicability, vocabulary, compute, memory, or data acquisition",
        "P4'": "JEPA == RRR only with a fixed grounded target; self-target ranks directions by persistence",
        "P7": "code recursion: knowledge changes the code length L_K of later hypotheses (index of resolvability)",
        "P8": "concept taxonomy and signature novelty (MODIFY / COMPOSE / state / beyond-vocabulary)",
        "P9": "action operators exist iff the coordinate span is invariant; finite windows cannot hold integrators",
        "P10": "finite-signature completeness (length n1+n2-1); environment relativity; two-sided quotient",
        "P11": "inquiry = expected predictive risk reduction on anticipated queries; design ignorability",
        "P12": "formation vs big bank (MDL risk inflation vs effective dof)"},
    "seeds_used": [971101, 971550], "seed_range": [971001, 971999],
    "seed_collision_check": load("SEED_COLLISION_CHECK_REV1.json")["verdict"],
    "r008_interaction": "read-only (docs 00-06, worlds8.py source text); no execution, no import, no writes",
    "contramamba_access": "M8a TRQ and Jacobian path-integral docs read (Google Docs opened; identical to Drive local .md copies)",
    "r009_proposal": "NOUS-JEPA-FOUNDATION-009 CPS-0; first gate X2-0 (+ cause diagnosis) on R008 CompWorld8; "
                     "H9-1..H9-12; <= 24 CPU-h; seeds 972001-974999 proposed; GRU baselines need gradient-path approval",
    "validation": {
        "V6a": "self-predictive / grounded task NMSE 1.75 [1.72,1.77] 0/20 with slow distractor; +grounded term 1.00",
        "V6b": "equivalent non-minimal realizations: GL residual 0.11 (operator), 0.22 (reachable states); signature diff 1e-14 without fit",
        "V7": "FIR fails on delay (1.00) and integrator/mixed (0.43-0.96); single-filter families formation=oracle 20/20; "
              "FAILURE: greedy forward admission picked a proxy in integrator/mixed (1.1-2.5x oracle; mixed n=160 2.0x bank)",
        "V7b": "swap/delete search fixes it: oracle +0.2-0.4% for n>=40, 0.14-0.86 vs bank",
        "V8": "ID design: mode var 0.20x, current risk 6.3x; future-aware design total 0.82; fixed lambda 1.06-1.12",
        "V9": "vs non-representing direct learners life-3 0.014-0.020; QPRIOR 1.00-1.16; SHUF/KB 65-95x",
        "V9b": "vs representing direct MDL selection (degree<=5): n=30 0.035, n=100 0.56, n>=300 0.99-1.00",
        "V10": "re-implemented CompWorld8 (easier than R008: tailored grammar, per-target supervision, in-sample admission, fixed order): gen1/gen2/side 10/10",
        "V10b": "fair no-vocabulary grammar with depth-5 template forms gen4 8/10 (comp8), 10/10 (comp8h): 'only with vocabulary' RETRACTED",
        "V10c": "4/8/16 episodes: KB/NOK-D5 0.48-1.12; vocabulary gain small in this world (identification gap small)"},
    "adversarial_review": "4 independent read-only skeptics (V10 fidelity, proofs, numbers, completeness); "
                          "all major findings addressed (see R1-04 last section)",
    "files_sha256": h}
json.dump(state, open("NOUS_ARCH_PR001_R1_STATE.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
lines = [f"{sha(f)}  {f.replace(os.sep, '/')}\n" for f in files(["SHA256SUMS"])]
open("SHA256SUMS.txt", "w", encoding="utf-8", newline="\n").write("".join(lines))
print(len(lines), "files hashed")
