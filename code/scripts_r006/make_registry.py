"""R006 registries, written BEFORE any R006 training (authority snapshot, seed allocation with collision check,
gradient path, execution contract). Official files are only READ. Refuses to overwrite.
Provenance: EXTERNAL_RESEARCH_AGENT (Claude Code Opus, NOUS-JEPA-FOUNDATION-006)."""
import glob, hashlib, json, os, re, subprocess, sys, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(REPO, "registry_r006")
DRIVE = os.environ.get("PM_DRIVE", "G:/내 드라이브")
RANGE = (954001, 956999)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def ints_in_text(s):
    return sorted(set(int(x) for x in re.findall(r"(?<!\d)(\d{6})(?!\d)", s) if RANGE[0] <= int(x) <= RANGE[1]))


def dump(name, obj):
    p = os.path.join(OUT, name)
    if os.path.exists(p):
        sys.exit(f"refusing to overwrite registry file {p}")
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    with open(p.replace(".json", ".sha256"), "w", newline="\n") as f:
        f.write(sha(p) + "  " + name + "\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    A = os.path.join(DRIVE, "ProtoMind-Research", "Authority"); AC = os.path.join(DRIVE, "ProtoMind-Research", "AntigravityContinuous")
    files = {f"Authority/{os.path.basename(p)}": p for p in sorted(glob.glob(os.path.join(A, "*"))) if os.path.isfile(p)}
    files.update({f"AntigravityContinuous/{os.path.basename(p)}": p for p in sorted(glob.glob(os.path.join(AC, "*.json"))) + sorted(glob.glob(os.path.join(AC, "*.md")))})
    files["R003/SEED_ALLOCATION_LOOM0.json"] = os.path.join(DRIVE, "Claude outputs/FOUNDATION_003_LOOM_0/registry/SEED_ALLOCATION_LOOM0.json")
    files["R004/SEED_ALLOCATION_R004.json"] = os.path.join(REPO, "registry_r004/SEED_ALLOCATION_R004.json")
    for p in sorted(glob.glob(os.path.join(REPO, "registry_r005", "*.json"))):
        files["R005/" + os.path.basename(p)] = p
    for p in sorted(glob.glob(os.path.join(REPO, "..", "..", "NOUS_R005", "ref", "omega_v42", "*.json"))):
        files["OMEGA_v42/" + os.path.basename(p)] = p
    snap, hits = {}, {}
    for k, p in files.items():
        if not os.path.exists(p):
            snap[k] = "MISSING"; continue
        snap[k] = sha(p)
        hits[k] = ints_in_text(open(p, encoding="utf-8", errors="replace").read())
    # latest research allocations on the shared GitHub research branch (JSON files only)
    branch_hits = {}
    try:
        out = subprocess.run(["git", "-C", REPO, "grep", "-I", "-l", "-E", r"95[4-6][0-9]{3}", "origin/research/protomind-next", "--", "*.json"],
                             capture_output=True, text=True, timeout=900).stdout.split()
        for f in out:
            txt = subprocess.run(["git", "-C", REPO, "show", f], capture_output=True, text=True, errors="replace").stdout
            h = ints_in_text(txt)
            if h:
                branch_hits[f] = h
    except Exception as e:
        branch_hits["_error"] = repr(e)
    gor = json.load(open(os.path.join(A, "GRADIENT_OWNERSHIP_REGISTRY.json"), encoding="utf-8"))
    collision = any(hits.values()) or any(v for k, v in branch_hits.items() if k != "_error")
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    p18 = "P18" in open(os.path.join(A, "RESEARCH_CONSTITUTION.md"), encoding="utf-8", errors="replace").read()
    dump("AUTHORITY_SNAPSHOT_R006.json", dict(utc=now, read_only=True, files_sha256=snap, constitution_has_P18=p18,
         note="Official files read, never written. The charter (RESEARCH_CONSTITUTION.md, P01-P18) has priority over the master plan."))
    dump("SEED_ALLOCATION_R006.json", dict(
        study="NOUS-JEPA-FOUNDATION-006 Prequential Knowledge Formation and Knowledge-Driven Recursive Discovery",
        created_utc=now, provenance="EXTERNAL_RESEARCH_AGENT", scope="DEV seeds only. No confirmation seeds (confirmation not approved).",
        official_registry_modified=False,
        collision_check=dict(range=list(RANGE), integers_in_range_per_file={k: v for k, v in hits.items()},
                             shared_branch_json_hits=branch_hits,
                             prior_ranges=["R001 SEED0=20261129000", "R002 SEED0=20261129500", "R003 941001-943999", "R004 944001-946999",
                                           "R005 951001-953999", "OMEGA v4.2 101101-153240", "protected confirmation seeds (>=1e12)"],
                             result="COLLISION" if collision else "NO_COLLISION"),
        allocation={
            "P0_machine_checks": [954001, 954099],
            "P1_exploration_calibration (never used for verdicts)": [954101, 954499],
            "E1_prequential_experts": [954501, 954599],
            "E2_hypothesis_conditioned_inquiry": [954601, 954699],
            "E3_context_preservation_reactivation": [954701, 954799],
            "E4_functional_reuse_and_composition": [954801, 954899],
            "E5_hypothesis_driven_laws": [954901, 954999],
            "E6_integrated_cycle": [955001, 955099],
            "reserve (follow-ups, replications)": [955100, 956999]}))
    dump("GRADIENT_PATH_REGISTRATION_R006.json", dict(
        path_id="NOUS-JEPA-F006-KC-LOOM-P-HCD", applies_to_study="NOUS-JEPA-FOUNDATION-006",
        registry_schema_ref="GRADIENT_OWNERSHIP_REGISTRY.json approved_new_training_paths[] (official file NOT modified; study-local registration)",
        official_state_observed=dict(approved_new_training_paths=gor.get("approved_new_training_paths"),
                                     new_gradient=gor.get("new_gradient"), current_execution=gor.get("current_execution")),
        approval_source="user instruction 2026-11-30 (FOUNDATIONAL RESEARCH 006 directive, section 2: R006 independent DEV)",
        status="REGISTERED_BEFORE_EXECUTION (R006-local)",
        gradient_modules={
            "kcloom.model.KCModel (rec='gru', enc)": "inherited R005 KC v2 learned coordinates z (MLP) and shared GRU recurrence h; R006 optimizer only",
            "kcloom.baselines.GRUWM": "GRU world model baseline (hidden 32)"},
        non_gradient_knowledge={
            "closed-form per-action operators": "OperatorStats posterior (ridge / NIG); never gradient parameters outside the differentiable solve",
            "hcd.pool (KC-LOOM-P)": "prequential expert weights: exponentiated cumulative log-error credit with fixed-share / mixing-past-posteriors",
            "hcd.contexts": "context library of per-context sufficient statistics; births by split-episode predictive test",
            "hcd.modes": "latent-mode hypotheses: switching per-action linear operators fitted by EM on Core episodes (closed form)",
            "hcd.inquiry": "plan value in nats (expected hypothesis information + operator information), softmax plan choice with recorded propensities",
            "hcd.reuse": "functional reuse: coordinate functions as SHADOW candidates, operator prior centre with empirical-Bayes precision, action correspondence",
            "grammar composition": "new grammar family over LIVE coordinates (products / gates / memories of admitted coordinates)"},
        objective="as R005 KC v2: L = mean_H ||x_hat_relift - x||^2 with per-action closed-form readout (+ lam_ind independent readout)",
        update_path="Adam lr 3e-3 cosine -> 10%, CPU float64, Core episodes only; gradients never reach evaluator or official code",
        data_source="synthetic CPU worlds (loom0.envs, nous_h.worlds_ext, kcloom.worlds, new hcd.worlds); Core receives dict(O, A, prop) only",
        budget=dict(max_optimizer_steps_per_cycle=1500, max_cycles_per_life=4, max_steps_per_life=6000,
                    baseline_extra_budget="none: gradient competitors get the same steps per cycle and the same cycles; pool variants that "
                                          "include a GRU expert use 2x gradient budget and are labelled as such"),
        stop_rules=["non-finite loss -> stop that training call, record NONFINITE", "latent collapse min z sd < 0.05 -> record LATENT_COLLAPSE",
                    "no validation improvement for 600 steps -> EARLY_STOP (steps used recorded)",
                    "an experiment whose P1 exploration shows a defect is fixed before its registered roots run; the fix is logged"],
        checks_before_run=["R005 P0 checks re-run on this platform (OperatorStats online=batch, gradcheck, information boundary)",
                           "hcd information boundary static scan (Core modules never import kcloom.worlds / hcd.worlds / loom0.evaluate)",
                           "pool weights reproduce exact Bayes posterior for log-loss with eta=1, alpha=0 (unit test)"],
        not_in_scope=["official ASTRA/OMEGA training paths", "protected/confirmation seeds", "official branch merge",
                      "official registry modification", "confirmation verdicts"]))
    dump("EXECUTION_CONTRACT_R006.json", dict(
        study="NOUS-JEPA-FOUNDATION-006", created_utc=now, verdict_level="DEV only",
        contract=dict(
            statistics="unit = independent root or lifeline; per-unit log error ratio; mean, t-interval 95%, sign count. Vocabulary as R005: "
                       "SUPPORT (ratio<=0.8, CI upper<1), SUPERIOR_SMALL (CI upper<1, ratio>0.8), NONINFERIOR (CI upper<1.10), INFERIOR (CI lower>1), "
                       "UNRESOLVED otherwise. Several comparisons are reported; no multiplicity correction unless stated.",
            prequential="Prequential metrics use only predictions made before the scored episode was observed (Core-side, honest by construction); "
                        "evaluator metrics use EVALUATOR_ONLY noise-free continuations at checkpoints.",
            exploration_vs_verdict="P1 roots (954101-954499) shape designs; only registered roots of E1-E6 enter verdicts. Designs may change "
                                   "after P1; every change is written to registry_r006/R006_DESIGN_LOG.json before the registered roots run.",
            evaluator="never used in fitting, selection, gating, ledger, inquiry value or context decisions (static scan)",
            raw_results="every job writes runs_r006/<EXP>/<job_id>.json atomically: RUN_META (code hash at import and at end, env, utc), job, "
                        "result, model states; failures keep traceback in <id>.FAILED.json",
            provenance="questions and hypotheses are labelled CORE_GENERATED (formed from the Core's own state) or EXTERNAL_DESIGN (fixed by the "
                       "researcher: plan menu, families, value formula)")))
    print("registry written", OUT, "COLLISION" if collision else "NO_COLLISION")


if __name__ == "__main__":
    main()
