"""R005 registries, written BEFORE any R005 training (seed allocation, gradient path, execution contract).
Official registries are only READ (hash snapshot); nothing official is modified.
Provenance: EXTERNAL_RESEARCH_AGENT (Claude Code Opus, NOUS-JEPA-FOUNDATION-005)."""
import hashlib, json, os, re, sys, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(REPO, "registry_r005")
DRIVE = os.environ.get("PM_DRIVE", "G:/내 드라이브")
RANGE = (951001, 953999)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def ints_in(path):
    s = open(path, encoding="utf-8", errors="replace").read()
    return sorted(set(int(x) for x in re.findall(r"(?<!\d)(\d{5,7})(?!\d)", s)))


def dump(name, obj):
    p = os.path.join(OUT, name)
    if os.path.exists(p):
        sys.exit(f"refusing to overwrite registry file {p}")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    with open(p.replace(".json", ".sha256"), "w") as f:
        f.write(sha(p) + "  " + name + "\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    official = {
        "Authority/SEED_REGISTRY.json": os.path.join(DRIVE, "ProtoMind-Research/Authority/SEED_REGISTRY.json"),
        "Authority/GRADIENT_OWNERSHIP_REGISTRY.json": os.path.join(DRIVE, "ProtoMind-Research/Authority/GRADIENT_OWNERSHIP_REGISTRY.json"),
        "Authority/FORBIDDEN_OPERATIONS.json": os.path.join(DRIVE, "ProtoMind-Research/Authority/FORBIDDEN_OPERATIONS.json"),
        "Authority/RESEARCH_CONSTITUTION.md": os.path.join(DRIVE, "ProtoMind-Research/Authority/RESEARCH_CONSTITUTION.md"),
        "AntigravityContinuous/DEV_SEED_REGISTRY.json": os.path.join(DRIVE, "ProtoMind-Research/AntigravityContinuous/DEV_SEED_REGISTRY.json"),
        "AntigravityContinuous/SEED_REGISTRY.json": os.path.join(DRIVE, "ProtoMind-Research/AntigravityContinuous/SEED_REGISTRY.json"),
        "AntigravityContinuous/GRADIENT_OWNERSHIP_REGISTRY.json": os.path.join(DRIVE, "ProtoMind-Research/AntigravityContinuous/GRADIENT_OWNERSHIP_REGISTRY.json"),
        "R003/SEED_ALLOCATION_LOOM0.json": os.path.join(DRIVE, "Claude outputs/FOUNDATION_003_LOOM_0/registry/SEED_ALLOCATION_LOOM0.json"),
        "R004/SEED_ALLOCATION_R004.json": os.path.join(REPO, "registry_r004/SEED_ALLOCATION_R004.json"),
    }
    ref = os.path.abspath(os.path.join(REPO, "..", "ref", "omega_v42"))
    for f in ("OMEGA_V42_RPI_DEV_CONTRACT.json", "LIFETIME_DEV_CONTRACT.json", "ORDER_DEV_CONTRACT.json", "CALIBRATION_LOCK_V2.json"):
        official["OMEGA_v42/" + f] = os.path.join(ref, f)
    snap, hits = {}, {}
    for k, p in official.items():
        if not os.path.exists(p):
            snap[k] = "MISSING"; continue
        snap[k] = sha(p)
        ins = [n for n in ints_in(p) if RANGE[0] <= n <= RANGE[1]]
        hits[k] = ins
    gor = json.load(open(official["Authority/GRADIENT_OWNERSHIP_REGISTRY.json"], encoding="utf-8"))
    collision = any(hits.values())
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    dump("AUTHORITY_SNAPSHOT_R005.json", dict(utc=now, read_only=True, files_sha256=snap,
         note="Official files read, never written. P18 present in RESEARCH_CONSTITUTION.md (charter has priority over master plan)."))
    dump("SEED_ALLOCATION_R005.json", dict(
        study="NOUS-JEPA-FOUNDATION-005 KC-LOOM integration", created_utc=now, provenance="EXTERNAL_RESEARCH_AGENT",
        scope="DEV seeds only. No confirmation seeds (confirmation not approved for R005).",
        official_registry_modified=False,
        collision_check=dict(range=list(RANGE), integers_in_range_per_file=hits,
                             prior_ranges_checked=["R001 SEED0=20261129000", "R002 SEED0=20261129500", "R003 941001-943999",
                                                   "R004 944001-946999", "OMEGA v4.2 101101-153240 roots",
                                                   "DEV_SEED_REGISTRY integers", "protected confirmation seeds (>=1e12)"],
                             result="COLLISION" if collision else "NO_COLLISION"),
        allocation={
            "P0_machine_checks": [951001, 951099],
            "P1_exploration_calibration (never used for verdicts)": [951101, 951499],
            "E1_competition_prediction": [951501, 951599],
            "E1b_biased_experience_synthesis": [951601, 951699],
            "E3_active_inquiry": [951701, 951799],
            "E4_laws": [951801, 951899],
            "E5_reuse_lifelines": [952001, 952199],
            "E6_adaptive_schedule": [952201, 952299],
            "GC_omega_packet_adapter": [952501, 952599],
            "GC_astra_w2_type_mode": [952601, 952699],
            "reserve": [952700, 953999]}))
    dump("GRADIENT_PATH_REGISTRATION_R005.json", dict(
        path_id="NOUS-JEPA-F005-GC-KC-LOOM", applies_to_study="NOUS-JEPA-FOUNDATION-005",
        registry_schema_ref="GRADIENT_OWNERSHIP_REGISTRY.json approved_new_training_paths[] (official file NOT modified; study-local registration)",
        official_state_observed=dict(approved_new_training_paths=gor.get("approved_new_training_paths"),
                                     new_gradient=gor.get("new_gradient"), current_execution=gor.get("current_execution")),
        approval_source="user instruction 2026-11-30 (FOUNDATIONAL RESEARCH 005 directive, section 2: R005 independent DEV + G-C)",
        status="REGISTERED_BEFORE_EXECUTION (R005-local)",
        modules_and_parameter_ownership={
            "kcloom.model.KCModel.enc": "Markov encoder z_t = MLP(x_t) (W1,b1,W2,b2). R005 optimizer only.",
            "kcloom.model.KCModel.rec[af]": "action-factored recurrence h_{t+1}=tanh(A_a h_t + U x_{t+1} + c_a) (A[m],U,c[m]). R005 optimizer only.",
            "kcloom.model.KCModel.rec[gru]": "GRU recurrent coordinates (competitor / R004-J port). R005 optimizer only.",
            "kcloom.model.KCModel.gate": "NOT a gradient parameter: scope gate is a logistic fit on Core held-out residuals (closed form IRLS).",
            "kcloom.baselines.GRUWM": "GRU world model baseline (hidden 32).",
            "closed-form operators K_a": "NOT gradient parameters (OperatorStats ridge / differentiable solve inside the loss only)",
            "omega Compact / SourceGRU (G-C)": "OMEGA v4.2 code executed read-only on NEW R005 roots (SourceGRU trained by its own 24-step AdamW routine)"},
        objective="L = mean_H ||x_hat_relift - x||^2 (closed-form per-action readout) + lam_ind * same with knowledge coordinates removed "
                  "(selective state separation) [+ beta JEPA latent term in the JEPA ablation only]",
        update_path="Adam lr 3e-3 cosine -> 10%, CPU float64, Core episodes only; gradients never reach evaluator, R003/R004 artefacts or official code",
        data_source="synthetic CPU worlds (loom0.envs, nous_h.worlds_ext, kcloom.worlds) and OMEGA v4.2 packet generator on new roots; Core receives dict(O, A, prop) only",
        budget=dict(max_optimizer_steps_per_cycle=1500, max_cycles_per_life=4, max_steps_per_life=6000,
                    baseline_extra_budget="none: every gradient competitor gets the same steps per cycle and the same cycles",
                    note="adaptive-schedule runs (E6) are capped by the same max_steps_per_life; actual steps are recorded"),
        stop_rules=["non-finite loss -> stop that training call, record event NONFINITE in raw result",
                    "latent collapse: min per-dim std of z < 0.05 (standardised) -> record flag LATENT_COLLAPSE (training continues)",
                    "learned block refused by the ledger 2 cycles in a row -> no further gradient cycles for that configuration (STOP_NO_ADMISSION)",
                    "validation error not improved for 600 steps -> early stop within the cycle (EARLY_STOP), steps used recorded"],
        checks_before_run=["OperatorStats batch vs online rank-1 equality (< 1e-9 rel)", "torch gradcheck of KCModel loss (float64)",
                           "information boundary static scan of kcloom Core modules", "R003 LOOM_full regression on root 942001 poly"],
        not_in_scope=["official ASTRA/OMEGA model training paths", "protected/confirmation seeds", "official branch merge",
                      "official registry modification", "confirmation verdicts"]))
    dump("EXECUTION_CONTRACT_R005.json", dict(
        study="NOUS-JEPA-FOUNDATION-005", created_utc=now, verdict_level="DEV only",
        contract=dict(
            steps_per_cycle=1500, cycles="E1: checkpoints 20 and 80 episodes (2 cycles, warm continuation); E3/E5/E6 as declared per experiment",
            baseline_budget="identical optimizer steps and cycles for GRU, J and KC variants; closed-form/ESN/LOOM baselines unbudgeted (no gradient)",
            stop_rules="see GRADIENT_PATH_REGISTRATION_R005.json stop_rules; implemented in kcloom.model.KCModel.train and recorded in raw results",
            statistics="unit = independent root (or lifeline). log error ratio per unit; mean, t-interval 95%, sign count. "
                       "Vocabulary: SUPPORT (ratio<=0.8, CI upper<1), PARTIAL (ratio<1, CI upper>=1), NONINFERIOR (CI upper<1.10), "
                       "INFERIOR (CI lower>1), UNRESOLVED otherwise.",
            evaluator="EVALUATOR_ONLY noise-free continuations; never used in fitting, selection, gating or ledger decisions",
            raw_results="every job writes its own run directory (never overwritten) with RUN_META (code hash, env, utc), result JSON and model state",
            resume="kcloom.runner: job list + status JSON; done jobs skipped; partial jobs restarted from scratch with the same seed")))
    print("registry written", OUT, "collision" if collision else "no collision")


if __name__ == "__main__":
    main()
