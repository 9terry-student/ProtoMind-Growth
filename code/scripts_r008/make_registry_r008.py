"""R008 registries, written BEFORE any R007 training (authority snapshot, seed allocation with collision check,
gradient path, execution contract). Official files are only READ. Refuses to overwrite.
Provenance: EXTERNAL_RESEARCH_AGENT (Claude Code Opus, NOUS-JEPA-FOUNDATION-008)."""
import glob, hashlib, json, os, re, subprocess, sys, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(REPO, "registry_r008")
DRIVE = os.environ.get("PM_DRIVE", "G:/내 드라이브")
RANGE = (960001, 962999)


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
    for p in sorted(glob.glob(os.path.join(REPO, "registry_r006", "*.json"))):
        files["R006/" + os.path.basename(p)] = p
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
        out = subprocess.run(["git", "-C", REPO, "grep", "-I", "-l", "-E", r"96[0-2][0-9]{3}", "origin/research/protomind-next", "--", "*.json"],
                             capture_output=True, text=True, timeout=900).stdout.split()
        for f in out:
            txt = subprocess.run(["git", "-C", REPO, "show", f], capture_output=True, text=True, errors="replace").stdout
            h = ints_in_text(txt)
            if h:
                branch_hits[f] = h
    except Exception as e:
        branch_hits["_error"] = repr(e)
    for p in sorted(glob.glob(os.path.join(REPO, "registry_r007", "*.json"))):
        files["R007/" + os.path.basename(p)] = p
    snap2 = {}
    for k, p in files.items():
        if k.startswith("R007/"):
            snap2[k] = sha(p); hits[k] = ints_in_text(open(p, encoding="utf-8", errors="replace").read())
    snap.update(snap2)
    gor = json.load(open(os.path.join(A, "GRADIENT_OWNERSHIP_REGISTRY.json"), encoding="utf-8"))
    collision = any(hits.values()) or any(v for k, v in branch_hits.items() if k != "_error")
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    p18 = "P18" in open(os.path.join(A, "RESEARCH_CONSTITUTION.md"), encoding="utf-8", errors="replace").read()
    dump("AUTHORITY_SNAPSHOT_R008.json", dict(utc=now, read_only=True, files_sha256=snap, constitution_has_P18=p18,
         note="Official files read, never written. The charter (RESEARCH_CONSTITUTION.md, P01-P18) has priority over the master plan."))
    dump("SEED_ALLOCATION_R008.json", dict(
        study="NOUS-JEPA-FOUNDATION-008 Generative Knowledge Credit and Autonomous Knowledge Construction",
        created_utc=now, provenance="EXTERNAL_RESEARCH_AGENT", scope="DEV seeds only. No confirmation seeds (confirmation not approved).",
        official_registry_modified=False,
        collision_check=dict(range=list(RANGE), integers_in_range_per_file={k: v for k, v in hits.items()},
                             shared_branch_json_hits=branch_hits,
                             prior_ranges=["R001 SEED0=20261129000", "R002 SEED0=20261129500", "R003 941001-943999", "R004 944001-946999",
                                           "R005 951001-953999", "R006 954001-956999", "R007 957001-959999", "OMEGA v4.2 101101-153240",
                                           "ASTRA R4/R41 270001-276008 (frozen source roots)", "protected confirmation seeds (>=1e12)"],
                             result="COLLISION" if collision else "NO_COLLISION"),
        allocation={
            "P0_machine_checks": [960001, 960099],
            "P1_exploration_cost_measurement (never used for verdicts)": [960101, 960499],
            "E1_yoked_generator_cross": [960501, 960599],
            "E2_parent_content_large_space": [960601, 960699],
            "E3_generative_knowledge_credit": [960701, 960799],
            "E4_inquiry_latent_state_K2": [960801, 960899],
            "E5_temporal_representation_omega": [960901, 960999],
            "E6_schema_use_horizon_lifelines": [961001, 961099],
            "E7_context_structure_selection": [961101, 961199],
            "E8_integrated_kc_loom_g": [961201, 961299],
            "reserve": [961300, 962999]}))
    dump("GRADIENT_PATH_REGISTRATION_R008.json", dict(
        path_id="NOUS-JEPA-F008-KC-LOOM-G-GKC", applies_to_study="NOUS-JEPA-FOUNDATION-008",
        registry_schema_ref="GRADIENT_OWNERSHIP_REGISTRY.json approved_new_training_paths[] (official file NOT modified; study-local registration)",
        official_state_observed=dict(approved_new_training_paths=gor.get("approved_new_training_paths"),
                                     new_gradient=gor.get("new_gradient"), current_execution=gor.get("current_execution")),
        approval_source="user instruction 2026-11-30 (FOUNDATIONAL RESEARCH 008 directive, section 2: R008 independent DEV)",
        status="REGISTERED_BEFORE_EXECUTION (R008-local)",
        gradient_modules={
            "ASTRA R41 frozen unified.LC (K2 branch, read-only import)": "meta-parameters (transition MLP, link, offsets) trained on NEW R008 DEV "
                "W2-format data only; official optimizer() AdamW lr 0.03 wd 1e-4; frozen source never modified; official weights never loaded or overwritten",
            "OMEGA v4.2 state.SourceGRU (read-only import via the R005 adapter)": "history GRU baseline exactly as OMEGA (24 AdamW steps) on new roots",
            "kcloom.baselines.GRUWM": "GRU world-model strong recurrent baseline (hidden 32), only where an experiment declares it"},
        non_gradient_knowledge={
            "closed-form operators": "OperatorStats posterior (ridge / NIG)",
            "kcd.trees / kcg.ttrees": "expression-tree and temporal-tree coordinates; lineage recorded",
            "kcg.gkc": "generative knowledge credit: Core-side estimate from the Core's own ledger and lineage",
            "kcg.gen": "functional generators (residual-targeted compose / modify, GKC-prioritised parents, shadow parents)",
            "kcd.kfv / kcg.inquiry": "KFV and generative / adaptive inquiry values (Core-side)"},
        budget=dict(max_optimizer_steps_per_cycle=1500, max_cycles_per_life=4, max_steps_per_life=6000,
                    k2_meta_training=dict(max_steps_per_root=300, early_stop_patience=60),
                    total_gradient_cpu_hours_max=10.0, comparison_arms="every gradient baseline gets the same step budget within an experiment",
                    note="R008 experiments are closed form unless declared"),
        stop_rules=["non-finite loss -> stop that training call, record NONFINITE", "no validation improvement for the patience -> EARLY_STOP",
                    "total gradient CPU above the cap -> stop new gradient jobs, record BUDGET_STOP",
                    "a P1 exploration defect is fixed before the registered roots run; the fix is logged with its commit"],
        checks_before_run=["R007 P0 suite on this platform", "kcd/kcg information boundary static scan (Core modules never import evaluator worlds)",
                           "tree coordinates reproduce R007 values exactly", "ASTRA frozen source hashes match SOURCE_MANIFEST.json"],
        not_in_scope=["official ASTRA/OMEGA training paths", "protected/confirmation seeds", "official branch merge",
                      "official registry modification", "confirmation verdicts"]))
    dump("EXECUTION_CONTRACT_R008.json", dict(
        study="NOUS-JEPA-FOUNDATION-008", created_utc=now, verdict_level="DEV only",
        contract=dict(
            statistics="unit = independent root or lifeline; per-unit log error ratio; mean, t-interval 95%, sign count. Vocabulary as R005-R007: "
                       "SUPPORT (ratio<=0.8, CI upper<1), SUPERIOR_SMALL (CI upper<1, ratio>0.8), NONINFERIOR (CI upper<1.10), INFERIOR (CI lower>1), "
                       "UNRESOLVED otherwise. Several comparisons are reported; no multiplicity correction unless stated. Every life is reported.",
            prequential="Prequential metrics use only predictions made before the scored episode was observed (Core-side); "
                        "evaluator metrics use EVALUATOR_ONLY noise-free continuations at checkpoints.",
            exploration_vs_verdict="P1 roots (960101-960499) shape designs and measure cost; only registered roots of E1-E8 enter verdicts. Designs may "
                                   "change after P1; every change is written to registry_r008/R008_DESIGN_LOG.json before the registered roots run.",
            evaluator="never used in fitting, selection, gating, ledger, generator, inquiry value, GKC or context decisions (static scan); "
                      "oracle diagnostics (identifiability R^2, true structures, counterfactual future risk) are EVALUATOR_ONLY",
            budget="registered closed-form compute target <= 60 CPU-h for E1-E8 (R007 used 46); gradient <= 10 CPU-h; measured per job (process time)",
            raw_results="every job writes runs_r008/<EXP>/<job_id>.json atomically: RUN_META (code hash at import and at end, env, utc), job, "
                        "result, model states; failures keep traceback in <id>.FAILED.json",
            provenance="HUMAN_SPECIFIED_PRIOR (grammar, rules, thresholds), EXTERNAL_RESEARCH_AGENT (designs, worlds), CORE_GENERATED "
                       "(knowledge, lineage, GKC estimates, schemas), EVALUATOR_ONLY (true structures, NMSE, counterfactual risks)")))
    print("registry written", OUT, "COLLISION" if collision else "NO_COLLISION")


if __name__ == "__main__":
    main()
