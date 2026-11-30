"""R007 registries, written BEFORE any R007 training (authority snapshot, seed allocation with collision check,
gradient path, execution contract). Official files are only READ. Refuses to overwrite.
Provenance: EXTERNAL_RESEARCH_AGENT (Claude Code Opus, NOUS-JEPA-FOUNDATION-007)."""
import glob, hashlib, json, os, re, subprocess, sys, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(REPO, "registry_r007")
DRIVE = os.environ.get("PM_DRIVE", "G:/내 드라이브")
RANGE = (957001, 959999)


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
        out = subprocess.run(["git", "-C", REPO, "grep", "-I", "-l", "-E", r"95[7-9][0-9]{3}", "origin/research/protomind-next", "--", "*.json"],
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
    dump("AUTHORITY_SNAPSHOT_R007.json", dict(utc=now, read_only=True, files_sha256=snap, constitution_has_P18=p18,
         note="Official files read, never written. The charter (RESEARCH_CONSTITUTION.md, P01-P18) has priority over the master plan."))
    dump("SEED_ALLOCATION_R007.json", dict(
        study="NOUS-JEPA-FOUNDATION-007 Knowledge Formation Value and Recursive Discovery Architecture",
        created_utc=now, provenance="EXTERNAL_RESEARCH_AGENT", scope="DEV seeds only. No confirmation seeds (confirmation not approved).",
        official_registry_modified=False,
        collision_check=dict(range=list(RANGE), integers_in_range_per_file={k: v for k, v in hits.items()},
                             shared_branch_json_hits=branch_hits,
                             prior_ranges=["R001 SEED0=20261129000", "R002 SEED0=20261129500", "R003 941001-943999", "R004 944001-946999",
                                           "R005 951001-953999", "R006 954001-956999", "OMEGA v4.2 101101-153240", "ASTRA R4/R41 270001-276008 (frozen source roots)", "protected confirmation seeds (>=1e12)"],
                             result="COLLISION" if collision else "NO_COLLISION"),
        allocation={
            "P0_machine_checks": [957001, 957099],
            "P1_exploration_cost_measurement (never used for verdicts)": [957101, 957499],
            "E1_use_horizon_matching": [957501, 957599],
            "E2a_local_expert_credit": [957601, 957649],
            "E2b_continuous_contexts": [957651, 957699],
            "E3_knowledge_formation_value_inquiry": [957701, 957799],
            "E4_recursive_hypothesis_generation": [957801, 957899],
            "E5_knowledge_to_learning_mechanism": [957901, 957999],
            "E6_parent_knowledge_independent_effect": [958001, 958099],
            "E7_integrated_cycle": [958101, 958199],
            "GC_astra_omega_cross_check": [958201, 958299],
            "reserve": [958300, 959999]}))
    dump("GRADIENT_PATH_REGISTRATION_R007.json", dict(
        path_id="NOUS-JEPA-F007-KC-LOOM-D-KFV", applies_to_study="NOUS-JEPA-FOUNDATION-007",
        registry_schema_ref="GRADIENT_OWNERSHIP_REGISTRY.json approved_new_training_paths[] (official file NOT modified; study-local registration)",
        official_state_observed=dict(approved_new_training_paths=gor.get("approved_new_training_paths"),
                                     new_gradient=gor.get("new_gradient"), current_execution=gor.get("current_execution")),
        approval_source="user instruction 2026-11-30 (FOUNDATIONAL RESEARCH 007 directive, section 2: R007 independent DEV)",
        status="REGISTERED_BEFORE_EXECUTION (R007-local)",
        gradient_modules={
            "kcloom.baselines.GRUWM": "GRU world model baseline (hidden 32), 1500 Adam steps per cycle",
            "kcloom.model.KCModel (rec='gru')": "R005/R006 KC v2 learned coordinates, only if an experiment declares it; R007 optimizer only"},
        non_gradient_knowledge={
            "closed-form operators": "OperatorStats posterior (ridge / NIG)",
            "kcd.trees": "expression-tree coordinates (prod / mem / gate over observations and admitted coordinates), lineage recorded",
            "kcd.generate": "hypothesis generators: enumeration, random, residual-conditioned, knowledge-based (admitted coordinates as subtrees), abstraction",
            "kcd.horizon": "prior strength / expert credit selected on the use horizon (multi-step prequential)",
            "kcd.local": "state-conditioned prequential expert credit (kernel-weighted cumulative loss)",
            "kcd.contexts2": "continuous contexts: adaptive forgetting, shared base + context residual, per-action context assignment",
            "kcd.kfv": "knowledge formation value of plans: use-weighted operator information, decision-relevant hypothesis resolution, admission value of open hypotheses",
            "ASTRA R41 frozen source (read-only copy)": "executed only on NEW R007 roots if the GC step runs; never modified"},
        budget=dict(max_optimizer_steps_per_cycle=1500, max_cycles_per_life=4, max_steps_per_life=6000,
                    note="R007 experiments are closed form unless declared; GRU baselines use the stated budget"),
        stop_rules=["non-finite loss -> stop that training call, record NONFINITE", "no validation improvement for 600 steps -> EARLY_STOP",
                    "a P1 exploration defect is fixed before the registered roots run; the fix is logged with its commit"],
        checks_before_run=["R006 P0 suite on this platform", "kcd information boundary static scan", "tree coordinates reproduce R006 prod/mem/cmem values exactly"],
        not_in_scope=["official ASTRA/OMEGA training paths", "protected/confirmation seeds", "official branch merge",
                      "official registry modification", "confirmation verdicts"]))
    dump("EXECUTION_CONTRACT_R007.json", dict(
        study="NOUS-JEPA-FOUNDATION-007", created_utc=now, verdict_level="DEV only",
        contract=dict(
            statistics="unit = independent root or lifeline; per-unit log error ratio; mean, t-interval 95%, sign count. Vocabulary as R005: "
                       "SUPPORT (ratio<=0.8, CI upper<1), SUPERIOR_SMALL (CI upper<1, ratio>0.8), NONINFERIOR (CI upper<1.10), INFERIOR (CI lower>1), "
                       "UNRESOLVED otherwise. Several comparisons are reported; no multiplicity correction unless stated.",
            prequential="Prequential metrics use only predictions made before the scored episode was observed (Core-side, honest by construction); "
                        "evaluator metrics use EVALUATOR_ONLY noise-free continuations at checkpoints.",
            exploration_vs_verdict="P1 roots (957101-957499) shape designs and measure cost; only registered roots of E1-E7 and GC enter verdicts. Designs may change "
                                   "after P1; every change is written to registry_r007/R007_DESIGN_LOG.json before the registered roots run.",
            evaluator="never used in fitting, selection, gating, ledger, inquiry value or context decisions (static scan)",
            raw_results="every job writes runs_r006/<EXP>/<job_id>.json atomically: RUN_META (code hash at import and at end, env, utc), job, "
                        "result, model states; failures keep traceback in <id>.FAILED.json",
            provenance="questions and hypotheses are labelled CORE_GENERATED (formed from the Core's own state) or EXTERNAL_DESIGN (fixed by the "
                       "researcher: plan menu, families, value formula)")))
    print("registry written", OUT, "COLLISION" if collision else "NO_COLLISION")


if __name__ == "__main__":
    main()
