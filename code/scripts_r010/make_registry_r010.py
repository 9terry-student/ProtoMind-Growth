"""R010 registries (written once; corrections go to *_ERRATUM.json / R010_DESIGN_LOG.json). Refuses to overwrite."""
import os, sys, json, hashlib, time
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE)); REG = os.path.join(REPO, "registry_r010")
AUTH = r"G:/내 드라이브/ProtoMind-Research/Authority"
utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write(name, obj):
    p = os.path.join(REG, name)
    if os.path.exists(p):
        print("exists, kept:", name); return
    s = json.dumps(obj, indent=1, ensure_ascii=False)
    open(p, "w", encoding="utf-8").write(s)
    open(p.replace(".json", ".sha256"), "w").write(hashlib.sha256(s.encode("utf-8")).hexdigest() + "  " + name + "\n")
    print("wrote", name)


sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
grad = json.load(open(os.path.join(AUTH, "GRADIENT_OWNERSHIP_REGISTRY.json"), encoding="utf-8"))
write("AUTHORITY_SNAPSHOT_R010.json", dict(
    utc=utc, read_only=True,
    files_sha256={f"Authority/{f}": sha(os.path.join(AUTH, f)) for f in sorted(os.listdir(AUTH)) if os.path.isfile(os.path.join(AUTH, f))},
    official_gradient_state=dict(approved_new_training_paths=grad.get("approved_new_training_paths"), new_gradient=grad.get("new_gradient"),
                                 current_execution=grad.get("current_execution")),
    unchanged_since_R008=True,
    note="Official files read, never written. Charter P01-P18 has priority. new_gradient=WAIT_AUTHORITY: the R010 directive "
         "(sec. 10) requires registration AND separate user approval before any gradient run; this study registers locally and asks."))

write("SEED_ALLOCATION_R010.json", dict(
    study="NOUS-JEPA-FOUNDATION-010", range=[975001, 977999], collision_check="SEED_COLLISION_CHECK_R010.json (PASS, 3742 files, 0 hits)",
    blocks={"975001-975099": "P0 checks and development probes (975001-975004 used)",
            "975101-975199": "X0 joint-objective decomposition (comp8 975101-975108, comp8h 975111-975116)",
            "975201-975399": "A/B integrated architecture (comp8h 975201-975208, tw 975211-975218)",
            "975401-975599": "C cost-aware operation units",
            "975601-975799": "D temporal state (OMEGA packet families)",
            "975801-976199": "E multi-life accumulation",
            "976201-976599": "F autonomous inquiry",
            "976601-976999": "gradient arms (only after user approval)",
            "977000-977999": "reserve"},
    protected="no protected / confirmation seeds used; R009 seeds 972001-974999 untouched", utc=utc))

write("EXECUTION_CONTRACT_R010.json", dict(
    study="NOUS-JEPA-FOUNDATION-010 (independent DEV)", branch="research/nous-jepa-f010-integrated-learning", base_commit="5df72de",
    budget=dict(total_cpu_h=30, job_cap_cpu_min=20, enforcement="runner10.py (reservation, soft cap 0.92, hard kill, ledger incl. failures)",
                experiment_lines_cpu_h={"P0+probes": 1.5, "X0": 2.5, "AB": 7.0, "C": 3.5, "D": 1.5, "E": 4.0, "F": 3.0,
                                        "gradient (if approved)": 4.0, "reserve": 3.0}),
    allowed=["closed-form computation", "new architecture implementation", "small DEV experiments", "read-only inheritance of R008/R009/ASTRA/OMEGA code"],
    not_allowed_without_further_approval=["any gradient training run", "exceeding 30 CPU-h", "confirmatory experiments", "official branch merge",
                                          "official model / seed / frozen code / verdict / registry changes", "starting R011"],
    information_boundary="Core modules code/rkl/* never import worlds or evaluators (P0 static scan); EVALUATOR_ONLY: worlds10.py, kcg.worlds8, "
                         "structure_match, functional formation; evaluator answers never used as Core signals",
    statistics="unit = independent root; paired per-root log ratio, 95% t-interval; labels SUPPORT/SUPERIOR_SMALL/NONINFERIOR/INFERIOR/UNRESOLVED (R009 stats9)",
    utc=utc))

write("GRADIENT_PATH_REGISTRATION_R010.json", dict(
    path_id="NOUS-JEPA-F010-RKL-GRADIENT", applies_to_study="NOUS-JEPA-FOUNDATION-010",
    official_state_observed=dict(new_gradient=grad.get("new_gradient"), approved_new_training_paths=grad.get("approved_new_training_paths")),
    status="REGISTERED_BEFORE_EXECUTION (R010-local) -- AWAITING SEPARATE USER APPROVAL; nothing runs before approval",
    gradient_modules={
        "rkl.grad.ResidualGRULatent": dict(purpose="gradient latent channel inside RKL-0: small GRU (hidden 8) over [obs, action one-hot, current "
                                                   "knowledge item values] trained to predict the residual of ONE target given the current design "
                                                   "(knowledge-conditioned residual JEPA); admitted by the same out-of-fold code-length rule as the "
                                                   "closed-form latent; then distilled (regression of the hidden state on candidate expressions)",
                                           owner="RKL-0 Core (this study only)", objective="MSE of residual (Core's own prediction error); no evaluator signal",
                                           inputs="public observations, actions, Core items; never hidden states or test data"),
        "rkl.grad.GRUWorldModel": dict(purpose="strong direct recurrent baseline: GRU (hidden 32) predicting all next observations from obs+action history",
                                       owner="baseline only", objective="one-step MSE on training episodes")},
    budget=dict(max_optimizer_steps_per_fit=800, optimizer="Adam lr 1e-2, full-batch over training episodes", early_stop="2-fold episode validation, patience 80 steps",
                max_fits_per_life=16, total_gradient_cpu_h_max=4.0, per_job_cap_cpu_min=20, threads=1,
                comparison="GRU baseline and closed-form arms evaluated on the same roots / test sets"),
    stop_rules=["non-finite loss -> stop that fit, record NONFINITE", "validation no improvement for patience -> EARLY_STOP",
                "gradient ledger above 4.0 CPU-h -> no new gradient jobs (EXP budget line)", "per-job soft cap 0.92 x 20 min saves state, hard kill at 20 min"],
    checkpoints="model state_dict + optimizer state saved per fit under runs_r010/<exp>/ckpt/ (zipped to Drive)",
    not_in_scope=["official ASTRA/OMEGA training paths or weights", "protected seeds", "official registry changes", "confirmation verdicts"], utc=utc))

write("HYPOTHESES_PREREGISTERED_R010.json", dict(
    study="NOUS-JEPA-FOUNDATION-010", utc=utc, note="DEV hypotheses; ratio < 1 = improvement; registered before the corresponding runs finished",
    hypotheses={
        "H10-X0": "R008/R009 joint failure decomposes: capacity (jd3->jd24), definition (jd24->jl24), pooled scoring (jl24->pt); the R009 "
                  "attribution 'joint objective alone' holds only if the pooled-scoring contrast carries the effect",
        "H10-1": "A: RKL-0 beats CPS-0 where the grammar is insufficient (comp8h, tw): NMSE_y rkl/cps0 SUPPORT at ne 64 and 16",
        "H10-2": "A: Core-created operators replace human temporal primitives on tw: rkl/cps0T NONINFERIOR or better",
        "H10-3": "A: RKL-0 beats the direct ridge learner on the same lift at small n (ne 8, 16)",
        "H10-4": "B: existing knowledge is the basis of new representations: rkl vs rkl_raw better functional formation of deep hidden quantities "
                 "(gen3, gen4, hidprod) and NMSE",
        "H10-5": "B: explicit (distilled) knowledge >= continuous latents: rkl vs rkl_nod NONINFERIOR at 64, better at small n",
        "H10-6": "insufficiency trigger is selective: latent growth is admitted where generating structure is outside the grammar, rarely where it is inside",
        "H10-7": "C: cost-aware units keep the small-unit formation gain and remove the large-unit CPU tail (no job > 20 min)",
        "H10-8": "D: RKL-0 temporal formation on OMEGA packet families vs R008 TT / Compact / CPS-0",
        "H10-9": "E: knowledge carried across lives (created operators, units) improves later-life sample efficiency vs fresh lives, "
                 "with parent cost included",
        "H10-10": "F: insufficiency/discrimination-driven inquiry vs uniform and diversity policies, target distribution and selected experience separated"}))
