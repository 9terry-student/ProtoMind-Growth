"""Write R011 registries (never overwrites an existing file): authority snapshot, seed allocation, execution contract,
pre-registered hypotheses, gradient path registration (NOT approved), design log. python scripts_r011/make_registry_r011.py"""
import os, json, hashlib, glob
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
REG = os.path.join(REPO, "registry_r011"); AUTH = r"G:/내 드라이브/ProtoMind-Research/Authority"
os.makedirs(REG, exist_ok=True)


def w(name, obj):
    p = os.path.join(REG, name)
    if os.path.exists(p):
        print("exists, kept:", name); return
    s = json.dumps(obj, indent=1, ensure_ascii=False)
    open(p, "w", encoding="utf-8").write(s)
    open(p.replace(".json", ".sha256"), "w").write(hashlib.sha256(s.encode("utf-8")).hexdigest() + "  " + name + "\n")
    print("wrote", name)


files = {("Authority/" + os.path.basename(f)): hashlib.sha256(open(f, "rb").read()).hexdigest() for f in sorted(glob.glob(AUTH + "/*"))}
prev = json.load(open(r"C:/Users/Home1/NOUS_R010/repo/registry_r010/AUTHORITY_SNAPSHOT_R010.json", encoding="utf-8"))["files_sha256"]
w("AUTHORITY_SNAPSHOT_R011.json", dict(utc="2026-12-01", read_only=True, files_sha256=files, unchanged_since_R010=(files == prev),
  official_gradient_state=dict(approved_new_training_paths=[], new_gradient="WAIT_AUTHORITY", current_execution="NO_TRAINING_ALL_STATE_READ_ONLY"),
  note="Official files read, never written. Charter P01-P18 has priority. R011 directive sec. 8: a new gradient path needs the latest authority check, "
       "registration AND separate user approval; R010's approval does not carry over. R011 registers a design only (GRADIENT_PATH_REGISTRATION_R011) and runs none."))
w("SEED_ALLOCATION_R011.json", dict(study="NOUS-JEPA-FOUNDATION-011", range=[978001, 980999],
  collision_check="SEED_COLLISION_CHECK_R011.json (PASS, 2539 files, 0 hits)",
  blocks={"978001-978099": "P0 checks and development probes (978001 P0; 978011 lw and 978012 sw dev probes: EXCLUDED from experiments)",
          "978101-978199": "OM: OMEGA v4.2 packet families (input-boundary diagnostic + RKL-1), roots 978101-978108",
          "978201-978299": "AB: LongWorld11 roots 978201-978208, SelWorld11 roots 978211-978218",
          "978301-978699": "E: multi-life chains (same-family and changed-world)",
          "978701-978899": "F: inquiry for representation formation (if run)",
          "978900-978999": "gradient arms (only after a separate user approval; none planned)",
          "979000-980999": "reserve"},
  protected="no protected / confirmation seeds are used; R001-R010 DEV seeds are not reused"))
w("EXECUTION_CONTRACT_R011.json", dict(study="NOUS-JEPA-FOUNDATION-011 (independent DEV)", branch="research/nous-jepa-f011-recursive-representation",
  base_commit="3a92de9", budget=dict(total_cpu_h=24, job_cap_cpu_min=20, enforcement="runner11.py: Job Objects (OS per-process 1.05 cap, per-tree remaining budget, "
  "KILL_ON_JOB_CLOSE), LAUNCH reservation / END ledger, soft cap 0.92, STOP file, code snapshot per run",
  experiment_lines_cpu_h={"P0+probes": 1.5, "OM (OMEGA packets)": 1.5, "AB (lw, sw)": 9.0, "E (multi-life)": 5.0, "F (inquiry, optional)": 2.5, "reserve": 4.5}),
  allowed=["closed-form computation", "new architecture implementation (rkl1)", "small DEV experiments", "read-only inheritance of R008-R010 / OMEGA code"],
  not_allowed_without_further_approval=["any gradient training run (new path needs registration + separate approval)", "exceeding 24 CPU-h",
                                        "confirmatory experiments", "official branch merge", "official model / seed / frozen code / verdict / registry changes", "starting R012"],
  information_boundary="Core modules code/rkl1/* never import worlds / evaluators (P0 static scan); EVALUATOR_ONLY: worlds11.py, worlds10.py, functional formation, OMEGA hidden signals",
  statistics="unit = independent root or chain; per-unit log ratio, 95% t-interval; SUPPORT / SUPERIOR_SMALL / NONINFERIOR (margin 1.10) / INFERIOR / UNRESOLVED"))
w("HYPOTHESES_PREREGISTERED_R011.json", dict(study="R011", registered_before="first experiment launch", hypotheses={
  "H11-1": "OMEGA input diagnostic: adding the public validity mask to RKL-0 (no new representation family) recovers part of the delay/variable/integrator gap to R008 TT; "
           "the remainder needs a non-LTI (selective / pole-1) state. Reported per family, rkl0m / rkl0 and rkl1 / rkl0m.",
  "H11-2": "Selective state (A): on SelWorld11 RKL-1 beats RKL-1 without SEL blocks (nosel) on NMSE_y at ne 16 and 32, and forms latch / charge / count (|corr| >= 0.95) in >= 6/8 roots; "
           "on OMEGA delay / variable / integrator RKL-1 beats RKL-0+mask.",
  "H11-3": "Knowledge-generated basis (B): on LongWorld11 RKL-1 beats the same Core with the base lift only (fixed) and with random-twin library kernels in the lift (rand) on NMSE_y; "
           "long delay formation (corr >= 0.95) RKL-1 >= 6/8 roots vs fixed <= 2/8; formed long-delay operators have library parents (lineage).",
  "H11-4": "Sequential unification (D): RKL-1 (forward-validated code for every move, cross-fitted latent columns) is NONINFERIOR or better than the same Core with the RKL-0 criterion mixture (mix) on NMSE_y; "
           "fewer latent admissions on OMEGA markov / impossible.",
  "H11-5": "Strong direct learner: RKL-1 beats ridge on a large human lift (lags 0-23, exp, all selective columns) at ne <= 16 on lw and sw.",
  "H11-6": "Multi-life (E): with few episodes per life on LongWorld11 chains, carrying the library + learned prior beats fresh lives (lives 1-3 NMSE_y); carry with a uniform prior and a random library do not; "
           "in changed-world chains carry is NONINFERIOR to fresh.",
  "H11-7": "RKL-0 is beaten by RKL-1 on lw and sw (the integrated architecture improves on R010)."}))
w("GRADIENT_PATH_REGISTRATION_R011.json", dict(status="REGISTERED_NOT_APPROVED_NOT_RUN",
  design="selective-SSM latent learned by gradient (input-dependent poles p(u) = sigmoid(w.u), write gate, readout) on the residual of the Core's design, "
         "cross-fitted, then distilled into rkl1 selective / rational operators; compared with the closed-form SEL basis",
  reason_not_run="R011 directive sec. 8 requires a separate user approval for any new gradient path; closed-form SEL blocks already cover the tested state families",
  budget_if_approved_cpu_h=3.0))
w("R011_DESIGN_LOG.json", dict(entries=[
  dict(id="D11-01", what="RKL-1 core written (knowledge-generated lift, SEL blocks, prequential code for all moves, library prior)", when="before P0"),
  dict(id="D11-02", what="P0 PASS 14/14 (tolerances cover ridge parameterisation 1e-5 nats)", when="after P0"),
  dict(id="D11-03", what="dev probes on roots 978011 (lw) / 978012 (sw) only: added MDL restructure move; latent channels enter later decisions as cross-fitted "
       "(leave-one-block-out) columns; distillation tries the ungated form, a beam of the top-4 screened blocks, and ranks each SEL column by its own sequential gain. "
       "Root cause (after 3 failed repairs): in a collinear 16-column SEL block the ridge weight sits on reset-sum columns; the true latch column was never tried.",
       when="before any experiment launch; probe roots excluded from experiments")]))
