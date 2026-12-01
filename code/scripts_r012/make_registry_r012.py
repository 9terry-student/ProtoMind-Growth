"""Write R012 registries (never overwrites an existing file): authority snapshot, seed allocation, execution contract,
pre-registered hypotheses, gradient path registration (NOT approved, NOT run), design log. python scripts_r012/make_registry_r012.py"""
import os, json, hashlib, glob
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
REG = os.path.join(REPO, "registry_r012"); AUTH = r"G:/내 드라이브/ProtoMind-Research/Authority"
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
prev = json.load(open(r"C:/Users/Home1/NOUS_R011/repo/registry_r011/AUTHORITY_SNAPSHOT_R011.json", encoding="utf-8"))["files_sha256"]
w("AUTHORITY_SNAPSHOT_R012.json", dict(utc="2026-12-01", read_only=True, files_sha256=files, unchanged_since_R011=(files == prev),
  official_gradient_state=dict(approved_new_training_paths=[], new_gradient="WAIT_AUTHORITY", current_execution="NO_TRAINING_ALL_STATE_READ_ONLY"),
  note="Official files read, never written. Charter P01-P18 has priority. R012 directive sec. 12: a new gradient path needs registration AND a separate "
       "user approval; R010 approval and R011 registration do not carry over. R012 registers a design only (GRADIENT_PATH_REGISTRATION_R012) and runs none."))
w("SEED_ALLOCATION_R012.json", dict(study="NOUS-JEPA-FOUNDATION-012", range=[981001, 983999],
  collision_check="SEED_COLLISION_CHECK_R012.json (PASS, 2979 files, 0 hits)",
  blocks={"981001-981099": "P0 (981001) and development probes 981011-981019 (EXCLUDED from experiments)",
          "981101-981199": "K: content discrimination, universes 981101-981112 (+ irrelevant-physics universes root+50)",
          "981201-981299": "Q: quantisation / exactness under continuous truths and noise",
          "981301-981499": "L: multi-life chains (same universe; universe switch)",
          "981501-981599": "F: inquiry (optional)",
          "981600-981699": "gradient arms (only after a separate user approval; none planned)",
          "981700-983999": "reserve"},
  derived_streams="life / episode streams are derived from a root as numpy SeedSequence entropy [root, k, ...] or root*10+k; they are not new roots",
  protected="no protected / confirmation seeds are used; R001-R011 DEV seeds are not reused"))
w("EXECUTION_CONTRACT_R012.json", dict(study="NOUS-JEPA-FOUNDATION-012 (independent DEV)", branch="research/nous-jepa-f012-generative-learning",
  base_commit="b20e4d6", budget=dict(total_cpu_h=24, job_cap_cpu_min=20, enforcement="runner12.py (logic of R011 runner11 unchanged): Job Objects "
  "(OS per-process 1.05 cap, per-tree remaining budget, KILL_ON_JOB_CLOSE), LAUNCH reservation / END ledger incl. failed and killed jobs, soft cap 0.92, "
  "STOP file, code snapshot per run; probes metered by meter12.py",
  experiment_lines_cpu_h={"P0+probes+R011 sec.9 check": 1.5, "K (content discrimination)": 6.0, "Q (quantisation)": 2.0, "L (multi-life)": 6.0,
                          "F (inquiry, optional)": 2.5, "reserve": 6.0},
  planning="per-job CPU measured under parallel load (R011 lesson: about 2x CPU-time inflation at full hyperthread load); workers <= 8 on 16 logical CPUs"),
  allowed=["closed-form computation", "new architecture implementation (rkl2)", "small DEV experiments", "read-only use of R011 code and snapshots"],
  not_allowed_without_further_approval=["any gradient training run", "exceeding 24 CPU-h or an experiment line", "confirmatory experiments",
                                        "official branch merge", "official model / seed / frozen code / verdict / registry changes", "starting R013"],
  information_boundary="Core modules code/rkl2/* never import worlds / evaluators / experiment code (P0 static scan); EVALUATOR_ONLY: worlds12.py "
                       "(hidden mechanism signals, physics kernels, mechanism-to-module matching used for ablation and formation)",
  statistics="unit = independent universe root or chain; per-unit log ratio, 95% t-interval; SUPPORT / SUPERIOR_SMALL / NONINFERIOR (margin 1.10) / INFERIOR / UNRESOLVED"))
w("HYPOTHESES_PREREGISTERED_R012.json", dict(study="R012", registered_before="first K launch (probes on 981011/981012 only)", hypotheses={
  "H12-1": "Content -> sample efficiency at fixed span: in child lives with n in {1, 2} episodes, know beats fresh (same Core, empty library, same span and "
           "gate range) and rand (reach-matched random twins of the parent operators) on NMSE_y (per-root log ratio SUPPORT); the advantage shrinks with n "
           "and know vs fresh at n = 32 is within the 1.10 margin or UNRESOLVED (content acts on the cost of learning, not on expressivity).",
  "H12-2": "Specificity: ablating the parent operator implementing D raises child NMSE on y3 (D.D), y4 (R.D), y6 (latch with delayed gate); R on y4, y5; "
           "K on y5; latch on y6; targets not containing the ablated mechanism are not affected (ratio CI covers 1 or within margin).",
  "H12-3": "Corrupted content (delay +-2, pole angle x(1 +- 0.25), leak +-0.08, latch -> (0.9, 0)) is refused: corrupt is NONINFERIOR to fresh and worse than know at n <= 2.",
  "H12-4": "Exactness (C): a parent library formed WITHOUT quantisation (approximate FIR operators) gives a smaller child advantage than the exact library, "
           "largest on the knowledge -> gate -> state target y6 (approximate delays cannot generate a binary gate).",
  "H12-5": "Paths: removing the KSE knowledge prior (structural proposals kept) loses part of the n = 1 advantage on y3-y5; removing knowledge gates costs only "
           "description on y6 (small); removing child quantisation (snap) keeps most of the accuracy (prior) but forms no explicit composite operators.",
  "H12-6": "No negative transfer: with irrelevant physics (another universe) know is NONINFERIOR to fresh; with partially shared physics (delta + 2) know >= fresh.",
  "H12-7": "The wide fixed model (evidence-regularised FIR 48 on every source jointly) is worse than fresh RKL-2 at n <= 4 on y3-y5.",
  "H12-8": "Multi-life (L): over chains of 5 lives (2 episodes each, random depth 1-3 tasks of the same physics) carrying the library lowers NMSE_y in lives 2-5 "
           "and total CPU vs fresh lives; a random reach-matched library does not; after a universe switch carry is NONINFERIOR to fresh.",
  "H12-9": "Quantisation (Q): storage-aware MDL snaps operators to exact structure when the truth is exact and keeps continuous / structured representations "
           "when the truth is a smooth kernel or the data do not identify it; false exact snaps are rare (< 20 % of lives)."}))
w("GRADIENT_PATH_REGISTRATION_R012.json", dict(status="REGISTERED_NOT_APPROVED_NOT_RUN",
  design="competing neural learner at the same span: a selective state-space network (input-dependent diagonal A(u), B(u), readout) trained by Adam per child "
         "life on the child episodes only, CPU, early stop on the last block; variant: A, B initialised from library operators (knowledge-initialised gradient path). "
         "Compared with RKL-2 know / fresh on the K child tasks at n in {1, 2, 4}.",
  information_boundary="child training episodes only; test episodes for evaluation only; no evaluator signal in training",
  budget_if_approved_cpu_h=2.0, stop="max 400 steps or no improvement on the held-out last block for 40 steps",
  reason_not_run="R012 directive sec. 12 requires a separate approval; the closed-form same-span learners already answer H12-1..H12-7"))
w("R012_DESIGN_LOG.json", dict(entries=[
  dict(id="D12-01", what="RKL-2 core written: KSE (knowledge-shaped evidence on a fixed FIR span, generic iso/TC prior + SBL over knowledge directions), "
       "time-ordered sequential code (hyperparameters, active knowledge set and weights from earlier blocks only), knowledge-generated gates, "
       "quantisation candidates (reuse / compose / shift-edit / delay / rational / SEL grid / refined), evaluator-local forward values (uid)", when="before P0"),
  dict(id="D12-02", what="dev probes 981011/981012 only: (a) block-0 rows of a forward latent column were 0, which corrupted the forward readout (SSE 40 vs 0.9): "
       "block 0 now gets its own fit (never a predicted block); (b) rational distillation: Prony init + pole refinement on the data; (c) storage-aware MDL: "
       "a latent stored as knowledge pays 1/2 d_eff log n (d_eff from the evidence fit) because a future life must store it without this life's data; exact / "
       "structured forms pay their own description; (d) working representation: when no stored form compresses, a latent with positive sequential gain is "
       "used for prediction but not stored as knowledge; (e) structural proposals decoupled from the KSE prior (cosine proposals when the prior is off)",
       when="before any experiment launch; probe roots excluded")]))
