"""Write R013 registries (never overwrites an existing file): authority snapshot, seed allocation, execution contract,
pre-registered hypotheses, gradient path registration (NOT approved, NOT run), design log. python scripts_r013/make_registry_r013.py"""
import os, json, hashlib, glob
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
REG = os.path.join(REPO, "registry_r013"); AUTH = r"G:/내 드라이브/ProtoMind-Research/Authority"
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
prev = json.load(open(r"C:/Users/Home1/NOUS_R012/repo/registry_r012/AUTHORITY_SNAPSHOT_R012.json", encoding="utf-8"))["files_sha256"]
w("AUTHORITY_SNAPSHOT_R013.json", dict(utc="2026-12-01", read_only=True, files_sha256=files, unchanged_since_R012=(files == prev),
  official_gradient_state=dict(approved_new_training_paths=[], new_gradient="WAIT_AUTHORITY", current_execution="NO_TRAINING_ALL_STATE_READ_ONLY"),
  note="Official files read, never written. Charter P01-P18 has priority. R013 directive sec. 12: a new gradient path needs registration AND a separate "
       "user approval. R013 registers designs only (GRADIENT_PATH_REGISTRATION_R013) and runs none."))
w("SEED_ALLOCATION_R013.json", dict(study="NOUS-JEPA-FOUNDATION-013", range=[984001, 986999],
  collision_check="SEED_COLLISION_CHECK_R013.json: 3484 files, 2 decimal values in range, both SRPD W1 environment seeds (985152, 986030) -> EXCLUDED",
  excluded=[985152, 986030],
  blocks={"984001": "P0", "984011-984019": "development probes (EXCLUDED from experiments)",
          "984101-984112": "M: hidden-atom natural chains (main)", "984201-984212": "L2: R012-L style natural chains",
          "984301-984308": "N: no-common-structure chains (every life another universe, physics stream root*100+50+g)",
          "984401-984410": "R: revision / falsification propagation / injection chains",
          "984501-984512": "T: trust at small n (parent -> child), irrelevant parent physics stream root*100+50",
          "984601-984699": "optional extensions (nonlinear / fully forward), only if registered in a design-log addendum before launch",
          "984700-984999": "reserve", "985000-986999": "reserve (985152, 986030 excluded)"},
  derived_streams="life / episode / twin streams derive from a root as numpy SeedSequence entropy [root, k, ...] or root*100+g, root*10+k; not new roots",
  protected="no protected / confirmation seeds are used; R001-R012 DEV seeds are not reused"))
w("EXECUTION_CONTRACT_R013.json", dict(study="NOUS-JEPA-FOUNDATION-013 (independent DEV)", branch="research/nous-jepa-f013-meta-knowledge",
  base_commit="2b0ab30", budget=dict(total_cpu_h=24, job_cap_cpu_min=15, enforcement="runner13.py (R012 runner12 logic unchanged): Job Objects "
  "(OS per-process 1.05 cap, per-tree remaining budget, KILL_ON_JOB_CLOSE), LAUNCH reservation / END ledger incl. failed and killed jobs, soft cap 0.92, "
  "STOP file, code snapshot per run; probes metered by meter13.py",
  experiment_lines_cpu_h={"P0+probes": 1.5, "M (hidden-atom chains)": 5.5, "L2 (R012-L style chains)": 3.0, "N (no common structure)": 2.0,
                          "R (revision / injection)": 4.5, "T (trust at small n)": 3.5, "optional extensions": 2.0, "reserve": 2.0},
  planning="experiment line = expected CPU + workers x cap (open reservations count at cap; R012 D12-06); workers <= 8 on 16 logical CPUs"),
  allowed=["closed-form computation", "new architecture implementation (rkl3)", "small DEV experiments", "read-only use of R012 code (rkl2 frozen, imported)"],
  not_allowed_without_further_approval=["any gradient training run", "exceeding 24 CPU-h or an experiment line", "confirmatory experiments",
                                        "official branch merge", "official model / seed / frozen code / verdict / registry changes", "starting R014"],
  information_boundary="Core modules code/rkl3/* (and the imported frozen code/rkl2/*) never import worlds / evaluators / experiment code (P0 static scan); "
                       "EVALUATOR_ONLY: worlds13.py / worlds12.py (hidden mechanisms, true factors, concept audit, task novelty, formation)",
  statistics="unit = independent universe root or chain; per-unit log ratio, 95% t-interval; SUPPORT / SUPERIOR_SMALL / NONINFERIOR (margin 1.10) / INFERIOR / UNRESOLVED",
  reference_principle="ProtoMind Track A v1.5 lifecycle (immutable concept id, monotone revision, Hold before publishing, Live/Snapshot dependents, "
                      "dependent re-verification) used as a computational principle only (user addendum 2026-12-01); no Track A code"))
w("HYPOTHESES_PREREGISTERED_R013.json", dict(study="R013", registered_before="first experiment launch (dev probes on 984011/984012 only)",
  unit="chain or universe root; ratio = per-unit geometric mean of NMSE_y over the stated lives, arm / reference", hypotheses={
  "H13-1": "M (hidden atoms): kal / fresh over lives 1-5 SUPPORT, and kal / rkl2 over lives 1-5 SUPPORT (knowledge about knowledge accumulates where "
           "R012's flat library did not).",
  "H13-2": "M: kal (2 episodes per life) is NONINFERIOR to fresh_n4 (4 episodes per life) over lives 2-5 (the carried knowledge system is worth at least "
           "doubling each life's experience). Reported with the opposite direction if it fails.",
  "H13-3": "M content: kal / kal_rand over lives 1-5 SUPPORT; kal_rand / fresh is not SUPPORT (reach-matched random concepts with the same structure do "
           "not reproduce the gain).",
  "H13-4": "M schema (exploratory direction): kal / kal_flat over lives 1-5 < 1 (learned schema mass adds to concept content).",
  "H13-5": "M higher knowledge (EVALUATOR_ONLY audit): after life 5 the knowledge system holds active concepts matching >= 3 of the 4 true factors "
           "(delay, leak pole, resonance pair, resonance zero) in >= 9 of 12 chains, although no task ever exposes a primitive alone; every chain shows "
           ">= 1 restructuring event (refactor / shared factor / chunk / concept power / revision); false live revisions are reported (precision).",
  "H13-6": "M novel combinations: on tasks whose role-free combination never occurred in an earlier life (EVALUATOR_ONLY classification), "
           "kal / fresh over lives 1-5 SUPPORT (the schema transfers to unseen combinations, not only to repeats).",
  "H13-7": "L2 (R012-L design, new roots): kal / fresh over lives 1-5 SUPPORT and kal / rkl2 over lives 1-5 SUPPORT.",
  "H13-8": "N (no common structure): kal / fresh over lives 1-5 NONINFERIOR (no harm from forming / carrying concepts where nothing recurs).",
  "H13-9": "T trust at n = 1: kal_rand / kal_fresh NONINFERIOR (upper 95% bound < 1.10) while kal_know / kal_fresh SUPPORT; kal_rand_noincl / kal_fresh "
           "is worse than kal_rand / kal_fresh (inclusion prior is the mechanism); utilisation (targets using parent knowledge) of kal_know >= 50%.",
  "H13-10": "R revision: (a) in >= 6 of 10 chains the transport-delay change (lives 3-4) produces a revision hypothesis or promotion on a DELAY concept "
            "while resonance / leak concepts are not revised (locality); (b) lives 5-6 (back to the original physics): kal / kal_norev < 1 "
            "(SUPPORT or SUPERIOR_SMALL) with reactivation events in >= 5 chains; (c) lives 3-4: kal / fresh <= 1 (SUPPORT or SUPERIOR_SMALL).",
  "H13-11": "R injection: injected corrupted concepts (never confirmed) are retired within 2 lives in >= 8 of 10 chains and are used by admitted "
            "structures in <= 20% of injected-concept lives; kal_inj / kal over lives 1-3 NONINFERIOR."}))
w("GRADIENT_PATH_REGISTRATION_R013.json", dict(status="REGISTERED_NOT_APPROVED_NOT_RUN", paths={
  "G13-1": "competing neural learner at the same span (R012 G registration carried forward): selective state-space network (input-dependent diagonal "
           "A(u), B(u), readout) trained by Adam per life on that life's episodes only, CPU; arms fresh-init vs concept-initialised (A, B from concept "
           "words) on the M chains; same per-life experience",
  "G13-2": "neural schema: a small set encoder over stored concept words trained across lives to predict the next life's admitted words (amortised "
           "proposal); compared with the closed-form Dirichlet schema"},
  information_boundary="training episodes of the current life (G13-1) or the Core's own stored words (G13-2) only; test episodes for evaluation only",
  budget_if_approved_cpu_h=3.0, reason_not_run="R013 directive sec. 12 requires a separate approval; the closed-form learners answer H13-1..H13-11"))
w("R013_DESIGN_LOG.json", dict(entries=[
  dict(id="D13-01", what="RKL-3 core written (rkl3/: kse3 = rkl2 kse + spike-and-slab inclusion prior; algebra = factor words, Bayes-factor sharing, "
       "profile-Hessian uncertainty, concepts with immutable ids / monotone revisions / Hold-active-historical-retired; schema = learned generative "
       "grammar over concept words; core3 = word and abduction candidates, concept registration with pooling, life-end consolidation: refactoring, "
       "shared factors, delay powers, revision identification, chunks, trust state machine with propagation)", when="before P0"),
  dict(id="D13-02", what="dev probe 984011: only the two latents with the best storage-penalised score were distilled (inherited from RKL-2), so a "
       "high-gain source latent that is expensive to store as a kernel was never quantised; RKL-3 distils the top-2 by score AND the top-2 by net gain",
       when="before experiments"),
  dict(id="D13-03", what="dev probe 984011: nuisance factors (pole -0.11, zero -0.13) and false revisions. Abduction now prunes every new factor that "
       "does not pay its description (greedy MDL), proposes higher-order rational remainders (q, nz) in {(1,0),(2,0),(2,1),(3,1)}, ignores structureless "
       "roots |p| < 0.05; a revision hypothesis needs a recorded refutation (the old concept tried in place of the new factor on the same target loses "
       "> 3 nats) and no other confirmation of the old revision in that life; a Hold revision confirmed in the same life as the active one is split "
       "into a distinct concept", when="before experiments"),
  dict(id="D13-04", what="dev probe 984011: a spurious delay-4 concept absorbed the true delay 12 as its cube; a delay concept can only become the "
       "power of a smaller delay concept that carries at least as much evidence (conf)", when="before experiments"),
  dict(id="D13-05", what="identifiability note (EVALUATOR_ONLY observation in dev probe): in worlds12 physics the leak pole p in [0.75, 0.9] and the "
       "resonance zero rho cos(theta) in [0.65, 0.86] overlap, so K.R is close to a pole-zero cancellation; a single composite cannot identify both "
       "factors. Kept as a property of the test bed, reported in the audit", when="before experiments")]))
