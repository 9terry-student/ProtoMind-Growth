# FKC-036 Local Working Rules

- **Objective:** Establish and validate a minimal, coherent, versioned **Autonomous Knowledge Expansion Core** (`protomind_core v1.0.0`) inside pure `{S, K}` combinatory logic, backed by a **3-valued structural and semantic verifier** (`PROVED`, `REFUTED`, `UNRESOLVED`).
- **Standing Preservation Authorization:** Permanently authorized by the FKC-036 directive — automatically commit, push to `origin`, mirror to Google Drive (`G:\내 드라이브\ProtoMind-Archive\protomind_fkc_036_<sha>`), upload `FKC-036_FINAL_<sha>_SHA256SUMS.txt` via Drive API (`qazwdx2929@gmail.com`), and re-read-verify upon completion of confirmatory run, regressions, blind review, and documentation.
- **Preservation:** Never modify `FKC-001` through `FKC-035` (including finalized `FKC-035` commit `83cbeb85bec653955a47a689f8d2f8d0055d8931`, frozen code `6a26484f81026562682ab2de8e952c994f858476`, `fkc035/results/run.zip` SHA-256 `3d87019c1ea3f6f0229a51a86d16c52b695065936630e3f3f9e89b1e9d6cf37b`, all verdicts, and M1/M2 disclosures). Report the `FKC-035` M1 re-audit separately without altering `FKC-035`.
- **No Heterogeneous Knowledge Fusion:** Untyped pure `{S, K}` is the primary foundation for `protomind_core v1.0.0`. `IPC(→)` (`E3`) is retained strictly as an independent reference experiment with zero cross-world fusion.
- **Architectural Isolation & Provenance:**
  - `protomind_core/` imports **zero** `fkc*` modules and contains **zero** evaluator panels or target identities.
  - `protomind_core/verifier.py` imports **only** Python stdlib (`enum`, `json`) — zero imports from `sk_engine.py`, `core.py`, or any `fkc*` module.
  - `HUMAN_SPECIFIED_PRIOR`: `{K, S}`, binary application, demand-driven normal-order `λβη` reduction, compiled DAG dependency tracker, uniform stack explorer (and optional hindsight table for ablation), intrinsic `compact_rel` selector, `d×d` law schemas, lossless backward subsumption, and 3-valued/structural verifier rules.
  - `PROTOMIND_CORE_GENERATED`: self-generated stack rollouts, novel canonical combinators, alternative construction histories, promoted tool DAGs, strict `d×d` equational laws (`T_min`), and explicit contextual `RewriteTrace` proofs.
  - `EVALUATOR_ONLY`: `U_core`, `U_ext`, `U_hard`, `U5_a3`, `RawSK_{<=7}`, typability split (`230`/`120`), `RawIPC_{<=7}`, `IPC_HARD_NS`, `IPC_BENCH_NS`, `CLASSIC_20` labels. Read strictly post-hoc in `fkc036/run.py`, never exposed to `protomind_core`.
- **Objective vs. Hypothesis Separation:** Expansion, consolidation, reorganization, and saturation are all valid developmental outcomes. Continuous indefinite growth, theoretical unification, and learner self-improvement are NOT mandatory outcomes.
- **Remediation of FKC-035 Disclosures:**
  1. `M1`: Explicit 3-valued verification (`PROVED`, `REFUTED`, `UNRESOLVED`); timeouts never become `REFUTED`; sound contextual `RewriteTrace` verification proves equational steps even inside non-normalizing expressions.
  2. `M2`: Pure allocation-budget stopping rule with zero episode-count cap plus explicit consecutive-cache-hit stall rollover (`20,000` consecutive cached episodes roll unused budget into subsequent periods); strict allocation parity verified (`|Δ allocs| <= 2,400`).
  3. Real executable negative controls (corrupted `IPC` lemma fed into `verify_ipc_lemma_library`, corrupted de Bruijn open law, 6 corrupted structural rewrite trace classes, 2 diverging boundary terms, 2 diverging contextual rewrites).
  4. Non-zero nontrivial primitive baseline (`PRIM_ONLY_H15`) for external solver transfer alongside `WITH_RAND_TOOLS`, counting strictly newly composed combinators.
  5. Strict non-subsumption for `IPC(→)` `mg_beyond_raw7`.
  6. True full-bank ground substitution (including intermediate bank DAG nodes, not just stack terminals).
  7. `fkc036/verify.py` implements its own independent Wilcoxon function (not imported from `run.py`).
  8. Strict RFC 8259 JSON (`allow_nan=False`), `n = 7` fresh prime seeds `[36107, 36109, 36131, 36137, 36151, 36161, 36187]`, excluded pilot `36001`.
- **Non-retroactive freeze:** Lock `registry/*.json` and `REGISTRATION_SHA256SUMS` before authoring `protomind_core/*.py` or `fkc036/{run,verify}.py`. Freeze all code (`code_or_registry_dirty: false`) before the single confirmatory run.
- **Compute:** `CPU_ONLY_ZERO_GRADIENT` (`0` GPU, `0` gradients, `0` paid cloud compute).
