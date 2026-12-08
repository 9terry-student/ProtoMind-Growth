# FKC-035 Independent Blind Review Record

- **Reviewer agent:** `fkc035-blind-review` (read-only adversarial `reviewer`, task `task_agent_mxese5nj_6`, closed cleanly)
- **Completed:** `2026-12-08 23:33 KST`
- **Overall verdict:** **`PASS_WITH_DISCLOSURES`** (**CRITICAL:** `0`, **MAJOR:** `2`, **MINOR:** `5`, **DISCLOSURE:** `8`)
- **Branch / registration commit / frozen code commit:** `research/protomind-fkc-035-autonomous-knowledge-expansion` / `b0355e7b616db162aaafd2710e4fdf18407834db` / `6a26484f81026562682ab2de8e952c994f858476` (`code_or_registry_dirty: false`)
- **Parent reference (verified unmodified):** `FKC-034` `46b2d16382e6f200e9437c6997111847cb4c1317`, `fkc034/results/run.zip` SHA-256 `be36b0185ff55458b9865c377f4629c56b668f56bf22f84dfb3d4ffbdeb195d0`
- **Archive hashes verified independently:**
  - `3d87019c1ea3f6f0229a51a86d16c52b695065936630e3f3f9e89b1e9d6cf37b  run.zip` (`143,663` bytes; `e1.json` `601,908` B, `e2.json` `388,266` B, `e3.json` `808,716` B)
  - `1111de5e14186f90f36e8762424bbc3bbf67bd8c0ccf29ba0e4f753bcec4b8df  summary.json` (`17,338` bytes)
- **Registry hashes verified byte-identical to `b0355e7` blobs:**
  - `e7983ec20ee5769ba90aeb857066efc7719a3ad27c47b8fca7f566a0a3b6b531  E1_IPC_STACK_EXPANSION.json`
  - `89b37da6556b0045a4814c3d35dcef123af2f3e25dc3d36f876d46b6b4420b56  E2_UNTYPED_SK_EXPANSION.json`
  - `3ac7e5066fd1d7509e0bb1b7c5169dcd162adf36f8d01302b7909558996762b1  E3_DXD_LAWS_AND_TRANSFER.json`
  - `f7b1ed905537a71f6ddf0a2b225d8fec4c818bcb82e9fa8aef3d5173c6034809  REGISTRATION_SHA256SUMS`
- **Prior-phase boundary:** `git diff --stat 46b2d16 6a26484` touches only `13` files under `fkc035/` (`4,141` insertions). All `11` entries in `code_sha256` match frozen blobs and the working tree.

---

## Independent Verification & Replay Evidence

1. **Verifier isolation:** `fkc035/indep_verify.py` imports **only** Python stdlib `json` (zero `fkc*` imports).
2. **IPC(→) proof replay (`E1`):** Robinson unification with occurs check in matching Modus Ponens order. All `1,176` extracted lemmas replayed from primitive-only `{K, S, MP}` token sequences with `0` failures. Re-ran `7` arms × `7` seeds of `E1`; every archived `mg_beyond_raw7` count reproduced identically.
3. **de Bruijn `λβη` normalizer (`E2` & `E3a`):** Standard shift/substitution, normal-order reduction, `η`-contraction with free-variable check; sound (incomplete only via step timeouts, counted as failures). Re-verified all `1,812` DAG nodes (`0` failures) and all `3,346` `T_min` laws (`0` failures, `0` primitive `K`/`S` atoms).
4. **Typability check:** Independent Hindley–Milner type inference agrees with the engine on all `375` `u_ext` keys; `u_hard` (`350`) splits `230` simply typable / `120` simply untypable as registered.
5. **Information boundary audit:** Evaluator panels are read only during post-extraction logging (`ipc_stack.py:650`). Evaluator-only fields in `E2` are computed after selection (`sk_stack.py:358`). `dxd_theory.py` receives no evaluator panels. **Zero leakage found.**
6. **Registry conformance & Wilcoxon:** All `45` registered checks and thresholds match `run.py:147-475` and `verify.py`. Hand-checked exact Wilcoxon values (`p = 8/128 = 0.0625` for `H2c u_hard`; `p = 2/128 = 0.015625` for `H1c` vs `RAND_LEMMA`) match `summary.json`. All `9` frozen verdicts match the archived data.
7. **Post-hoc `E2` single-arm replay (verification worker `fkc035-verify-exec`):** Re-ran `SK_COMPACT_REL` seed `35107` in memory; `final` block and `exec_allocs` matched the frozen archive identically.

---

## Findings by Severity

### CRITICAL (Fabrication / Leakage / Unsound Law / Prior-Phase Tamper)
- **None.**

### MAJOR (2 items)

- **M1 — `E3c` `lhs_timeout` (seeds `35111` and `35153`): sound laws, sound-but-incomplete verifier, flawed corpus/verification protocol.**
  - Both failing pairs apply independently verified, sound `weak` `T_min` laws:
    - **Seed `35111`:** `(L8/M[a=1] (L10/T[a=2] x0)) -> (L8/M[a=1] x0)` (`L8 = λx.xx`, `L10 = T = λab.ba`) applied to `((L8 (L10 L11)) x0) -> ((L8 L11) x0)` with `L11 = λx.xxx`. Since `L11 L11 -> L11 L11 L11 -> …`, the expression has **no head normal form**.
    - **Seed `35153`:** `((L10/T[a=2] x0) (L4/e79[a=1] x1)) -> ((L4/e79[a=1] x1) x0)` applied to `(((L10 L20) (L4 L1)) (x1 L1)) -> (((L4 L1) L20) (x1 L1))`.
  - Independent tests up to `200,000` steps (`lhs_timeout`) and `10^6` steps / recursion limit `60,000` (`RecursionError` at `≈60k` and `≈210k` steps on both sides of both pairs) confirm non-normalization — no step-limit increase resolves them.
  - **Root cause:** Random corpus generation (`dxd_theory.py:607-610`) permits self-applying lemmas without checking normalizability, while verification (`indep_verify.py:330`, `:455`; `run.py:578`) compares only normal forms instead of checking structural single-step soundness (verified law instance applied in context).
  - **Consequences:**
    1. Only `19 / 21` (`90.5%`) simplified pairs complete normal-form checking (below the registered `"100%"` requirement at `E3_DXD_LAWS_AND_TRANSFER.json:62`).
    2. Timeouts are tallied under `indep_simplification_mismatches` (`run.py:470`) and printed as `FAIL: - E3c simplification semantic failures: 2` (`verify.py:335-336`), causing frozen `python -u -m fkc035.verify fkc035/results` to exit `1` (the sole verifier error).
    3. `H3c` verdict (`NOT_SUPPORTED`) is **unaffected**: it independently fails both simplified-count thresholds (`1–6 / 250 < 25` and `< 20` vs shuffled null).

- **M2 — `H2a` control (`SK_NO_REUSE_LONG`) did not receive matched `exec_allocs` budget.**
  - `SK_NO_REUSE_LONG` hit the `2,500`-episode-per-generation cap (`sk_stack.py:112`, `:224`) in all `6` generations (`15,000` total episodes), consuming only `217,291–270,804` `exec_allocs` (`36.2–45.1%` of `600k`) compared with `598,815–599,965` for expanding arms.
  - The stopping rule was pre-registered (`E2_UNTYPED_SK_EXPANSION.json:23`), but the `H2a` description (`:67`) calls it `"matched-budget"`. Note it also ran `~254.6k` stack steps vs `51k–61k` for `SK_COMPACT_REL`.
  - **Follow-up resolution (post-hoc diagnostic by `fkc035-verify-exec`, scratch only, `max_eps_per_gen = 10^9`):** At full `598,806–599,259` `exec_allocs` (`62,924–79,433` episodes, `1.07M–1.35M` stack steps), `SK_NO_REUSE_LONG` improves from `u_hard = [5, 4, 4, 4, 4, 4, 4]` to `[10, 9, 10, 8, 9, 9, 10]`. Frozen `SK_COMPACT_REL` (`[19, 23, 24, 23, 19, 22, 19]`) still exceeds it by **`[9, 14, 14, 15, 10, 13, 9]`** (median `13`, `7/7 >= 5`, exact one-sided Wilcoxon `p = 0.0078125`, `W+ = 28.0`). Thus `H2a`'s margin survives, while the frozen discrepancy remains disclosed.

### MINOR (5 items)

1. **`IPC` negative control cannot fail:** `indep_verify.py:282-288` checks only `(0, 0) != (0, 1)` rather than feeding a corrupted lemma through `verify_ipc_lemma_library`. The de Bruijn negative control (`:464-475`) tests only the open-term `not_equal` path.
2. **Baselines equal to `0` by construction:** `NO_REUSE_SHORT` reaches at most `5` primitive leaves vs `RawIPC_{<=7}` (`7` leaves), and `E3b PRIMITIVE_ONLY` (`horizon = 7`, ≤`4` leaves) is `0` for both `IPC` and `SK`. Those difference checks reduce to absolute thresholds.
3. **Empty shuffled-RHS null:** `SHUFFLED_RHS_CONTROL` proved `0` laws on every seed (`77–107` attempts), so its `E3c` simplification count is always `0` and `H3c`'s Wilcoxon test against it passes trivially.
4. **`verify.py` reuses `run.py` helpers:** `verify.py:30`, `:68-69` imports the same Wilcoxon and `indep_verify` functions as `run.py`. Also `indep_verify.py:68` docstring says `"Pratt"`, while the implementation performs standard Wilcoxon zero-exclusion (consistent with `AGENTS.md`).
5. **Ground-substitution pool narrower than registered:** `dxd_theory.py:404` samples from stack-terminal discovered entries (`1,227–1,493` IDs for `SK_COMPACT_REL`) rather than the full bank including intermediates (`1,836–2,181` IDs; `E3:35` says `"ENTIRE"`). It uses the engine's `eval_demand`, and `64–104` undecided cases per `SK_COMPACT_REL` seed are excluded.

### DISCLOSURE (8 items)

1. **`mg_beyond_raw7` uses exact non-membership, not strict non-subsumption** (`ipc_stack.py:652`, `:685`). Under strict non-subsumption, counts decrease by at most `16`; `LOW - NO_REUSE_LONG` becomes `[117, 362, 288, 610, 400, 138, 207]`, so **`H1a` still passes** and `H1b`/`H1c` are unchanged.
2. **`E3b` counts include supplied lemma types/combinators** (`ipc_stack.py:713`, `sk_stack.py:484`). Under strict novelty excluding supplied lemmas, **`H3b` still passes**:
   - `IPC LOW - PRIM`: `[69, 136, 151, 226, 158, 97, 108]`
   - `IPC LOW - RAND`: `[35, 114, 54, 203, 150, 61, 57]`
   - `SK COMPACT - RAND` (newly composed): `[6, 7, 2, 7, 11, 7, 7]`
3. **`E1` compute asymmetry:** Stack steps are matched (`LOW` `71.7k–77.3k` ≤ `NO_REUSE_LONG` `78.0k–78.5k`), but unique unification calls are higher for `LOW` (`5.7k–9.9k` vs `~2.2k`).
4. **`H2b` vs `SK_RAND_LEMMA` bundles compactness + relevance filter** (`sk_stack.py:333` vs `:337`), and the relevance rule ("all arguments used") matches `u_ext` membership (design alignment, not data leakage). The clean comparator `SK_LOW_REPROV_REL` (same filter) still loses by `16–24`.
5. **Aggregate outcome counts not independently re-counted:** `indep_verify.py` verifies lemmas, DAGs, laws, and simplifications; aggregate counts (`mg_b7`, `u_hard`, `T_min`, `E3b`) originate from the engine (spot-replayed by reviewer & worker).
6. **No multiplicity correction across 9 hypotheses;** each hypothesis is a conjunction of multiple criteria (conservative within hypothesis).
7. **`H3a` `NOT_SUPPORTED` reflects raw law-count metric:** `SK_RAND_LEMMA`'s `264–588` laws come almost entirely from registered schemas (≤`3`/seed from extra shapes at `dxd_theory.py:317`/`:349`), inflated by `39–101` variable-dropping laws vs `0–3` for `SK_COMPACT_REL`. Verdict is valid under the registered metric.
8. **Minor unregistered implementation details:** `E3a` RNG seed `91000 + seed` (with `+17` and `+313` offsets); `marginal` backoff weight is not read at `ipc_stack.py:526` (value is `1.0`, zero behavioral impact).

---

## Disposition

Under the FKC non-retroactive freeze policy, **no frozen `FKC-035` code (`6a26484`), registry JSON (`b0355e7`), archive (`run.zip` / `summary.json`), or verdict is modified**. In particular, frozen `fkc035/verify.py` is kept verbatim (exiting `1` on the 2 non-normalizing `E3c` `lhs_timeout` cases of `M1`), and `M2` is documented alongside its read-only post-hoc diagnostic. Any structural rewrite-step verifier or corpus normalizability filter is deferred to `FKC-036`.
