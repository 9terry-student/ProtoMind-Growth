# FKC-034 Independent Blind Review Record

- **Reviewer agent:** `fkc034-blind-review` (read-only adversarial `reviewer`, task `task_agent_mxeoq38n_5`, closed cleanly)
- **Completed:** `2026-12-08 21:50 KST`
- **Overall verdict:** **`PASS_WITH_DISCLOSURES`** (**P0:** `0`, **P1:** `0`, **P2:** `5`, **P3:** `10`)
- **Branch / registration commit / frozen code commit:** `research/protomind-fkc-034-autonomous-knowledge-development` / `c8e4f6ec428e218608fcfccaa7106e5cb16f83dd` / `9b06f2cb45dacc36e9a9a651c44c97c80d50dfe9` (`code_or_registry_dirty: false`)
- **Parent reference (verified unmodified):** `FKC-033` `a2822daa03894077be6eb3b048cf7089e2205b6a`, `fkc033/results/run.zip` SHA-256 `03e7be3655551d71afe9345382af69170bae8922c510f411cd4f90a246dbf7b4`
- **Archive hashes verified independently:**
  - `be36b0185ff55458b9865c377f4629c56b668f56bf22f84dfb3d4ffbdeb195d0  run.zip` (`167,544` bytes)
  - `c7212ff09fb98a4c36412816efc999710866bfaf91f80df7d4d66d670218ebb0  summary.json` (`7,814` bytes)
- **Registry hashes verified byte-identical to `c8e4f6e` blobs:**
  - `aada18db61d6956dc20b85119fa1b8d3c9b3c37cd92b52192756032e916398df  E1_INTEGRITY_AND_SENSITIVITY.json`
  - `0a358b7231e3a7a2ef06cbaf849e43132d25cf5dda975d8057ca2d8e0103d92f  E2_AUTONOMOUS_LAW_DEVELOPMENT.json`
  - `3cc15915e1ed9027ac01f9e54b46e3f59cf9e10263974bf0f232caee979884c1  E3_GENERALIZATION_AND_USE.json`
  - `a9fea82ead9532c53a8fabfb84933702a26e2a7181dfaa0d3d9c34f64234484d  REGISTRATION_SHA256SUMS`
- **Prior-phase boundary:** `git diff a2822da 9b06f2c` over `fkc001`–`fkc033`, `docs`, `track_b`, and `README` is empty. All 8 entries in `code_sha256` match both `9b06f2c` blobs and the working tree.

---

## Independent Verification & Spot-Replay Evidence

1. **Exact deterministic replays:**
   - `E1 BOUNDED_RANDOM_EVICT`, seed `33107`, windows `W1` and `W2`: snapshots identical to archive (ignoring wall/CPU clocks).
   - `E2 BOUNDED_DL_COMPACT`, seed `34123`: `W1` snapshot and theory log identical to archive.
   - Full 6-window `E2 BOUNDED_DL_COMPACT` run + theory (with backward subsumption patched to `max_steps=6`): reproduced archived `740 / 470 / 1.5745 / 115 / 123 / 62 / 22 / 501` identically, confirming the `max_steps=3` vs `6` discrepancy (P3-5) had zero effect on seed `34123`.
2. **Step-by-step integrity check (`P2-3` fix):**
   - 7 configurations (`k_cap=60`, seed `34001`, `90k` allocs each: lazy `random`, `fifo`, `dl`, `dual`, `backbone` + eager `random`, `dl`).
   - Verified after every step: rule exists iff `MODE_COMP`; no rule anywhere (not only reachable) references a `None` rule; `comp_ref` and `uncomp_ref` rebuilt from scratch equal tracked counters; `check_integrity_every_step` passes.
   - Result: **0 violations**, and continuing from `clone_state()` gave bit-identical windows.
3. **Independent law verification (zero `fkc` code reused):**
   - Reviewer wrote an independent de Bruijn `λβη` normalizer and an independent weak-reduction routine.
   - Result: re-proved **`120/120`** archived catalog laws (`60` `DL_COMPACT` + `60` `UNBOUNDED_LAZY_EXEC`, seed `34123`), reproduced **`120/120`** `weak` vs `extensional_eta` labels, and correctly refuted a deliberately corrupted negative-control RHS.
4. **Information boundaries & `P2-3` audit:**
   - `_sync_node` (`fkc034/sk_learner.py:296-352`) covers `DEAD↔UNCOMP`, `UNCOMP↔COMP`, `COMP→UNCOMP`, `COMP→DEAD`; adds new refs before removing old refs; drops a rule only when `comp_ref == 0` and node is inactive (asserted at `:314`). Eager-admit pins are released regardless of admission outcome. Compiled tombstones are charged `2 + raw_nodes`.
   - `EVALUATOR_ONLY` panels and structural flags feed only tallies/`Entry` flags; neither scheduler nor eviction policy reads them. Inside `TheoryBuilder`, `bsk7_fn` feeds only counts, `key_fn` and `CLASSIC_20_KEYS` feed only `format_pat_eval_only`, `pl_fn` is unused. `W4` snapshot is deep-copied before `E3`.
5. **Independent 10/10 verdict recomputation:** All 10 verdicts (`H1a` NOT_SUPPORTED, `H1b` SUPPORTED, `H2a` SUPPORTED, `H2b` NOT_SUPPORTED, `H2c` SUPPORTED, `H2d` NOT_SUPPORTED, `H2e` SUPPORTED [see P2-1], `H3a` SUPPORTED, `H3b` SUPPORTED, `H3c` NOT_SUPPORTED) match `summary.json` verbatim.

---

## Findings by Severity

### P0 (Critical / Fabrication / Prior-Phase Tamper)
- None.

### P1 (Fatal Soundness / Verdict Bug)
- None.

### P2 (Material Methodological / Interpretation Disclosures — 5 items)

- **P2-1 — `H2e` passes only under an unregistered zero-control rule.**
  - `fkc034/run.py:322-323` (mirrored in `fkc034/verify.py:144-145`) counts `control == 0 and treatment > 0` as a pass.
  - `E2_AUTONOMOUS_LAW_DEVELOPMENT.json:109` has no zero-control clause for `H2e`'s `beyond_SK7` ratio, whereas `H2b` (`:78`) specifies `zero_ctrl_ok_if_treat_gte: 15`.
  - Under `H2b`'s rule, seeds `34127` and `34147` (`13` laws each) fail and `H2e` becomes `NOT_SUPPORTED`; if `x/0` is undefined, all 5 seeds fail.
  - `UNBOUNDED_LAZY_EXEC` admitted `1,238–1,288` `beyond_SK7` combinators yet produced `0` such laws. `BOUNDED_DL_COMPACT` also supplies `2.3–2.6×` more unique collisions (`52,984` vs `20,398` on seed `34123`), so breadth gains are partly throughput-driven.
- **P2-2 — `H2a`'s automated soundness check is not independent.**
  - `fkc034/theory.py:777-779` re-runs the exact `eval_demand` call and limits used during certification (`:385`), and `verify.py` reuses the same function.
  - Ground-substitution draws only from the first `64` canonical IDs (`theory.py:753`), not "across the bank" as registered.
  - Full `T_min` (`~403–479` laws/seed for `DL_COMPACT`) is not archived; independent de Bruijn verification covers the `120` archived catalog laws only.
- **P2-3 — `E3a`/`E3b` mean less than their names suggest.**
  - The "strictly unseen" filter (`theory.py:1009`) removes nothing (`unseen == total` on all seeds, e.g. `18,235 == 18,235`); `GROUND_LOOKUP` is hard-coded to `0` (`:1011`).
  - `PRIM_REWRITE` explains ~`50%` of collisions (capped rewrite engine), whereas the real evaluator explains `100%`.
  - `H3b` largely re-counts `H3a`: its denominator is collisions only, `prim_strictly_simplified == prim_rewrite` identically (e.g. `9,139`), and `extra_strictly_simplified` (`1,480`, `2,097`, …) closely tracks `full - prim` (`1,456`, `2,070`, …).
  - On the strict `derived × derived` probe, frozen `T_min` adds only `18, 11, 32, 30, 18` explanations over `3,900–4,436` collisions (~`0.3–0.7%`). Thus the `7–10%` prospective gain comes mainly from pairs including `K` or `S`.
  - The false-positive check (`theory.py:1038`) checks only rewrites ending in a single constant.
- **P2-4 — Baselines require explicit context.**
  - `PRIM_BFS` is a single deterministic run (`n=1`) that certifies `232` active laws (`215` weak, `17` extensional) vs `DL_COMPACT`'s `119–147`, using only `87,343` of its `360k` theory allocs. It loses on `beyond_SK7` (`0`) because it reaches at most `8` leaves by construction.
  - `SHUFFLED_CONJ_CONTROL` is near-null by design (`1, 1, 0, 1, 1`). Therefore "structured discovery beats primitive enumeration" cannot be claimed in general.
- **P2-5 — Thin statistical power and knife-edge `H1a` failure.**
  - Five seeds with all-seed thresholds and no inferential tests; `E1` reuses `FKC-033` seeds; `E2`/`E3` share one trajectory.
  - `H1a` fails solely because of 1 abstain (`16` vs `<= 15` on seed `33113`); every integrity sub-criterion passes.
  - Residual `DL_COMPACT` `lambda_depth` rate (`1.5–2.0 / 10k` attempts) matches uncompiled `LITERAL_DL_COMPACT` (`0.4–1.6 / 10k`), which has no compiled rules and cannot dangle. The residual is therefore genuine.

### P3 (Minor Technical Notes / Future Improvements — 10 items)

1. `summary.json` contains bare `Infinity` at lines `255–259` (`beyond_sk7_ratios`), so it is not strict RFC 8259 JSON (`e1.json`, `e2.json`, `e3.json` are strict JSON).
2. Runtime dangling guard (`sk_learner.py:584`, `:843`) checks only top-level `('D', v)` atoms, not deeper occurrences during `eval_demand`. Covered in practice by the `:314` assert and step-by-step checks.
3. Eager-admit pin path (`sk_learner.py:966`) is not exercised by any confirmatory arm (all use `lazy_compile_at=2`); spot-check exercised it with `0` violations.
4. Window-end integrity check compares tombstone counts rather than exact sets.
5. Backward subsumption uses `max_steps=3` (`theory.py:266`) vs registered `6` (`E2` json:37); patched replay confirmed `0` effect on seed `34123`.
6. `E3c` undercharges treatment (no cost for failed rewrites or pattern matching), and uncharged verification evals inflate treatment wall-clock (`sk_learner.py:807-830`). `H3c` fails regardless.
7. "Matched theory budget" counts only certification evals; `DL_COMPACT` theory wall time is `6.5–6.7s` vs `2.7–3.7s` for `LAZY`.
8. `H1b` memory counts only `effective_retention_nodes`; evicted `Entry` objects remain in `bank`. Charging `+2` nodes per evicted entry still yields `0.677–0.708` savings (`>= 0.60`).
9. The `extensional_eta` label is relative to each constant's specific `{K, S}` construction tree.
10. Backward subsumption is not checked to be lossless under the full `T_min` `max_steps=6` rewrite engine (consistent with `DIRECT_ONLY` slightly exceeding `FULL_THEORY` in `E3a`).

---

## Disposition

In accordance with the FKC non-retroactive freeze policy, **no frozen `FKC-034` code (`9b06f2c`), registry JSON (`c8e4f6e`), or confirmatory verdict is modified**. All five `P2` disclosures and ten `P3` notes are preserved here and in `fkc034/RESULTS.md`, and fed forward into `FKC-035` design priorities in `fkc034/RESUME_HANDOFF.md`.
