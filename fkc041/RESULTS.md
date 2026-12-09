# FKC-041 Official Experimental Results — Development Across Acquired Forms of Knowledge

* **Phase:** FKC-041 (`protomind_core` v1.5.0, pure untyped `{S, K}`, `CPU_ONLY_ZERO_GRADIENT`)
* **Branch:** `research/protomind-fkc-041-cross-form-knowledge-dev`
* **Parent FKC-040 Commit:** `f92be29b79b7196d36310511766d89d72fb6d6da` (frozen; `fkc040/results/run.zip` SHA-256 `0dc41e00504a9aa8ee25c54abc6a3e3ec0528f929b8f0888fa34004a779328c2`, `9 SUPPORTED / 2 NOT_SUPPORTED`: `H3b` inconclusive per `M40-1`, `H4c` null; retracted FKC-040 non-entailment counts and frozen verifier failure `e603f890…` with amendment `79f9d6a2…` preserved verbatim)
* **Prospective Registration Lock Commit:** `39153bff54a771480884af682dc6bfc8feae9989` (`2026-12-09T18:24:00+09:00`; **0 pre- or post-execution registry amendments**)
* **Frozen Code Commit (Official Run):** `6394119a3961e1e5d4485d8c6daa52abcedbad80` (`2026-12-09T18:43:52+09:00`; `code_or_registry_dirty: false`; untouched post-run — **0 code drift**)
* **Official Confirmatory Archive:** `fkc041/results/run.zip` (`3,380,256 B`, SHA-256 `b560817ec1f06777f07bbd23a6d1118859a05723f2aad49b371fc472e088a363`), `fkc041/results/summary.json` (`12,333 B`, SHA-256 `7b8440b0ab561c4513aff60d81bd645693f64b88de1d1a283db1d2c3c37e6c9b`)
* **Strict Frozen Verifier (`fkc041/verify.py`, NO `--allow-code-drift`):** **`PASS` (`0` errors, `code_drifted = []`)** on the first official execution (`33.96 s` Lead / `34.9 s` independent reviewer)
* **Scale / Runtime:** `--scale 1.0`, `1,781.079 s` (`E1 13.895 s`, `E2 345.721 s`, `E3 440.958 s`, `E4 980.190 s`) on Python `3.13.2` / `Windows-11-10.0.26300-SP0`
* **Confirmatory Fresh Prime Seeds (`n = 7`):** `[41017, 41023, 41039, 41047, 41051, 41057, 41077]` (excluded pilot prime seed: `41011`; `0` occurrences in confirmatory outputs)
* **Strict Registered-Text Tally (per blind review `MAJ-1`):** **`9 SUPPORTED / 3 NOT_SUPPORTED`** (`H1a` **`NOT_SUPPORTED` as strictly registered**, `H3b_nonent = NOT_SUPPORTED`, `H4c = NOT_SUPPORTED`)
* **Archived Coded-Criterion Tally (`run.zip` / `summary.json`):** **`10 SUPPORTED / 2 NOT_SUPPORTED`** (`H3b_nonent`, `H4c`; reflects `fkc041/run.py:596` checking the 5 primary active-study ledgers rather than all emitted core ledgers — see §0 item 1)
* **Independent Blind Review (`blind-review-fkc041`, `task_agent_mxfzd1ta_g`):** **`PASS_WITH_DISCLOSURES`** (`0 CRITICAL / 1 MAJOR / 7 MINOR`; see `fkc041/REVIEW_RECORD.md`)

---

## 0. Mandatory Material Disclosures & Claim Boundaries

All `11` disclosures required by the independent blind review (`fkc041/REVIEW_RECORD.md`) are stated here up front. **Neither the frozen commit `6394119`, nor `fkc041/registry/*`, nor `fkc041/results/run.zip` was modified after the official run.**

1. **`MAJ-1` — `H1a` accounting-boundary mismatch (strict registered text = `NOT_SUPPORTED`, `9/12`):** The registered `H1a` description specifies `accounting_boundary` on "all emitted ledger dictionaries" (`m40-9`). However, `fkc041/run.py:596` checked only `5` hand-picked ledgers (`core.cost_ledger()`, `persistent_update`, `expand`, `scoped`, and `online_core`), all of which include the field. Three remaining `ProtoMindCore` ledger-emitting methods — `extract_endogenous_knowledge` (`protomind_core/core.py:4098`), `derive_knowledge_from_knowledge` (`protomind_core/core.py:4484`), and `discover_laws` (`protomind_core/core.py:5731`) — omit `accounting_boundary`, and E1 itself invokes two of them (`_ext`, `dl_res`). Therefore, **under the strict registered wording, `H1a` is `NOT_SUPPORTED` (overall tally `9/12`)**, `m40-9` is only partially remediated, and the description-vs-criterion gap from `m40-11` recurs here. The archived `10/12` tally is preserved unchanged as the output of the frozen coded predicate. (Non-blocking: docstrings at `core.py:1` and `core.py:1458` still read `"v1.4.0"`; deferred to the next phase so `6394119` retains zero code drift.)
2. **Exact meaning of `NOT_ENTAILED_ESTABLISHED` and `sk_reinterp_fresh_const` share:** `NOT_ENTAILED_ESTABLISHED` certifies strictly that a candidate equation is **not derivable from `LAW_ONLY_ITER`'s combined minimal rule set treated as an abstract equational theory** (with tool indices treated as uninterpreted signature constants under Birkhoff equational logic). It does **not** mean semantic falsity in pure `{S, K}` (every admitted law is `PROVED` in pure `{S, K}`). Across all `511` archived countermodel entries verified by `verify.py` (`279` `sk_reinterp_shared_const`, `232` `sk_reinterp_fresh_const`, `0` `finite_magma_2`), **`232 / 511` are `sk_reinterp_fresh_const`** (no rule in the premise pool mentions the reinterpreted constant). Excluding the overlapping `unified_full_gl_reduce` audit gives `426` law entries (`237` shared, `189` fresh) plus `29` conditional-Horn bridge entries (`8` shared, `21` fresh). All `511` countermodels were additionally re-verified by the blind reviewer against the larger un-subsumed union of laws.
3. **`H3b_new` is mostly `UNESTABLISHED_WITHIN_BUDGET`, not non-entailment:** Of the `195` counted `survival` `unified_gl_reduce` laws that are literally absent and not `ENTAILED_VERIFIED` within budget, **`166` (`85.1%`) are `UNESTABLISHED_WITHIN_BUDGET`** and only **`29` (`14.9%`) are `NOT_ENTAILED_ESTABLISHED`**. Bounded proof-search failure is never classified or interpreted as mathematical non-entailment.
4. **`H3c` holds by construction:** In `protomind_core/core.py:4835-4897`, every `ground_law_overlap_expand` candidate replaces a leaf constant `gr` with a binary application `[f, a]` (`size_delta = +2`). Across all `14/14` runs, `tested = proved = recorded = 120 × rounds_executed` (`3,840` total, hitting the per-round cap of `120`). `H3c = SUPPORTED` therefore establishes only that the expanding operator executed soundly up to cap and produced verified size-increasing records with full provenance — not a surprising empirical rate.
5. **Scoped-knowledge qualifications (`H3d`):**
   * `68 / 79` `image_guarded_universal` laws (`47/54` `survival`, `21/25` `uniform`) are already `ENTAILED_VERIFIED` by `LAW_ONLY_ITER` (only `2` are `NOT_ENTAILED_ESTABLISHED`, `9` `UNESTABLISHED_WITHIN_BUDGET`).
   * All `102` verified `conditional_horn` rules (`46` `survival`, `56` `uniform`: `56` `wrapper_invariance_right`, `46` `wrapper_invariance_left`) are **wrapper-invariance** rules (`0` cross-conjecture Horn conditionals). Non-triviality is enforced syntactically and via alias/refutation checks only; every antecedent has `>= 1` verified ground solution, and `11 / 102` strictly extend the parent conjecture's finite proved tool domain (`wrapper_extends_finite_domain`, `11/11` independently confirmed valid by the blind reviewer).
6. **Literal self-entailment shortcut (`m-1`):** All `855` E1 and `7,905` E3 literal self-entailment checks returned immediately via the `literal_member` shortcut (`core.py:1245-1262`) rather than exercising BFS. Mitigating independent evidence: the blind reviewer ran a variable-renamed BFS check (bypassing the literal shortcut) on all `7,905` E3 members and obtained **`7,905 / 7,905` `ENTAILED_VERIFIED` with replayable step traces**.
7. **`H4b` interpretation and sampling boundary (`m-7`):**
   * `P24` target novelty is defined by canonical representation key rather than underlying `(fi, ai)` application edge. On `survival 41017` (audited by the reviewer), `20 / 300` sampled targets re-express application edges already seen by `P16`; `9 / 126` covered `T2ab + T1` targets are among them, and `2` of those explanations use the same edge's `P16` form (`H4b` remains strongly positive: gain `>= 35` even if removed).
   * Explanation search is bounded (`<= 1` ground step per side, `<= 6` forward rewrite steps).
   * Adding Tier 1 to a rule pool is monotonic (it cannot reduce reachable coverage under the fixed union search), so only the magnitude of the strict positive increase is empirical.
   * Deterministic stride sampling (`run.py:268-273`) stops after `300` items and does not reach the tail of sorted candidate lists (e.g., `261` of `5,661` items skipped at the tail on `survival 41051`).
8. **LOO `witness_disjoint` is a lower bound on dependence, not full independence (`m-6`):** On `survival 41017`, capturing full candidate-registration lineage showed `1` trace marked `witness_disjoint` in each of the `6` LOO regimes was still indirectly linked to the left-out target, and full derivation lineage of iterated `LAW_ONLY_ITER` laws is not tracked.
9. **Seven placeholder metrics in `summary.json` (`m-3`):** Seven registered criteria are emitted as hard-coded `0` placeholders in `run.py` and omitted from `run.py`'s internal `H3a`/`H4a` predicates (`run.py:1545-1547`, `:1971-1975`). Every one of the seven is independently measured by `fkc041/verify.py`, which verified `0` for all seven.
10. **Diagnostic refuted near-laws are NOT verified knowledge:** `DIAG_P16_T2ab_REFUTED_NEAR` diagnostic counts apply semantically **`REFUTED`** conjectures as rewrite rules purely for structural comparison with FKC-040. They are never admitted to any verified pool and must never be reported as proved laws or valid explanations.
11. **Registration timestamp boundary:** Commit `39153bf` (`2026-12-09T18:24:00+09:00`, registrations only) strictly precedes `6394119` (`2026-12-09T18:43:52+09:00`, `+4,575` code lines, `0` registry changes). No confirmatory seed was executed prior to `39153bf`, but a git-only audit cannot cryptographically rule out code being drafted during or before the `19 min 52 s` interval between the two commits.
12. **Separation from historical frozen findings & provenance:** Corrected FKC-041 hypotheses (`H3b_new`, `H3b_nonent`, `H3c`) are distinct from frozen FKC-040 (`H3a` partly vacuous, `H3b` inconclusive, `H4c` null), FKC-039 (`H2b = NOT_SUPPORTED`; cancelled Attempt 1 `f26af9c41b172eb906528ec9c2eb647c69166e77` preserved by reference), and FKC-038 (`H3a = NOT_SUPPORTED`). Pure untyped `{S, K}` remains strictly separate from finite algebra and `IPC(->)`. `VerifyCache` rejects raw dicts and subclasses with `INVALID_EVIDENCE("invalid_cache_object")` and is **not** claimed to be tamper-resistant against in-process Python reflection. Provenance tags follow `fkc041/AGENTS.md` (`HUMAN_SPECIFIED_PRIOR`, `EXTERNAL_RESEARCH_AGENT`, `PROTOMIND_CORE_GENERATED`, `EVALUATOR_ONLY`).

---

## 1. Summary of Registered Hypotheses (`12` Hypotheses)

All Wilcoxon tests are exact one-sided paired tests (`n = 7`, `W+ = 28 -> p = 1/128 = 0.007812`). **Exploratory/descriptive metrics appear only where explicitly labeled in §§3–4 and never alter verdicts.**

| Hyp | Study | Archived Verdict | Registered-Text Verdict | Key Quantitative Outcome (`survival`, `n = 7` unless noted) | Audit Qualification (`REVIEW_RECORD.md`) |
|---|---|---|---:|---|---|
| `H1a` | E1 | `SUPPORTED` | **`NOT_SUPPORTED`** | `v1.5.0`, `sk_engine.py` pinned `4782b826…`, `0` `fkc*` imports, lazy isolated, `verifier.py` stdlib-only (`enum`, `json`), battery `32/32`, `VerifyCache` dict/subclass rejected, `dual_eval` pos ctrl `20` vs `0` across 5 paths, `discover_laws` delta `1,170 == 1,170`, forced `rewrite_none` fallback `3/3`, `5/5` checked ledgers have `accounting_boundary` | **`MAJ-1`:** 3 other `core.py` ledgers (`:4098`, `:4484`, `:5731`) omit `accounting_boundary`. `m-5` label |
| `H1b` | E1 | `SUPPORTED` | `SUPPORTED` | `_pleaves` unit exact, synthetic non-confluent entailment `ENTAILED_VERIFIED` w/ trace, `855/855` probe self-entailment, all 3 entailment statuses exercised (`fresh`, `shared`, `finite_magma_2`, `unestablished`), `0` tampered countermodels accepted, `0` mixed v1/v2 support mismatches, dual-parent LGG `[1,0,0,0,1]` (real probe `5,147/5,147`, `0` mis), `SINGLE_CTX_SUBST` pos ok & `0` neg accepted | `m-1` (shortcut on 855 literal checks; synthetic dual-parent re-implemented in `run.py`) |
| `H2a` | E2 | `SUPPORTED` | `SUPPORTED` | `0` v1-vs-v2 key, proved-support, refuted-support, or top-40 mismatches; `0` `FULL_REBUILD` Tier 1 mismatches; `0` P12→P20 round-trip mismatches; `58,661 PROVED / 0 REFUTED / 0 INVALID / 0 UNRESOLVED` direct-mult checks; `0` `tool_dag` stats missing; `0` `accounting_boundary` missing (in E2 ledgers); `0` direct `eval_demand` calls | `m-4` (live replay on `survival 41017` only; reviewer verified v1/v2 live counters `0` mismatches P4–P16) |
| `H2b` | E2 | `SUPPORTED` | `SUPPORTED` | `0` dual-parent LGG active mismatches (`84/105` ckpts had pairs w/ inactive parent); `0` superseded `lgg_buckets` entries; P20 `v1/v2` ratio median **`2.4833 [2.4625..2.5027]`** (`7/7`, `p = 0.007812`) | — |
| `H3a` | E3 | `SUPPORTED` | `SUPPORTED` | `13,484` unique laws verified at `500k` ops: `0` non-`PROVED`, `0` K/S violations; `0` deductive `crit_pair` / `gl_reduce` / `gl_expand` refuted; ground-sub `516 PROVED / 0 REFUTED / 44 UNRESOLVED`; `0` refuted conjectures admitted; `0` scoped-cert / entailed-trace / countermodel failures; `14/14` runs `gl_reduce` eligible `> 0`; `7/7` `survival` `gl_reduce` tested `[86,31,5,36,4,51,34]` & `gl_expand` `[240,240,120,240,120,120,240]`; `0` `eval_demand` | `m-1` (7,905 literal shortcut; reviewer verified `7,905/7,905` variable-renamed BFS), `m-3` (placeholders checked by `verify.py`) |
| `H3b_new` | E3 | `SUPPORTED` | `SUPPORTED` | `survival` `unified_gl_reduce` literally absent & not `ENTAILED_VERIFIED`: **`[78, 29, 4, 34, 4, 23, 23]`** (sum `195`, `7/7 >= 1`, `p = 0.007812`) | §0.3: `166/195` are `UNESTABLISHED_WITHIN_BUDGET`, `29/195` are `NOT_ENTAILED_ESTABLISHED` |
| `H3b_nonent` | E3 | **`NOT_SUPPORTED`** | **`NOT_SUPPORTED`** | `survival` `unified_gl_reduce` `NOT_ENTAILED_ESTABLISHED` (verified Birkhoff countermodel): **`[2, 9, 0, 9, 1, 8, 0]`** (`5/7 >= 1`, `p = 0.03125`; threshold required `>= 6/7` seeds). `uniform`: `[2, 6, 6, 0, 6, 7, 0]` (`5/7`) | Valid registered negative (misses seed-count gate by 1 despite `56` verified countermodels across 14 runs: `34` shared, `22` fresh) |
| `H3c` | E3 | `SUPPORTED` | `SUPPORTED` | `survival` `ground_law_overlap_expand` size-increasing (`+2`) `PROVED` records: `[240, 240, 120, 240, 120, 120, 240]` (sum `1,320`; `uniform` `2,520`; total `3,840`; `7/7 >= 1`, `p = 0.007812`) | `m-2` / §0.4: **true by construction** (`size_delta = +2`, capped at `120 × rounds`) |
| `H3d` | E3 | `SUPPORTED` | `SUPPORTED` | `survival` bounded-domain distinct tools `>= 2`: `[22, 20, 19, 22, 22, 22, 21]` (`7/7`); non-finite scoped theorems (`image_guarded + conditional_horn`): **`[18, 11, 19, 9, 19, 11, 13]`** (`7/7 >= 1`, `p = 0.007812`; Horn alone `[8, 6, 3, 7, 8, 9, 5]`) | §0.5: `68/79` image-guarded already entailed by `LAW_ONLY_ITER`; `102/102` Horn are wrapper-invariance (`11` extend finite domain) |
| `H4a` | E4 | `SUPPORTED` | `SUPPORTED` | `16,182` prospective/LOO explanation traces (`0` failed, `0` P24 leakage, `0` ground step outside P16 active digest, `0` LOO self-use); `532` online traces (`0` failed, `0` NF mismatch); `rw_none == fallback_calls` (`18 == 18`); `0` snapshot 5-key mismatches; `0` refresh `eval_demand` calls | `m-1` (fallback counter co-incremented), `m-3` (placeholders checked by `verify.py`), `m-4` (reviewer re-proved `1,184/1,184` E4 ground eqs on `41017`) |
| `H4b` | E4 | `SUPPORTED` | `SUPPORTED` | `survival` prospective `P16 -> P24` (`300` targets): `T2ab` `[88, 88, 84, 79, 91, 81, 96]` → `T2ab + T1` **`[126, 136, 141, 104, 136, 103, 149]`**, gain **`[+38, +48, +57, +25, +45, +22, +53]`** (`7/7`, `p = 0.007812`), beating `LAW_ITER` gain `[+4, 0, +6, 0, +1, +1, +3]` on `7/7` (`p = 0.007812`) | `m-7` / §0.7: novelty by key (`20/300` re-expressed edges on `41017`, gain still `>= 35`), monotonic add, bounded trace, stride tail skipped |
| `H4c` | E4 | **`NOT_SUPPORTED`** | **`NOT_SUPPORTED`** | `survival` prospective `UNIFIED_FULL` `[94, 88, 92, 79, 92, 82, 100]` vs `LAW_ITER` `[92, 88, 90, 79, 92, 82, 99]` (`+2, 0, +2, 0, 0, 0, +1`: **`3/7` strictly higher, `0/7` lower, `p = 0.125`**) | Valid registered negative (note exploratory `UNIFIED_FULL_T1` vs `LAW_ITER_T1` in §4) |

---

## 2. E2 — Lossless Support Parity & Persistent Lifecycle (P20, `345.721 s`)

Checkpoints `[4, 8, 12, 16, 20]`, round-trip split at `P12`, `direct_eval_demand_calls_total = 0`, `58,661 PROVED / 0 REFUTED / 0 INVALID_EVIDENCE / 0 UNRESOLVED` direct-mult verifications.

* **`m40-3` Support-Count Parity:** Compact v2 (`PERS_V2_COMPACT`) achieved **`0` mismatches** against `PERS_V1_HIST` across all checkpoints and seeds on keys, proved-law support counts, refuted-conjecture support counts, and top-40 refuted candidate rankings, while preserving a `~2.48×` byte reduction (`~59.7%` smaller strict JSON).
  * `survival` P20 `v1` bytes: `[5,000,056; 5,586,567; 7,230,351; 4,989,095; 6,525,255; 4,592,330; 5,971,021]`.
  * `survival` P20 `v2` bytes: `[2,010,374; 2,249,960; 2,936,207; 1,993,465; 2,630,592; 1,836,496; 2,404,429]` (`v1/v2` ratios `[2.4871, 2.4830, 2.4625, 2.5027, 2.4805, 2.5006, 2.4833]`, median **`2.4833`**).
  * `uniform` P20 `v1/v2` ratios: `[2.5059, 2.4925, 2.4939, 2.5013, 2.4760, 2.4931, 2.4700]`.
  * `survival` P20 `PERS_V2_COMPACT` wall incl. serialize was `0.66–2.76 s` vs `FULL_REBUILD` `1.81–3.98 s` (`5/7` faster at P20; `41051` and `41057` slower including full serialization).
* **`m40-4` Dual-Parent Active LGG & Support Policies:** Zero dual-parent `lgg_active_sup` mismatches and zero superseded entries in `lgg_buckets` (with `84/105` audited checkpoints genuinely containing pairs whose parents were not both active). Relative to `PERS_V2_COMPACT` P20 `t2_full` counts (`v2 - arm`):
  * `survival` `PERS_V2_ACTIVE_ONLY`: `[+16, +20, +49, +19, +36, +18, +21]` (sum `179` fewer proved laws; `2.94–4.49 MB`, larger JSON than `PERS_V2_COMPACT` because dual-parent lineage maps are retained).
  * `survival` `PERS_V2_PRUNE_SUP1`: `[+1, +1, +10, +3, +4, +3, +7]` (sum `29` fewer proved laws; `2.71–4.18 MB`).
  * `uniform` `PERS_V2_ACTIVE_ONLY`: `[+10, -1, +4, +2, +1, +5, +1]` (sum `22`). On `uniform 41023`, `PERS_V2_ACTIVE_ONLY` proved **`1` extra law** (`-1`) because evicting superseded entries from `lgg_buckets` kept bucket length below cap when an active partner arrived.

---

## 3. E3 — Cross-Form Interactions & Scoped Validity (`440.958 s`, P16 Snapshot)

### 3.1 Manipulation Checks & Round Counts (`M40-1`, `m40-10`)

Every run (`14/14`) had `36` promoted tools and `100%` direct-multiplication eligibility under `ground_overlap_size_unit = "leaves"` (`230–296` in `survival`, `225–296` in `uniform`). With `max_pool_size_for_next_round = 600`, `5/7` `survival` `UNIFIED_FULL` / `UNIFIED_GL_REDUCE` runs reached rounds `2–3` (`41017, 41077`: rd `3`; `41023, 41047, 41057`: rd `2`; `41039, 41051`: stopped at rd `1` due to `pool_cap`). In `UNIFIED_GL_BOTH`, `4/7` `survival` runs reached rd `2` and `3/7` stopped at rd `1`. All `7/7` `uniform` runs completed all `3` rounds across all 4 arms. `refutation_spec` ran in round `1` only (invariant `ref_pool` and `n_tools`), testing `1,212–1,436` candidates/run and proving `0–6` (`survival` total `14`, `uniform` total `4`).

| Policy | Seed | Base `2a/2b` | `dm` Elig/Pass | `rd` (`LO/RED/BOTH/UF`) | `gl_reduce` Proved/Tested | `gl_expand` Proved/Raw (`in_min`) | `ref_spec` Proved/Tested | Scoped `bd>=2 / ig / ch` |
|---|---|---|---:|---|---:|---|---:|---|
| `survival` | `41017` | `141/11` | `296/296` | `3/3/2/3` | `86/86` | `240/10,741` (`233`) | `6/1,399` | `22 / 10 / 8` |
| `survival` | `41023` | `141/18` | `255/255` | `2/2/2/2` | `31/31` | `240/8,746` (`238`) | `0/1,399` | `20 / 5 / 6` |
| `survival` | `41039` | `232/23` | `230/230` | `1/1/1/1` | `5/5` | `120/3,981` (`120`) | `4/1,212` | `19 / 16 / 3` |
| `survival` | `41047` | `114/16` | `255/255` | `2/2/2/2` | `36/36` | `240/7,560` (`240`) | `0/1,402` | `22 / 2 / 7` |
| `survival` | `41051` | `192/21` | `252/252` | `1/1/1/1` | `4/4` | `120/3,978` (`120`) | `3/1,252` | `22 / 11 / 8` |
| `survival` | `41057` | `117/10` | `266/266` | `2/2/1/2` | `51/51` | `120/2,592` (`120`) | `0/1,402` | `22 / 2 / 9` |
| `survival` | `41077` | `165/11` | `247/247` | `3/3/2/3` | `34/34` | `240/7,524` (`238`) | `1/1,397` | `21 / 8 / 5` |
| `uniform` | `41017`–`41077` | `56–87 / 3–7` | `225–296` (`100%`) | `3/3/3/3` (`7/7`) | `[22,27,32,24,41,51,9]` (sum `206`) | `360` each (raw `7,757–13,941`; `in_min` `325–360`) | `[0,1,0,1,1,0,1]` (sum `4`) | `21–23 / 2–5 / 7–9` |

*(Totals: `gl_reduce` `453/453 PROVED`, `gl_expand` `3,840/3,840 PROVED`, `refutation_spec` `18` `PROVED`, `UNIFIED_FULL` ground-substitution `516 PROVED / 0 REFUTED / 44 UNRESOLVED`.)*

### 3.2 Three-Valued Equational Entailment vs `LAW_ONLY_ITER` (`M40-2`)

| Audit Set | Policy | `ENTAILED_VERIFIED` | `NOT_ENTAILED_ESTABLISHED` (`shared / fresh`) | `UNESTABLISHED_WITHIN_BUDGET` |
|---|---|---:|---|---:|
| `unified_gl_reduce` | `survival` | `19` | `29` (`23 / 6`) | `166` |
| `unified_gl_reduce` | `uniform` | `74` | `27` (`11 / 16`) | `105` |
| `unified_full_gl_reduce` | `survival` / `uniform` | `19` / `74` | `29` (`23 / 6`) / `27` (`11 / 16`) | `140` / `105` |
| `unified_full_refutation_spec` | `survival` / `uniform` | `6` / `0` | `1` (`1 / 0`) / `1` (`1 / 0`) | `7` / `3` |
| `unified_gl_expand_sample` | `survival` | `0` | `100` (`100 / 0`) | `320` |
| `unified_gl_expand_sample` | `uniform` | `0` | `266` (`99 / 167`) | `154` |
| `image_guarded_universal` | `survival` / `uniform` | `47` / `21` | `1` (`1 / 0`) / `1` (`1 / 0`) | `6` / `3` |
| `conditional_horn` non-syntactic bridges | all `14` runs | `26` | `29` (`8 / 21`) | `71` |

* Every `ENTAILED_VERIFIED` trace (`286` replayed) and Birkhoff countermodel (`511` total across all rows above: `279` `sk_reinterp_shared_const`, `232` `sk_reinterp_fresh_const`, `0` `finite_magma_2`) passed strict independent verification in `fkc041/verify.py`.

### 3.3 Representative `PROTOMIND_CORE_GENERATED` Constructions & Provenance

*(Notation: integer `k` is promoted tool index `Lk`; `x0, x1` are pattern variables `["V", 0], ["V", 1]`.)*

1. **Reducing ground × law (`NOT_ENTAILED_ESTABLISHED`, shared-const Birkhoff countermodel) — `survival 41023`, round 1:**
   * Derived universal law: `(L5 (L5 x0)) = (L31 x0)` (`PROVED`, `size_delta = -2`, literally absent from `LAW_ONLY_ITER`).
   * Provenance: parent universal law `((L21 x0) x1) = (x0 (x0 x1))` + concrete ground relation `(L21 L5) = L31`.
   * Independence certificate: `sk_reinterp_shared_const` reinterpreting `L31 -> L5` (`9` rules mentioning `L31` in `LAW_ONLY_ITER` re-checked and remain `PROVED`, while `(L5 (L5 x0)) = (L5 x0)` is `REFUTED`).
2. **Reducing ground × law (`NOT_ENTAILED_ESTABLISHED`, shared-const Birkhoff countermodel) — `survival 41017`, round 2:**
   * Derived universal law: `((L29 L13) x0) = (x0 L13)` (`PROVED`, `size_delta = -2`, literally absent from `LAW_ONLY_ITER`).
   * Provenance: parent universal law `((L29 x0) x1) = (x1 (L4 x0))` + concrete ground relation `(L4 L13) = L13`.
   * Independence certificate: `sk_reinterp_shared_const` reinterpreting `L13 -> K` (`2` rules mentioning `L13` re-checked `PROVED`, target `REFUTED`).
3. **Reducing ground × law (`ENTAILED_VERIFIED` despite literal absence) — `survival 41017`, round 3:**
   * `(x0 (L4 (L7 L29))) = (L7 x0)` from `((L31 L29) = L7)` + `(x0 (L4 (L7 L29))) = ((L31 L29) x0)`. Literally absent as an ordered pair, yet formally `ENTAILED_VERIFIED` from `LAW_ONLY_ITER`.
4. **Expanding ground × law (`PROVED`, `size_delta = +2`) — `survival 41017`, round 1:**
   * `(((L10 L0) L15) x0) = L15` from concrete ground relation `(L10 L0) = L0` + parent universal law `((L0 L15) x0) = L15` (`NOT_ENTAILED_ESTABLISHED` from `LAW_ONLY_ITER`). Note `233/240` expanding records remained unsubsumed in `combined_min` on `41017`.
5. **Refutation specialization (`NOT_ENTAILED_ESTABLISHED`) — `survival 41017`, round 1:**
   * `(L13 (L34 x0)) = (L34 x0)` specialized from universally `REFUTED` conjecture `(L13 x0) = x0` (also surfaced as an `image_guard_left` universal theorem).
6. **Bounded finite domain vs image-guarded universal vs conditional Horn (`SINGLE_CTX_SUBST`):**
   * *Bounded domain (`survival 41017`):* `(L23 x0) = x0` is **universally `REFUTED`** (`support = 63`), yet verified `PROVED` on `22` distinct promoted tools (`[0, 1, 3, 4, 5, 7, 8, 9, 11, 12, 14, 15, 16, 17, 20, 23, 24, 25, 28, 29, 31, 33]`). Stored strictly as `BOUNDED_FINITE_TOOL_DOMAIN`, never as a universal law.
   * *Image-guarded universal (`survival 41017`):* `(L23 (L3 x0)) = (L3 x0)` (`PROVED` universally, `UNIVERSAL_IMAGE_GUARDED`, already `ENTAILED_VERIFIED` as a literal member of `LAW_ONLY_ITER`).
   * *Conditional Horn (`survival 41023`, `CONDITIONAL_HORN_VERIFIED`, `wrapper_invariance_right`):* `(L29 x0) = L0 ==> (L29 (x0 L0)) = L0` via context `(v1 L0)`, justified by two non-syntactic `PROVED` equational bridges `(L29 (x0 L0)) = ((L29 x0) L0)` and `(L0 L0) = L0`.

---

## 4. E4 — Prospective `P16 -> P24` Utilization, LOO Audit & Online Fallback (`980.190 s`)

Freezing `P16` knowledge before stepping periods `17–24` yielded `3,726–5,661` brand-new canonical-key Tier 1 equations in `survival` (`1,383–1,992` in `uniform`), from which `300` targets/run were evaluated (plus `200` targets/run for `P16` strict leave-one-out).

| Policy | Seed | `T1_ONLY` / `DM_ONLY` | `T2ab` | `LAW_ITER` | `UNIF_RED` | `UNIF_FULL` | `T2ab+T1` | `LO+T1` | `UF+T1` *(expl.)* | `LOO T2ab` (`disj`) | `LOO T2+T1` (`disj`) | `DIAG_REF_NEAR` *(unproved!)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `survival` | `41017` | `0 / 0` | `88` | `92` | `92` | `94` | `126` | `130` | `133` | `70 (21)` | `116 (67)` | `120` |
| `survival` | `41023` | `0 / 0` | `88` | `88` | `88` | `88` | `136` | `138` | `144` | `64 (27)` | `109 (72)` | `131` |
| `survival` | `41039` | `0 / 0` | `84` | `90` | `91` | `92` | `141` | `149` | `149` | `77 (36)` | `132 (91)` | `115` |
| `survival` | `41047` | `0 / 0` | `79` | `79` | `79` | `79` | `104` | `107` | `112` | `64 (27)` | `110 (73)` | `107` |
| `survival` | `41051` | `0 / 0` | `91` | `92` | `92` | `92` | `136` | `138` | `139` | `64 (29)` | `111 (76)` | `126` |
| `survival` | `41057` | `0 / 0` | `81` | `82` | `82` | `82` | `103` | `106` | `121` | `62 (28)` | `104 (70)` | `112` |
| `survival` | `41077` | `0 / 0` | `96` | `99` | `99` | `100` | `149` | `153` | `154` | `74 (27)` | `120 (73)` | `124` |
| `uniform` | `41017`–`41077` | `0 / 0` | `14–32` | `18–33` | `18–33` | `18–33` | `47–71` | `49–77` | `49–77` | `18–27 (3–10)` | `63–91 (51–76)` | `86–102` |

* **Cross-form compositional synergy (`H4b`):** Concrete `P16` ground relations alone (`T1_ONLY` and `DM_ONLY`) covered **`0 / 300`** future targets on all `14/14` runs. Composing them with universal `T2ab` laws raised `survival` prospective coverage by **`+22` to `+57`** (`7/7`, `p = 0.007812`), whereas law-from-law iteration (`LAW_ITER`) alone added only `0` to `+6`.
* **Preregistered `H4c = NOT_SUPPORTED`:** Without Tier 1 side-steps, `UNIFIED_FULL` beat `LAW_ITER` on `3/7` `survival` seeds (`+2, 0, +2, 0, 0, 0, +1`, `p = 0.125`) and `2/7` `uniform` seeds (`41039: 20 vs 19`, `41051: 20 vs 18`).
* **Exploratory / Descriptive Observations (non-confirmatory, do not alter `H4c`):**
  1. When `P16` Tier 1 side-steps are also included, `UNIFIED_FULL_T1` exceeded `LAW_ITER_T1` on `6/7` `survival` seeds (`+3, +6, 0, +5, +1, +15, +1`) and `2/7` `uniform` seeds (`+2` on `41023`, `+2` on `41051`).
  2. *Prospective law anticipation (`P16` newly expanded sets matching brand-new `P24` minimal laws discovered later):* `survival` `LAW_ONLY_ITER` `[26, 16, 17, 2, 9, 3, 7]` (sum `80`), `UNIFIED_GL_REDUCE` `[28, 22, 18, 7, 10, 5, 8]` (sum `98`, higher on `7/7`), `UNIFIED_FULL` `[31, 22, 20, 7, 13, 5, 9]` (sum `107`), `image_guarded_universal` `[3, 0, 2, 0, 3, 0, 1]` (sum `9`). In `uniform`: `LAW_ONLY_ITER` sum `13`, `UNIFIED_GL_REDUCE` sum `16`, `UNIFIED_FULL` sum `17`.
  3. *LOO indirect witness dependence:* In `survival` `LOO_T2ab`, more than half of covered targets (`53–70%`) were `direct_witness_linked` to the held-out target; `witness_disjoint` coverage was `21–36` (and rose to `67–91` with Tier 1). See §0.8 (`witness_disjoint` is a lower bound on dependence).
* **Online Rewrite Fallback (`m40-7`, `m40-11`, `survival` P1–P12):** Across `7` seeds, `532` verified rewrite traces (`445` `cached_shortcut`, `87` `uncached_rewrite_exec`, `0` failed traces, `0` normal-form mismatches, `0` snapshot cumulative/delta 5-key mismatches, `0` refresh `eval_demand` calls). `online_uncached_rewrite_none` fired on `5/7` seeds (`[2, 3, 9, 2, 2, 0, 0]`, sum `18`) with matching `online_uncached_rewrite_fallback_calls` (`[2, 3, 9, 2, 2, 0, 0]`, sum `18`). Note `m-1`: behavioral triggering of `_apply_ids` after `None` is confirmed by E1's forced-None probe (`3/3`).
