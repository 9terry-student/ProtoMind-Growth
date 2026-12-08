# FKC-038 Independent Blind Review Record

* **Review Agent:** `fkc038-blind-review` (`reviewer`, read-only, fresh context)
* **Task ID:** `task_agent_mxf58yuw_d`
* **Protocol:** Blind adversarial audit — reviewer received only commit SHAs (`16fb0ac`, `0bcc14b`, `b41fd4d`), registry paths, code paths, result package paths, excluded pilot seed (`38003`), and FKC-037 `REVIEW_RECORD.md` remediation targets, with **zero** Lead conclusions or verdict tallies disclosed.
* **Overall Rating:** **`PASS_WITH_DISCLOSURES`**
* **Severity Counts:** **`0 CRITICAL` / `0 MAJOR` / `3 MINOR` (`m-A`–`m-C`) / `9 DISCLOSURE` (`D1`–`D9`)**
* **Verdict Agreement:** **`10 / 10` exact match** (`7 SUPPORTED / 3 NOT_SUPPORTED`), exact one-sided Wilcoxon `p`-values recomputed via `fractions.Fraction`.
* **Reviewer Scratch Artifacts:** `C:\Users\Home1\.mixdog\data\scratch\s.b1a1fe8717f86fed\audit038` (repo untouched).

---

## 1. Independent Verification Scope Executed by Reviewer

1. **Git Provenance & Immutability:**
   * Commit lineage verified `16fb0ac → 0bcc14b → b41fd4d` (`HEAD = b41fd4d`).
   * `git diff 0bcc14b HEAD -- fkc038/registry` empty; all 4 registry JSONs and `REGISTRATION_SHA256SUMS` byte-identical across `0bcc14b`, `HEAD`, and disk.
   * All 4 registry and 8 code SHA-256 values match `summary.json`; `SHA256SUMS` matches `run.zip` (`980e58bf…`) and `summary.json` (`6e1570f1…`); `code_or_registry_dirty == false`.
   * `git diff 16fb0ac HEAD` touches only `fkc038/*` and `protomind_core/*` (`fkc001/`–`fkc037/` untouched).
   * Pilot seed `38003` absent everywhere in `e1.json`–`e4.json` (value, key, and string search).
   * Live reproducibility spot-checks: E2 `SURVIVAL_RETAIN` `seed = 38011` P16 clock-stripped bit-exact; E3 `FIXED36` checkpoint hash exact (`f3ff7520…`); E4b `H = 9` exact across all 14 runs.
   * `python -B -m fkc038.verify`: `PASS, 0 errors` (`68.5 s`).
2. **Isolation & Boundaries:**
   * AST scan: `0` `fkc*` imports in `protomind_core/`; `verifier.py` imports only `enum` and `json`.
   * PEP 562 lazy import verified (`from protomind_core import verifier` does not load `core` or `sk_engine`).
   * No evaluator panel names in `protomind_core/`; no IPC references in `core.py` or `sk_engine.py`.
3. **Adversarial Negative & Property Probes (`P1`–`P8`):**
   * **`m1` (`P1a`–`P1c`, `P2a`–`P2c`):** False law labeled `"PROVED"` → `INVALID_EVIDENCE(referenced_law_not_proved)`; true law labeled `"REFUTED"` → `PROVED(proved_structural_weak)` (label ignored); witness search with forged law → `UNRESOLVED(no_single_step_witness_found)`; missing `lemma_db` → `INVALID_EVIDENCE(missing_lemma_db_for_law_recheck)`; wrong length → `INVALID_EVIDENCE(lemma_db_length_mismatch)`.
   * **`m2` (`P3a`–`P3h`):** Extra substitution key `'2'` → `extra_subst_var`; int-only key → `missing_subst_var`; duplicate int+str key → `extra_subst_var`; bool subst/path → `malformed_subst_term` / `invalid_path`; backward step unbound var → `unbound_fresh_rhs_var`.
   * **`m3` (`P4a`–`P4g`):** Child & grandchild of `UNRESOLVED` parent → `unresolved_parent`; child of `REFUTED` / (`UNRESOLVED` + `REFUTED`) / (`UNRESOLVED` + dangling) → `INVALID`; bool parent / self-loop → `malformed_node` / `dag_cycle`.
   * **`m4` (`P5a`–`P5g`):** `SKK : (a→a)→(a→a)` → `PROVED` default, `INVALID(prim_non_principal_instance)` in strict mode; non-instances (`a→b`, `K: a→(b→b)`, bare `a`) → `REFUTED(prim_type_mismatch)`; valid `K` instances → `PROVED`.
   * **`m8` (`P6a`–`P6i`):** Cache shared across distinct `max_law_steps`, used tool defs, and alpha-renamings safe (see `m-C` for residual caller-boundary cases `P6e/g/j/k`).
   * **Head-index rewriting (`P7`):** `60,000` comparisons (`2,626` rule sets with wildcards, `13,432` variable-headed terms) — **`0` mismatches**.
   * **`m7` inner-lambda pretty-print & SK round-trip (`P8`):** `1,500` random βη-normal keys (`782` with inner lambdas) — **`0` format failures, `0` round-trip failures**.
4. **Full Differential Soundness (Independent Lazy NbE + η-Contraction Normalizer):**
   * `3,000` random SK terms vs `db_normalize`: `2,996` agree, **`0` disagree**, `4` neither resolves.
   * All `20,134` SK trees (`<= 7` leaves) vs `sk_engine`: **`0` disagreements** (`82` engine abstains; `21` keys only NbE resolves have arity `>= 7`).
   * **100% exhaustive check (not a sample):**
     * All `2,332` E2 P16 universal laws: **`0` false `PROVED`**.
     * All `6,310` E3 P32 universal laws: **`0` false `PROVED`**.
     * All `280` archived direct multiplication-table samples: **`0` false `PROVED`**.
     * All `4,713` E4 online traces (`NF(fi·ai) = NF(orig) = NF(rewritten) = key(resolved)` + bank keys equal): **`0` failures**.
     * All `3,086` snapshot laws: **`0` false `PROVED`**.
   * Instrumented rerun of `seed = 38011`: **`0` `eval_demand` calls inside `extract_endogenous_knowledge`** at P8 and P16; allocations, cache, bank, and RNG state unchanged; all `2,700` P16 verifier statuses (`229` mult-table, `200` ground samples, `556` `PROVED` + `1,715` `REFUTED` conjectures) agree with independent NbE.
   * Ground-sub audits: `0` refuted of `1,120` samples (`46` `UNRESOLVED`; NbE resolved `2` of the `46`, both equal).

---

## 2. Severity-Classified Findings (Verbatim Attribution)

### CRITICAL (`0`) / MAJOR (`0`)
None.

### MINOR (`3` — logged for FKC-039 remediation; frozen `b41fd4d` preserved unchanged)

| ID | Location | Finding | Lead Disposition |
|---|---|---|---|
| **m-A** | `protomind_core/core.py:1644`, `fkc038/run.py:1761` | `sk_eval_allocs` in `extract_endogenous_knowledge` is returned as literal `0`, not measured via a delta counter, so `endo_sk_eval_allocs_all_zero` cannot fail mechanically. Factually verified true by reviewer's instrumented probe (`0` `eval_demand` calls). | Accepted. Replace literal `0` with measured `exec_allocs`/`unique_eval_calls` before/after delta in FKC-039. |
| **m-B** | `fkc038/verify.py:308`, `:524` | `m6` fix is partial: verdict recomputation imports `run.evaluate_all_verdicts`, and `verify.py` does not live-replay full mult-table counts, ground-sample counts, H2b support strata, H2c bilateral comparisons, or E4b `new_u_hard` (keys not archived). Reviewer independently verified all of them with `0` discrepancies. | Accepted. Inline standalone verdict formulas and archive/replay remaining fields in FKC-039. |
| **m-C** | `protomind_core/verifier.py:858`, `:915`, `:649` | Three caller-boundary gaps in `m8` cache key (none reached by any repo caller): (1) key includes only tools referenced by the law, whereas fresh check requires all `lemma_db` entries closed (`P6e` vs `P6g`); (2) caller-supplied `_law_cache` is trusted if pre-poisoned (`P6j`); (3) JSON-list `lemma_db` raises `TypeError` instead of returning `INVALID_EVIDENCE` (`P6k`). | Accepted. Fix all 3 in `protomind_core` v1.3.0 (check full `lemma_db` closedness independently of cache, keep cache internal/opaque or hash-bound, coerce/reject list inputs cleanly). |

### DISCLOSURES (`9` — `D1`–`D9`, plus Regression Note)

| ID | Topic | Detail |
|---|---|---|
| **D1** | Decides `H3a` | On `CONT68_H9_SURV` `seed = 38039`, sampled bank node `4421` hits `normalize_db_depth` because `verify_sk_dag_nodes` (`verifier.py:542`) does not forward `max_depth`, leaving the default `96` (`:345`). Child `8394` is marked `unresolved_parent`. At `max_depth = 400`, node `4421` is **`PROVED`** with exact canonical key match in `173` steps (confirmed by independent NbE). Resource limit, not soundness error; `H3a = NOT_SUPPORTED` stands strictly per registered criterion. |
| **D2** | Allocation vs compute matching | E3 wall times: `SURV ~8.6 s`, `UNIF ~2.6 s`, `NO_REUSE_H21 ~17.4 s`. E4a total wall times: `ENDO 7.23 s`, `BASE 4.48 s`, `BATCH 4.23 s` (theory time `ENDO 2.44 s` vs `BATCH 0.29 s`). `ENDO` verifier `db_ops` are not charged against the allocation cap while `BATCH` is charged `72.5k–91.8k` `theory_allocs`, giving `ENDO` ~`81k` more `exec_allocs` (favors `ENDO` on `H4b` `evals_saved`). `BATCH` verifier ops are not separately itemized (`core.py:1788`). |
| **D3** | No net compute saving in `H4a` | `ENDO_LAW_FB` saves `383–548` `eval_demand` calls but uses **61% more total wall time** than `BASE_NO_LAW` (`7.23 s` vs `4.48 s`), with neutral `u_hard` (`p = 0.6094`) and lower `beyond_SK7` (`p = 0.9766`). |
| **D4** | Corpus composition & novelty scope | E2 P16 `SURVIVAL_RETAIN` universal laws are `95.1%–97.8%` 1-variable (`91–107` variable-dropping per seed; `5–13` multi-variable per seed). `H2c` novelty means outside the 6 fixed batch template shapes and not joinable within 6 rewrite steps of batch `T_min` — not non-derivability in general equational logic. |
| **D5** | Structural K/S exclusion | K/S-violation criteria pass by construction because promoted tool lists exclude eids `0` and `1` (`core.py:670-671`). |
| **D6** | Registry wording on `H2b` support | Support counts come primarily from `app_cache` ground equations that are not individually verified (only `200` random samples + all direct mult-table equations are verified per seed), despite registry phrase "verified ground collisions". Refutations themselves are 100% real (`1,715/1,715` confirmed by NbE on `seed = 38011`). |
| **D7** | `UNRESOLVED` ground-sub share | `46 / 1,120` (~`4.1%`) ground-substitution samples are `UNRESOLVED`, so "`0` refuted" covers ~`95.9%` of samples. |
| **D8** | Pilot provenance & cadence | Registration (`0bcc14b`) to freeze (`b41fd4d`) elapsed ~30 min (`~3,450` added lines). Excluded pilot (`seed = 38003`) predated registration and lives in scratch (not in repo). All met thresholds clear by large margins (e.g., `8,991–9,895` vs `>= 1,000` ground eqs). |
| **D9** | Multi-factor contrast & solver time | `NO_REUSE_H21` differs from `FIXED36_H9_SURV` in both horizon (`21` vs `9`) and policy (`uniform` vs `survival`), chosen because `H = 17` stalled at 32p. In E4b, survival solver takes ~`1.8×` wall time of uniform. |

* **Regression Disclosure (Live Tree vs Frozen Snapshots):** Because `protomind_core` was upgraded in place to v1.2.0 (`17 → 26` control battery, updated file hashes), running `fkc037.verify` on the live tree reports expected `code_sha256` and `control_battery` mismatches; running `fkc037.verify` on detached snapshot `16fb0ac` returns **`PASS` (`rc = 0`, `26.62 s`)**, and `fkc036.verify` on detached snapshot `a6c0866` returns **`PASS CLEAN_EXACT RFC8259_STRICT`**.
* **Reviewer Operational Note:** One read-only reviewer probe invoked a PowerShell pipe (`| Select-String`); zero effect on repository state.

---

## 3. Independent Verdict Recomputation Table (Reviewer)

| Hypothesis | `summary.json` | Reviewer Independent | Criteria | Match |
|---|---|---|---:|---|
| `H1a` | `SUPPORTED` | `SUPPORTED` | 10/10 | Exact |
| `H1b` | `SUPPORTED` | `SUPPORTED` | 11/11 | Exact |
| `H2a` | `SUPPORTED` | `SUPPORTED` | 9/9 | Exact |
| `H2b` | `SUPPORTED` | `SUPPORTED` | 2/2 | Exact |
| `H2c` | `SUPPORTED` | `SUPPORTED` | 1/1 | Exact |
| `H3a` | `NOT_SUPPORTED` | `NOT_SUPPORTED` | 16/17 | Exact |
| `H3b` | `NOT_SUPPORTED` | `NOT_SUPPORTED` | 2/4 | Exact |
| `H4a` | `SUPPORTED` | `SUPPORTED` | 7/7 | Exact |
| `H4b` | `NOT_SUPPORTED` | `NOT_SUPPORTED` | 2/4 | Exact |
| `H4c` | `SUPPORTED` | `SUPPORTED` | 2/2 | Exact |
