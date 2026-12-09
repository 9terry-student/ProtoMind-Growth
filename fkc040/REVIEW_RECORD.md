# FKC-040 Independent Blind Review Record

* **Review Agent:** `blind-review-fkc040` (`reviewer`, read-only, fresh context, `anthropic-oauth/claude-opus-5-5`, effort `xhigh`)
* **Task ID:** `task_agent_mxfvyhgy_f`
* **Protocol:** Blind adversarial audit — reviewer inspected the repo and archive read-only prior to creation of any `fkc040/*.md` narrative result documents, with no Lead conclusions or verdict tallies disclosed.
* **Overall Rating:** **`PASS_WITH_DISCLOSURES`** (contingent on disclosing `M40-1` and `M40-2` without claiming concrete ground relations entered expansion, without interpreting `H3b = NOT_SUPPORTED` as a scientific null, and dropping the invalid per-operator non-entailment counts — all satisfied in `fkc040/RESULTS.md` §0, §1, §4, and §5)
* **Severity Counts:** **`0 CRITICAL` / `2 MAJOR` (`M40-1`–`M40-2`) / `11 MINOR` (`m40-1`–`m40-11`)**
* **Verdict Agreement:** **`11 / 11` hypotheses exact match** (`9 SUPPORTED / 2 NOT_SUPPORTED`: `H3b`, `H4c`), verified independently with both the frozen `b107d48` verifier (which failed on replay bytes only) and the post-run amended `fkc040/verify.py` (`0` errors under `--allow-code-drift`).
* **Repo Untouched:** Confirmed read-only audit.

---

## 1. Independent Evidence Executed by Reviewer

1. Ran the edited `fkc040/verify.py` with `--allow-code-drift`: `PASS`, `0` errors (`code_drifted = ["fkc040/verify.py"]`).
2. Ran the frozen `b107d48` `fkc040/verify.py` from a scratch snapshot: `1` error (`"replay E2 state_json_bytes mismatch at P20"`, exit `1`).
3. Executed a live `PERS_V1_HIST` vs `PERS_V2_COMPACT_LOSSLESS` support-count comparison on seed `40013` up to P16 (uncovering `m40-3`).
4. Executed an entailment literal-membership re-check across all `14` E3 runs (uncovering `M40-2`: `948/957` laws flagged `non_entailed_by_law_iter` are literal members of `LAW_ONLY_ITER`).
5. Verified archive integrity (`run.zip` SHA-256 `0dc41e00…`, all `8` `code_sha256` entries vs `b107d48` blobs, all `4` registry hashes, `code_or_registry_dirty: false`, seed lists), historical immutability (`fkc001/`–`fkc039/`, `sk_engine.py` `4782b826…`), PEP 562 lazy import isolation, and spot-checked E1–E4 payloads.

*Open provenance note raised by reviewer:* Git state alone cannot independently establish whether any confirmatory seed was executed prior to the pre-execution `E2`/`E4` limits amendment in `b107d48`.

---

## 2. Severity-Classified Findings & Lead Dispositions

### CRITICAL (`0`)
None. Frozen commit `b107d48` and `fkc040/results/run.zip` remain untouched byte-for-byte.

### MAJOR (`2` — Material Claim Restrictions; Verdicts Preserved Frozen)

| ID | Location | Finding | Lead Disposition |
|---|---|---|---|
| **M40-1** | `protomind_core/core.py:3844`, `:212-217`, `fkc040/registry/E3…json` | `ground_law_overlap` filters `_psize(gl) <= ground_overlap_max_lhs_size` (`2`), but `_psize` counts AST nodes so every direct-multiplication equation `[f, a] = e` has `_psize = 3`. `ground_eqs_eligible = 0` on `14/14` E3 runs (`212–291` equations passed; counts `0/0/0/0/0`), and `0` E4 runs record a `ground_law_overlap` hit. Thus `H3a`'s `deductive_ground_overlap_refuted_eq` passes vacuously, `H3b` tested `refutation_spec` alone, and E3/E4 expansion never touched concrete ground relations. | **Accepted (confirmed directly by Lead).** Keep verdicts frozen; annotated `H3a` as partly vacuous and `H3b` as **not validly tested / inconclusive** in `RESULTS.md` §0, §1, §4, §5. Fix size unit and add an `eligible > 0` manipulation check in a future prospective phase. |
| **M40-2** | `protomind_core/core.py:827-836` | `bidir_equational_entailed` rewrites both `lhs` and `rhs` forward first and seeds BFS queues exclusively from `(nl, nr)`. In non-confluent rule sets the original pair cannot be recovered: `948 / 957` laws flagged `non_entailed_by_law_iter` are literal members of the very `LAW_ONLY_ITER` rule set checked against (e.g., `[[32, 5], x0] -> [4, 5]`). Inflates non-entailment, so `H3b = NOT_SUPPORTED` still holds, but archived flags, per-source non-entailed counts, and representative non-entailment labels are invalid. | **Accepted (verified at `core.py:827-836`).** Retracted and omitted all `non_entailed_by_source` counts, archived flags, and the non-entailment label on `sample_refutation_spec_non_entailed` from `RESULTS.md` §0 and §4; report only exact ordered-pair literal absence for `refutation_spec` (`5` survival, `4` uniform). Seed BFS from original `(lhs, rhs)` in a future phase. |

### MINOR (`11` — Logged for FKC-041 Remediation)

| ID | Location | Finding | Lead Disposition |
|---|---|---|---|
| **m40-1** | `fkc040/verify.py:905-910` | Frozen `verify.py` (`e603f890…` at `b107d48`) exits `1` on `"replay E2 state_json_bytes mismatch at P20"`. The post-run edit (`79f9d6a2…`) passes the registered final-checkpoint flags and passes with `0` errors only under `--allow-code-drift`. | **Accepted.** Committed as a documented post-run verifier amendment; never claim frozen `verify.py` passed (`RESULTS.md` §0, `EXECUTION_STATE.md`, `RESUME_HANDOFF.md`, `summary.json`). |
| **m40-2** | `fkc040/registry/E2…json`, `E4…json` | `pre_execution_amendment_note` says "solely" to replace invalid `max_depth` with `sk_engine.DEFAULT_LIMITS`, but also lowered `max_steps` (`4000 → 400`) and `max_allocs` (`8000 → 1200`) and added the remaining default keys (matching FKC-039 and pilot `40009`). Dropping `max_depth` alone was valid. | **Accepted.** Disclosed exact diff (`max_steps`, `max_allocs`, added keys) and the git-only audit limit regarding pre-amendment execution in `RESULTS.md` §0 and `EXECUTION_STATE.md`. |
| **m40-3** | `protomind_core/core.py:957-966` | Compact v2 state increments `proved`/`refuted_meta` support by `+1` on every re-registration regardless of source (`is_lgg`), whereas v1 separates `cand_sup` and `lgg_pair_sup`. Seed `40013` P16: `6/524` proved-law and `7/59` refuted-conjecture supports differ (e.g., `(L0 x0) = x0`: `74` in v1 vs `149` in v2). Affects E3 `refutation_spec` top-40 truncation (`7` runs had `41–52` eligible). | **Accepted (verified at `core.py:957-966`).** Qualified v2 as lossless for key sets only, not support counts, in `RESULTS.md` §0, §3, §4. |
| **m40-4** | `protomind_core/core.py:1249` | `active_only` ties LGG candidate active support only to the newly conjectured ground equation `gk`, and LGG buckets never evict superseded partners, leaving stale evidence counted as active. | **Accepted (verified at `core.py:1249`).** Logged for FKC-041 bucket eviction / dual-parent tracking. |
| **m40-5** | `protomind_core/core.py:764-769`, `self.proved` | `retracted_proved_count` is always `0` by construction (nothing deletes from `self.proved`), 5-key `tested` is defined as the sum of the other four fields (making sum-identity checks tautological), and active `<=` historical verified counts follow nearly directly from active `<=` historical support. | **Accepted.** Noted in `RESULTS.md` §1; replace tautological gates with behavioral/invariant checks in FKC-041. |
| **m40-6** | `protomind_core/core.py:4461`, `:4468` | `discover_laws` ground-substitution `eval_demand` calls charge `theory_allocs` but are not added to `unique_eval_calls`. E1 probed `ground_sub_samples = 0`, missing the gap at default `6`. | **Accepted (verified at `core.py:4461,4468`).** Increment `unique_eval_calls` and test `ground_sub_samples > 0` in FKC-041. |
| **m40-7** | `protomind_core/core.py:2643-2650`, `:2657` | When an uncached rewrite evaluates to `None`, `resolved_by_law = True` suppresses fallback direct evaluation and leaves the original application uncached (`2–22` times/seed), recounting hits on re-encounter. Allocation charging itself is honest (~`1.199M` `exec_allocs`, matched across arms). | **Accepted (verified at `core.py:2643-2657`).** Disclosed in `RESULTS.md` §5; fix fallback in FKC-041. |
| **m40-8** | `fkc040/verify.py` | Partial `m39-C`: `H1a`/`H1b` trust archived booleans; replay skips v1 byte denominator and `FULL_REBUILD` Tier 1 hashes; explanation coverage checks emitted traces only; LOO ground steps are not checked for membership in active Tier 1; `H4c` panel intersections are not recomputed. | **Accepted.** Noted in `RESULTS.md` §1; expand raw recomputation in FKC-041. |
| **m40-9** | Code / archive ledgers | Online refresh verifier `db_ops` (`1.0–4.6M` per seed in `UNIFIED` arms vs `0.2–0.4M` in `INCR`) sit outside `exec_allocs` without an in-code/in-archive boundary field. | **Accepted.** Disclosed explicitly in `RESULTS.md` §5 and `EXECUTION_STATE.md`; embed boundary metadata in FKC-041 ledgers. |
| **m40-10** | `protomind_core/core.py:4048` | All `7/7` `survival` E3 runs stop after round `1` at `pool_cap = 400`, and `refutation_spec` executes only in round `1`. | **Accepted.** Disclosed in `RESULTS.md` §4.1. |
| **m40-11** | `fkc040/run.py:115-134`, `H2a`, E4 snapshots | `run.py` patches only `core.eval_demand` while registry says `sk_engine.eval_demand` (functionally bound at import; positive control `1,766`; `verify.py` patches both). `H2a` text says `"REFUTED"` for direct-mult while code checks `REFUTED + INVALID_EVIDENCE` (allowing `UNRESOLVED`, though measured `UNRESOLVED = 0`). E4 law snapshots store cumulative-only 5-key counters. | **Accepted.** Disclosed in `RESULTS.md` §1–§2. |

---

## 3. Reviewer Audit Check Table

| Audit Area | Outcome | Key Notes |
|---|---|---|
| Historical immutability | **PASS** | `fkc001/`–`fkc039/` `0` diff since `71c6ab8`; `sk_engine.py` unchanged (`4782b826…`) |
| Registry pre-execution amendment | **PASS with disclosure** | `38537fc` locked pre-code; `E2`/`E4` limits + note changed (`m40-2`) |
| Registry-vs-code parity (`m39-B`) | **PARTIAL** | Criteria match executable predicates, but `M40-1`, `m40-5`, `m40-11` |
| `m39-A` (`VerifyCache`) | **PASS** | No tamper-resistance claim; raw dict & subclass rejected; battery `32/32` |
| Verifier isolation | **PASS** | `verifier.py` stdlib-only (`enum`, `json`); `0` `fkc*` imports; lazy import live-verified |
| `m39-C` (`verify.py`) | **PARTIAL** | Zero `fkc040.run` imports, `law_max_ops = 500k`, `pat_has_primitive_ks` on all archived admitted laws; see `m40-1`, `m40-8` |
| `m39-D` (accounting) | **PARTIAL** | All `verify_sk_dag_nodes` call sites record `stats`, `total_wall_sec_incl_serialize` & online bytes present; see `m40-6`, `m40-9` |
| `m39-E` (direct `eval_demand` probe) | **PASS** | `0` calls across extract, update, expand, online refresh, and replay |
| 5-key completeness | **PASS (tautological)** | Exact sums everywhere; see `m40-5` |
| v2 compaction soundness | **PASS (key sets)** | `70/70`, `35/35`, `7/7`, live replay exact; support counts not lossless (`m40-3`) |
| `support_policy` | **PARTIAL** | See `m40-4`, `m40-5` |
| `expand_equational_knowledge` non-staging | **PASS w/ `M40-1`** | Non-staged, no evaluator priors, `0` refuted admitted; concrete relations unused (`M40-1`), `survival` 1 round (`m40-10`) |
| `bidir_equational_entailed` | **FAIL** | Forward-rewrite-before-BFS bug (`M40-2`, `948/957` false non-entailment); claims retracted |
| Online `uncached_rewrite_exec` accounting | **PASS** | `8,058` traces, `0` failures, `0` NF mismatches; disclose `m40-7` |
| Archive integrity | **PASS** | `run.zip` `0dc41e00…`, `8/8` code hashes, `4/4` registry hashes, `dirty = false`, `11/11` verdicts exact |
