# FKC-041 Independent Blind Review Record

* **Review Agent:** `blind-review-fkc041` (`reviewer`, read-only, fresh context)
* **Task ID:** `task_agent_mxfzd1ta_g`
* **Protocol:** Blind adversarial audit executed read-only **prior to creation of any `fkc041/*.md` narrative result documents**, with no Lead conclusions, interpretations, or verdict tallies disclosed.
* **Overall Rating:** **`PASS_WITH_DISCLOSURES`** (contingent on disclosing `MAJ-1` — that under the strict registered `H1a` wording, `H1a` is `NOT_SUPPORTED`, giving **`9/12`** vs archived coded `10/12` — plus items 2–11 below; all satisfied in `fkc041/RESULTS.md` §0 and §§1–4).
* **Mathematical Soundness Conclusion:** Equational-entailment, Birkhoff countermodel, and `SINGLE_CTX_SUBST` conditional Horn machinery verified sound — `0` false non-entailments, `0` unsound proof traces, and `0` refuted conjectures admitted as universal laws.
* **Severity Counts:** **`0 CRITICAL` / `1 MAJOR` (`MAJ-1`) / `7 MINOR` (`m-1`–`m-7`)** (plus `1` non-blocking stale-docstring note at `protomind_core/core.py:1` and `:1458`).
* **Repo Untouched:** Confirmed read-only audit; reviewer audit scripts stored exclusively in scratch `audit_fkc041_r1/` (`a3_archive.py`, `a4_replay.py`, `a5_more.py`).

---

## 1. Independent Evidence Executed by Reviewer

1. Confirmed commit chain `f92be29 -> 39153bf -> 6394119` (`39153bf`: registries, `REGISTRATION_SHA256SUMS`, `AGENTS.md` only; `6394119`: code only, `0` registry lines), `0` diff in `fkc001/`–`fkc040/`, `sk_engine.py`, and `verifier.py`.
2. Confirmed `run.zip` and `summary.json` SHA-256 vs `SHA256SUMS`, `8/8` `code_sha256` and `5/5` `registry_sha256` entries vs `6394119` blobs and working tree, `code_or_registry_dirty == false`, and exact seed exclusivity (7 registered primes; pilot `41011` absent).
3. Executed strict `python -B -u fkc041/verify.py --zip fkc041/results/run.zip` (no `--allow-code-drift`): exited `0` in `34.9 s`, zero `fkc041.run` imports.
4. (`a3_archive.py`) Re-verified archived countermodels (all `511`, **also** against the larger un-subsumed union of laws; `0` `finite_magma_2` in E3, `232` `sk_reinterp_fresh_const`), proof traces, Horn certificates, bounded domains, LOO targets, and ran a **variable-renamed BFS test** bypassing the `literal_member` shortcut on all `7,905` E3 members (`7,905 / 7,905` `ENTAILED_VERIFIED` with replayable traces). Also confirmed `84 / 105` E2 checkpoints contain LGG pairs whose parents are not both active, and `11 / 11` `wrapper_extends_finite_domain` witnesses are valid.
5. (`a4_replay.py`) Replayed `survival 41017`: `P16` active/ever-seen digests and all `300` `P24` targets reproduced identically. Audited full candidate-registration lineage (finding `m-6`) and underlying edge re-expression (finding `m-7`).
6. (`a5_more.py`) Live-checked all `ProtoMindCore` emitted ledgers (uncovering `MAJ-1`), live `v1` vs `v2` support counters across `P4–P16` on `41017` (`0` mismatches), and semantically re-proved `1,184 / 1,184` E4 ground equations on `41017`.

*Open audit-coverage note from reviewer:* Candidate-registration lineage, underlying edge re-expression, and live `v1`/`v2` counter checks ran on `survival 41017` only.

---

## 2. Severity-Classified Findings & Lead Dispositions

### CRITICAL (`0`)
None. Frozen commit `6394119` and `fkc041/results/run.zip` remain untouched byte-for-byte.

### MAJOR (`1` — Preserved Frozen; Strict Registered Tally Disclosed)

| ID | Location | Finding | Lead Disposition |
|---|---|---|---|
| **MAJ-1** | `fkc041/run.py:596`; `protomind_core/core.py:4098`, `:4484`, `:5731` | Registered `H1a` text requires `accounting_boundary` on "all emitted ledger dictionaries", but `run.py:596` checks only `5` hand-picked ledgers. Live check shows ledgers emitted by `extract_endogenous_knowledge` (`:4098`), `derive_knowledge_from_knowledge` (`:4484`), and `discover_laws` (`:5731`) omit `accounting_boundary`, and E1 invokes two of them (`_ext`, `dl_res`). Under the registered wording, `H1a` fails (`9/12`); `m40-9` is partial and the `m40-11` description/criterion mismatch recurs. | **Accepted (verified verbatim at `core.py:4098,4484,5731` and `run.py:596`).** Keep `6394119` and `run.zip` untouched post-run; prominently report **both** strict registered-text tally (`9/12`, `H1a = NOT_SUPPORTED`) and archived coded tally (`10/12`) in `RESULTS.md` header, §0.1, §1, `EXECUTION_STATE.md`, and `RESUME_HANDOFF.md`. Add `accounting_boundary` to all 3 remaining ledgers and inspect all ledger dicts programmatically in the next phase. |

### MINOR (`7` — Disclosed & Logged for Next Phase)

| ID | Location | Finding | Lead Disposition |
|---|---|---|---|
| **m-1** | `core.py:1245-1262`, `:3360-3361`; `run.py:736-760`; `verify.py:847-850` | Several checks pass tautologically: `7,905` E3 and `855` E1 literal self-entailment checks hit the `literal_member` shortcut without running BFS; `online_uncached_rewrite_fallback_calls` increments right beside `online_uncached_rewrite_none`; the E1 dual-parent LGG probe re-implements supersession inside `run.py` instead of calling `update()`. Mitigating evidence: reviewer's variable-renamed BFS passed `7,905/7,905`; E2 dual-parent check hit `84/105` inactive-parent checkpoints; E1 forced-None probe passed `3/3`. | **Accepted.** Disclosed in `RESULTS.md` §0.6, §1, and §4 alongside the mitigating evidence. Add variable-renamed BFS gate and increment fallback counter inside the actual `_apply_ids` call branch next phase. |
| **m-2** | `core.py:4835-4897` | `H3c` is true by construction: all `3,840` expanding records replace a leaf constant with `[f, a]` (`size_delta = +2`), and every run has `tested = proved = recorded = 120 × rounds`. | **Accepted.** Disclosed in `RESULTS.md` §0.4 and §1 that `H3c` confirms sound capped execution and provenance recording only. |
| **m-3** | `run.py:1545-1547`, `:1971-1975` | Seven registered criteria are hard-coded to `0` in `summary.json` and omitted from `run.py`'s `H3a`/`H4a` predicates; only `verify.py` measures them (confirming `0` for all `7`). | **Accepted.** Disclosed in `RESULTS.md` §0.9 and §1. Compute directly in `run.py` next phase. |
| **m-4** | `verify.py:943`, `:1031`, H1a/H1b blocks | `verify.py` still trusts several archived fields (`m40-8` partial): H1a/H1b counters/booleans, E2 boundary flags/LGG counters, E3 manipulation/ground-sub counts, E4 active/ever-seen digests, `online_nf_mismatches`, and `wrapper_extends_finite_domain`; E4 ground steps checked by digest; live replay covers `survival 41017` only. Reviewer independently re-proved `1,184/1,184` E4 ground eqs and `11/11` domain-extension witnesses. | **Accepted.** Noted in `RESULTS.md` §1 and logged for `verify.py` hardening next phase. |
| **m-5** | `run.py:588` | `discover_laws_gs_eval_calls` actually stores the total `discover_laws` eval delta (`1,170`), not the ground-substitution-only count (`1,170 == 1,170` exact-delta check remains valid). | **Accepted.** Named accurately in `RESULTS.md` §1 and `EXECUTION_STATE.md`. |
| **m-6** | `run.py:1700-1731` | `witness_disjoint` does not prove full causal independence: full candidate-registration lineage on `survival 41017` showed `1` trace marked `witness_disjoint` in each of the `6` LOO regimes was linked to the left-out target; derived `LAW_ONLY_ITER` lineage is not tracked. | **Accepted.** Framed strictly as a lower bound on dependence in `RESULTS.md` §0.8 and §4. |
| **m-7** | `run.py:268-273`, `core.py:1653-1672` | `P24` novelty uses canonical representation key rather than `(fi, ai)` application edge (`20/300` sampled targets on `41017` re-express edges seen by `P16`; `9/126` covered `T2ab+T1`, `2` using the edge's `P16` form; `H4b` gain remains `>= 35`). Stride sampling stops before the tail of sorted lists (`261/5,661` items skipped on `41051`). | **Accepted.** Disclosed in `RESULTS.md` §0.7 and §1. Use edge-level deduplication and uniform seeded sampling next phase. |

*Non-blocking:* Stale `"v1.4.0"` docstrings at `protomind_core/core.py:1` and `:1458` left untouched post-freeze to preserve `0` code drift; logged for cleanup in the next phase.

---

## 3. FKC-040 Remediation Scorecard (`M40-1`, `M40-2`, `m40-1`–`m40-11`)

| Prior ID | Status | Reviewer Basis |
|---|---|---|
| `M40-1` | **FIXED** | Leaf counting via `_pleaves`; eligible `> 0` on `14/14`; `gl_reduce` `453/453 PROVED`; `gl_expand` `3,840` tested/proved |
| `M40-2` | **FIXED** | BFS seeded from original pair (`7,905/7,905` renamed members entailed); 3-valued status; `bidir_equational_entailed` delegates; `511/511` countermodels re-verified (incl. un-subsumed union); `0` `finite_magma_2` in E3 |
| `m40-1` | **FIXED** | Strict frozen `verify.py` exits `0` without `--allow-code-drift` (`33.96 s` / `34.9 s`) |
| `m40-2` | **FIXED** | `rollout_config.limits` matches `sk_engine.DEFAULT_LIMITS` verbatim; `0` registry amendments |
| `m40-3` | **FIXED** | Live `v1` vs `v2` support counters at `P4–P16` (`41017`): `0` mismatches |
| `m40-4` | **FIXED** | Core dual-parent LGG & eviction correct (`84/105` ckpts active); probe caveat in `m-1` |
| `m40-5` | **PARTIAL** | See `m-1`, `m-2` |
| `m40-6` | **FIXED** | Increments at `core.py:5626,5634`; metric label note in `m-5` |
| `m40-7` | **FIXED** | Fallback reaches `_apply_ids`; `rw_none > 0` on `5/7` seeds (`18 == 18`); `0` NF mismatches |
| `m40-8` | **PARTIAL** | See `m-4` |
| `m40-9` | **PARTIAL** | See `MAJ-1` (`5/8` ledger sites updated; `3` missed) |
| `m40-10` | **PARTIAL** | Pool cap raised to `600`, but `survival` `GL_REDUCE` still stops at rd `1` on `2/7` seeds and `GL_BOTH` on `3/7`; round-1 `refutation_spec` policy recorded |
| `m40-11` | **PARTIAL** | Dual `eval_demand` patching, cumulative+delta snapshot counters, and `UNRESOLVED` handling fixed; `H1a` description/criterion mismatch remains (`MAJ-1`) |
