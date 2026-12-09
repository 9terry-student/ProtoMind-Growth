# FKC-040 Official Experimental Results — Continued Development of Acquired Knowledge

* **Phase:** FKC-040 (`protomind_core` v1.4.0, pure untyped `{S, K}`, `CPU_ONLY_ZERO_GRADIENT`)
* **Branch:** `research/protomind-fkc-040-acquired-knowledge-dev`
* **Parent FKC-039 Commit:** `71c6ab8c4d5b24e4a03b311f8516f7404d9fabda` (frozen; `fkc039/results/run.zip` SHA-256 `10a3a23d5e4f9e824bdf230e70bc9e1f95045ce40e965d3ce5705d2acbc2393e`, `10 SUPPORTED / 1 NOT_SUPPORTED`, `H2b`)
* **Initial Registration Commit:** `38537fc94ba6eeffe13a3172b4acdbae17410691`
* **Frozen Code Commit (Official Run):** `b107d48e817f111efa6c597729241940ddd525a7` (`code_or_registry_dirty: false`, includes pre-execution E2/E4 `rollout_config.limits` amendment — see §0)
* **Official Confirmatory Archive:** `fkc040/results/run.zip` (`962,263 B`, SHA-256 `0dc41e00504a9aa8ee25c54abc6a3e3ec0528f929b8f0888fa34004a779328c2`), `fkc040/results/summary.json` (`3,128 B`, SHA-256 `71169641dc5d2937d5bcc4174c44e0b0d53252985eebbaa502437ae4e72fb95f`)
* **Scale / Runtime:** `--scale 1.0`, `788.53 s` (`E1 4.72 s`, `E2 367.35 s`, `E3 114.13 s`, `E4 291.16 s`) on Python `3.13.2` / `Windows-11-10.0.26300-SP0`
* **Confirmatory Prime Seeds (`n = 7`):** `[40013, 40031, 40037, 40039, 40063, 40087, 40093]` (excluded pilot seed: `40009`; pilot-informed hypothesis design noted below)
* **Official Frozen Tally:** **`9 SUPPORTED / 2 NOT_SUPPORTED`** (`H3b` — **not validly tested / inconclusive**, see `M40-1`; `H4c` — **null**)
* **Independent Blind Review (`blind-review-fkc040`):** **`PASS_WITH_DISCLOSURES`** (`0 CRITICAL / 2 MAJOR / 11 MINOR`; `11/11` verdicts exact match; see `fkc040/REVIEW_RECORD.md`)

---

## 0. Mandatory Material Disclosures & Retracted Claims

Before reading any study result below, note the following material conditions established jointly by Lead inspection and the independent blind review (`fkc040/REVIEW_RECORD.md`). **No frozen verdict, archive byte, or implementation file from `b107d48` was altered.**

1. **`M40-1` — Concrete ground relations were NEVER used in E3 or E4 expansion (`ground_law_overlap` never ran):** In `protomind_core/core.py:3844`, candidate direct-multiplication equations `[f, a] = e` are filtered by `_psize(gl) <= ground_overlap_max_lhs_size`, where the E3 registry sets `ground_overlap_max_lhs_size = 2`. Because `_psize` (`core.py:212-217`) counts AST nodes (`_psize([f, a]) = 3`), **zero** equations qualified on all `14/14` E3 runs (`ground_eqs_eligible = 0` while `212–291` direct-multiplication equations were supplied; operator 5-key totals `0/0/0/0/0`), `sample_ground_law_overlap` in `e3.json` is empty `[]`, and **zero** E4 runs record a `ground_law_overlap` hit. Consequently:
   * Neither E3 `UNIFIED_ITER` nor E4 `endogenous_unified` incorporated concrete ground relations into law expansion; they differed from law-only iteration exclusively by adding `refutation_spec`.
   * `H3a`'s check `deductive_ground_overlap_refuted_eq` (`0 == 0`) passed **vacuously**.
   * `H3b`'s `NOT_SUPPORTED` verdict **must not be interpreted as a scientific null** of cross-artifact expansion; it is classified as **not validly tested / inconclusive** (`refutation_spec` alone produced `0–3` laws per run).
2. **`M40-2` — `bidir_equational_entailed` falsely flags entailed laws as non-entailed (retraction of descriptive non-entailment counts):** In `protomind_core/core.py:827-836`, `bidir_equational_entailed` rewrites both `lhs` and `rhs` forward before seeding the bidirectional BFS queues exclusively from the rewritten terms `(nl, nr)` rather than the original pair `(lhs, rhs)`. Under a non-confluent reducing rule set, the original equation cannot be recovered if another rule fires first. The blind reviewer's probe showed **`948 / 957`** laws flagged `non_entailed_by_law_iter` in E3 are literal members of the very `LAW_ONLY_ITER` rule set checked against (e.g., `[[32, 5], x0] -> [4, 5]`). Because this bias only inflates non-entailment counts, `H3b = NOT_SUPPORTED` stands mathematically under the frozen predicate. However, **this document retracts and omits all archived `non_entailed_by_source` counts, `non_entailed_by_law_iter` flags, and the non-entailment label on `representative_knowledge.sample_refutation_spec_non_entailed`**. Where `refutation_spec` uniqueness is reported below, only exact ordered-pair set absence from `law_only_iter`'s combined minimal lists is stated (`5` survival, `4` uniform).
3. **`m40-1` — Post-run `fkc040/verify.py` replay fix (frozen verifier does NOT pass):** Running the committed frozen `fkc040/verify.py` (`e603f890…` from `b107d48`) against `run.zip` fails (exit `1`, `37.34 s`) with `"replay E2 state_json_bytes mismatch at P20"` because `_live_replay_seed` passed `verify_direct_mult_all=False` and `verify_ground_sample_count=0` at P20 instead of the registered final-checkpoint flags. After patching lines `905–910` (post-run SHA-256 `79f9d6a2…`), `fkc040.verify --archive fkc040/results/run.zip --allow-code-drift` passes with **`0` errors** (`38.46 s`), reporting `code_drifted = ["fkc040/verify.py"]`. The frozen verifier itself did not pass; the patch is committed as a documented post-run verifier amendment.
4. **`m40-2` — Pre-execution registry amendment (`38537fc → b107d48`) changed more than the invalid key:** The `pre_execution_amendment_note` added to `E2_PERSISTENT_COMPACTION_AND_LIFECYCLE.json` (`47931cfc… → 6d9b2f03…`) and `E4_ONLINE_UNIFIED_UTILIZATION.json` (`f85d6139… → f567614b…`) states it was amended "solely" to replace the invalid `max_depth` key in `rollout_config.limits` with `sk_engine.DEFAULT_LIMITS`. Strictly, replacing the dict with `sk_engine.DEFAULT_LIMITS` also lowered `max_steps` (`4000 → 400`) and `max_allocs` (`8000 → 1200`) and specified `max_visits = 4800`, `max_arity = 6`, `max_lambda_depth = 12`, and `max_canon_tree = 1200` (matching FKC-039 and pilot `40009`). Dropping `max_depth` alone would also have been accepted by `sk_engine.eval_demand`. Zero hypotheses, seeds, or pass criteria changed; `E1` and `E3` hashes are unchanged. The `TypeError` was hit during scratch smoke testing prior to any confirmatory seed execution, though git state alone cannot independently prove no confirmatory seed was started beforehand.
5. **`m40-3` — `PERS_V2_COMPACT_LOSSLESS` is lossless for key sets, NOT for support counts:** Re-registering an already-verified key in compact mode (`core.py:957-966`) increments `proved`/`refuted_meta` support by `+1` regardless of source (`is_lgg`), whereas `PERS_V1_HIST` increments separate `cand_sup` and `lgg_pair_sup` tables. On seed `40013` at P16, `6/524` proved-law supports and `7/59` refuted-conjecture supports differ (e.g., `(L0 x0) = x0` has support `74` in v1 vs `149` in v2). Because E3's `refutation_spec` ranks and truncates eligible refuted conjectures to the top `40` by support (and `7` runs had `41–52` eligible), this altered truncation ordering relative to v1.
6. **Preservation of Historical Records & Cancelled FKC-039 Attempt 1:** `fkc001/`–`fkc039/` and `protomind_core/sk_engine.py` (SHA-256 `4782b82659c4c1f8551653f32489efcb2eba54ec311ce3a301355d5c1274deb0`) are untouched byte-for-byte. Frozen negative verdicts FKC-038 `H3a = NOT_SUPPORTED` and FKC-039 `H2b = NOT_SUPPORTED` remain unchanged. Cancelled FKC-039 Attempt 1 (`f26af9c41b172eb906528ec9c2eb647c69166e77`, cancelled in E4 after `3,355 s`; no partial telemetry archived in `repo/`) is preserved by reference without fabricating unavailable telemetry.
7. **Pilot Caveat & Security Framing:** Hypotheses were formulated after pilot diagnostics on excluded prime seed `40009` (`0` occurrences in confirmatory seeds). `VerifyCache` is an encapsulated non-dict Python cache handle; it is **not** claimed to be tamper-resistant against arbitrary in-process Python reflection (`m39-A`).
8. **Provenance Classification:** `HUMAN_SPECIFIED_PRIOR` = `{K, S}`, binary application, demand-driven normal-order `lambda-beta-eta` reduction, compiled DAG tracking, and 4-valued verifier semantics (`PROVED`, `REFUTED`, `INVALID_EVIDENCE`, `UNRESOLVED`). `EXTERNAL_RESEARCH_AGENT` = core loop, policies, `PersistentEndoState`, `expand_equational_knowledge`, explanation tracer, and online rewrite execution. `PROTOMIND_CORE_GENERATED` = rollouts, novel combinators, concrete `app_cache` equivalences, tool DAGs, Tier 1/Tier 2/expanded laws, refuted conjectures (kept `REFUTED`, never admitted), and rewrite traces. `EVALUATOR_ONLY` = `RawSK_{<=7}`, `U_core`, `U_ext`, `U_hard`, and descriptive SK renderings.

---

## 1. Summary of Registered Hypotheses (`72` Executable Checks)

| Hyp | Study | Frozen Verdict | Checks | Key Quantitative Outcome (Exact One-Sided Wilcoxon `p`) | Audit Qualification |
|---|---|---|---:|---|---|
| `H1a` | E1 | `SUPPORTED` | `15/15` | `verifier.py` stdlib-only (`enum`, `json`), lazy isolated, battery `32/32`, deep spine `n=1000` `PROVED`, direct `eval_demand` probe positive control `1,766` vs `0` across all 5 endogenous paths | `m40-8` (archive bools), `m40-11` (`core.eval_demand` patch in `run.py`) |
| `H1b` | E1 | `SUPPORTED` | `11/11` | Tool-DAG stats recorded across all 6 tested ops (`16–29` calls, `1,481–4,007` `db_ops`), `wall_incl_serialize` `0.1400 >= 0.1286 s`, online `endo_state_json_bytes = 92,035`, `discover_laws` `unique_eval_calls` `1,766 → 2,186` (`+420`) | `m40-5` (5-key sum tautological), `m40-6` (`ground_sub_samples=0` hides gap at default `6`) |
| `H2a` | E2 | `SUPPORTED` | `10/10` | Tier 1 parity `70/70`, `v2` vs `v1` law/proved key-set parity `35/35`, P12→P20 round-trip `7/7`, `11,526` P20 laws checked (`2,682` unique) `0` non-`PROVED`, `0` K/S violations, `0` direct-mult (`14,663 PROVED`) & ground-sub (`2,240 PROVED`) refuted, `0` `eval_demand` calls | `m40-3` (support counts differ from v1), `m40-5`, `m40-11` |
| `H2b` | E2 | `SUPPORTED` | `2/2` | `survival` P20 `v2/v1` JSON byte ratio **`0.4029 [0.4008..0.4043]`** (`7/7 <= 0.60`, `p = 1/128`) | Non-gating wall incl. serialize: `v2 4.86 s` vs `v1 4.78 s` (no wall speedup) |
| `H2c` | E2 | `SUPPORTED` | `3/3` | `retracted_proved_total = 0`, `active_only` newly verified `<= hist` (`7/7`), `historical_only_sup_candidates` `5,282–9,844` (`7/7 > 0`) | `m40-4` (LGG active tracking incomplete), `m40-5` (`retracted=0` by construction) |
| `H3a` | E3 | `SUPPORTED` | `9/9` | `6,231` unique new/base laws verified at `law_max_ops=500k` `0` non-`PROVED`, `0` K/S violations, `crit_pair` `0` refuted (`5` unresolved in `survival`), `ground_sub` `537 PROVED / 0 REFUTED / 23 UNRESOLVED`, `0` refuted conjectures admitted, `0` `eval_demand` calls | **Partly vacuous (`M40-1`):** `ground_law_overlap` `tested = 0` |
| `H3b` | E3 | **`NOT_SUPPORTED`** | `0/4` | Frozen predicate bridge counts (`refutation_spec` only): `survival [1, 3, 0, 1, 0, 0, 0]` (`p = 1/8`), `uniform [1, 0, 1, 0, 1, 1, 0]` (`p = 1/16`) | **Not validly tested / inconclusive (`M40-1`); BFS entailment flags unreliable (`M40-2`)** |
| `H3c` | E3 | `SUPPORTED` | `6/6` | `4,643` explanation traces verified (`0` failed, `0` LOO self-use); `LOO_T1 - T2ab = [54, 50, 48, 66, 59, 74, 76]` (`p = 1/128`); margin over `LAW_ITER = [51, 50, 48, 65, 57, 73, 75]` (`p = 1/128`) | `m40-8` (emitted traces checked; LOO step Tier-1 membership not re-checked) |
| `H4a` | E4 | `SUPPORTED` | `6/6` | `8,058` online traces verified (`0` failed, `0` NF mismatch), `25,671` snapshot laws `0` K/S violations, `0` refresh `eval_demand` calls, `21/21` law arms `endo_state_json_bytes > 0`, `28/28` runs `verify_dag_db_ops > 0` | `m40-11` (cumulative-only 5-key counters) |
| `H4b` | E4 | `SUPPORTED` | `4/4` | `UNIFIED_REWRITE_EXEC`: uncached execs `[19, 22, 40, 87, 89, 131, 60]` (`p = 1/128`), cached shortcuts `[179, 158, 236, 557, 808, 699, 385]` (`p = 1/128`) | `m40-7` (`2–22` failed uncached rewrites skipped fallback eval) |
| `H4c` | E4 | **`NOT_SUPPORTED`** | `0/2` | `beyond_sk7(UNIFIED_REWRITE_EXEC) - BASE_NO_LAW = [-216, -155, -134, 339, 572, 251, -928]` (**`p = 15/32 = 0.46875`**) | Valid scientific null (registered falsifiable test); expansion lacked `ground_law_overlap` (`M40-1`) |

---

## 2. E1 — Core v1.4.0 Integrity, Isolation & Accounting (`4.72 s`)

* **Isolation & `m39-A`:** `protomind_core.__version__ == "1.4.0"`. `protomind_core/verifier.py` imports only `["enum", "json"]`; `0` `fkc*` imports across `protomind_core/`; PEP 562 lazy probe confirms `{"core": false, "sk": false}`. `VerifyCache` rejects raw `dict` and subclasses with `INVALID_EVIDENCE` while omitting any tamper-resistance claim. `run_control_battery` passes `32/32`; iterative left-spine check at `deep_spine_n = 1000` (`max_depth = 512`) returns `PROVED`.
* **Direct `eval_demand` Probe (`m39-E`):** Positive control logged **`1,766`** calls; `extract_endogenous_knowledge`, `PersistentEndoState.update`, `expand_equational_knowledge`, `online_incr_refresh`, and `online_unified_refresh` each logged **`0`** calls, with `delta_counters_zero = true`. *(Note `m40-11`: `run.py` patches `core.eval_demand`; `verify.py` patches both `core` and `sk_engine`.)*
* **Accounting (`m39-D`):** `verify_sk_dag_nodes` stats recorded at all 6 probed call sites (`_promote_tools`: `16` calls / `204` steps / `4,007` `db_ops`; `extract`, `persist`, `k2`, `unified_expand`, `discover_laws`: `29` calls / `72` steps / `1,481` `db_ops` each). `PersistentEndoState.update` records `total_wall_sec = 0.1286 s`, `state_serialize_wall_sec = 0.0114 s`, and `total_wall_sec_incl_serialize = 0.1400 s`. Online runs populate `cost_ledger.endo_state_json_bytes = 92,035 B`. `discover_laws` updates `unique_eval_calls` from `1,766 → 2,186` (`delta = 420`, `theory_allocs = 5,712`), though see `m40-6` regarding `ground_sub_samples > 0`.

---

## 3. E2 — Persistent Compaction & Lifecycle Trade-Offs (P20, `367.35 s`)

Checkpoints `[4, 8, 12, 16, 20]` (`75,000 allocs/period`, round-trip split at P12, `direct_eval_demand_calls_total = 0`). Values below are `median [min..max]` across `n = 7` seeds.

### 3.1 `survival` Policy (5 Arms)

| Arm | P20 State Bytes (`ratio / V1`) | Cum. Wall excl. Ser. (s) | Cum. Wall incl. Ser. (s) | Cum. Verifier `db_ops` | P20 `tier2a` / `tier2b` / `proved` |
|---|---:|---:|---:|---:|---|
| `FULL_REBUILD` | `89,475 [57,188..122,636]` | `7.49 [6.51..10.30]` | `7.49 [6.51..10.30]` | `1,219,413 [886,708..2,400,096]` | `234 / 30 / —` |
| `PERS_V1_HIST` | `6,978,793 [5,164,603..8,898,359]` (`1.000×`) | `3.03 [2.55..3.80]` | `4.78 [3.75..6.23]` | `620,929 [493,192..1,085,300]` | `272 / 33 / 753` |
| `PERS_V2_COMPACT_LOSSLESS` | `2,804,731 [2,082,560..3,566,880]` (**`0.4029×`**) | `3.11 [2.49..5.20]` | `4.86 [3.89..6.90]` | `620,929 [493,192..1,085,300]` | `272 / 33 / 753` |
| `PERS_V2_ACTIVE_ONLY` | `4,157,920 [3,087,833..5,242,740]` (`0.5958×`) | `3.58 [2.65..4.96]` | `6.56 [4.55..7.35]` | `594,939 [481,754..1,069,628]` | `269 / 33 / 727` |
| `PERS_V2_PRUNE_STALE_SUP1` | `3,864,555 [2,834,212..4,775,858]` (`0.5528×`) | `3.78 [3.13..5.12]` | `5.48 [4.19..7.01]` | `614,748 [490,001..1,077,291]` | `272 / 33 / 746` |

* Per-seed `PERS_V2_COMPACT_LOSSLESS / PERS_V1_HIST` byte ratios: `[0.4036, 0.4022, 0.4032, 0.4043, 0.4019, 0.4008, 0.4029]` (`7/7 <= 0.60`, Wilcoxon `W+ = 28`, `p = 1/128`). Despite cutting serialized JSON by `59.7%`, median serialization-inclusive wall time did **not** beat `PERS_V1_HIST` (`4.86 s` vs `4.78 s`).
* **Loss of proved laws under pruning/filtering (vs `PERS_V2_COMPACT_LOSSLESS`):**
  * `PERS_V2_ACTIVE_ONLY` omitted `[30, 21, 18, 21, 26, 61, 37]` (sum `214`) proved laws and gained `0` extra; `proved_without_active_support_count = [91, 98, 114, 98, 96, 132, 155]`; `historical_only_sup_candidates = [5,856, 5,282, 5,609, 6,357, 6,023, 9,844, 8,044]`.
  * `PERS_V2_PRUNE_STALE_SUP1` pruned `5,081–9,442` cumulative stale support-1 entries per seed and **lost `55` proved laws** total (`[15, 3, 6, 7, 7, 11, 6]`, `0` extra), while occupying more serialized JSON (`0.5528×` of v1) than `PERS_V2_COMPACT_LOSSLESS` (`0.4029×`).
* **Round-trip & Parity:** P12→P20 compact strict-JSON round-trip (split median `1,297,409 B [1,044,418..1,810,536]`) matched `tier2a`, `tier2b`, and `proved` key-set hashes on `7/7` seeds. Key-set parity with `PERS_V1_HIST` is `35/35`, though support counts are **not** lossless (`m40-3`).
* **`uniform` Policy (3 Arms):** `FULL_REBUILD` `19,306 B`, wall `3.97 s`; `PERS_V2_COMPACT_LOSSLESS` `1,132,619 B [1,014,326..1,203,753]`, wall incl. serialize `2.08 s`; `PERS_V2_ACTIVE_ONLY` **`1,687,989 B [1,528,166..1,788,837]`** (larger than `PERS_V2_COMPACT_LOSSLESS`, max `1.79 MB` vs `1.20 MB`), wall incl. serialize `2.78 s`, omitting `[6, 6, 11, 15, 13, 13, 16]` (sum `80`) proved laws (`0` extra). Tier 1 parity matches `FULL_REBUILD` on `70/70` combined checkpoints (`35 survival + 35 uniform`).
* **Final-Checkpoint Verification:** `14,663 PROVED / 0 REFUTED / 0 INVALID_EVIDENCE / 0 UNRESOLVED` direct-multiplication checks; `2,240 PROVED / 0 REFUTED / 0 INVALID_EVIDENCE / 0 UNRESOLVED` ground-substitution samples. Total E2 `tool_dag_ops = 773,184`.

---

## 4. E3 — Uniform Equational Expansion & Explanation Decomposition (P16, `114.13 s`)

Snapshot input: E2 P16 `PERS_V2_COMPACT_LOSSLESS` (`direct_eval_demand_calls_total = 0`). Single uniform operator suite (`max_rounds = 3`, `max_pool_size_for_next_round = 400`, no staged K3/K4 levels). **Reminder (`M40-1`):** `ground_law_overlap` had `ground_eqs_eligible = 0` on all `14/14` runs, so `UNIFIED_ITER` exercised only `crit_pair`, `erase_lift`, `law_lgg`, and round-1 `refutation_spec`.

### 4.1 5-Key Candidate-Status Totals (`UNIFIED_ITER`, 7-Seed Sums)

| Policy | Operator | `tested` | `proved` | `refuted` | `invalid` | `unresolved` | Admitted New Minimal (Per-Seed) |
|---|---|---:|---:|---:|---:|---:|---|
| `survival` | `crit_pair` (`deductive_from_laws`) | `3,428` | `3,423` | `0` | `0` | `5` | `3,257` (`[248, 331, 285, 509, 262, 1052, 570]`) |
| `survival` | `erase_lift` (`inductive_generalization`) | `3,662` | `48` | `3,614` | `0` | `0` | `47` combined (`[3, 16, 1, 5, 2, 8, 12]`) |
| `survival` | `law_lgg` (`inductive_generalization`) | `765` | `19` | `746` | `0` | `0` | *(included above)* |
| `survival` | `ground_law_overlap` *(inactive — `M40-1`)* | `0` | `0` | `0` | `0` | `0` | `0` |
| `survival` | `refutation_spec` (`inductive_refutation_spec`) | `9,249` | `5` | `9,217` | `0` | `27` | `5` (`[1, 3, 0, 1, 0, 0, 0]`) |
| `uniform` | `crit_pair` (`deductive_from_laws`) | `648` | `648` | `0` | `0` | `0` | `583` (`[94, 49, 129, 92, 140, 15, 64]`) |
| `uniform` | `erase_lift` (`inductive_generalization`) | `3,260` | `137` | `3,123` | `0` | `0` | `187` combined (`[17, 25, 42, 25, 26, 1, 51]`) |
| `uniform` | `law_lgg` (`inductive_generalization`) | `648` | `58` | `590` | `0` | `0` | *(included above)* |
| `uniform` | `ground_law_overlap` *(inactive — `M40-1`)* | `0` | `0` | `0` | `0` | `0` | `0` |
| `uniform` | `refutation_spec` (`inductive_refutation_spec`) | `9,623` | `4` | `9,619` | `0` | `0` | `4` (`[1, 0, 1, 0, 1, 1, 0]`) |

* **Termination & `refutation_spec` (`m40-10`):** All `7/7` `survival` runs terminated at `pool_cap` (`400`) after **round `1`**; all `7/7` `uniform` runs ran all **`3`** rounds (`stop_reason = "max_rounds"`). `refutation_spec` is called only in round `1` (`core.py:4048`), tested `~1,213–1,402` candidates per run, and proved `0–3` per run (all other resolved candidates were semantically `REFUTED` and never admitted).
* **Literal-Pair Absence (Replacing Retracted `M40-2` BFS Counts):** All `5` `survival` and `4` `uniform` proved `refutation_spec` laws are absent as ordered `(lhs, rhs)` pairs from `law_only_iter`'s combined minimal lists (e.g., `survival` seed `40013`: `(L0 (L28 x0)) -> (L28 x0)`, specialized from semantically refuted `(L0 x0) = x0`, whose compact-v2 support is printed as `149` — note `m40-3`: v1 support is `74`). **Equational non-entailment via `bidir_equational_entailed` is NOT claimed** due to `M40-2`.
* **Connectivity & Ground-Substitution Check:** On `survival`, `base_T2` laws already cover `33–36` tools in `1–4` components; expansion raises co-occurrence edges (`206..282 → 233..390`, e.g., seed `40093`: `276 → 371`) while adding **`0`** newly covered tools and leaving component counts identical. On `uniform`, coverage stays at `24–29` tools in `8–13` components while edges grow (`76..98 → 107..157`). Ground-substitution checks: `survival` `263 PROVED / 0 REFUTED / 17 UNRESOLVED`; `uniform` `274 PROVED / 0 REFUTED / 6 UNRESOLVED` (combined `537/560` proved, `23` unresolved, `0` refuted). `new_min_multivar`: `survival [28, 49, 11, 56, 10, 34, 66]`, `uniform [16, 23, 39, 22, 26, 1, 42]`.

### 4.2 Explanation Coverage of `300` Sampled Active Tier 1 Ground Equations (`H3c`)

| Rule Set | `survival` Median `[min..max]` | `uniform` Median `[min..max]` | Notes |
|---|---:|---:|---|
| `R_T2a` | `88.0 [86..108]` | `27.0 [24..30]` | Base reducing open laws only |
| `R_T2ab` | `95.0 [93..117]` | `32.0 [29..36]` | `+` balanced open laws |
| `R_T2ab_LAW_ITER` | `97.0 [94..118]` | `32.0 [29..39]` | `+` law-only iterated laws (`+0..+3` over `R_T2ab`) |
| `R_UNIFIED_1step` | `97.0 [94..118]` | `32.0 [29..39]` | Identical coverage to `LAW_ITER` on `14/14` runs |
| `R_UNIFIED_DM_1step` | `108.0 [105..125]` | `39.0 [32..44]` | `+` 1-step direct-multiplication ground eqs |
| **`R_T2ab_LOO_T1_1step`** | **`154.0 [147..191]`** | **`100.0 [84..109]`** | `+` strict leave-one-out Tier 1 ground eqs (`0` self-use) |
| `R_T2ab_BFS_diag` *(diag)* | `96.0 [94..118]` | `32.0 [29..36]` | Non-gating bounded BFS diagnostic |
| `DIAG_T2ab_plus_REFUTED_NEAR_LAWS` *(non-proved diag)* | `136.0 [127..154]` | `100.0 [90..113]` | **Not proved**; separated strictly from valid proofs |

* On `survival`, `R_T2ab_LOO_T1_1step - R_T2ab = [54, 50, 48, 66, 59, 74, 76]` (`p = 1/128`, all `427/427` extra `survival` steps and `463/463` extra `uniform` steps via `"bwd"` replacement). Margin over `R_T2ab_LAW_ITER` is `[51, 50, 48, 65, 57, 73, 75]` (`p = 1/128`).
* **Core Scientific Finding:** Law-from-law iteration adds almost zero explanatory reach (`0–3` of `300` ground equations) despite admitting `251–1,060` new minimal laws in `survival`. By contrast, concrete Tier 1 ground relations bridge `+48..+76` additional equations in a single backward step, and non-proved high-support semantically `REFUTED` near-laws (e.g., `(L0 x0) = x0`) match `+33..+57` additional instances — indicating much of the unexplained gap reflects local/partial structure rather than missing global universal laws derivable from `crit_pair`.

---

## 5. E4 — Online Unified Utilization Beyond Cached Shortcuts (P16, `survival`, `291.16 s`)

Refresh periods `[2, 4, 6, 8, 10, 12, 14]`, `75,000 allocs/period`, `direct_eval_demand_calls_in_refresh_total = 0`. **Allocation-cap boundary (`m40-9`):** online refresh `endo_verifier_db_ops` are accounted in `cost_ledger` separately from `exec_allocs` (not deducted from the `~1.20M` execution budget). **Reminder (`M40-1`):** `UNIFIED_*` arms did not execute `ground_law_overlap`.

| Arm | `beyond_sk7` Med `[min..max]` | `u_hard` Med `[min..max]` | Theory Wall (s) | Total Wall (s) | 7-Seed `exec_allocs` | 7-Seed `endo_verifier_db_ops` | P16 `endo_state_json_bytes` Med |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BASE_NO_LAW` | `3,788 [3,078..4,517]` | `23 [19..28]` | `0.00` | `5.14 [4.67..5.94]` | `8,394,457` | `0` | `0` |
| `INCR_T2_SHORTCUT` | `3,518 [2,893..4,425]` | `22 [19..30]` | `4.07 [2.91..4.88]` | `9.53 [7.85..10.75]` | `8,394,309` | `1,955,525` | `1,714,128` |
| `UNIFIED_SHORTCUT` | `3,542 [2,960..4,482]` | `26 [21..28]` | `7.27 [5.41..12.20]` | `11.91 [10.48..18.71]` | `8,395,768` | `18,634,448` | `1,549,411` |
| `UNIFIED_REWRITE_EXEC` | `3,589 [2,944..4,573]` | `25 [21..29]` | `7.51 [5.45..14.41]` | `13.16 [10.76..20.98]` | `8,394,734` | `19,308,968` | `1,842,004` |

* **Uncached Rewrite Execution (`H4b` SUPPORTED):** `UNIFIED_REWRITE_EXEC` executed `[19, 22, 40, 87, 89, 131, 60]` verified uncached rewrites (`p = 1/128`), `[179, 158, 236, 557, 808, 699, 385]` cached shortcuts (`p = 1/128`), and created `[6, 2, 5, 17, 14, 16, 8]` intermediate new bank entries (`online_uncached_rewrite_none = [2, 3, 9, 13, 14, 22, 4]`, see `m40-7`). All `8,058` logged online traces passed verification with `0` failures and `0` 4-way normal-form mismatches.
* **Hits by Source (`UNIFIED_REWRITE_EXEC`, 7-seed totals):** `erase_abs = 1,398`, `shared_abs = 943`, `iter_lift = 652`, `plotkin_lgg = 275`, `crit_pair = 220` (`[8..71]`), `refutation_spec = 127` (`[3..33]`), `erase_lift = 2`, `ground_law_overlap = 0` (`M40-1`).
* **Autonomous Discovery (`H4c` NOT_SUPPORTED — Null):** `beyond_sk7(UNIFIED_REWRITE_EXEC) - BASE_NO_LAW = [-216, -155, -134, 339, 572, 251, -928]` (`W+ = 15`, `p = 15/32 = 0.46875`). All three law-enabled arms had lower median `beyond_sk7` than `BASE_NO_LAW` (`3,518–3,589` vs `3,788`; `bank_size` median `4,113` vs `4,305`) and `1.85–2.56×` higher median wall time (`9.53–13.16 s` vs `5.14 s`). Exploratory `u_hard` diff (`UNIFIED_REWRITE_EXEC - BASE`) was `[-2, 3, 2, 5, -3, 4, 2]`. Cumulative `UNIFIED_REWRITE_EXEC` conjecture counts: `tested = 71,501`, `proved = 11,803`, `refuted = 59,627`, `invalid = 0`, `unresolved = 71`.
