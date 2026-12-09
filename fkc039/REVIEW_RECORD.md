# FKC-039 Independent Blind Review Record

* **Review Agent:** `fkc039-blind-review` (`reviewer`, read-only, fresh context)
* **Task ID:** `task_agent_mxfqu8xu_e`
* **Protocol:** Blind adversarial audit — reviewer received only commit SHAs (`3235e70`, `57d98c2`, `f26af9c`, `826c0bf`), archive path/SHA, confirmatory prime seeds (`[39019..39089]`), excluded pilot seed (`38993`) and unused candidate (`39007`), FKC-038 remediation targets (`m-A`–`m-C`, `D1`, `D2`), and the list of Lead commands executed — with **zero** Lead conclusions or verdict tallies disclosed.
* **Overall Rating:** **`PASS_WITH_DISCLOSURES`**
* **Severity Counts:** **`0 CRITICAL` / `0 MAJOR` / `5 MINOR` (`m39-A`–`m39-E`) / `10 DISCLOSURE` (`D39-1`–`D39-10`)** (plus 1 Lead transparency note on E4 snapshot counter compaction)
* **Verdict Agreement:** **`11 / 11` hypotheses and `90 / 90` checks exact match** (`10 SUPPORTED / 1 NOT_SUPPORTED`, `H2b`), with every one-sided Wilcoxon signed-rank `p`-value independently recomputed as exactly `1/128` using `fractions.Fraction`.
* **Reviewer Scratch Artifacts:** `C:\Users\Home1\.mixdog\data\scratch\s.2f5d0be08c5aeecd\audit039` (`repo/` confirmed untouched).

---

## 1. Independent Verification Scope & Counts Executed by Reviewer

1. **Git Provenance & Immutability:**
   * Commit lineage verified through commit parents: `3235e70 → 57d98c2 → f26af9c → 826c0bf`.
   * All 4 registry blobs identical across `57d98c2`, `HEAD`, and disk; `REGISTRATION_SHA256SUMS` matched `4/4`.
   * `meta.json`: `code_or_registry_dirty == false`; all `8` code SHA-256 and `4` registry SHA-256 values match disk.
   * `fkc001/`–`fkc038/` and `protomind_core/sk_engine.py`: `0` diff since `3235e70`.
   * FKC-038 archive SHA-256 intact and `H3a = NOT_SUPPORTED` untouched.
   * Pilot seed `38993` and unused candidate `39007` appear `0` times as keys or values; the only two `"38993"` string hits are substrings inside `exec_allocs` integers `3899304` and `3899367`.
2. **Exact Semantic Equivalence of `f26af9c..826c0bf` (`lossless_backward_subsumption`):**
   * Completed a hand proof of equivalence for the reverse-dependency max-heap rewrite.
   * Fuzzed against the exact `f26af9c` git blob across `30,000` random cases and `3,000` large cases (`148,559` rules total), plus `275` real calls captured from E2/E3 (`n <= 771`): **`0` mismatches**.
   * *Bounded scope note:* E4 raw law sets (up to ~`11k` rules) were not fuzzed against the `O(M^3)` implementation.
3. **Isolation, `D1` & Independent Normalizer Differential Check (NbE):**
   * `protomind_core/verifier.py` imports stdlib only (`enum`, `json`); `0` `fkc*` imports in core; PEP 562 lazy import keeps `core`/`sk_engine` unloaded.
   * Differential check against independent lazy NbE normalizer across `32,134` SK terms (all `20,134` trees up to 7 leaves, `6,000` closed, `6,000` open): **`0` mismatches** between NbE, v1.3, and v1.2, with identical step counts.
   * Sanity check on `7,161` law pairs: `100%` agreement (`3,465 PROVED`, `3,696 REFUTED`).
   * `D1` left-spine check: at default recursion limit, `n = 1000` and `n = 3000` return `PROVED` where v1.2 returned `recursion_limit`. FKC-038 `CONT68` `seed = 38039` diagnostic reproduced: at `max_depth = 96`, `4421` hits `normalize_db_depth` and `8394` is `unresolved_parent`; at `max_depth = 512`, both are `PROVED`, and NbE confirmed both keys plus all `218` audit-DAG nodes.
4. **Live Replays & Invariance (Exact on All Non-Clock Fields):**
   * Live instrumentation of `eval_demand`: **`0` calls** inside `196` extraction, update, and `K2` calls (out of `462,812` total `eval_demand` calls), and `0` calls during online refreshes.
   * E2: `14` runs, `168` snapshot records, live Tier 1 parity **`56/56`**, `PersistentEndoState` JSON round-trip **`8/8`** with SHAs matching `run.zip`.
   * E3: `14` `K2` records, `42` explanation rule sets, `21` E3b runs.
   * Invariance (core counters and RNG state unchanged across extraction): **`0` failures**.
5. **Exhaustive Artifact Verification with Independent NbE Normalizer:**
   * **`28,216`** DAG nodes: `0` mismatches.
   * **`104,137`** universal laws (E2 `5,337`; E3a `K2` `3,801`; E4 P64 endogenous `13,966`; E4 `K2` P64 `81,033`) + **`3,360`** direct-multiplication samples: **all `PROVED`** (`0` false `PROVED`).
   * FKC-038 re-check: **`8,642`** laws, all `PROVED`.
   * Traces: **`2,898`** explanation proofs (`5,796` traces) and **`8,720`** online traces all valid, with 4-way bank NF agreement on all `8,720`.
   * Ground-sub: **`2,240`** samples, `0` refuted (`95` `UNRESOLVED`; NbE resolved `4` of the `95`, all `PROVED`).
   * Control battery: `32/32` live checks identical to archive.
6. **Checks Left Unrepeated by Reviewer (Covered by Lead's `fkc039.verify` Run):**
   * Full E4 64-period rollouts and live E4 checkpoint continuation parity (`3/3` checked by Lead's `fkc039.verify`).
   * FKC-038 DAG nodes/traces, FKC-037/FKC-036 full re-audits, and `fkc031` engine equivalence (rest on archived counts + Lead's `fkc039.verify` & detached snapshot verifier runs).
   * Attempt 1 (`f26af9c`) partial outputs (no logs archived in `repo/`).

---

## 2. Severity-Classified Findings

### CRITICAL (`0`) / MAJOR (`0`)
None. Frozen commit `826c0bf` and `fkc039/results/run.zip` remain untouched.

### MINOR (`5` — Logged for FKC-040 Remediation)

| ID | Location | Finding | Lead Disposition |
|---|---|---|---|
| **m39-A** (`m-C`) | `protomind_core/verifier.py:37-61`, `:949` | Raw dicts and subclasses are rejected (`invalid_cache_object`), but an in-process caller holding a genuine `VerifyCache` can still poison it via (1) reassigning `vc._access`, (2) writing through `vc._access.__closure__` cells, or (3) calling `vc._access(V._CACHE_SEAL)` — each accepted a forged `M x = x` trace as `PROVED`. No repo code does this, and all archived traces re-check clean. | Accepted. Do not claim tamper-resistance against arbitrary in-process Python reflection; describe as an encapsulated non-dict cache handle (and in FKC-040 consider internal-only per-call caching or HMAC/frozen `__slots__` if exposed). |
| **m39-B** (`H4a`) | `fkc039/registry/E4_EXTENDED_64P_EXPANSION.json:64` vs `:74-75` | Narrative description states 0 ground-sub samples "remain UNRESOLVED", whereas the executable registered criteria (`:74-75`) check only `dag_refuted_or_invalid`, `dag_unresolved`, and `ground_sub_refuted`. `17/560` P64 samples are `UNRESOLVED` (`0` refuted). Official verdict follows the registered criteria; under a strict reading of the prose alone, `H4a` would fail. | Accepted & disclosed prominently in `RESULTS.md` §1. Ensure prose matches predicate fields verbatim in future locked registries. |
| **m39-C** (`m-B`) | `fkc039/verify.py:750`, `:853-876`, `:892`, `:951-952`, `:1054`, `:1063`, `:1140`, `:1173`, `:1199` | `verify.py` has zero `fkc039.run` imports, but trusts archive fields instead of recomputing: Tier 1 parity flags for `52/56` snapshots (only `39019` `SURV` live-replayed), `H2b` ratio fields, `sk_eval_allocs`, `crit_pair` `REFUTED` counts, `combined_min_multivar`/`base_min_multivar`, and E3b theory metrics. Also re-verifies E4 endo/`K2` P64 laws with `max_ops = dag_max_ops` (`8M`) instead of registered `law_max_ops` (`500k`), and omits primitive `K/S` check on `K2` P64 laws. All gaps were covered with `0` discrepancies by the reviewer's independent audit. | Accepted. Recompute all summary ratio/count fields directly from raw lists, pass `law_max_ops = 500k` consistently, and enforce primitive `K/S` check on E4 `K2` laws in FKC-040. |
| **m39-D** (`D2`) | `protomind_core/core.py:884`, `:1288-1296`, `:2347`, `:2838`, `:3199`, `:3223-3226` | Five residual accounting gaps: (1) tool-DAG verification work is omitted from verifier-ops ledgers (no `stats` passed); (2) `PERS` `total_wall_sec` is captured before state serialization (`+1.5–3.0 s` cumulative per `SURV` seed; state `6.4–7.7 MB` vs `75–87 KB` `FULL` laws); (3) in online `INCR_ENDO_LAW_FB`, `cost_ledger.endo_state_json_bytes` is `0` (`run.py` logs it separately as `endo_state_json_bytes_end`, `4.43–5.78 MB` decimal / `4,330–5,646 KiB`); (4) `discover_laws` increments theory allocations without incrementing `unique_eval_calls`; (5) endogenous verifier `db_ops` are not charged against the allocation cap while `BATCH` is charged `73.6k–95.1k` `theory_allocs`. | Accepted & disclosed in `RESULTS.md` §4.3 & §5.3. Unify ledger fields and pass `stats` to tool-DAG calls in FKC-040. |
| **m39-E** (`m-A`) | `protomind_core/core.py:2342` | E1's `m-A` probe injects counter increments via `_debug_hook`, validating delta subtraction arithmetic rather than hooking `eval_demand` directly. Reviewer's live `eval_demand` monkeypatch confirmed `0` calls across `196` extraction/update/`K2` calls and online refreshes. | Accepted. Replace/augment hook probe with a real `eval_demand` test invocation in FKC-040. |

* **Lead Transparency Note (`fkc039/run.py:2063-2065`):** Compacted E4 trajectory snapshots serialize `new_conjectures_tested`, `new_conjectures_proved`, and `new_conjectures_refuted` while omitting `new_conjectures_invalid` and `new_conjectures_unresolved`. On `7/56` snapshots, `tested - (proved + refuted) == 1`; none of those conjectures were admitted (`13,966/13,966` P64 endogenous laws `PROVED`).

### DISCLOSURES (`10` — `D39-1`–`D39-10`)

| ID | Topic | Detail |
|---|---|---|
| **D39-1** | Re-freeze & wall-clock sensitivity | Attempt 1 (`f26af9c`) ran `3,355 s`, printed E1–E3 summaries, and was cancelled in E4 (no repo telemetry). Attempt 2 (`826c0bf`) took `2,398.0 s` (`E1 34.6`, `E2 218.7`, `E3 211.3`, `E4 1,930.6`). Non-clock outputs are provably identical. Counterfactual wall saving at old subsumption cost: `H2b` `SURV` `0.225–0.362` (`6/7 >= 0.25`; with serialization included, `0.080–0.268`, `2/7`; `H2b` fails on `db_ops` regardless); `H3d` theory wall diff stays `p = 1/128`. |
| **D39-2** | Persistent vs full & naive extraction | `PERSISTENT_PROPAGATED` keeps support from superseded equations, yielding `1.15–1.34×` `FULL`'s law count (`39019` P16: `+38` vs `FULL`, `-2` missed; fresh one-shot rebuild matches `FULL` exactly), so `H2b`'s `>= 0.85 × FULL` check passes trivially. `H2c`'s `>= 100` delta is a net count difference; `NAIVE_NEW_ONLY` holds stale equations at `P8+` (not a subset of `PERS`), so true missed equations are at least as large. |
| **D39-3** | `H3a`/`H3b` operator dominance & interaction | Admitted `K2` new laws are `99.5%` deductive `crit_pair` in `SURV` (`3,368/3,385`) and `100%` in `UNIF` (`416/416`). Inductive operators are almost always `REFUTED` (`erase_lift` `3,231/3,253` `SURV`, `1,291/1,296` `UNIF`; `law_lgg` `572/593` `SURV`, `368/368` `UNIF`). `crit_pair` had `37` `UNRESOLVED` in E3a (`686` in E4). Multi-variable gains come from `crit_pair` (~half with `Tier 2b` parents) and yield `0` on `UNIF` (lowering combined `mv`), showing a mechanism × knowledge interaction; single-variable laws remain `0.914–0.970` of `SURV` combined. |
| **D39-4** | `H3c` modest incremental `K2` lift | Adding `K2` on top of `R_T2ab` explains only `[3, 3, 2, 6, 1, 4, 0]` additional equations out of `300` (`p = 1/64`); most of the `+9` gain over `R_T2a` comes from `Tier 2b` (`+6`). Roughly `1/3` of sampled ground eqs are explained, averaging `~1.07` rewrite steps per proof. |
| **D39-5** | E3b net wall overhead & null discovery | `INCR_ENDO_LAW_FB` saves `465–581` `eval_demand` calls but has higher total wall time than `BASE_NO_LAW` (`6.18–8.56 s` vs `4.45–5.84 s`). Its `u_hard` effect is null vs `BASE` (`p = 0.500`) and vs `BATCH` (`p = 0.172`). |
| **D39-6** | E4 deceleration & baseline movement | `FIXED36_H9_SURV` `beyond_SK7` growth per 8-period block roughly halves (`~3,000–3,260` in `B1` to `~1,400–1,700` in `B8`). Baseline arms also gain `u_hard` over P32→P64 (`NO_REUSE +8..+14`, `UNIF +5..+9` vs `FIXED36 +3..+14`), so `H4b` growth is not specific to `SURVIVAL_RETAIN`. `NO_REUSE_H21` reaches `~50k` `beyond_SK7` (`~3×` `FIXED36`). |
| **D39-7** | Ground-sub `UNRESOLVED` share | `95 / 2,240` (`4.2%`) ground-substitution samples are `UNRESOLVED` (E2 `42`, E3a `36`, E4 `17`). Reviewer's NbE resolved `4` of the `95` (all `PROVED`); the rest hit recursion/step limits. `0` refuted. |
| **D39-8** | `D1` recursive helpers fail closed | Iterative `whnf` handles deep left spines (`n = 1000/3000` `PROVED`), while `shift` and `subst` remain recursive and can still hit `recursion_limit` on deeply nested arguments (failing closed as `UNRESOLVED`). |
| **D39-9** | Provenance tags, K/S & live `fkc038` | Provenance classification is maintained in docs/registries/docstrings rather than per-record archive fields. Primitive `K/S`-violation checks pass by construction (`core.py:1768-1769`). Live `fkc038.verify` raises `TypeError` because `_law_cache` was removed in the in-place v1.3.0 upgrade (snapshot `3235e70` passes cleanly, `75.14 s`). |
| **D39-10** | FKC-038 `H3a` remains `NOT_SUPPORTED` | `fkc038/results/run.zip` SHA-256 is unchanged; `H3a = NOT_SUPPORTED` is untouched. `D1` diagnostic (`seed = 38039`, `4421`/`8394`) confirmed as a `max_depth = 96` limit, resolved at `max_depth = 512` and confirmed by NbE. |

---

## 3. Full 11-Hypothesis Independent Verdict Comparison Table

| Hypothesis | `verdicts.json` | Reviewer Independent | Checks Matched | Exact One-Sided Wilcoxon `p`-Values |
|---|---|---|---:|---|
| `H1a` | `SUPPORTED` | `SUPPORTED` | `12 / 12` | — |
| `H1b` | `SUPPORTED` | `SUPPORTED` | `14 / 14` | — |
| `H2a` | `SUPPORTED` | `SUPPORTED` | `11 / 11` | — |
| `H2b` | **`NOT_SUPPORTED`** | **`NOT_SUPPORTED`** | `5 / 5` (fails `ops_ratio >= 0.30`: `2/7`) | `db_ops`: `1/128`, `wall`: `1/128` |
| `H2c` | `SUPPORTED` | `SUPPORTED` | `4 / 4` | `1/128` |
| `H3a` | `SUPPORTED` | `SUPPORTED` | `8 / 8` | — |
| `H3b` | `SUPPORTED` | `SUPPORTED` | `4 / 4` | gain: `1/128`, `SURV−UNIF`: `1/128` |
| `H3c` | `SUPPORTED` | `SUPPORTED` | `3 / 3` | `1/128` (obs. `K2` over `T2ab`: `1/64`) |
| `H3d` | `SUPPORTED` | `SUPPORTED` | `10 / 10` | `db_ops`: `1/128`, `wall`: `1/128` |
| `H4a` | `SUPPORTED` | `SUPPORTED` | `17 / 17` | `beyond_SK7`: `1/128`, vs `UNIF`: `1/128`, vs `NO_REUSE`: `1/128` |
| `H4b` | `SUPPORTED` | `SUPPORTED` | `2 / 2` | `1/128` |
| **Total** | **`10 SUP / 1 NOT_SUP`** | **`10 SUP / 1 NOT_SUP`** | **`90 / 90`** | **100% exact match** |
