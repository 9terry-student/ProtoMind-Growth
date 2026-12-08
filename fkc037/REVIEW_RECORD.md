# FKC-037 Independent Blind Review Record

* **Phase:** FKC-037 (`research/protomind-fkc-037-core-v1-1-expansion`)
* **Reviewer agent:** `reviewer` (`tag: fkc037-blind-review`, read-only, independent adversarial audit; received only commits, registry paths, code paths, result paths, and checklist — no Lead conclusions or author report)
* **Audited commits:** parent `a6c08666b40d57b974149c9fc6357300bc20cb90` → registration `45019c4135a045ae20cedec99a34e5f19195d5a9` → frozen code `0bd9399ed7a2ad1c5cdaec1d7d6d1c99013063fa`
* **Audited package:** `fkc037/results/{run.zip,summary.json,SHA256SUMS}` (`scale=1.0`, `dirty=False`)
* **Overall review verdict:** **`PASS_WITH_DISCLOSURES`**
* **Severity counts:** `CRITICAL: 0` | `MAJOR: 0` | `MINOR: 8 (m1–m8)` | `DISCLOSURE: 8 (D1–D8)`
* **Repository state during review:** zero repository files modified; helper scripts confined to scratch `rev037_blind_x9/`.

---

## 1. Provenance & Integrity Verification

* **Commit order:** `45019c4` is the direct parent of `0bd9399`; the freeze commit modifies zero registry files.
* **Registry & code hashes:** Disk files, `REGISTRATION_SHA256SUMS`, `summary.json`, and `45019c4`/`0bd9399` git blobs match 100%. Both entries in `fkc037/results/SHA256SUMS` match.
* **Excluded pilot seed:** Seed `37003` is absent from all seed lists and all `seed` fields in `e2.json`–`e4.json`.
* **Prior-phase preservation:** `git diff a6c0866..HEAD` touches only `fkc037/*` and `protomind_core/*`. `fkc001`–`fkc036` are untouched; `fkc036/results/run.zip` SHA-256 `e4c76e6bbc584139d140b7e036cc41b305b426fc46356b6ad81023a29749a54d` matches on disk, at `a6c0866`, and at `HEAD`.

---

## 2. Independent Adversarial Probe Results

* **Discrepancies flagged (all isolated to non-executed or non-decisive paths):** P1 extra substitution variables (`m2`), P2 IPC non-principal theorem instance (`m4`), P3 child of diverging DAG parent (`m3`), P4 label-trusting `PROVED` via unused `infer_single_step_witness` (`m1`), P5 shared private law cache (`m8`).
* **Adversarial controls passed:** `verify_rewrite_trace` without `lemma_db` returns `INVALID_EVIDENCE`; malformed inputs rejected (`bool` or `2` path bits, `bool` substitution value, `bool` law index, bad direction, `bool` DAG parent); non-linear matching passes on equal subterms and rejects mismatches; forward unbound fresh RHS variable rejected; `lemma_db` length mismatch and path into variable leaf rejected; valid backward rewrite step `PROVED`.
* **Differential normalizer test (`verifier.db_normalize` vs `sk_engine.eval_demand`):**
  * `4,000` random closed `{S, K}` terms: **`3,950` agree, `0` disagree**, `21` resolved only by verifier, `29` by neither.
  * `1,500` open terms: **`1,488` agree** (`12` remaining were η-contraction artifacts of the reviewer's test harness).
* **Bank-level online law short-circuit check (decisive probe):** **`734 / 734`** archived E4 online short-circuit records verified: `nf(key[fi] key[ai]) == key[resolved_eid]` and both sides of `orig` evaluate to `fi` and `ai`.
* **Ground-substitution audit recheck:** **`560 / 560`** statuses reproduced, **`0` refuted**.
* **Full-scale independent reruns:** E1 rerun matches archived `e1.json` (clock-stripped); checkpoint-parity rerun passes **`3 / 3`** and matches archived final SHA-256 hashes; `survival` policy retains `1,390` stack-table rows and **`0` goal tables**.
* **Independent `fkc037.verify` run:** **`PASS`** (`39.3 s`).
* **Bottom line:** Zero false `PROVED` on any path used by FKC-037 results.

---

## 3. Severity-Classified Findings & Disposition

Frozen code (`0bd9399`) and archived results are preserved untouched; no `CRITICAL` or `MAJOR` issue exists. All 8 `MINOR` findings are queued for FKC-038 hardening.

### MINOR Findings (`m1`–`m8`)

| ID | Location | Finding | Impact on FKC-037 | Target Disposition |
|---|---|---|---|---|
| **m1** | `protomind_core/verifier.py:951`, `:861` | Exported helper `infer_single_step_witness` defaults `lemma_db=None` and sets `require_law_recheck=(lemma_db is not None)`, trusting caller's `"status"` label and returning `PROVED` on a false law `I x = K x` tagged `PROVED`. | **None** — never called anywhere in FKC-037 (only frozen FKC-036 called it). | Require `lemma_db` unconditionally (or drop legacy default) in FKC-038. |
| **m2** | `protomind_core/verifier.py:871-872` | `verify_rewrite_trace` checks required substitution keys are present but accepts extra unused keys (e.g. `{"0":3,"7":4,"8":"garbage"}`), contradicting registry wording listing extra substitution variables as `INVALID_EVIDENCE`. | **None** — soundness unaffected (extra keys ignored). | Enforce exact key-set equality `set(subst.keys()) == expected_vars` in FKC-038. |
| **m3** | `protomind_core/verifier.py:487-488` | In `verify_sk_dag_nodes`, a child whose parent hit a step/op limit (`UNRESOLVED`) is classified `INVALID_EVIDENCE` (`unverified_parent`) instead of `UNRESOLVED` (e.g., `K I Ω`). | **None** — 0 archived DAG nodes failed or hit limits. | Propagate parent `UNRESOLVED` as child `UNRESOLVED` in FKC-038. |
| **m4** | `protomind_core/verifier.py:239` | IPC checker compares claimed type strictly against principal type, labelling valid non-principal theorem instances (e.g., `SKK : (a→a)→(a→a)`) as `REFUTED` (`prim_type_mismatch`). | **None** — all `588/588` FKC-036 IPC lemmas were `PROVED`. | Rename/clarify principal-type mismatch or check substitution-instance subsumption in FKC-038. |
| **m5** | `fkc037/run.py:829`, `:846` | `_indep_ground_sub_audit` discards `refuted`/`invalid` lists returned by `verify_sk_dag_nodes` and records missing nodes as `UNRESOLVED` (`dag_node_unresolved`). | **None** — `0` such records occurred in FKC-037 (`560/560` rechecked). | Surface DAG `refuted`/`invalid` explicitly into audit counters in FKC-038. |
| **m6** | `fkc037/verify.py:507-512`, `:891`, `:900`, `:907` | `verify.py` reads 3 criterion inputs from the archive rather than recomputing them live (engine-equivalence mismatch counts, checkpoint parity `exact_match`, and ground-sub counts). | **None** — reviewer reran all 3 live at full scale and reproduced exact archive values. | Add live recomputation flags/checks to next phase's verifier. |
| **m7** | `fkc037/run.py:226`, `:347` | Display-only `_format_canon_lambda` names inner-lambda binders using count `k` instead of de Bruijn level (`26/51` catalog `lambda_nf` strings misprinted, e.g. `lam x0 x1. ((x0 x1) (lam x1. x2))`). Same bug in `_bracket_abs` (untriggered: `0/375` `U_ext` keys have inner lambdas). | **None on stored math/keys** — canonical `key` fields are 100% exact; `RESULTS.md` decodes directly from `key`. | Fix de Bruijn level binder indexing in FKC-038. |
| **m8** | `protomind_core/verifier.py:848` | Private law caches (`_law_cache`, `_weak_cache`) are keyed only by integer law index; sharing one cache dict across distinct law lists returns stale `PROVED`. | **None** — every repo caller allocates a fresh cache per law list. | Key by `(id(laws), idx)` or content digest in FKC-038. |

### Disclosures (`D1`–`D8`)

* **D1 (Registration window):** Committed at `17:30:24Z`, frozen at `18:01:50Z`; all code files modified after registration. Pilot seed `37003` is listed as excluded in the registry; pilot scripts live only in session scratch (not tracked in repo). `H2a` failing its own per-seed threshold (`5/7` vs `6/7`) argues against threshold tuning.
* **D2 (Partial E4 theory cost accounting):** `theory_allocs` counts only `sk_engine` evaluation allocations during candidate law discovery (`core.py:1083, 1274`), omitting verifier normalization, weak classification, law pruning, and online rewrite matching. This favors law-feedback arms, yet `H4b` still fails (only `3–10%` of `theory_allocs` recouped).
* **D3 (Allocation-matched vs wall-clock compute):** Mean E2 `total_wall_sec`: `UNIFORM 0.83s`, `SURVIVAL_RESET 1.98s`, `SURVIVAL_RETAIN 2.54s`, `HINDSIGHT_RETAIN 6.00s`, `NO_REUSE_LONG 6.35s`. `policy_wall_sec` omits `_stack_sig` (`core.py:820` precedes timer at `:824`), and `policy_weight_ops` omits table-decay sweeps.
* **D4 (Scope of formal DAG verification):** Only `promoted_dag` and `u_hard_dag` nodes (`10,573` nodes total) are formally verified; `unique_eval_calls`, `beyond_SK7`, and `u5_a3` rely on `sk_engine` keys/counters (supported by the reviewer's `3,950/3,950` differential test agreement).
* **D5 (Ground-substitution audit `UNRESOLVED` fraction):** `68 / 560` (`12.1%`) samples are `UNRESOLVED` at `max_ops=500_000`. At `20M` ops / `20k` steps, `1` resolves to `PROVED` and `67` remain `UNRESOLVED`; `"0 refuted"` covers `~88%` of sampled substitutions.
* **D6 (Live `fkc036` API incompatibility):** Upgrading `verify_sk_dag_nodes` and `verify_ipc_lemma_library` from 3-tuples to 4-tuples causes `fkc036/verify.py` to fail with `ValueError: too many values to unpack (expected 3)` at `HEAD`. Historical reproduction of FKC-036 requires checking out/archiving `a6c0866` (verified `PASS`, `29.82s`). `fkc035.verify`'s `E3c=2` failure is unrelated and pre-existing.
* **D7 (`H2a` Wilcoxon boundary):** Dropping the single zero diff (`seed 37061`) yields `n = 6`, `p = 1/64 = alpha`. The `NOT_SUPPORTED` verdict is determined by the `5/7` (`< 6/7`) per-seed `>= 4` count.
* **D8 (Additional observations):** (a) 2 FKC-036 `weak_unresolved` laws resolve to `weak_beta` under v1.1.0; (b) E4b `ALL_28_H9_SURVIVAL` vs `ALL_28_H7_UNIFORM` varies both horizon and policy; (c) `H4a`'s minimum per-seed savings is `22` of `~8,000` unique evaluations.

---

## 4. Independent Verdict Reconciliation

All 8 verdicts recomputed directly from raw `e1.json`–`e4.json` match `fkc037/results/summary.json` identically: `H1a=SUPPORTED`, `H1b=SUPPORTED`, `H2a=NOT_SUPPORTED`, `H2b=NOT_SUPPORTED`, `H2c=SUPPORTED`, `H3a=SUPPORTED`, `H4a=SUPPORTED`, `H4b=NOT_SUPPORTED` (**5 SUPPORTED / 3 NOT_SUPPORTED**).
