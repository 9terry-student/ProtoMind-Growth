# FKC-043 Independent Blind Review Record

- **Reviewer Agent:** `blind-review-fkc043` (`reviewer` role, read-only on `repo/`; scratch outputs in `C:\Users\Home1\.mixdog\data\scratch\s.1c41f2ea5bb21b9a\`)
- **Reviewed Commits & Artifacts:** range `bbc00b9..e586c9a` (registration lock `aff2420`, E2 amendment `be0e952`, freeze `1f17b55`, evaluator fix `7aa4806`, performance commits `1fab48e`, `e586c9a`), `fkc043/results/{run.zip, summary.json, SHA256SUMS}`, the official pipeline log and the logs of cancelled Attempts 1–3.
- **Independence:** the reviewer received the problem, the review range, the phase rules, the compute constraints and the factual execution history, not the Lead's conclusions; the Attempt 1 `H1a = NOT_SUPPORTED` fact was supplied as soon as the Lead found it in the log, before any Lead interpretation.
- **Overall Review Verdict:** **`PASS_WITH_DISCLOSURES`** (**`0 CRITICAL` / `3 MAJOR` / `10 MINOR`**)
- **Strict Registered-Text Tally:** **`6 SUPPORTED / 4 NOT_SUPPORTED`** (`H1a`, `H2a`, `H3a` [borderline], `H4b`); `7/10` if `H3a` is read leniently
- **Archived Coded-Criterion Tally:** **`9 SUPPORTED / 1 NOT_SUPPORTED`** (`H4b`); **`8/10`** under the frozen `1f17b55` evaluator
- **Lead Freeze Policy:** As in FKC-041 and FKC-042, the official-run commit `e586c9a` and `fkc043/results/*` are preserved untouched (no retroactive edits or re-runs). Both tallies are reported side by side in all official documents and in the checksum header. All `13` findings are accepted and queued for the next phase.

## 1. Independent Evidence Executed by the Reviewer

- **Chronology & isolation:** `aff2420` locked the registry and `AGENTS.md` before any code commit; `sk_engine.py` (`4782b826…`) and `verifier.py` (`362b75c3…`) are byte-identical to the parent; `fkc001`–`fkc042` untouched; the working tree matched HEAD `e586c9a`; the official run started `5 s` after the HEAD commit.
- **Archive integrity:** `SHA256SUMS` match; `summary.json` identical to its `run.zip` member; all `6` members parse as strict JSON; manifest HEAD `e586c9a`, not dirty, `dirty_files: []`, scale `1.0`, the `7` registered seeds, `pinned_hashes_ok: true`; all `8` code hashes equal the HEAD blobs; registry hashes equal `REGISTRATION_SHA256SUMS`.
- **Statistics:** own exact one-sided zero-drop Wilcoxon with rational mid-ranks reproduces every gated `p`-value; all `220` cells of the E4 pairwise matrix match (`p`, wins/ties/losses, `mean_diff`); `run.py`'s float-to-string path gives the same `p` in every cell.
- **E2 inputs:** revision input equals `K_0` on `7/7`; the size control is the size-ordered prefix; the random control matches `Random(seed + 430009)`; loss-audit samples match `Random(seed + 430103)` on all three arms; per-pool targets feasible on `7/7` (amendment inactive).
- **E3:** join counts recounted from trace lists equal the summary; any-strategy search agrees with all `17` discordant equations.
- **E4:** `35` runs; arm arrays match per-run values; `42` revision cycles, all 2-valued, `0` `NOT_ENTAILED_ESTABLISHED`, `1,648` `MAINTAIN_NOT_PROVED_ENTAILED_2VAL`; yoked caps equal `REVISE` snapshot counts (`0` exceedances); `11` ledgers per seed with boundaries.
- **Re-executions at `--scale 1.0`:** E2/E3 at `e586c9a` identical to the archive except timing, the P16 checkpoint hash and the three Horn fields; E4 `REVISE` and `YOKED` for `43051`, `43063`, `43067`, `43093` at `7aa4806` vs `e586c9a`: all `15` digest fields identical, and the `e586c9a` runs match the archive's traces, audits and counts. Attempt 2 matches the official run on `7/7` printed lines, Attempt 3 on `61/61`; Attempt 1 differs only in the `H1a` verdict.
- **Performance-commit equivalence:** `283k` candidate-index fuzz checks and `18k` each for rewrite variants, cache and `replace` paths; before/after comparisons on synthetic inputs, E2/E3 on `4` seeds and E4 on `43013` at `--scale ≤ 0.1`: `0` mismatches, no counterexample.
- **Attempt 1 reproduction at `1f17b55`:** `H1a = NOT_SUPPORTED`, failing key `checkpoint_roundtrip_bit_identical` only; differing field `hit_counts` (`122` keys, same keys and values, different order); reversed/shuffled hit-count orders after a P8 restore give an identical P12 state.
- **Not checked by the reviewer:** a rerun of `verify.py` (the pipeline log was used, including the live replay of `43019`); E4 at `7aa4806` for seeds `43019`, `43037`, `43049`; E2/E3 at `7aa4806` beyond the `3` seeds printed in Attempt 2; an independent recomputation of `H3a` key leakage (impossible without the P16 rep tree); order-independence of Core dictionaries other than the two hit-count dictionaries; re-verification of every archived trace and countermodel.

## 2. Severity-Classified Findings & Lead Dispositions

| ID | Severity | Location | Finding | Lead disposition |
| --- | --- | --- | --- | --- |
| `MAJ-1` | **MAJOR** | `7aa4806`; `run.py:813`, `verify.py:712` | A gated confirmatory criterion's evaluator (`H1a` `checkpoint_roundtrip_bit_identical`) was changed after Attempt 1 printed `H1a = NOT_SUPPORTED`; runner and verifier changed together; commit message silent on the flip. The change is technically correct (dictionary order is not Core state; no counterexample). | **ACCEPTED.** Disclosed in `RESULTS.md` §0.1 with both coded tallies (`8/10` frozen evaluator, `9/10` corrected); strict `H1a` `NOT_SUPPORTED`. |
| `MAJ-2` | **MAJOR** | `run.py:1386-1389`, `core.py:7502-7504`, `verify.py:1105` | Key-name mismatch (`*_records` vs `bounded_domain`/`conditional_horn`) left the Horn-certificate check empty (`0/37` archived). Reviewer re-check with aliased keys: `37/37` pass. | **ACCEPTED (spot-checked `run.py:1385-1391`, `core.py:7500-7506`).** Strict `H2a` `NOT_SUPPORTED`; archive not modified; fix the key names and archive the certificates in the next phase. |
| `MAJ-3` | **MAJOR** | `run.py:1326-1327`, `core.py:6631-6806, 6933, 6938` | `H2b` is circular by construction: of `1,050` sampled removed laws, `728` were deleted after the same checker derived them, `308` are original forms of modified laws, `14` dormant; `1,048/1,050` re-derived. | **ACCEPTED.** `RESULTS.md` §0.3 restricts `H2b` to internal consistency; `H3b` is the non-circular test. |
| `m43-1` | MINOR | `1fab48e`, `e586c9a` | Performance commits authored after Attempts 2–3 printed confirmatory E2/E3 outputs; all tests show equivalence. | **ACCEPTED.** Disclosed in `RESULTS.md` §0.1 with the equivalence evidence. |
| `m43-2` | MINOR | `be0e952` | Amendment shares the freeze timestamp, was triggered by a `--scale 0.1` smoke on confirmatory seed `43019`, cites absent pilot scripts, is one-directionally conservative, and `E3` was not amended. Inactive at scale `1.0` (`7/7` feasible). | **ACCEPTED.** Disclosed in `RESULTS.md` §0.2. |
| `m43-3` | MINOR | `run.py:1670, 1776, 2063` | `MAJ-1 (FKC-042)` remediation partial: three gated criteria hard-coded in `run.py` (computed in `verify.py`, so fail-safe). | **ACCEPTED.** Compute all gated criteria in `run.py` in the next phase. |
| `m43-4` | MINOR | `verify.py:654-656, 833-835, 1091, 1169, 1405-1411` | Registered claims not checked by `verify.py` (online-refresh eval probe, shape-only lineage checks, `H3a` key leakage source, subsumed modified-parent re-proofs, `mean_diff`, cycle count / scale / seeds, `H3b` non-joins, `--skip-replay`). | **ACCEPTED.** Strict `H1a` and `H3a` `NOT_SUPPORTED`; reviewer closed four gaps independently; register only what `verify.py` checks next time. |
| `m43-5` | MINOR | `core.py:4563`, `run.py:848-852` | Audit isolation by convention: `31` shared term objects; E1 probe clears rather than mutates. | **ACCEPTED.** Disclosed in `RESULTS.md` §0.8; deep-copy audit records in the next phase. |
| `m43-6` | MINOR | `core.py:7052, 4568` | Label/diagnostic precision: `REACTIVATE_NOT_ENTAILED` (2-valued), `rederived_after_delete` includes base re-extraction, `p16_checkpoint_sha256` wall-clock-bearing, yoked control unlabeled inside the Core. | **ACCEPTED.** Disclosed in `RESULTS.md` §0.5, §0.7, §0.9, §0.10. |
| `m43-7` | MINOR | E1 config, `core.py:2426` | `m42-8` partial: hard-coded policy parameters (`top_k_refuted = 10`, defaults). | **ACCEPTED.** Register all policy parameters next time. |
| `m43-8` | MINOR | `H2c` | Test equals a sign count; counts dominated by the two exploding seeds; `52/46,379` modified-parent laws already in `K_0`. Generativity, not usefulness. | **ACCEPTED.** Disclosed in `RESULTS.md` §0.6. |
| `m43-9` | MINOR | `H3b` | Small effect vs size control (`15` vs `2` discordant equations, `1`–`6` per seed); no gain over `RAW` (`p = 0.27`); still passes under any-strategy search (`p = 1/64`). | **ACCEPTED.** Disclosed in `RESULTS.md` §0.6. |
| `m43-10` | MINOR | `H1a` text | "Bit-for-bit" is literally false for in-memory dictionary order. | **ACCEPTED.** Disclosed in `RESULTS.md` §0.1. |

**Interim concerns resolved by the reviewer:** the `H4c` carry-versus-revise confound (`REVISE` beats `RAW` and `YOKED` on derived-or-revised hits, `p = 1/128` each, and `RAW` on derived-only hits `7/7`); the `H4b` dormant concern (P24 dormant `21`–`81`, far below the `RAW − REVISE` gaps).

## 3. FKC-042 Remediation Scorecard (`MAJ-1`, `m42-1`–`m42-8`)

| FKC-042 item | FKC-043 status | Evidence / residual |
| --- | --- | --- |
| `MAJ-1` (registered prose = `verify.py` coverage) | **PARTIAL** | `0` `fkc043.run` imports in `verify.py`, all gated criteria recomputed; residual `m43-3`, `m43-4`, `MAJ-2`. |
| `m42-1` (rewrite-`None` probe) | **CLOSED** | Exact `(fi, ai)` and post-`_apply_ids` increment (`core.py:4336`), budget-exhaust branch. |
| `m42-2` (full derivation DAG) | **CLOSED** | `derivation_dag_all_proved` with `subsumed_in_final`; `0` missing parents in E1 and E2. |
| `m42-3` (raw `app_cache` provenance) | **CLOSED in `run.py`, PARTIAL in `verify.py`** | Key leakage in `verify.py` relies on archived run keys (`verify.py:1169`). |
| `m42-4` (entailment-mode labels) | **CLOSED** | 3-valued in E1/E2/E3, 2-valued labeled in E4. |
| `m42-5` (pairwise matrix) | **MOSTLY CLOSED** | Full matrix serialized; `verify.py` skips `mean_diff` (reviewer confirmed all `220` cells). |
| `m42-6` (`found_count ≥ expected_min`) | **CLOSED** | Negative control rejected; `≥ 6` / `≥ 1` / `≥ 11` ledgers per seed. |
| `m42-7` (E1 probe parity) | **PARTIAL** | Online-refresh eval probe missing in `verify.py`; lineage checks shape-only. |
| `m42-8` (register offsets/flags; drop `TypeError`) | **PARTIAL** | Offsets registered, `TypeError` branch removed; some policy defaults still hard-coded (`m43-7`). |
