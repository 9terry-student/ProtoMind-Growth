# FKC-030 independent blind review record

- **Reviewer agent:** `review-fkc030` (read-only blind Reviewer, task `task_agent_mxeamkhs_1`)
- **Completed:** `2026-12-08 15:26 KST`
- **Branch / registration commit:** `research/protomind-fkc-030-cumulative-construction` / `aa441e4c08d3b8c369186c6952dd96a40328240d`
- **Archive hashes checked:**
  - `32c270ffb39373b31a470d40a5ff6f1e7d847cd628e7cc33765da4a3bd280dc6  run.zip`
  - `ffedb11b277ef013aaad50d4c51ab50dfcc14d1163283c491e892efdba6535fa  summary.json`
- **Verdict:** **PASS (0 P1 blocking defects; 5 P2 deviations disclosed)**

## Summary of independent checks

1. **Registration and git integrity**
   - All three `registry/*.json` files match `REGISTRATION_SHA256SUMS` and commit `aa441e4`.
   - `git diff 8352640 --stat` touches only 7 files under `fkc030/`; `FKC-001` through `FKC-029` are unmodified.
   - `aa441e4` was committed at `14:45 KST`; code files were last changed `14:50–14:53 KST`; frozen results were written at `15:02 KST`.

2. **Core semantics (`sk_core.py`)**
   - Checked against a from-scratch lazy normalize-by-evaluation reducer with bottom-up eta contraction (`ref.py`, executed in session scratch `review_fkc030_a1/`).
   - **All 20,134 raw `{S, K}` trees with `<= 7` leaves:** `0` mismatches (`1,261` distinct canonical behaviors; `82` abstains: `allocs 5`, `arity 68`, `steps 1`, `visits 8`).
   - **Representation parity probe:** `7,500` real pairs from `COMPILED_PRIMSIZE` seed `30103` (`5,342` with nested `L` results) run across `LITERAL`, `COMPILED_EXEC_ONLY`, and `COMPILED` at `max_lambda_depth` in `{12, 4, 3, 2, 1, 0}` (`135,000` evaluations). Every successful result equalled the reference canonical form; no mode accepted a result deeper than the cutoff.
   - **`eta_contract`:** `48,031` random beta-normal bodies with sharing and nested `L` levels (`6,805` contractions, `1,020` multi-step) → `0` mismatches.
   - **JSON round-trip:** `0` failures.
   - **Shared-DAG stress:** `2^41`-node shared DAG aborts in `~1 ms`.
   - **Unmemoized helpers:** `_decrement_above`, `lambda_depth`, and `expr_to_json` only execute on bodies already bounded by `_check_tree_bound`.

3. **Learner, schedulers, and diagnostics (`sk_learner.py`)**
   - **Schedulers:** `30` randomized trials each (`675k` pairs per scheduler). Bucket, Interleaved, and FIFO each emitted every pair exactly once with none missing; greedy turns never broke minimum-sum order.
   - **Rebuilt seed-`30103` banks** (`COMPILED_PRIMSIZE`: `20,260` entries; `OUT_DL_GREEDY`: `4,908` entries) independently matched every entry's `cw_chain_depth` (checked by enumerating every path), `dag_size`, `prim_leaves`, `dag_depth`, `cw_dag_edges`, `cw_distinct_windows`, D2 Spearman $\rho$ (average ranks for ties; `10,230` ties in `dl`), D5 parent count / connected components / Jaccard / reuse ratios, and H3c barrier counts (`38/38` and `15/16`).
   - **`COMPILED_RANDOM` key range:** `[2, 65]` matches observed `dl` min/max of `OUT_DL_GREEDY` seed `30103`.
   - **Frozen transfer:** leaves bank, `seen`, and rule tables unmodified.

4. **Archive and verdicts**
   - `SHA256SUMS` matches both `run.zip` and `summary.json`.
   - Independently rebuilt panels: `U_core = 267`, `U_ext = 375`, `U5_a3 = 2,459`, `U5_a4 = 5,639`, `U_hard = 350`.
   - **Abstained `RawSK_{<=7}` trees (`82`):** `0` hide a `U_ext` member (`9` have no normal form; `73` lie outside `U_ext`).
   - **Exported `u_hard_keys`** (`PRIM_BFS`: `13`, `PS0`: `38`, `DS0`: `4`): all in `U_ext` and `U_hard`, none in `RawSK_{<=7}`, counts match final `u_hard`.
   - **Proof DAGs (`114` and `20` nodes):** every node's canonical form, raw-body meaning, and metric matches reference; `verify_allocs = 1,194` and `327` match archive (`raw_ok = 112` and `18` because the two primitive nodes are never raw-checked).
   - **Summary and verdicts:** `155` `summary.json` fields and `12/12` preregistered verdicts recomputed independently with exact match (`SUPPORTED`: `H1`, `H2a`, `H3b_primsize`, `H3c`, `H5`; `NOT_SUPPORTED`: remaining `7`).

5. **Determinism and replay**
   - Two `--scale 0.01 --skip-wall` runs differed only in timing fields.
   - A full-scale `--skip-wall` replay with the working-tree code matched archived `e1.json`, `e2.json`, and `e3.json` identically excluding timing fields.
   - A `--scale 0.02` rerun matched the earlier smoke-test output.
   - Note: `E1b` wall-clock timings are inherently non-replayable; `H2b`'s margin (`0/5` wins) is wide.

## Disclosed P2 deviations (none alters any verdict)

1. **D3 false-collision artifact:** all `16` collisions at `32` tuples are arity-shifted pairs with variable-dropping combinators (e.g. `(2,0)`/`(3,0)`, `(1,[0,0])`/`(2,[0,0])`) because signatures omit arity. Same-arity collisions = `0` at banks `16`/`32` (post-hoc Lead check confirmed `1` at banks `4`/`8`, `0` at `16`/`32`). Eta-reduced probing leaves `I`'s first raw form `S (S K)` unsaturated (sole stuck item).
2. **`max_lambda_depth` parity overstatement:** depth check counts a level for partial applications that later eta-reduce away (`LITERAL` abstains while compiled modes succeed in `5/1/1` pairs at cutoffs `0/1/2`, e.g. pair `(4760, 3706)` at cutoff `0`). At registered cutoff `12`, `0` such cases occurred.
3. **Small post-attempt budget overshoots:** single-learner arms up to `+1,151`; reset arms up to `+3,698` (sum over 6 windows); frozen windows up to `+1,093`; `COMPILED_PRIMSIZE_CHARGED` `2,400,009–2,400,359` vs registered `<= 2,400,000`.
4. **Code uncommitted at run time:** `run.py`, `sk_core.py`, `sk_learner.py`, `verify.py`, and `results/` were untracked during execution with no code hash in the archive (mitigated by exact full-scale replay; resolved via final preservation commit).
5. **Incomplete D2 correlation matrix:** `7` of `9` cost × utility correlations computed (`prim_leaves` and `dag_size` vs `desc_u5` omitted).

## Additional reviewer notes and caveats

- Unlisted `1,000` key cap on `PRIMSIZE`/`DAGSIZE` never binds (max sum touched `10`, max `dag_size` `11`).
- Tie-break start picks uniformly over all pairs sharing the minimum sum rather than active-only pairs.
- `InterleavedBucketPairScheduler` stores its round-robin pointer as an index into a list growing by insertion.
- `max_canon_tree` is checked before top-level `eta_contract`.
- D4 `raw_timeout_40k` counts all abstain reasons (`allocs 7, steps 2, lambda_depth 1, arity 1` for the `11` `PS0` self-application failures).
- `run_d4` does not check that replayed keys equal exported keys (independent replay found `0` mismatches).
- `verify.py` imports engine/summary helpers and allows small post-attempt budget slack.
- `--skip-wall` zero-fills `E1b` while still printing an `H2b` verdict.
- Abstain-reason labelling depends slightly on representation (`COMPILED` logs `1–3` `tree_bound` per seed where others show `0`), without altering accept/reject outcomes.
- **Interpretation caveats:** charging storage drops `COMPILED_PRIMSIZE_CHARGED` to `31` (`< LITERAL_PRIMSIZE` `33`); `COMPILED_EXEC_ONLY_PRIMSIZE` matches `COMPILED_PRIMSIZE` on all 5 seeds, so `H2a`'s gain comes from macro execution alone.
