# FKC-029 execution state

Executed and verified on `2026-12-08 KST` in working tree descended from FKC-028 `9df2d60651e26db93cbcc72319c2abd100224b51` (`research/protomind-fkc-028-generalization-opportunity`). All `fkc029/` files are currently **untracked** on local disk; git commit, remote push, and Google Drive upload await explicit user authorization. Earlier phases (`FKC-001` through `FKC-028`) remain unmodified.

| Study / artifact | Registration | Status | Outcome |
| --- | --- | --- | --- |
| E1. `T3_000001022` vs `NAND` foundation diagnosis | `registry/E1_FOUNDATION_DIAGNOSIS.json` | Completed & verified | `H1a`, `H1b`, `H1c` **SUPPORTED**. Exact bijection `[11, 64, 523, 7706]`, 0 single-term DAG gaps (vs `NAND` `XOR2` gap `1`, `XOR3` gap `>= 6`), 9-read (`0.0105 ms`) carrier recovery. |
| E2. Pure `{S, K}` developmental study (1.5M allocs, 5 seeds) | `registry/E2_SK_DEVELOPMENT.json` | Completed & verified | `H2`, `H3`, `H4`, `H5a` **NOT_SUPPORTED** on `COMPILED_MDL` (`u_hard = 6`). Alternative `H5a` DAG-edge count = `3` (`SUPPORTED`) recorded alongside primary chain count `1`. `COMPILED_PRIMSIZE` reached `27` vs `PRIM_BFS` `6`. |
| D1. Reconstruction, transfer, aliasing, classics | `registry/D1_RECONSTRUCTION_AND_CAUSALITY.json` | Completed & verified | `H5b` **NOT_SUPPORTED** (verify cost `99 / 1.5M = 7e-5` passes; cold `PRIM_BFS` 1.5M recovery `2/6 = 0.3333 >= 0.25` fails). Compiled eval speedup `7.11x` allocs. D1c uninformative (see deviations in `RESULTS.md`). |
| D2. Post-hoc `PRIMSIZE` pairing & 3.0M `PRIM_BFS` | Unregistered (post-hoc exploratory) | Completed & hashed | `LITERAL_PRIMSIZE` `24` (`24` @ 1.75M) vs `COMPILED_PRIMSIZE` `27` (`32` @ 1.75M) vs `PRIM_BFS` `13` @ 3.0M (`3.78 s`). Does not alter frozen verdicts. |

## Failure, retry, and review ledger

- **Run 1 (cancelled):** hung for ~54 min in E2 due to exponential shared-DAG expansion during reduction/canonicalization. Root cause fixed with `_check_tree_bound` and `visits / max_visits` guards in `sk_core.py` (including `_ground_reduce_closed`), verified against synthetic `2^40` and `256^4` DAGs (`0.24 ms`, `1.16 ms`).
- **Sorting TypeError:** fixed `u_hard_keys` JSON serialization sort key in `sk_learner.py`.
- **Independent blind review round 1 (`review-fkc029`):** **NEEDS_FIX**. Confirmed Theorems 1–3 sound with 0 counterexamples for all `n >= 1`, flagged two P1 defects:
  1. `eta_contract` omitted de Bruijn level decrement inside nested `("L", m, body)` nodes (causing rare `LITERAL` vs `COMPILED` canonical key mismatches). Fixed via `_decrement_above` in `sk_core.py`.
  2. `H5a` metric ambiguity between longest cross-window chain (`1`) and distinct cross-window DAG ancestry edges (`3`). Both are now emitted in `sk_learner.py` and `run.py`; primary frozen verdict kept strict (`NOT_SUPPORTED`).
  3. Addressed P2 fixes: separated `PRIM_BFS` `main_seen` snapshot at exact 1.5M allocs (correcting `u_hard_keys` count `8 -> 6` and D1b recovery base), strengthened `verify.py` (independent H1a–c recomputation, `max_tree_size` formula, `_check_u_ext_member`, `summary.json` cross-checks), extracted reproducible `d2_exploratory.py` with clean field names, and appended `d2_exploratory.json` to `results/SHA256SUMS`.
- **Final rerun & verification:** `fkc029.run` → `fkc029.d2_exploratory` → `fkc029.verify` all passed (`FKC-029 VERIFY OK`, `raw_sk_7_distinct = 1262`, `COMPILED_PRIMSIZE distinct_total = 9454`, wall time ~88 s total, 0 GPU / 0 gradient). Legacy regressions `python -m pytest fkc002/tests -q` (`18 passed`) and `python -m fkc028.verify` passed.
- **Independent blind review round 2 (`review-fkc029`):** **PASS**. Confirmed `0 / 18,826` key mismatches (`15,580` with nested `L`), exact H5a chain/DAG counts, exact 1.5M `main_seen` equivalence, clean `d2_exploratory.json` schema and hashes, and exact non-timing archive replay. Minor stale docstring in `d2_exploratory.py` cleaned after review.

## Pending external preservation actions (require user authorization)

- Create/select git commit and push `fkc029/` to GitHub.
- Upload frozen package (`results/run.zip`, `results/summary.json`, `results/d2_exploratory.json`, `results/SHA256SUMS`) and reports to Google Drive with checksum verification.

[Audit](TAKEOVER_AUDIT.md) · [Results](RESULTS.md) · [Checksums](results/SHA256SUMS) · [Handoff](RESUME_HANDOFF.md)
