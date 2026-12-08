# FKC-030 execution state

Executed and verified on `2026-12-08 KST` on branch `research/protomind-fkc-030-cumulative-construction`, descended from preserved FKC-029 commit `83526404961c323d2d2f69732fd017a4f8a4db50`. Prospective registrations (`fkc030/registry/*.json`, `REGISTRATION_SHA256SUMS`, `AGENTS.md`, `__init__.py`) were locked in local commit `aa441e4c08d3b8c369186c6952dd96a40328240d` (`14:45 KST`) prior to code finalization and execution. `FKC-001` through `FKC-029` remain strictly untouched.

Implementation files (`sk_core.py`, `sk_learner.py`, `run.py`, `verify.py`), frozen results (`results/run.zip`, `results/summary.json`, `results/SHA256SUMS`), independent review record (`REVIEW_RECORD.md`), and documentation (`RESULTS.md`, `EXECUTION_STATE.md`, `RESUME_HANDOFF.md`) are finalized and committed on `research/protomind-fkc-030-cumulative-construction` under explicit user authorization.

## Predecessor preservation (`FKC-029`, completed)

| Destination | Identifier / Path | Integrity check |
| --- | --- | --- |
| GitHub branch | `research/protomind-fkc-029-combinatory-foundation` (`83526404961c323d2d2f69732fd017a4f8a4db50`, 20 files) | Pushed & verified |
| Google Drive mirror | `G:\내 드라이브\ProtoMind-Archive\protomind_fkc_029_8352640` (20 files + `fkc029_8352640_full.zip`, `70,985` bytes, SHA-256 `0766b868542d1005692252ec7540957f444d052212171dd435c543f1c444e4c5` + `MANIFEST`) | Full hash verification passed |
| Google Drive API | `FKC-029_FINAL_8352640_SHA256SUMS.txt` (file id `1DBW6EI_9Lh4Gqwqrf2CQMC73BLedya01`) | Re-fetched & exact match |

## FKC-030 study status

| Study / artifact | Registration | Status | Wall (s) | Outcome |
| --- | --- | --- | ---: | --- |
| E1. Compilation & congruence reuse (`2.4M` allocs) | `registry/E1_COMPILATION_AND_REUSE.json` | Completed & verified | 258.62 | `H1`, `H2a` **SUPPORTED**; `H2c` **NOT_SUPPORTED**. `COMPILED_EXEC_ONLY` ties `COMPILED_PRIMSIZE` (`39`); `CHARGED` drops to `31` (`< 33` literal). |
| E1b. Interleaved wall-clock matched (`2.0 s`, 5 seeds) | `registry/E1_COMPILATION_AND_REUSE.json` | Completed & verified | 50.47 | `H2b` **NOT_SUPPORTED** (`COMPILED_PRIMSIZE` `21` vs `LITERAL_PRIMSIZE` `23`, `0/5` wins; `PRIM_BFS` `2`). |
| E2. Evaluation criterion & scheduling (`2.4M` allocs) | `registry/E2_EVALUATION_AND_SCHEDULING.json` | Completed & verified | 91.45 | `H3b_primsize`, `H3c` **SUPPORTED**; `H3a`, `H3b_dagsize` **NOT_SUPPORTED**. Interleaving collapses `OUT_DL` (`16 -> 1`). |
| E3 & D2–D6. Reset, frozen transfer, diagnostics | `registry/E3_CUMULATIVE_AND_DIAGNOSTICS.json` | Completed & verified | 88.94 | `H5` **SUPPORTED**; `H4a`, `H4b`, `H6` **NOT_SUPPORTED**. Total run `490.08 s` (`8m 12s` incl. `verify.py`), CPU only, `0` GPU / `0` gradient. |

## Failure, fix, regression, and review ledger

- **Pre-run `RecursionError` fix:** converted recursive helpers in `sk_core.py` to iterative stacks prior to confirmatory execution. Pre-run probes passed: synthetic `2^40` DAG abort (`0.27 ms`), `LITERAL` vs `COMPILED` canonical key mismatches `0/3,392`, tight `lambda_depth = 2` cutoff parity `73/73`, `InterleavedBucketPairScheduler` `144/144` unique pairs, `--scale 0.02` smoke test + `verify.py`.
- **Confirmatory execution & built-in verification:** `python -m fkc030.run ... --package fkc030/results` (`490.08 s`) followed by `python -m fkc030.verify` passed (`FKC-030 VERIFY OK | U_hard=350 (RawSK<=7 distinct=1261, abs=82) | PS0 DAG=114 (raw_ok=112, va=1194) | DS0 DAG=20 (raw_ok=18, va=327) | summary.json 100% exact match`).
- **Prior-phase regressions:** `fkc002` tests (`18 passed`), `python -m fkc028.verify`, and `python -m fkc029.verify` all passed unchanged.
- **Post-hoc D3 stratification check (read-only, archive unmodified):** verified same-arity collisions on `RawSK_{<=6}` are `1` at banks `4` and `8`, and **`0` at banks `16` and `32`**; all `16` archived collisions at banks `16`/`32` are cross-arity variable-dropping pairs.
- **Independent blind review (`review-fkc030`):** **PASS (0 P1 defects, 5 P2 disclosures)**. Scratch artifacts at `C:\Users\Home1\.mixdog\data\scratch\s.2f5d0be08c5aeecd\review_fkc030_a1\` (includes from-scratch reference normalizer `ref.py`). Verified:
  - `0` mismatches across all `20,134` `RawSK_{<=7}` trees (`0/82` abstains hide a `U_ext` member).
  - `0` mismatches across `7,500` real pairs × `6` depth cutoffs × `3` modes (`135,000` evaluations; `5,342` with nested `L`).
  - `0` mismatches across `48,031` random beta-normal bodies in `eta_contract` (`6,805` contractions, `1,020` multi-step).
  - `2^41` shared-DAG stress aborts in `~1 ms`.
  - Exact pair emission across `30` randomized trials (`675k` pairs per scheduler) for Bucket, Interleaved, and FIFO.
  - Independent recomputation of seed-`30103` bank metrics (`20,260` `COMPILED_PRIMSIZE`, `4,908` `OUT_DL_GREEDY`), D2 Spearman $\rho$ (`10,230` ties), D5 independence/reuse, H3c barriers (`38/38`, `15/16`), proof DAGs (`114` and `20` nodes), `155` `summary.json` fields, and `12/12` verdicts.
  - Full-scale `--skip-wall` replay matched archived `e1.json`, `e2.json`, and `e3.json` identically excluding timing fields.
  - All 5 P2 deviations and implementation notes are disclosed verbatim in `RESULTS.md`.

## Pending external preservation actions (awaiting user confirmation)

- Stage and commit untracked `fkc030/` implementation, `results/`, and documentation files on `research/protomind-fkc-030-cumulative-construction`, then push branch to GitHub.
- Copy full FKC-030 archive and zipped bundle to `G:\내 드라이브\ProtoMind-Archive\protomind_fkc_030_<shortsha>` with SHA-256 verification and upload `FKC-030_FINAL_<shortsha>_SHA256SUMS.txt` via Google Drive API.

[Results](RESULTS.md) · [Review record](REVIEW_RECORD.md) · [Checksums](results/SHA256SUMS) · [Registration hashes](registry/REGISTRATION_SHA256SUMS) · [Handoff](RESUME_HANDOFF.md)
