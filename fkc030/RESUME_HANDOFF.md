# FKC-030 reproduction and handoff

Read [AGENTS.md](AGENTS.md), [registry/](registry/), [RESULTS.md](RESULTS.md), [REVIEW_RECORD.md](REVIEW_RECORD.md), and [EXECUTION_STATE.md](EXECUTION_STATE.md). All earlier phases (`FKC-001` through `FKC-029`) are preserved unmodified.

## Authoritative files, commits, and checksums

- Parent commit (`FKC-029` pushed): `83526404961c323d2d2f69732fd017a4f8a4db50` on `research/protomind-fkc-029-combinatory-foundation`.
- Prospective registration commit (`FKC-030`, local): `aa441e4c08d3b8c369186c6952dd96a40328240d` on `research/protomind-fkc-030-cumulative-construction`.
- Registration checksums (`fkc030/registry/REGISTRATION_SHA256SUMS`):
  - `7d6e165f1ae19f9c400cd4ee61b8b7d6472c99e0350399798627a22ac31b8e8e  E1_COMPILATION_AND_REUSE.json`
  - `22234650b52621c2b7c710ec65bd6b1da7bf49a962a7b31b4c1c4d00e9010c68  E2_EVALUATION_AND_SCHEDULING.json`
  - `09852d1be7b31e76879d5072c7f83e450aa268874e10cd07185531c199b2b8f9  E3_CUMULATIVE_AND_DIAGNOSTICS.json`
- Frozen results archive (`fkc030/results/SHA256SUMS`):
  - `32c270ffb39373b31a470d40a5ff6f1e7d847cd628e7cc33765da4a3bd280dc6  run.zip` (`57,867` bytes; `e1.json`, `e2.json`, `e3.json`)
  - `ffedb11b277ef013aaad50d4c51ab50dfcc14d1163283c491e892efdba6535fa  summary.json` (`6,309` bytes)

Recorded environment: Windows 11 (`Windows-11-10.0.26300-SP0`), Python `3.13.2`, NumPy `2.5.3` (CPU only, zero gradient, `scale = 1.0`).

## Verify frozen records

From the repository root (`repo/`):

```text
python -m fkc030.verify
python -m fkc029.verify
python -m fkc028.verify
python -m pytest fkc002/tests -q
```

## Full scratch reproduction and exact replay check

Run a deterministic non-wall reproduction into a fresh scratch directory and check exact non-timing equivalence against `fkc030/results/run.zip` (note: `--skip-wall` skips `E1b` wall-clock matching and zero-fills `E1b` fields; omit `--skip-wall` to also re-measure `2.0 s` wall-clock arms):

```text
python -m fkc030.run scratch-fkc030 --skip-wall --package scratch-fkc030-pkg
python -m fkc030.verify --replay scratch-fkc030-pkg/run.zip
```

Full confirmatory runtime (including `E1b`): `490.08 s` (~8.2 min) on single-process CPU.

## Current state and open directions for FKC-031+

- **Pending preservation:** `fkc030/{sk_core,sk_learner,run,verify}.py`, `fkc030/results/`, and `fkc030/{RESULTS,EXECUTION_STATE,RESUME_HANDOFF}.md` are complete, verified, and untracked locally on `research/protomind-fkc-030-cumulative-construction` awaiting explicit user authorization for `git commit`, GitHub `push`, and Google Drive archival.
- **What FKC-030 established:**
  1. Exact semantic congruence deduplication (`LITERAL_PRIMSIZE` `33` vs `PRIM_BFS` `13`, `PRIM_SAMPLE` `11`) accounts for the largest share of discovery reach (`H1` **SUPPORTED**).
  2. Macro rule execution (without `canon_rules`) gives a genuine allocation gain (`39` vs `33`, `H2a` **SUPPORTED**), but incurs Python wall-clock overhead (`21` vs `23` in `2.0 s`, `H2b` **NOT_SUPPORTED**) and storage cost (`31` when `retention_nodes` are charged).
  3. Behavioral output-DL stalls because `100%` of `PRIMSIZE`'s `U_hard` hits cross strict non-monotonic `OUT_DL` barriers and `OUT_DL_GREEDY` spends `87.2%` of attempts on duplicates (`71.1%` variable-dropping admissions); naive 1:1 round-robin interleaving worsens `OUT_DL` (`16 -> 1`) by wasting budget on high-`dl` aborting pairs.
  4. Compressed DAG size (`DAGSIZE`, `4`) over-prioritizes deep, abort-prone reuse; immediate cost metrics across all tested schedulers correlate weakly with future `U_hard` descendant utility (`|rho| <= 0.136`).
  5. Library retention clearly outperforms periodic resets (`39` vs `23`) and supports frozen transfer (`40` vs `13` at `2.8M`), yet `cw_chain_depth` remains shallow (`1 < 3`), and cold `PRIM_BFS` still recovers `34.2%` of `U_hard` (`>= 25%`).
- **Concrete open problems for future preregistered work:**
  - *Execution cost vs allocation cost:* measure whether selective compilation (compiling only heavily reused or high-reduction-step rules) or a lower-overhead reducer recovers wall-clock and storage-charged advantage.
  - *Evaluation criteria under non-monotonic barriers:* design non-oracle criteria that distinguish productive stepping stones (`dl(S (K S)) = 13` en route to `B`, `dl = 8`) from variable-dropping duplicate sinks without leaking target combinators or crashing into high-allocation abstains.
  - *Cross-window depth:* investigate why `PRIMSIZE` achieves `max(cw_chain_depth) = 1` across 6 windows while `OUT_DL_GREEDY` reaches `2` (`cw_dag_edges = 6`) with deeper internal reuse (`median 2.16x`) — separating genuine multi-stage compounding from width-dominated frontier expansion.
  - *Instrumentation hygiene:* include arity in D3 probe signatures and compute all 9 D2 correlations; enforce hard pre-attempt or exact budget caps on storage-charged arms.
