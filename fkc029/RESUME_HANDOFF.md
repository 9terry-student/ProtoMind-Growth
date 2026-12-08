# FKC-029 reproduction and handoff

Read [TAKEOVER_AUDIT.md](TAKEOVER_AUDIT.md), [registry/](registry/), [RESULTS.md](RESULTS.md), and [EXECUTION_STATE.md](EXECUTION_STATE.md). All earlier phases (`FKC-001` through `FKC-028`) are preserved unchanged.

## Authoritative files and checksums

Frozen archive directory: `fkc029/results/` (`SHA256SUMS`):

- `2cb60117fd753da01b34fd5dacf2b72ea62593d80bda68005dc38d5a30fc04cf  run.zip` (`e1.json`, `e2.json`, `d1.json`)
- `d1af8ead1cff348e10ebebbee2e4ad5758628eeb15eaccf3974a702ba162785b  summary.json`
- `209fa832e62e379a0e384283f50bc564919c88c57dfa6777c1ed058b1b2c5a0a  d2_exploratory.json` (post-hoc exploratory)

Recorded environment: Windows 11 (`Windows-11-10.0.26300-SP0`), Python `3.13.2`, NumPy `2.5.3` (CPU only, zero gradient).

## Verify frozen records

From the repository root (`repo/`):

```text
python -m fkc029.verify
python -m fkc028.verify
python -m pytest fkc002/tests -q
```

## Full scratch reproduction and replay check

Run confirmatory E1/E2/D1 into a fresh scratch directory and check exact non-timing equivalence against the frozen archive:

```text
python -m fkc029.run scratch-fkc029 --package scratch-fkc029-pkg
python -m fkc029.verify --replay scratch-fkc029-pkg/run.zip
```

To regenerate the post-hoc D2 record (note: `run.py --package` rewrites `SHA256SUMS` with only `run.zip` and `summary.json`, so `d2_exploratory` must run *after* repackaging if updating `fkc029/results/`):

```text
python -m fkc029.d2_exploratory
python -m fkc029.verify
```

## Current state and open directions for FKC-030

- **Preservation blocker:** `fkc029/` is untracked on branch `research/protomind-fkc-028-generalization-opportunity` (`9df2d60`). Commit, branch push to GitHub, and Google Drive upload have not been executed and require explicit user request.
- **What is established:** `T3_000001022` has zero single-term DAG reuse gap (`min_dag == min_tree` for all `n >= 1`), polynomial max tree size `max(2n-1, C(n,2))`, and 9-read (`0.0105 ms`) carrier recovery. In pure `{S, K}`, greedy behavioral `dl(i) + dl(j)` (`COMPILED_MDL`) stalled at `u_hard = 6` across all 5 seeds, failing `H2`–`H5`.
- **Promising post-hoc signal (unconfirmed):** `COMPILED_PRIMSIZE` reached `u_hard = 27` at 1.5M allocs and `32` at 1.75M vs `LITERAL_PRIMSIZE` `24` (`24` @ 1.75M) and `PRIM_BFS` `6` (`8` @ 1.75M, `13` @ 3.0M). Any FKC-030 follow-up should:
  1. Preregister the `LITERAL_PRIMSIZE` vs `COMPILED_PRIMSIZE` comparison, exact `H5a` metric definition (chain length vs distinct cross-window DAG edges), and explicit `max_visits` / `_check_tree_bound` / `max_canon_depth` parity (eliminating the `D`-reference depth advantage).
  2. Test stepping-stone-friendly scheduling directly against syntactic `prim_leaves` (e.g., testing why greedy `dl` delays `S` + `K S`, `dl = 10 + 11 = 21`, en route to `B`, `dl = 8`).
  3. Replace single-argument `D1c` probing with fully applied ground terms (saturating each combinator's arity) so aliasing is actually testable, and freeze the Window-6 library during `D1a`.
  4. Commit prospective registrations *before* executing experiments, and expand `verify.py` to check all `summary.json` fields and `U_hard` exclusion from `RawSK_{<=7}`.
