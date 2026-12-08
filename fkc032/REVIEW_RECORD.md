# FKC-032 independent blind review record

- **Reviewer agent:** `fkc032-blind-review` (read-only blind `reviewer`, task `task_agent_mxegrygp_3`)
- **Completed:** `2026-12-08 18:08 KST`
- **Branch / registration commit / frozen code commit:** `research/protomind-fkc-032-functional-organization` / `5f44df186ed0b4a10c61b56ea870c8549a7ead5b` / `21dab6be1b63a05f82c9ca4f9ff21b1131bf7dc9`
- **Archive hashes verified:**
  - `bd2503dad6c80237e951edc3d8f76588c54efff20f4df57ce6d0e38c09a1a9fe  run.zip` (`68,184` bytes)
  - `e84d42bd0c16abf875965b0ebb72aa05b07bf48e02d46889eced9efe42d77b31  summary.json` (`11,774` bytes)
- **Verdict:** **PASS_WITH_DISCLOSURES (`0` P0, `0` P1, `6` P2 interpretive disclosures, `10` P3 minor notes)**

## Independent verdict recomputation (`10/10` exact match vs `summary.json`)

Seed order: `[32117, 32141, 32159, 32173, 32189]`.

| H | Verdict | Per-seed numbers | Margin against registered thresholds |
| --- | --- | --- | --- |
| `H1a` | **SUPPORTED** | Baseline `U_hard` `[33,33,33,34,34]`. `NO_DROP` `[4,4,4,2,4]`, drops `[29,29,29,32,30]`. `NO_DUP`, `NO_REORD`, `NO_RNEST` all `[0,0,0,0,0]`. | `4/4` arms pass (needs `>= 3`). `NO_DROP`: med rel `0.879` (`+0.629`), med abs `29` (`+21`). Other three: `1.0` and `33` (`+25`). **See P2-1.** |
| `H1b` | **SUPPORTED** | `non_reord` targets: `[22,22,22,22,23] -> [0,0,0,0,0]`. | Med rel `1.0` (`+0.75`), med abs `22` (`+18`). **See P2-1.** |
| `H1c` | **NOT_SUPPORTED** | Unrecovered excess `[0,0,0,0,0]`. Drop `SUBTREE − NODE_ONLY`: `[−8,−5,−4,−9,−5]`. | Med excess `0` (`−4`). Subtree wins `0/5` (needs `>= 4`). **See P2-2.** |
| `H1d` | **NOT_SUPPORTED** | Drop `SUBTREE − HIST_MATCHED_CTRL`: `[−8,−11,−5,−14,−12]`. Control drops `[0,6,1,3,6]`. | `0/5` seeds, med `−11` (`−14`). **See P2-2.** |
| `H2a` | **SUPPORTED** | Utilization `[0.353,0.336,0.289,0.349,0.316]`. `FULL` `[105,95,109,98,86]` vs `EARLY` `[54,42,60,48,43]`. | Gate min `0.289` (`+0.139`). Wins `5/5`. Med ratio `2.0` (`+0.85`). Med gain `50` (`+40`). **See P2-3.** |
| `H2b` | **NOT_SUPPORTED** | Utilization min `0.272` (gate passes). `FULL` `[34,29,26,23,21]` vs `EARLY` `[30,31,25,38,25]`. | Wins `2/5`. Med ratio `0.936` (`−0.214`). Med gain `−2` (`−12`). |
| `H2c` | **NOT_SUPPORTED** | Utilization min `0.776` (gate passes). `FULL` `[2,2,4,2,4]` vs `EARLY` `[1,5,5,5,0]`. | Wins `2/5`. Med ratio `0.8`. Med gain `−1` (`−11`). **See P2-4.** |
| `H3a` | **NOT_SUPPORTED** | `U_hard`: `BACKBONE` `[26,27,27,26,31]` vs `FIFO` `[18,23,18,20,22]`. `bsk7`: `[777,869,907,713,989]` vs `[1514,2124,926,1443,837]`. | `U_hard` passes: `5/5`, med gain `8` (`+3`). `bsk7` fails: wins `1/5`, med ratio `0.513` (`−0.737`). **See P2-5.** |
| `H3b` | **NOT_SUPPORTED** | Memory savings `[0.908,0.908,0.912,0.898,0.908]`. Med `U_hard` `27` vs `0.85 × 33 = 28.05`. `rel_proper_ge6`: `[460,487,508,424,533]` vs `DL_COMPACT` `[662,678,660,668,679]`. | Memory passes. `U_hard` fails (`−1.05`). `rel_proper_ge6` wins `0/5`, med ratio `0.718` (`−1.28`). **See P2-5, P2-6.** |
| `H3c` | **NOT_SUPPORTED** | `U_hard` gains vs `RANDOM`: `[−3,1,1,−3,10]`. `bsk7` wins `1/5`. | Wins `3/5`, med gain `1` (`−2`). **See P2-5.** |

Control twin `E2a_LITERAL_S10` (not one of the 10 primary hypotheses) evaluates to **`UNINFORMATIVE`**: seed `32159` utilization is `0.0885 < 0.15`.

No verdict rests on a single fragile threshold (`H3b`'s `U_hard` clause sits `1.05` below threshold, while its `rel_proper_ge6` clause fails by `0/5`).

## Disclosed P2 findings (`6` interpretive limitations; code matches registry)

1. **P2-1 — `H1a` and `H1b` count one deterministic collapse three times.** `EXEC_NO_DUP`, `EXEC_NO_REORD`, and `EXEC_NO_RNEST` produce bit-identical results on every seed: `62` derived entries admitted (`61` pure-drop combinators `1000` plus `I` `0000`), `4,096 = 64²` attempts, `25,799 / 1,800,000` allocs used (`1.43%`), after which the scheduler runs out of pairs (`min_incomplete_sum = None`). Re-running confirmed identical admitted and rejected key sets across all three arms and all seeds: all `42` rejected keys are partial applications of `S` carrying `dup`, `reorder`, and `right_nested` simultaneously. Counted as distinct interventions, only `2` pass (`NO_DROP` and "no `S`-partials"), fewer than `3`. `H1b` reflects that same `S`-partial collapse (`0` hits on every panel), not a complementarity effect specific to reordering.
2. **P2-2 — `H1c` and `H1d` were nearly untestable on the selected root.** The registered root rule (largest W1 subtree at `prim_leaves = 3`) picks the same combinator `[3,[[[0,1],2],[[1,[0,1]],2]]]` in every seed, which leads to only `[1,1,1,0,0]` of ~`20` late `U_hard` entries — so `H1c`'s `"median excess >= 4"` could not be met. In seed `32117`, a different `pl=3` W1 root (`eid=13`) is an ancestor of `14/20` late `U_hard` entries. Moreover, pairs involving banned entries are skipped at zero cost (`sk_learner.py:697-698`), reallocating saved budget (`12.5k–18.7k` skipped pairs in `SUBTREE_BAN`, yielding `+4..+11` more `U_hard`; `8.8k–15.0k` skipped in `HIST_MATCHED_CTRL`), and `HIST_MATCHED_CTRL` overlaps `SUBTREE_BAN` (`281/1,102` entries in seed `32117`, `sk_learner.py:1102`). Both biases run against `H1c`/`H1d`, so `NOT_SUPPORTED` holds, but these tests do not evaluate lineages that actually feed `U_hard`.
3. **P2-3 — `H2a`'s gain comes from wrapping late entries in `K` or `S`.** Exact replay of seed `32117`: of `105` new `proper_beyond_sk7` hits in `FULL`, `63` come from `K` or `S` applied to a late `pl=9` entry (`K`: `26`, `S`: `37`) and `4` from a late entry applied to `K` or `S`; `42/105` drop a variable. `early x early` yields ~`1.2%` per attempt in both `FULL` and `EARLY`. There is no `U_hard` transfer (`FULL` `[1,3,2,2,1]` vs `EARLY` `[2,1,1,0,0]`), and the effect disappears at `s=11` (`H2b`). The `E2d` `pl=9` diagnostic agrees (`179–251` late vs `46–72` early).
4. **P2-4 — `H2c` is at the floor.** Only `0–5` hits per probe from ~`700–940` attempts, making `"median gain >= +10"` nearly unreachable. `NOT_SUPPORTED` here is low-power, not strong negative evidence.
5. **P2-5 — `BOUNDED_BACKBONE` behaves like a frozen bank.** In exact replay of seed `32141`, all `12,556` evictions removed the entry admitted immediately before, and zero victims had live children. The final active set is the first `1,999` derived entries admitted plus one churn slot, matching `BOUNDED_STATIC_SMALL`'s `U_hard` identically on `4/5` seeds (`[26,27,27,26]`). The code matches the registered tie-break `(live_children, -prim_leaves, -eid)` verbatim: every newly admitted entry has `live_children = 0` and the largest `prim_leaves`/`eid`. Thus `H3a`–`H3c` compare a near-frozen bank against the other policies.
6. **P2-6 — E3 credits discoveries when generated, not when kept (`sk_learner.py:768`, before eviction/rejection at line `770`).** In seed `32117`, `21/26` of `STATIC`'s `U_hard` and `353/662` of `DL_COMPACT`'s `rel_proper_ge6` were never admitted to the active bank. The `H3b` verdict does not change: counting admitted-only entries gives a `rel_proper_ge6` ratio of `1.49 < 2.0`, and the `U_hard` clause fails as well.

## Disclosed P3 findings (`10` minor notes)

1. `H3b`'s memory comparator is eager `EXEC_PRIMSIZE` (~`395k`); against `UNBOUNDED_LAZY_EXEC` (~`111k`), the peak effective saving is ~`67%`, not ~`91%`.
2. In bounded arms, `duplicate_rate` is not directly comparable to unbounded arms because regenerated evicted keys are logged as reconstructions or cap rejections rather than duplicates.
3. Rejected keys in E1a ablation arms are credited before the admission size check (`sk_learner.py:761`), unlike `EXEC_PRIMSIZE` (`sk_learner.py:779`); asymmetric, works against `H1a`/`H1b`.
4. In lazy compilation arms, a pair popped at a window boundary is dropped if the compile-budget check fails (`sk_learner.py:702-708`), at most one pair per window.
5. `verify.py:122` checks knockout budgets only at the end of the run, not per window, and reuses `run.compute_verdicts` rather than independent verdict logic.
6. The deterministic zip timestamp is hard-coded to `17:35` (`run.py:358`), earlier than the `17:46:03` freeze commit; cosmetic only (`git_head = 21dab6b`, `dirty = False` establishes provenance).
7. `fkc032/results/` is untracked in git (intentional pending user confirmation).
8. Pilot `LITERAL` `s=10` accessibility (`0.3164`) did not hold across all confirmatory seeds (`0.0933` on seed `32159`).
9. `E2d` `pl=9` diagnostic's early pool in seed `32141` had `7,974` untried pairs rather than all `10,072`, and its prose label says `W2–W3` while code uses `window <= 3` (no `pl=9` entries exist in W1).
10. Theorem `T2`'s `0 / 5,639` non-duplicating check follows trivially by pigeonhole for an all-variables-used (`relevant_only=True`) panel.

## Independent verification & replay scope

- **Git & checksums:** `c60d163..HEAD` touches only `fkc032/` (`11` files). `5f44df1` holds only registry/metadata; `21dab6b` adds only the `4` Python modules. All `3` registry SHA-256 hashes, both result hashes, `code_or_registry_dirty == False`, and all `5` `code_sha256` entries (including `fkc031/sk_core.py` `f6bfdfc5…`) match committed blobs and working tree.
- **Budgets & ledgers:** Zero window overshoot across all E1 and E3 arms; `eval + canon + compile == exec` in every window; `sched_ops` present everywhere including `PRIM_BFS` (`102,983` at `1.8M`, `117,599` at `2,098,811`); all knockouts `<= 1.8M`; largest E2 probe `299,967 / 300,000`.
- **Bounded invariants:** `active_seen` and `active_bank` never exceed `2,002`; incremental `tombstone_count` matches independent BFS at every window end; `BOUNDED_STATIC_SMALL` has `0` evictions.
- **Information boundaries & de Bruijn levels:** Panels and structural flags are read only in metric code; `admit_filter` applies only to E1a; E3 eviction reads only `live_children`, `prim_leaves`, `eid`, `dl`, or RNG; E1b roots/controls come solely from the W1 snapshot (`298,821` allocs). Verified `S I K -> (1,(0,('L',1,0)))` keeps top-level variables unshifted inside nested lambdas.
- **Exact scratch replays:** `EXEC_PRIMSIZE` seed `32117`, `E2a` `FULL`/`EARLY` probes (`105` / `54`), `BOUNDED_BACKBONE` seed `32141`, `DL_COMPACT` and `STATIC` seed `32117`, `NO_RNEST` closure check, and empty-ban-list knockout (`40,732` attempts, `1,798,867` allocs, identical `U_hard` set) all reproduced archived values verbatim. Probe scripts live in `C:\Users\Home1\.mixdog\data\scratch\s.03456d1a726c4257\fkc032_probe`.
- **Bounded scope:** Reviewer replayed seed `32117` (`EXEC`, `E2a`, `DL_COMPACT`, `STATIC`) and seed `32141` (`BACKBONE`, `NO_RNEST`); other seeds were audited from the archived JSON (no full-package `--replay` rerun).
