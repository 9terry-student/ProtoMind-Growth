# PGC-001 | Resume handoff

## Where things are

- Lab repository: `C:\Users\Home1\PROTOMIND_FKC_LAB\repo`, branch `research/protomind-pgc-001-grounded-compounding`, rooted on FKC-160 final `59e92e3` (restored from the Drive bundle chain 129→160 on top of GitHub `research/protomind-fkc-128-two-input-constructions`, partial clone `--filter=blob:none`). Sparse checkout; add paths with `git sparse-checkout add`.
- Registration v1 `0cacd99` (retired, seeds 9101–9110 never analysed); registration v2 `e30c485` (seeds 9201–9210). Results commit and SHA256 manifest follow in this file's final section.
- GitHub `9terry-student/ProtoMind-Growth` is **public**. Nothing from PGC is pushed there. Private preservation is the Drive folder `ProtoMind-Archive/PGC-001-grounded-compounding/` (Git bundle relative to `59e92e3`, results, documents, `SHA256SUMS.txt`).
- Stable legacy Core `protomind_core` v1.9.0 is untouched; PGC imports its `sk_engine` reducer and `verifier.db_normalize`.

## Reproduce

```
python -m unittest pgc.tests.test_pgc
python -m pgc.run --seeds 9201-9210 --out <dir> --workers 6 --periods 12 --allocs-per-period 25000000 --probes-per-period 8
python -m pgc.analyze <dir> --save <summary.json>
```

Each (world, condition) writes one JSON and is skipped if present, so an interrupted batch resumes. Yoked conditions (`intrinsic`, `random`) read the same world's `full` file and therefore run after it.

## State

| Item | Status |
|---|---|
| Pilot 9001, 9002 (v1 code, eval-count budget) | completed, non-voting, `results/pilot/` |
| Engineering smoke 9003 (v1 code), 9004 ×3 (two with the provenance mask bug, one fixed) | completed, non-voting, `results/engineering_smoke*` |
| Confirmatory v1, seeds 9101–9110 | cancelled after 13.5 min on review findings; 2 lifetime files kept unopened in `results/confirmatory_v1_aborted_unopened/`; seeds retired |
| Confirmatory v2, seeds 9201–9210, 6 conditions | completed 60/60; verdicts in `RESULTS.md` / `RESULTS_KO.md` |
| Independent review | v1 code review (3 P1, 4 P2 found), fix recheck (1 new P1 found), second recheck PASS before v2 |

## CPU ledger (PGC-001, registered cap 20 CPU-h)

| Run | CPU s | Basis |
|---|---:|---|
| Development smoke (pre-pilot) | 433 | measured |
| Pilot | 12,253 | measured |
| Engineering smokes | 386 | measured |
| Confirmatory v1 (cancelled) | ≤ 4,860 | upper bound: 13.5 min wall × 6 workers, files unopened |
| Confirmatory v2 | 47,034 | measured |
| Calibration, profiling, tests, reviewer probes | ≈ 1,000 | estimate |
| **Total** | **≤ 65,966 (≤ 18.3 CPU-h)** | |

No GPU, no gradient training, no paid service.

## Next

The verdicts point at one bottleneck: the library only grows and every atom costs the same to search with, so second-generation knowledge buys nothing (H3b) and knowledge without grounded content hurts (H2). Ordered by what the evidence makes most informative:

1. Knowledge-shaped search: make an atom's search cost depend on its measured contribution, and consolidate atoms that never contribute; re-test full vs gen1. Separates "higher-generation knowledge is useless here" from "it is drowned by branching".
2. Deeper worlds in which first-generation knowledge cannot compensate, to re-test H3b.
3. Glue invention: the ^ family fails for want of combinators no phenomenon explains; test whether compressing shared structure across established explanations lets the Core invent them.
4. An unending stream of phenomena, to test whether knowledge-construction ability itself improves rather than saturating.

Heterogeneous-foundation fusion is not started.

## Provenance of components

| Class | Components |
|---|---|
| HUMAN_SPECIFIED_PRIOR | {S, K} and reducer limits; Church-numeral input encoding and decoder; size-ordered enumeration; shortest-consistent preference; establishment rule (≥ 4 observations, ≥ 1 passed risky prediction); probe ranking; budgets |
| CORE_GENERATED | every acquired atom, hypothesis, probe input choice, establishment, retraction, construction provenance |
| EVALUATOR_ONLY | world expressions, value tables, levels; correctness scoring; necessity analysis; controls' yoking schedules |
| EXTERNAL_RESEARCH_AGENT | the PGC design itself, the world generator, the conditions and hypotheses |
