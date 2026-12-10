# FKC-045 Resume & Handoff

The full-scale, CPU-only, zero-gradient confirmatory study is complete on `research/protomind-fkc-045-knowledge-retention-accessibility`. Its official run and strict replay used clean commit `9c1884d6ce15c27442835723dcd20722a5e744bc` (Core v1.9.0). Parent and Core v1.8.0 reference: `325dfeaa13510ad055cb1334150f73892be9f5e8`. Neither the pinned S/K engine nor the semantic verifier changed.

`registry/REGISTRATION_SHA256SUMS` pins the two prospective registration documents. `results/` contains the runner archive, strict report, and registered descriptive loss anatomy; `results/SHA256SUMS` covers only runner output and deliberately excludes the latter two files. The preservation checksum manifest additionally covers the complete mirror and its incremental Git bundle. `EXECUTION_STATE.md` records attempts and costs, `REVIEW_RECORD.md` records independent reviews, and `RESULTS.md` explains the scientific verdicts.

## Reproduce from the locked revision

Use the locked commit in a clean isolated checkout and an external copy of `fkc045/results/`. The verifier checks live `HEAD` and provenance before replay even when a confirmatory archive is supplied without `--require-clean`. The verifier overwrites its report, so never point it at the preserved original. The incremental bundle requires the parent commit.

```text
python -B -u -m fkc045.verify <external-results-copy> --require-clean --workers 7
python -B -u -m fkc045.anatomy <external-results-copy>
python -B -m unittest fkc045.test_run_budget fkc045.test_coverage_reference
```

The runner entry point is `python -B -u -m fkc045.run --out-dir <new-external-folder>`. This is the reproduction command, not authorization to repeat the confirmatory attempt; obtain the applicable execution authority before spending new compute. Parent and older regression scopes retain their own commits. Preserve FKC-043 strict 6/4, original frozen evaluator 8/2, and coded 9/1 together; FKC-044’s empirical result is 2 supported / 1 not supported. Do not pool across phases.

## What remains open

1. FKC-045 establishes an access–compactness trade-off over 24 periods, not a long-horizon growth bound. The number of explicit laws still increased in every late trajectory.
2. Broad bounded accessibility did not meet the registered margin against v1.7. Inspect loss-anatomy categories and verified examples before choosing a direction; unresolved queries are not countermodels.
3. A stronger account of downstream construction would need a prospective matched intervention on retention evidence or representations, with causal parent use, total resource costs and separate provenance. Neither the existing hit counts nor the current parent tags settle that question.
4. COH18 remains the meaningful low-cost reference. ERE outperformed it on registered access/use comparisons but used more closed-loop CPU and more total measured operational bytes in six seeds. Preserve both paths; no official replacement is inferred from these results.

Keep the archive inaccessible to the Core, continue within pure S/K, and leave finite-algebra and `IPC(->)` foundations separate. No heterogeneous knowledge fusion was tested or authorized for this phase.
