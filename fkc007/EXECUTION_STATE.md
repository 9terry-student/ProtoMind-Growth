# FKC-007 execution state

Completed on 2026-12-04 KST on `research/protomind-fkc-007-guided-construction`, descended from verified FKC-006 `f8264733ab04d92b7b2e0ede8793642593540a19`. All earlier research trees and conclusion records are preserved.

The [registry](registry/) is authoritative for the experimental scope and criteria. [Results](RESULTS.md) covers the independent findings and negative results. [Handoff](RESUME_HANDOFF.md) contains reproduction and unresolved questions.

| Study | Prospective commit | Status |
| --- | --- | --- |
| E1 adaptive tool use and relation filtering | `9604385` | Complete. Adaptive selection preserved most diversity. Relation filtering lost CPU-adjusted coverage. Stock admission produced no tools. |
| E2 endogenous behavioral admission | `5eddb74` | Complete for the stock versus reuse comparison. Relation candidate exposure failed due to the time limit. |
| E2-R1 repair of relation opportunity | `58a94c7` | Complete. All 24 extra candidates were evaluated and independently classified as redundant. Identical bounded executable gains with and without explicit relations. |

Artifacts include three frozen learner archives, their independently regenerated readouts, two opportunity checks, and [SHA-256 checksums](results/SHA256SUMS). The old FKC-002 regression suite passed 18 tests. Independent verification uses the archived input, exact reference reach and the evaluator's own semantics.
