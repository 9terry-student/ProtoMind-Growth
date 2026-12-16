# PGC-001 results (registration v2, worlds 9201–9210)

Korean narrative: `RESULTS_KO.md`. Raw lifetimes: `results/confirmatory_v2/`. Analysis output: `results/confirmatory_v2_analysis.json` (from `python -m pgc.analyze`).

## Verdicts

| Hypothesis | Per-world outcome | Mean diff | Exact one-sided p | Verdict |
|---|---|---:|---:|---|
| H1 full > noreuse | 10 wins / 0 ties / 0 losses | +15.4 | 1/1024 | supported |
| H2a full > intrinsic | 10 / 0 / 0 | +16.5 | 1/1024 | supported |
| H2b full > random | 10 / 0 / 0 | +19.6 | 1/1024 | supported |
| H3a correct-chain depth ≥ 3 (DL-necessity) | 9/10 worlds (depths 3,3,3,4,3,3,3,2,4,3); frontier depth 2 in all | — | — | supported |
| H3b full > gen1 | 1 / 4 / 5 | −0.9 | 0.984 | not supported |
| H4 (secondary) probe_random − full false establishments | 7 / 3 / 0 | +1.8 | 0.0078 | supported |
| H4 (secondary) full − probe_random correct | 3 / 3 / 4 | −0.2 | 0.77 | not supported |

CPU-matched robustness (full at the last period whose Core CPU ≤ control's total): vs noreuse, intrinsic, random 10/10 wins each (p = 1/1024); vs gen1 1 win (p = 0.98). Fixed joint reading of H3: chains are used inside the trajectory, but development without second-generation reuse compensates by other routes.

## Condition means over 10 worlds (32 phenomena each)

| Condition | Correct | Wrong final | False establishments | Retractions | Atoms | Core CPU s |
|---|---:|---:|---:|---:|---:|---:|
| full | 29.1 | 0.3 | 1.0 | 0.7 | 31.4 | 659 |
| gen1 | 30.0 | 0 | 0.9 | 0.9 | 11.0 | 652 |
| probe_random | 29.3 | 0.5 | 2.8 | 2.3 | 33.3 | 645 |
| noreuse | 13.7 | 0 | 0.6 | 0.6 | 2 | 500 |
| intrinsic | 12.6 | 0 | 0.7 | 0.7 | 31.4 | 334 |
| random | 9.5 | 0 | 0.7 | 0.7 | 31.4 | 385 |

Atom counts include the primitives S and K (gen1 range 9–13). Every lifetime consumed 300.0–300.15 M allocations. Correct identifications by hidden level (levels 4/5/6 present: 87/102/26): full 81/85/25, gen1 84/87/24, noreuse 31/15/1, intrinsic 34/6/0, random 21/6/0. full's acquired explanation atoms (S, K excluded) by provenance generation: 87 / 138 / 62 / 7 (generations 1–4); counting only evaluator-correct atoms: 79 / 137 / 61 / 7. Phenomena equal to 2^x (9 across worlds): gen1 9, full 5; gen1 used size 4–5 constructions such as `((S I) (K 2))` for 8 of them while full's final complete enumeration reached size 3. That branching cost explains the gap is an interpretation, not an intervention result. Phenomena missed: full 29 (17 involve ^), gen1 20 (8 involve ^). No final explanation remained unresolved; evaluator fallback inputs per world: full 5.7, gen1 10.4.

## Not established

Compounding beyond one generation as a causal contributor to identification; sustained development (the finite world saturates by period ~5); generality beyond the succ/+/×/^ world family; cross-domain reuse independent of the researcher-chosen Church encoding (e.g. the multiplication explanation is the B combinator, and Church 2 applied to x is x²). "Not supported" verdicts are not equivalence claims.
