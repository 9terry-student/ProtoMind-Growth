# FKC-003 results

Two exploratory experiments isolated archived decision memory in the existing finite-algebra agent. The replay tested what memory actually contributes to decisions and what it costs. The live intervention tested the effect of withholding prior memory while the agent generated and processed new experiences. An evaluator-only follow-up produced concrete evidence of missing theory and missing inference in different snapshots.

## E1 · Paired archive replay

All 48 final snapshots across nine worlds completed. Within each snapshot the intervention held R, E and concepts fixed. Independent finite execution checked every query label, each archived snapshot and every reported positive. No false equality or false stored law or concept table was detected.

| Primary CONT world | Additional frontier decisions with full M versus R alone, seeds 0/1/2 | Full-memory frontier decisions lost by ranked quarter | Ranked/full CPU ratio on the timed prefix |
|---|---:|---:|---:|
| IMP | 5 / 1 / 2 | 3 / 1 / 2 | 0.95 / 0.93 / 0.92 |
| IMPF | 0 / 1 / 0 | 0 / 1 / 0 | 0.85 / 0.85 / 0.77 |
| NAND | 11 / 9 / 8 | 8 / 6 / 5 | 0.77 / 0.84 / 0.84 |
| NOR | 7 / 7 / 6 | 6 / 2 / 5 | 0.74 / 0.72 / 0.83 |
| R3_11 | 25 / 28 / 25 | 9 / 8 / 11 | 0.39 / 0.51 / 0.52 |
| R3_12 | 21 / 15 / 19 | 2 / 1 / 2 | 0.56 / 0.48 / 0.46 |

Full memory met the registered gain threshold in three of six worlds. Only R3_12 met the usage-ranked quarter's joint threshold against the size-matched random controls and full memory. Its arity-two test still lost 4/2/2 decisions, and ranking cost 1.36–1.81 CPU seconds to save about 0.25–0.31 seconds per 64-query frontier prefix. The 60 ms budget showed a floor effect. The median number of completed frontier queries across snapshots was zero for R, full M and ranked M. The fixed-workload CPU ratios are machine-local and exclude rebuilding, encoding and the separately measured ranking cost.

Even full-memory continuation occasionally lost old sampled decisions relative to the E1 history. NAND, R3_11 and R3_12 each lost at least one arity-two decision in one of three seeds. These paired decisions are a different endpoint from the archived certificates. The original bounded e-graph and two/three-element model audit left all 847 sampled R misses unresolved. Full memory nonetheless joined 188 of those pairs. [Registry](registry/E1_REPLAY.json) · [Per-seed results](results/e1_summary.json) · [Raw archive](results/e1_raw.zip)

## E2 · Paired live frontier probe

All 15 pairs completed. The only intentional difference at restoration was the availability of the archived M. The same one-level discovery probe was allocated four process CPU seconds per arm. Actual probe time summed to 53.84 seconds with M and 55.17 seconds without it. The largest probe consumed 5.08 seconds. The full measured worker cost, including restoration and verification, was 195.47 CPU seconds.

The preregistered small-model novelty endpoint yielded zero detections in all 30 arms, so neither arm met the pilot criterion. The agents added 23 laws with M and 44 with M withheld. Law count cannot establish novelty. Full-memory probes preserved all old sampled decisions, while withholding M lost 248 paired arity-two decisions across the 15 histories. For R3_11 the losses were 57/57/56 of 160 true test pairs. This includes the direct effect of withholding a working part of the decision procedure. It measures capability preservation under the intervention. [Registry](registry/E2_LIVE.json) · [Per-seed results](results/e2_summary.json) · [Raw archive](results/e2_raw.zip)

## Evaluator-only theory and inference diagnosis

- **IMP inference gaps.** All six archived IMP theories directly contained the three Abbott basis identities, checked after canonical variable renaming and pair orientation. Their true primitive equalities therefore follow from E. The 32 audited R misses across those snapshots are inference gaps even though the original bounded e-graph failed to prove them. This is an external mathematical audit of the learned theory. [Gareau and Padmanabhan, *Two Axioms for Implication Algebras*](https://www.cs.unm.edu/~veroff/ADAM/2006/ImplicationAlgebras.pdf)
- **SQUAG theory gaps.** An explicitly constructed 81-element distributive Steiner quasigroup satisfied every archived E, R and M equation, including demoted laws, for each SQUAG seed. It falsified all 72 audited R misses, with the 24 common query identities repeated across three histories. It also falsified every new SQUAG law from E2, 17 in each arm across the three seeds. Each law held in the target. The verifier exhaustively checked the reference after proving that its left translations permit fixing one variable at zero. It independently rechecked the violating assignments pointwise. Neither arm started with an archived M entry in SQUAG, so these probes demonstrate independently witnessed theory growth and the blind spot of the small-model endpoint. [Elhamdadi, §4](https://arxiv.org/abs/1209.6518) · [Proof and witness records](results/anchor_diagnostics.json)

These controls expose two distinct failure modes. More memory can improve practical decisions and preserve learned capabilities even while the cause of many rich-world gaps remains unknown. Conversely, the SQUAG witnesses show how real theory growth can go undetected at the available model sizes. Discovery advantages in the memory-rich worlds remain unestablished. A global saturation conclusion requires a mathematical argument about the target theory. A stable sample, a bounded search, or a zero detection streak supports a narrower claim.

## Cost, amendments and follow-up

The first E1 attempt was stopped after four analyzed snapshots and about 122 CPU seconds when full-workload timing repetitions threatened its budget. The amended run performed one full coverage pass and three short timing repeats. Its first launch halted before inference because a sparse R3_11 workload contained too few collisions. The next locked amendment continued the same seeded stream in fixed blocks until it reached the registered sample size. The final run used 869.41 CPU seconds under its 900-second dispatch cutoff. E2 used 195.47 seconds of worker CPU and the theory/inference diagnostic 1.42 seconds. The combined recorded cost of completed research and the stopped replay was about 20 CPU minutes, excluding preliminary checks and historical archive verification. [Stopped attempt](results/e1_stopped_attempt.zip) · [Workload generation failure](results/e1_workload_generation_failed.txt)

The next discriminating experiment should qualify an evaluator on both exact controls and establish reachable novelty witnesses on memory-rich worlds before another live test. A generic bounded proof search that produces checkable derivations and a solver able to produce larger finite countermodels are concrete options. R3_12 provides a narrow candidate for amortized, capability-preserving rule selection. Its old-arity losses make aggressive deletion a poor starting intervention. The registered results give no reason to change the learning architecture.
