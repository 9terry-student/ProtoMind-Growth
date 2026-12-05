# FKC-027 results

A fixed learner started from primitives, used autonomously certified equations to change which programs it investigated, and constructed further reusable equations across six windows. One rule with two cross-window dependencies later shortened a fresh program. These results establish bounded development with verified causal provenance. Literal reuse remained a stronger exploration control at matched primitive work and achieved essentially the same simplification. Reconstructing from retained observations reproduced the live trajectory.

## One learning loop

Every attempt composes two native programs or edits one leaf. Before an edit, the learner can use an acquired equality to change the program's syntax without changing its current function. That alternate syntax supplies a different site for investigation. Distinct programs computing the same function supply candidate equations. When two sides share a proper compound and an input is free, the learner tests replacing the compound by an independent variable. It keeps that lift only when exact, otherwise preserving the witnessed equality. Certified equations immediately become available to the same loop. The investigators supplied the grammar, fixed proposal mixture, lifting rule, verifier and exposure. Specific equations, counterexamples, selected contexts and dependencies came from native evidence.

The study used five paired lineages at rank four. Each arm ran 960 attempts. Live carried its own compiled schemas. Cold rebuild discarded compiled schemas and the execution cache at each window and reconstructed from its own retained collision evidence. Episode-fresh independently revived the same learner at each boundary, could rediscover freely within the window, and was credited with the union of discoveries over all windows. Literal reuse kept its prior observations and used exact witnessed alternate subterms before editing. It could still learn general schemas for the shared held evaluation.

## Causal reuse and transfer

- Live made 1,207 certified syntax moves before an edit. In 190 cases the resulting program's function was new while the paired edit on the original program gave a known function. The original-only result occurred 205 times. Both edits gave new functions 217 times, including 142 comparisons with different exact functions. Neither gave a new function in 595 cases. The paired original was never executed by the learner. This is a local comparison at the same prior knowledge state, with novelty assessed before admitting either result.
- Earlier-window equations supplied **809 moves**, including 122 actual-only discoveries. There were 546 equation admissions whose proposal used a move from an earlier window. Sixty-two admissions had at least two cross-window edges in their recorded ancestry. The maximum was three edges, with at least two in every live lineage. Each new equation passed an exact check. An ancestry edge records a constructive dependency and does not establish logical independence from the old theory.
- For lineage 27101, admission 121 in the first window supplied a move to admission 342 in the third. Admission 342 then supplied a move to admission 715 in the fifth. During held use, rule 715 shortened a new program from six to five binary nodes with the same exact function. The held evaluator recorded one use of a rule with at least two cross-window edges across 400 programs. Most of the recorded ancestry did not contribute to this downstream test.
- Live tested 923 lifts of shared subexpressions and refuted 797, retaining the original exact equation in those cases. Ninety-three accepted, distinct lifted equations entered the live banks. Every live lineage continued to obtain new behaviors through the final window, adding 20–34 in that window. The observed horizon and exact closure give no claim of sustained growth beyond six windows.

## Strong controls

| Arm | Final distinct functions per lineage, range | Median at 384 paid products | Median at 768 paid products | Median training elapsed per lineage |
| --- | ---: | ---: | ---: | ---: |
| Live | 322–351 | 123 | 201 | 68.9 ms |
| Cold rebuild | 322–351 | 98 | 158 | 112.3 ms |
| Episode-fresh, union | 296–311 | 125 | 192 | 45.5 ms |
| Literal reuse | 329–343 | 142 | 240 | 51.4 ms |
| Exact primitive closure trajectory | 523 at completion | 168 | 221 | 211.7 ms to completion |

Literal reuse beat live coverage at both matched work points in all five paired lineages. The direct schedule reached its prefix counts in 0.42 and 0.67 ms in the measured implementation. It finished with every operation after 273,529 products. The independent minimum-cost calculation established that all 523 functions are expressible with at most seven binary nodes. The learned method had room to continue exploring within its nine-node cap. The equality-driven strategy did not extend this exact semantic frontier. A product count alone does not equate the total work of acquisition, caching, selection, certification and bookkeeping.

Held evaluation started from the same 2,780 binary nodes across 400 fresh terms per arm. The live bank reduced 275 terms and left 2,267 nodes. The final episode-fresh banks reduced 118 and left 2,635. Literal reuse reduced 270 and left 2,265. Direct minimum sizes sum to 1,563 nodes. The growing live libraries improved held simplification relative to their own midpoint and the episode-fresh control. The exact same operation could generally be built with fewer primitive nodes than the learned reducer reached. The measured final held simplifier cost about 2.6 s median per live lineage, compared with 0.16 s for episode-fresh and 2.3 s for literal at the respective final bank sizes. The full direct minimum-size computation took about 281 ms. These times characterize the tested implementations. No end-to-end speed advantage from schema storage or use is established.

## D1. What recompilation costs

Cold rebuild regenerated the complete live behavior across all five seeds. It used 27,381 paid products versus 8,608 for live. The warm diagnostic retained the exact product memo, reconstructed the schemas from the same collision records and reproduced the same trajectories again. Both warm paths paid **8,608** products. Rebuilding incurred 114,307 cache hits versus 38,742 for live and took 551–623 ms across five seeds per repetition, compared with 339–394 ms for live in three alternating-order repetitions. The product penalty in the original rebuild therefore came from clearing the execution memo under that policy. Keeping the compiled knowledge still avoided substantial metered reuse and elapsed overhead. Warm rebuilding retains raw observations and a semantic cache, whose acquisition is part of the measured trajectories.

The five final live schema banks occupied 134,099 bytes in compact JSON. Held validation, full provenance and cache hits are recorded separately in the archive. These sizes exclude working memory. Training is deterministic under the registered seeds, and timing ranges and CPU clock granularity limit broader performance claims.

FKC-027 shows that a discovered relation can change the next investigation and contribute to later useful knowledge without installing another learner between windows. The evidence supports a specific developmental loop. Cumulative advantage over simpler experience reuse, superiority over direct construction, and broader autonomous intellectual development remain open.

[Takeover audit](TAKEOVER_AUDIT.md) · [Registry](registry/) · [Independent readout](results/summary.json) · [Reproduction and handoff](RESUME_HANDOFF.md)
