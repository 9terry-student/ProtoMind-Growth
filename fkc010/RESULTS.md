# FKC-010 results

The original endogenous score predicted later novel short-construction utility well in the earlier vocabularies. Its mature-state objective was narrower than the value the agent could obtain from reusing or reorganizing its existing knowledge. FKC-010 tested the distinction without changing a live learning rule.

## E1. Predictive validity across states and contexts

Three ancestry-matched lineages were frozen at the FKC-008 warm start and FKC-009 terminal BASE. For every candidate supplied by either proposal prefix, independently seeded streams supplied a forecast and two subsequent validation samples. SINGLE used one same-context sample. REPEAT combined three independently seeded same-context samples. MIX combined one sample from each context. Each estimator used 18,000 proposals and at most 240 executed expressions. A case is a candidate, prefix and context within a lineage. Repeated cases for one body are correlated.

| Prospective short-utility result | Earlier state | Later state |
| --- | --- | --- |
| Positive in both future samples | 173 of 261 cases | 0 of 135 cases |
| Positive in at least one future sample | 229 | 8 |
| SINGLE at the unchanged threshold | 164 correct positives, 38 false positives | 0 correct positives, 16 false positives |
| SINGLE AUC by lineage | 0.964 / 0.915 / 0.944 | Undefined with no positive labels |
| REPEAT AUC by lineage | 0.914 / 0.845 / 0.904 | Undefined |
| MIX AUC by lineage | 0.888 / 0.879 / 0.973 | Undefined |

SINGLE had good early predictive validity for its intended outcome. The fixed aggregation alternatives did not meet their registered criterion. None of the three late lineages provided enough valid positives for the comparison. The late gate had candidate and eligible function supply, so this result measures scarcity of repeatedly useful candidate-function matches under the registered scope. The two later samples used independent seeds and shared 31–55 function values per context pair across the early and late stages.

With the proposal-prefix exclusion removed for a neutral transport check, seven early candidates had stable short utility in exactly one context, eleven in two, and 35 in all three. Of 57 early feasible bodies transported into the developed vocabulary, 28 matched an available operation's table up to argument permutation under the native duplicate test. Seven retained neutral utility, 18 lost it, and four had none at either state. None gained neutral support only later. Transport measures two frozen states and cannot establish whether keeping a low-immediate-use discovery causes later intellectual development.

### Exact factoring of longer programs

The independent evaluator also checked whether a candidate could factor repeated subprograms of any length, with a one-time definition-call charge. This tests reuse and generalization of a definition to new substitutions. It makes no tool available to a learner.

Thirty-one mature candidate/prefix/context cases repeatedly produced positive net program factoring across both later batches even though none produced persistent novel short utility. SINGLE's AUC against this factoring outcome was 0.376 / 0.474 / 0.627. Proposal recurrence, a cheap ranking-only comparator, scored 0.761 / 0.622 / 0.788. This supplies a reason to measure utility for the work being performed. It does not establish a replacement admission policy, a globally minimal program, or actual runtime savings.

## D1. What could leave the active vocabulary?

Reversible one-at-a-time omission preserved the complete exact five- and six-variable two-call repertoire when applied to any one of the three earliest tools in every mature lineage. Each of these operators accounts for nine active table cells. Other compiled tables and the original definitions were kept. The same omission tests removed short access to 285–3,420 six-variable functions for each of the four subsequent tools, and lost 35–141 distinct observed future functions across the three streams.

An add-only admission mechanism leaves operational redundancies in its active vocabulary. Individual omission identifies some earlier work that could potentially be delegated to the later repertoire. This evidence does not establish joint removability, safety of deleting definitions, theoretical consolidation, preservation of longer reasoning, or measured CPU savings.

## D2. Novel work and repeated work have different utility

After E1, the frozen shortlist candidates were tested on new blind predictor and future cohorts. The original novelty scope excluded functions already in the proposal prefix. The all-work scope counted those functions whenever a candidate made them short beyond the parent repertoire. Both paid the same definition cost and used the same unchanged positive threshold.

| Mature lineage | Stable novel-only cases | Stable all-work cases | Correct all-work forecasts under NOVEL / ALL_WORK | ALL_WORK false positives |
| --- | --- | --- | --- | --- |
| 0 | 0 | 3 | 0 / 3 | 4 |
| 1 | 0 | 23 | 0 / 23 | 1 |
| 2 | 0 | 2 | 0 / 0 | 5 |

On the common stable all-work outcome, the broadened predictor correctly identified 26 of 28 cases and made 10 false-positive predictions. The original predictor identified none and made five false-positive predictions. The broader outcome was concentrated in one lineage. All stable cases occurred in recombination streams, and none was supported by repeated work alone in both future batches. Repeated work provided the extra evidence needed to clear definition cost. The finding supports a context-sensitive distinction between discovery and reuse. The hypothetical forecasts do not establish that installing these candidates would be valuable in live ordinary search.

## Cost and decision

E1 used 63.64 CPU seconds for prefix and evidence generation, 0.38 for restoration, 74.81 for the shared candidate scoring pass and 6.13 for independent setup and checks. Repeated and single evidence generation took 13.55 and 13.28 seconds respectively across the whole experiment. MIX reused the balanced archive for diagnosis, so there is no isolated end-to-end MIX runtime estimate. D1 took 58.52 CPU seconds. D2 used 19.48 CPU seconds for fresh cohorts plus 38.03 for scoring and verification. Historical acquisition was about 26 seconds per early snapshot and 113 seconds per late snapshot. It is reported separately because the alternative forecasts reuse that same acquired state.

Evidence supports retaining the original criterion as an instrument for novel short construction and testing separate utility for reuse and organization. There is insufficient evidence to justify a learner that changes its own criterion. No live adaptation, reorganization, new theory or putative speedup was deployed. One algebra and three correlated lineages limit each comparative claim.

[Prediction registry](registry/E1_PREDICTION.json) · [Prediction readout](results/e1_summary.json) · [Omission readout](results/d1_organization.json) · [Repeat-work readout](results/d2_reuse_scope.json)
