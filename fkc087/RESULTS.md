# FKC-087 | The first-period language could express what was discovered hundreds of periods later

**Both registered criteria passed.** In all six histories, two early instructions already suffice to change what a single register can express. In three histories the P348 expansion still produced genuinely different operations relative to the entire recorded comparison family through P344 and the additions before expansion. Ten selected actions passed concrete separation from all earlier live classes in their own histories. Every one could also be described by the first-period language once its target expression was given.

This is a distinction between **denoting a result** and **autonomously obtaining a proof about it**. It is not evidence that all later knowledge was already present, or that a compiler could predict what the system would construct.

## What changed at P1

Start with an unknown x in a single register. A left instruction takes r to c r; a right instruction takes r to r c. There is no scratch register or arbitrary expression literal. At P0 only S and K are admitted as c. L_K adds an unused binder and L_S sends r to λy z.r z (y z). Appending a closed argument on the right also preserves a free x at the head beneath any leading abstractions. Hence **no finite primitive-only program** can turn x into λu.u x, whose head is bound. This limitation applies to these four instructions, not to arbitrary S/K expression trees.

At P1 add only tools actually promoted by that time. Each history had the same four tool meanings by recorded key, in two index orders. In every search, among 157 programs through length two, 138 had free heads, 18 had other bound heads and exactly one was the turn. All 942 cases resolved with no ambiguity. The winning program was always:

    1. r ← K r
    2. r ← g r,     where g x z = z (x z).

g was local tool 1 in 54101, 54133 and 54151, and 2 in 54113, 54121 and 54139. In all six it had the same recorded key. Thus g (K x) z = z x. No shorter program worked. This is a shared promotion pattern, **not six independent inventions** or evidence that the agent had recorded this general explanation at P1.

One turn is enough. To append an arbitrary closed tree U V on the right, use L_K, L_S, then recursively append U and V. The result is S (K r) U V = r (U V). Given any one-free-variable S/K expression E, bracket abstraction gives a closed T with T x = E. Turn x and append T. This uses only the early letters, even if E copies or erases x. The construction does not guarantee termination of every E, or minimum program size. See registry/ALGEBRA.md for the proof, which does not depend on extrapolation from short examples.

## What still appeared at P348

For each history the P344 comparison included every subtree on both sides of all recorded proofs and additional observations, including inactive ones. Open subtrees were diagonalized to one variable; closed terms were applied on the left and right. It also included x and the two lifts of every earlier name and primitive. The 111,964 distinct comparison terms (summed over histories) gave 9,804 live open classes. Additions before expansion brought that total to 9,864, with no unresolved symbolic comparators. No arbitrary closure, general multivariable substitutions or equality oracle was silently included.

|seed|P344 keys|live before → at expansion|actual expansions|eligible new meanings|selected / confirmed|both sides encoded|active / online at exit|
|---:|---:|---:|---:|---:|---:|---:|---:|
|54101|5,360|1,411 → 1,423|2|0|0 / 0|0|0 / 0|
|54113|77,640|2,908 → 2,918|516|4|4 / 4|4|4 / 0|
|54121|5,515|1,491 → 1,502|4|0|0 / 0|0|0 / 0|
|54133|8,114|1,149 → 1,165|47|2|2 / 2|1|2 / 0|
|54139|52,618|1,835 → 1,840|1,432|36|4 / 4|4|4 / 4|
|54151|2,458|1,010 → 1,016|0|0|0 / 0|0|0 / 0|

H1 required 6/6 and got 6/6. H2 required at least 2/6 and got 3/6. These are observations on continuing histories, not statistical significance or population estimates. Of 2,001 expansions, 101 were already named, 415 did not have the required unary form, 54 were constant, 1,311 denoted earlier meanings and 78 repeated eligible meanings from this expansion. This left 42 distinct eligible new classes; only the first four per history could vote. The other 32 are **not** 32 confirmed discoveries. All 42 arose in just three histories.

For each of the ten selected operations both sides matched on earlier named probes, producing at least two different answers. All 21,362 candidate-to-old-class comparisons received concrete inequalities, possibly on different probes. All ten outputs were active at the terminal boundary; only four were in the online reducing snapshot. Nineteen of twenty scripts passed the full compiler and ground checks. The right side of 54133 expansion 2 had a structurally checked 126-letter program but hit a symbolic normalization limit. The left side passed with 108 letters as the protocol allows. The successful lengths ranged from 30 to 117 instructions and are not optimal lengths.

**Concrete example.** At P348 in 54139, expansion 5 (event 50) used the P60 rule 5 (1 x) = 15 x and the P344 rule (5 y) y = 15 y. Substitute y=1 x in the second and rewrite by the first:

    (15 x) (1 x) = (5 (1 x)) (1 x) = 15 (1 x).

This actual new rule separated from all 1,840 prior live forms and remained online. Its sides were independently encoded in 33 and 30 letters. Thus the needed representations existed by P1, but the *recorded proof* used one premise first seen just one review earlier. The timeline does not prove counterfactual dependence on those exact premises. A different pattern appeared in 54113: all four selected operations used the same newly extracted link 16 ((18 x) 34) = x (P348 event 46), with four distinct earlier partners first seen at P132, P236, P264 and P44. Four selected classes are not four independent triggering discoveries.

## A negative distinction and a separate example

All ten registered successes had **free** heads. They do not establish that these particular operations needed a promoted instruction rather than some other primitive-only register program. No minimum-length advantage follows.

Only one of all 42 eligible meanings had a bound head. It came after the cap, in 54139 expansion 41 (event 86), so it was examined separately after the decisive analysis. Let y=18 (32 x). The P124 rule (16 y) (33 y) = 30 (16 y) combined with the new P348 extraction 33 (18 (32 x)) = 5, giving (16 y) 5 = 30 (16 y). Its normal form is **λz.((z I) x) I**, with I the identity. This excludes every primitive-only register program. It remained balanced and separated on earlier named probes from all 1,840 live classes.

Both literal-side programs for that example (117 and 123 instructions) hit symbolic bounds. Rather than change the bounds, a post hoc algebraic simplification was recorded separately. With J=S I (K I), the expression S (S J (K x)) (K I) has the displayed meaning. A 63-instruction early-language encoding was checked on the open term and on two different ground answers (inputs 4 and 0). This uses knowledge of the desired normal form. It cannot repair a registered case or enter the vote. See results/posthoc_bound_head.json and results/posthoc_short.json.

## Integrity and limits

The six new P344→348 intervals matched separate deterministic replay. The two calibration intervals were disjoint at P304→308. No earlier acquisition or old archive audit was redone. The frozen pure S/K Core ran under the FKC-057 repair of 055 with active FKC-054 supplemental reassessment after stock revision and the FKC-072 observer. This is not unassisted stock Core. All instruction and probe tests were offline. The expanded graph parser, independent S/K and lambda interpretations and the separately reconstructed decision checks are verification by the same investigator, not an external review.

The mature reviews yielded 259 extractions, 2,001 expansions, 290 revision returns and 2,355 first keys, not 2,355 novel operations. Of 576 supplemental visits, 342 were unresolved, 17 deactivated and three modified. All 523 successful native feedback rows received direct exact proofs; 474 used an earlier actual open proof. The separate pilot feedback bound and its congruence proof are documented in registry/PILOT.md. Mature acquisition and replay workers recorded 432.45 and 746.09 CPU seconds respectively. Original paired archives occupy 28,372,086 bytes.

A still stronger issue is whether actual acquired **equations**, rather than analyst access to the denotations of tools, suffice to recover a general proof language. BOOTSTRAP.md reports only a disjoint calibration lead and a failed alternative, not a mature result.
