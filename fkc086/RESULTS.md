# FKC-086 | What three individually stable operations can express

**The active equations in five of six histories certify three idempotents whose products distinguish every finite binary string on one fixed input. One history also acquired a switch with a provable obstruction to expression by any finite word in its preceding passive dictionary. That second result falls short of the registered two-history threshold.**

This is a deduction from actual active equations, not an assertion that the system named a code, aimed for a binary alphabet, or ran an infinite computation. There was no targeted challenge or compiler in learning. The mathematical dictionary is sharply narrower than all earlier S/K knowledge.

## Why the order survives

In each history an expression like 5 (20 x) = x denotes a recorded open identity using local names. Capital letters below denote unary operations. Suppose AU = AV₀ = B₀U = AV₁ = B₁U = I. Then Pᵢ=VᵢA and Qᵢ=UBᵢ are idempotent. When B or V is shared, this uses only three actions. Write Tᵢ=QᵢPᵢ and Hᵢ=BᵢVᵢ. The equality TᵢU=UHᵢ propagates through an arbitrary word w, so A T(w) U(a) = H(w)(a). If decoded outputs differ, the direct outputs on the single fixed input U(a) already differed.

For example, the P340 knowledge of 54113 includes:

    5 ((4 16) x) = x     5 (20 x) = x
    6 ((4 16) x) = x     0 ((4 16) x) = x.

The first, third and fourth keys were first recorded as critical pairs at P288, the second by revision at P20. Take A=5, U=(4 16), V=20, B₀=6, B₁=0. The two decoded actions reduce to **λz.x** and **λz.z x**. Acting on marker 4, which reduces to Δ=λz.z z, the outermost binder either ignores its argument or applies it to a smaller closed output. The base marker applies the binder to itself. Thus every bit and the endpoint are recoverable. The fixed direct input is (4 16) 4. Dates are first recorded returns, not the first time all equations coexisted.

More generally, registry/ALGEBRA.md proves a cancellation and factorization result for passive normal-form contexts. They contain x but never use x immediately as the function in an application. Their compositions are literal substitutions without beta or eta interference. Noncommutation of two such contexts suffices for distinct products of all words. A closed marker absent as a subtree gives unique decoding on that same marker at all lengths. In the registered construction, length m therefore gives 2^m different outputs with 2m applications of generators. Two idempotents cannot do this: adjacent repeats collapse, leaving at most 4m+1 different products through length 2m. Three is minimal for this exponential distinction **among fixed idempotent generators**. This is not a runtime or memory bound for arbitrary machines.

## Registered observations

Disjoint calibration at P300→304 did not vote. For each continuation the P340 inventory was fixed before the new P344 observation. The table counts positions with a passive branch, comparisons of distinct choices at P340, eligible noncommuting pairs with a marker, and the subsequent new-link comparison. Earlier forms and atoms are distinct within one history, not necessarily across histories.

|seed|P340 forms / atoms|positions|distinct pairs|commute|eligible / forks|first link keys P344|P344 forms / atoms|H1 / H2|
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
|54101|7 / 7|54|26|0|26 / 10|0|7 / 7|yes / no|
|54113|15 / 5|603|262|86|176 / 85|2|15 / 5|yes / no|
|54121|16 / 11|139|117|8|109 / 30|0|16 / 11|yes / no|
|54133|6 / 2|42|9|1|8 / 6|2|13 / 7|yes / yes|
|54139|16 / 6|325|116|27|89 / 39|10|13 / 6|yes / no|
|54151|0 / 0|0|0|0|0 / 0|0|0 / 0|no / no|

**H1 supported, 5/6.** Of 530 distinct pairs in the measured positions, 122 commuted and 408 did not. All 408 noncommuting pairs had markers, at 170 eligible forks. All 20 ranked earlier examples passed all 15 words through length three, empty word included. That is 300 open and 300 ground checks, each via two evaluators. The unbounded conclusion rests on the proof, not extrapolation.

**H2 not supported, 1/6.** There were 14 first link keys, and 47 comparisons requiring a surviving branch and a side from a first key. Of these 23 had the same meaning and four commuted. Twenty were noncommuting with a marker; 18 lacked a missing atom. Both remaining examples passed all 15 words. Both came from the same new key, with the same missing atom, in one history. They are not two replications. There were 16 and 18 unresolved gap counts at the two boundaries, respectively. These are not evidence of nonexistence. No selected example was censored. These are fixed votes on continued histories, not significance tests or iid trials.

## The one new path, 54133

Here the new link can be traced through an actual productive use of older premises. Define h(t) = 8 (32 t). The P76 proof y (8 (32 x)) = (9 y) x and the P72 proof (9 6) x = x were both still carried into this expansion. At P344:

1. Event 25 abstracted **11 (1 (32 t)) = 6 t** from concrete supports t=35 and t=(16 28). This key was absent from the earlier recorded history.
2. Event 50, expansion 16, used the P76 rule and this new abstraction in that order. The output was **11 (1 ((9 32) x)) = 6 (8 (32 x))**.
3. Event 70 revised that output with the P76 and P72 rules to **11 (1 ((9 32) x)) = x**. This became the new active side.

An independently checked derivation is

    11 (1 ((9 32) x))
      = 11 (1 (32 (8 (32 x))))    [P76, y=32, backwards]
      = 6 (8 (32 x))              [event 25]
      = (9 6) x                   [P76, y=6]
      = x.                        [P72]

This witnesses the actual premise lineage, not a counterfactual proof that the learner needed those exact premises. The independent equality chain is a mathematical reconstruction. See results/posthoc_path.json for the selected trace positions and checks.

Use A=11, U=(9 (9 17)), B=34, V₀(x)=(9 32) x and V₁(x)=1 ((9 32) x). AU, AV₀ and BU were first recorded at P88, P76 and P212 and all survived. Here the two gaps are

    H₀(x) = λz.z (λu.x)          H₁(x) = λz.z (z (λu.x)).

Before this interval the six passive meanings factored entirely over the two atoms λu.x and λz.z x. The second gap has the new atom λz.z (z x). The double use of the **same binder** is not two nested applications of λz.z x, which would introduce different binders. Thus at every positive length m, **2^m−1 distinct open actions** from this pair are outside arbitrary finite composition of the preceding certified passive gaps. The marker Δ was absent from every earlier gap, so this exclusion also holds on the decoded ground input Δ. The three idempotents separate the corresponding words on the one direct input (9 (9 17)) 4. A second choice B=24 adds an unused outer binder to both expressions and gives the same exclusion. Neither case proves that these terms were previously inaccessible to arbitrary S/K application or to another language.

## Post hoc: exactly what changed, including losses

With unique atom words one can decide generation by **any** length of products of a finite passive dictionary. Reach position zero; from each reachable position advance by a complete matching dictionary word. A path to the end gives a composition. Otherwise the reached set closed under all such moves is a negative certificate. A separate backward recurrence checks shortest length or impossibility. Testing each generator in both directions decides inclusion of the generated monoids. This is stronger than counting new atoms; it did not alter either registered threshold.

* 54133 alone had **strict growth**. Its six earlier meanings remained expressible, and of seven additions one had an earlier length-two expression, six did not. The irreducible basis grew from two to seven. Only two of those six obstructions relied on the genuinely first side above. Four instead came through a returning center 8 ((9 (9 17)) x) = x first recorded at P84 and **not active at P340**. Growth of the active language is not all first discovery.
* The other five mature closures were equal across this interval. In 54139 three meanings disappeared as explicit entries, but each remained a product of two terminal meanings. In 54151 both measured passive dictionaries were empty. The other equal cases were 54101, 54113 and 54121. Basis sizes in seed order were 7, 5, 11, 2→7, 6 and 0.
* Nonvoting 54001 was equal. In 54007 one earlier meaning ceased to be expressible in the later measured dictionary, reducing the basis from 11 to 10. This is not a claim of permanent forgetting.

## Post hoc: where the registered screen missed a solution

54151 lacked any registered passive gap. A **different** route nevertheless separates arbitrary choices. Use the active links 5 ((0 26) x) = x, 5 (16 x) = x, 3 ((0 26) x) = x and 33 ((0 26) x) = x (first records P12, P16, P12, P20). One can replace 3 by 13 (P16) with the same action. The gaps are H₀(f)=λz.f (z z) and H₁(f)=λz.f (z I), with I=λw.w. They call f, so passive substitution is not available.

For marker Δ start t=z; scan the written composition word from left to right, replacing t by t t for 0 and t I for 1. The decoded result is λz.t t. All t are neutral and z-headed, never I. There is no beta redex, nor a final eta contraction: either the argument is not z or z occurs in the function as well. Remove the final duplication. Until t=z, the right child I identifies 1; equality with the left child identifies 0. The left child recovers the preceding prefix. Thus all lengths separate on the one entry (0 26) 4. Each literal variant passed the 15 closed tests. This is exploratory, not a sixth registered vote and not two new histories.

## Scope and integrity

The unmodified pure S/K Core ran through the FKC-057 repair of 055, including FKC-054 supplemental review after stock revision, with the FKC-072 observer. It was **not** unassisted stock Core. The six new reviews recorded 221 extractions, 2,263 expansions, 359 revision returns, 2,523 first return keys, and 170 first terminal online keys. These are not distinct new meanings. The 576 supplemental visits included 318 unresolved decisions, 28 deactivations and two modifications. All 448 recorded successful native feedback rows received exact proofs; 418 used an earlier actual open proof. No history outside the new intervals was rerun.

All six new acquisitions matched their separate deterministic replay. Two normalization paths, separate context factorizations, independent enumeration and status checks are same-investigator verification, not an external review. The recorded acquisition and replay worker CPU totals were 426.01 and 854.79 seconds. Original paired mature archives occupy 27,525,824 bytes. Preserved records include failed hypotheses, censored gaps, first-return provenance, ordered premise slots and the complete inventories. REGISTER.md discusses why a much broader language might have been expressively complete much earlier without a corresponding explicit discovery.
