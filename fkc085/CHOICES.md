# A different question: can a choice be made at every step?

**Exploratory, P296 calibration tables only, after preregistration.** This analysis is not a third mature test, cannot affect either vote, and did not enter any trajectory. The two earlier pilot histories were used because our main theorem is about distinguishing the length and endpoints of an alternation. Any two individually idempotent generators yield at most 2n+1 distinct actions through length n: delete adjacent repeats. Their two alternating words per positive length preclude exponentially many distinct choices. What if more than two of the observed idempotents can operate through the same interface?

## Four learned equations

In calibration history 54007 at P296 these exact active identities occurred (juxtaposition is application):

    32 (6 x)        = x       5 (6 x) = x
    32 (8 (24 x))   = x
    32 (28 (6 x))   = x

Put A(x)=32 x, U(x)=6 x, B(x)=5 x, V₀(x)=8 (24 x), V₁(x)=28 (6 x). Thus AU = AV₀ = AV₁ = BU = I, using ordinary composition for the capital letters. The three maps Q = UB and Pᵢ = VᵢA each stabilize after a single application. Yet Tᵢ = Q Pᵢ satisfies

    Tᵢ U(x) = U Hᵢ(x),    Hᵢ = B Vᵢ,
    H₀(x) = λz.x,         H₁(x) = λz.z x.

The last line is the observed pure S/K meaning, independently normalized in two ways. The same earlier name 4 has closed normal form a = λz.z z. Use the single input U(a), literally 6 4. Apply a word of m choices of T₀ or T₁ in composition order, then A. The output is the corresponding nested word of H₀,H₁ around a. These closed arguments cannot create a new beta or eta redex. The outside binder is unused for H₀, whereas for H₁ it is visibly the function applied to a closed argument. The marker a fits neither pattern: the final argument in z z is that binder, not a closed term. Thus decoding the outside pattern recovers the next bit and its remaining subterm until the common end marker. This proves **2ᵐ different results on the same input** after 2m uses of individually stable maps; a decoder distinction implies a direct-output distinction. Together with the two-generator upper bound, three is the smallest number of idempotent generators capable of such a family. This is not asserted to be a priority claim in abstract algebra.

## Scope of the search

retrospective.lead groups the earlier certified passive gaps by shared literal (A,U) link and different normal-form meanings. It compares the two possible composition orders as ordered factor strings and, separately, compares shortest repeated blocks. Passive factors are pure one-variable open normal forms that never place the free variable immediately in function position. Candidate suffixes are common, independently scoped subterms covering all occurrences of that variable. A second prefix implementation checks the decompositions. A noncommuting pair with a named marker absent from both trees is a lead. This screen neither declares an autonomous theorem nor replaces a general proof about all such pairs. It allows up to four projections; the concrete example above needs only three.

History 54001 had five centers with a passive gap but no pair of different meanings at one center. For 54007 there were 146 centers with a passive gap, 655 center-and-meaning pairs, 64 commuting and 591 noncommuting with a marker, spread across 92 centers. Of the 591, 374 minimum-cost literal representatives shared one side link as well as the center. These counts are descriptive and overlapping. We checked the first two ordered candidates, not all pairs, against the actual interpreted expressions through all words of lengths zero to three. Both yielded 15 different decoded outputs. This finite check is not the proof for all lengths. See results/posthoc_p296_choices.json and the precise source keys; the repeated fifth item in the displayed case is the shared BU.

The developmental question is whether a newly acquired equation ever adds a distinction outside even the **unbounded** closure of the previously witnessed family. The example is a mathematical consequence of real prior equations; it does not show that this learner intended, recognized, or executed that coding scheme. None of the measured histories can be assumed to realize it without their own evidence.
