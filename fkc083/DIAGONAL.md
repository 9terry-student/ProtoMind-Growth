# One discovered rewrite opens infinitely many distinct closed equalities

This is an **exploratory theorem** about one actual learned presentation, selected after reading the 54101 outcome, not an additional registered success. It concerns an exact arrow, not the creation of infinitely many stored entries, first mathematical truth, or the outcome of a fresh natural interaction. Numerals name 54101 tools, not integers to be added or multiplied.

## A change in use, not the first knowledge of self-application

The following equation was already active as a **balanced** fact at P328. Its first recorded proof is P4.

    P: x x = 4 x.

The law is balanced because the two sides each cost three tree nodes. The online reducing list does not orient it. The new P332 reducing law was

    G: (u v) (u v) → 4 (u v).

This is an instance of P, with x = u v. What changes is that the left side now has seven nodes and the right side five. More generally, for any expression T the two sizes for T T and 4 T are 2|T|+1 and |T|+2. An application, but not a single name or variable, gives strict shrinkage. This is a mathematical explanation of the size distinction; it is not an attribution of an optimizer's intent.

The new proof record does **not** cite P directly. At P332 the shared abstraction at event 12 had two threshold-role examples: T = 22 1 and T = 22 28. It produced the equation for T = 22 x. Event 24 lifted it to G. Neither recorded example key, the intermediate nor G had an earlier exact entry under this history index. The old general balanced fact and the new extraction ancestry must not be conflated.

## Preservation by factorization

Consider the P296 transformation

    L: x ((22 x) (22 x)) → 7 (22 x).

At P332 it was no longer in the list. Event 235 names L as the edited law and G as the modifying rule. The new rule is

    M: x (4 (22 x)) → 7 (22 x).

The new presentation implements L by G in the argument and M at the root. The ordinary detached priority order actually takes these two steps on this input. Both G and M are in N. Neither **new** arrow was possible under the earlier directed system, as the two separate earlier obstructions show. The no-N test for **L** has a singleton obstruction. The individual deletion results are below. This is about necessity for a route in a fixed presentation, not what an alternative learning history would have produced.

The same upstream generalization had a different effect on another old law. Event 231 edits

    W: x ((5 x) (5 x)) → 17 (3 (22 x))

using G. Here the result was a **balanced** fact

    C: x (4 (5 x)) = 17 (3 (22 x)).

The earlier W arrow no longer has any finite directed implementation: its closed reachable set has just its original source and the left side of C. Nevertheless G followed by C proves W as an equality of terms. In both cases the edited right side was left unchanged. In one the old input still has a route to the exact old answer; in the other equality survives and the directed route does not.

## The infinite claim and proof

In this vocabulary define B₀ = 8, Bₙ₊₁ = 22 Bₙ. For every n ≥ 1 the earlier online system has **no step anywhere** on Bₙ Bₙ; the new one has exactly one legal step, G at the root, yielding 4 Bₙ. Moreover these pairs give infinitely many distinct closed beta-eta normal forms, not merely different spellings of a single answer.

**Step availability.** Let d be the largest left pattern depth in the two finite lists, counting application edges. At a root match the pattern can test only application or leaf symbols at depths ≤ d, and equality of subtrees at repeated-variable sites at those depths. For m > d, each subtree of Bₘ visible there is either a leaf 22 or a suffix Bₘ₋ᵣ with 0 ≤ r ≤ d. Each suffix is an application, unequal to 22, and two such suffixes agree exactly when their offsets agree. For Bₘ Bₘ the same description applies below its two identical branches; the entire source, if compared, is larger than any proper subterm. Consequently, for **each rule** and each of the two root templates, root matching stabilizes once m > d. All proper applications inside Bₙ Bₙ are of the form Bⱼ, 1 ≤ j ≤ n, and the only leaves are 8 and 22. Exhaustive matching through n = d+1 therefore suffices. For the actual two lists d = 4. The supplementary program checks n = 1 through 10 with indexed and independent unindexed traversals, including every position; it separately checks native priority. This is a finite base plus a pattern-depth proof, not induction by visual extrapolation.

**Distinguishability.** Independent open interpreters recover

    4  = λa. a a
    8  = λa b. b a
    22 = λf g h. f (g h).

Put m = n+1. The base B₀ already equals λx z. z x. Inductively for n ≥ 0,

    Bₙ = λx₁ … xₘ z. z (x₁ x₂ … xₘ)

where all products associate left. Indeed 22 Bₙ takes f and g to Bₙ (f g), replacing the first variable by f g. Applying Bₙ to itself, for n ≥ 1 (m ≥ 2), gives

    Bₙ Bₙ = 4 Bₙ = λx₂ … xₘ z. z (λp q. q (x₂ … xₘ p)).

This expression is beta-eta normal: the application heads are bound variables, with no final argument allowing eta contraction. It has exactly m leading abstractions, so different n give genuinely distinct forms. The two independent normalizers also match the formula for n = 1 through 10. The initial exploratory index convention treated 8 as the first successor rather than the base and failed its comparison. Correcting that off-by-one gives m = n+1. Neither the observed histories nor the registered criteria changed. The expressions are finite at every n. The unbounded statement depends on the displayed algebra and pattern proof, not on exceeding the evaluation budgets.

These are consequences a researcher can establish about the learned rules. The learner was neither supplied this sequence nor observed producing the infinite argument. All of the displayed equalities for the diagonal follow equationally from P at the old boundary. The novelty is strict, universal **directed access** on a grounded family of semantically distinct answers.

## Single deletions and recorded uses

Without G, L has its original source as the entire reachable set. Without M, L reaches only the source and the intermediate x (4 (22 x)). Each rule is therefore indispensable individually. Of the original events mentioning G as a parent, 123 were expansions (one child literally retained as an online key, 122 absent from both final active lists); three were revisions (one online, one balanced, one absent). Absence under an exact spelling does not exclude revised descendants. See retrospective/diagonal.py and its JSON output.
