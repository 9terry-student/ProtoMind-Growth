# Mathematical interpretation and later diagnostics

The registered scores use registry/SCOPE.md and results/prospective_access.json. The selected examples below were specified as explanations only. The erasure theorem and the search for older general equations instantiating future hits are post hoc. No cross-world information reached any learner.

## Why an attractive missing corner can be false

These are the deterministic pilot illustrations, **not** a part of the mature vote. Juxtaposition below means function application, x is open, K x y = x, I x = x. Let B(x) = λa b. x (a b), T(x) = λa. a x, and C(x) = x I. C(B(x)) = C(T(x)) = x. Their role in the two separate histories is reversed:

* In 54001 the selected decoder is D(x) = λa. x (K a) a. Its shared encoder with C is B. The other known C-encoders chosen for illustration are E⁺(x) = K x and E⁻(x) = T(x). The first works under D. But D(T(x)) = λa. a a, independent of x, and differs from x on earlier named input 0.
* In 54007 the selected decoder is D(x) = x K K. Its shared encoder with C is T. Take E⁺(x) = λa. a (K x) I and E⁻(x) = B(x). Both are decoded by C, but only the former is decoded by D: D(B(x)) = x (K K), which is K on the earlier self-application input 4.

The two histories thus contained the same two functions B and T, in opposite roles as the successful shared encoder and an alternative that fails with another decoder. No object was transferred between them. The support equations, representatives, residual normal forms and projection-product tests are in results/pilot_corners.json. The point is not that a motif is a proof. Conversely a failed analogy is informative: it exposes which restriction on the decoder's input was essential.

## The same contrast in two of the six mature histories

The committed selection rule chooses the same five open normal forms as the first pilot in 54113 and 54139, although local integer names differ. Both have a decoder that succeeds on K and fails on T, yielding the self-application function as residual in the latter case. This coincidence is descriptive, not an independent test of an across-world transfer model.

In 54133 the selected forms are D(x) = (x I) x, A(x) = λa b. x, C(x) = (x I) I, E⁺(x) = λa. a (K x), E⁻(x) = λa b. b x. For either alternative the first incoming argument I supplies the right way to recover x under C. D's second argument is not fixed at I. It supplies the very object being decoded. This is harmless for E⁺, because that argument is discarded. With E⁻, the residual is λa. a x, which differs from x at earlier input 4. The profile of neighbors does not reveal that condition. The 54121 residual instead contains x applied to itself and then to λa. a x.

The required shared triple with opposite answers did not exist in 54101 or 54151. It did exist in the other four histories. For each selected alternative in these four, both projection-product identities held for the compatible choice and failed for the incompatible one. See results/confirmatory_corners.json. These products were computed outside the learner; they do not imply spontaneous discovery of the projection criterion.

## Why holding the encoder degree fixed mattered

In 54101, **all 24** of the motif successes used the single encoder U₂(x) = λa b. x. It already had nine active decoders. None of those 24 successes enters the common comparison strata when D and encoder degree are fixed. They cannot be used as evidence of an advantage in those strata. More generally the six histories had 56 motif successes and five comparison successes with encoders of the form Uᵣ below. Of those, just one motif and all five comparison successes entered the restricted matched population. This is a change in the population of combinations being compared, not merely a different standard error.

## A complete criterion in one family, independent of the observed graph

Consider the pure lambda interpretations of these S/K expressions under beta-eta equality. For r ≥ 1 let Uᵣ(x) = λa₁ … aᵣ. x. Take any finite beta-eta normal form d(z) whose only possible free variable is z. Then

    d(Uᵣ(x)) = x

if and only if, up to bound-variable renaming, d has the following shape for some n ≥ 0:

    λb₁ … bₙ. z M₁ … Mᵣ b₁ … bₙ.

The M terms may contain both z and the surrounding binders; they need not be constants or even the same across decoders. The statement concerns the **normal form** of d, not its original S/K syntax.

**Proof.** Use fresh variable names throughout. First note a cancellation fact. If M is beta-eta normal and M[Uᵣ(x)/z] is beta-eta equal to a variable b different from x,z, then M was b. Write M in the form λc₁ … cₖ. h N₁ … Nₘ with head variable h. If h is z, replacement can only give head x after consuming arguments, possibly with extra abstractions. If h is a different variable from b and z, it cannot become b. Thus h = b. The only way for a headed term with this head to contract to b is m = k and each substituted argument to normalize to its corresponding binder cᵢ. By induction on the proper subterms this requires Nᵢ = cᵢ. If k > 0 the original expression already contained an eta redex, contrary to normality. This proves the cancellation fact. Substitution of the constant function does not introduce a general normalization assumption: a head z simply erases arguments and exposes x, and the surviving arguments have the same inductive form.

Now write d = λb₁ … bₙ. h N₁ … Nₘ. To get x the head must be z. Fewer than r arguments leave extra vacuous abstractions. Otherwise the first r arguments disappear, and eta reduction to x requires exactly n remaining arguments that become b₁ … bₙ in order. The cancellation fact forces these arguments to be literally those variables already. Conversely the displayed shape immediately reduces to x: erase the first r arguments and eta-contract the remaining n. In particular a fixed d cannot decode two different positive widths. This also follows directly from Uₛ = Uᵣ ∘ Uₛ₋ᵣ for s > r.

**Checks and limits.** lifts.py examines the frozen tables without new learner observations. It enumerates all 994 beta-eta normal forms of sizes one through eight (one node per variable, abstraction and application, using de Bruijn indices for bound variables, with at most one free name), comparing the structural criterion with explicit substitution at widths one through four. All 3,976 comparisons agreed. Among the six mature histories, 577 missing combinations used the constant-function family: 61 identities and 516 concrete distinctions. The structural criterion agreed on all 577. There were no unknowns in this subset. These are post hoc exact checks, not a second opportunity to pass H1. This restricted theorem is the analyst's deduction, not a general law attributed to the learner and not a claim of mathematical priority.

The structural rule precludes treating the different contents of erased arguments as independent reasons a decoder works. More importantly, a missing unary equation may be a direct substitution instance of an old rule with extra variables. New operations, new decompositions, and new presentations of an old schema must be counted separately.
