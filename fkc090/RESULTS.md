# FKC-090 | Two statements can identify an operation without explaining its later uses

**Five of six histories contained a pair of self-application laws that determined a tool uniquely, though neither statement alone did. Four histories later produced equations discriminating that meaning from both alternatives. Not one of the 75 discriminating equations followed under the stronger free-generator test. None of the chosen pair literals was a recorded parent of a new construction.**

## The mathematical result

Across five histories the same two statements were available in the archive, always about local tool 5. Write it f, and let I x = x, K x y = x, T x y = y x. The equations in question are:

    A. (f f) x = x                 B. f x = x (f f)

Each is ambiguous alone. A says f f = I and is satisfied, for example, by the constant function K I. This does not satisfy B. For B put p = f f. Then f x = x p, and f f = f p = p p. **All** B solutions are therefore in one-to-one correspondence with the self-idempotents p p = p. Conversely any such p gives f = λx.x p, whose application to itself is p. No convergence assumption or iterative choice is required. The two different solutions p = I and p = T T both satisfy this condition: T T = λx.x T and (T T) (T T) = (T T) T = T T. Using the latter p satisfies B but not A. Together the two laws force p = I, so the unique solution is f = λx.x I. The stored implementation and both alternative truth tables were verified independently.

The historical census did not ask for this exact form. It admitted any single-name open pair of the shape in registry/ALGEBRA.md and froze the earliest complete pair per name. The other shape in the disjoint pilots, whose recursive law has an infinite family of solutions, did not supply a mature positive. None of the five identified names was available by the named-head-only closure. That contrast does not establish that self-reference was the only possible route.

History | First A | First B | Both active and online at P356? | Active alternative support dated by
---|---:|---:|---|---:
54101 | 296 | 196 | no | 20
54113 | 140 | 136 | yes | 16
54121 | 8 | 8 | no | 12
54133 | 84 | 80 | no | 24
54139 | 212 | 208 | yes | 60
54151 | no complete pair | no complete pair | no | not recovered

The period columns record first proofs, not continuous occupancy. Four of the five had B first. One had both in the same review. Only two had the complete pair available at the same earlier snapshot. The last column comes from a separate nonvoting test below.

## An important correction to a tempting interpretation (post hoc)

The proof concerns A and B **in isolation**. It does not show the earlier history as a whole was ambiguous. In fact in all five histories both specified wrong meanings were already contradicted by some **other** P4 proof, holding the other names at their actual meanings. More strongly, without supplying meanings of other names, the P356 active equations still identify 5 after deletion of **both** selected literal keys. Each time the dictionary proof is of the form

    h x = x,            f x = x h

for an opaque compound h not equal syntactically to f f. In seed order among the five, h is (0 33), (0 13), (0 24), (0 28), (0 20). The dates in the last column of the table are the latest first-proof date of the two alternative warrants. In four histories this predates the completion of A and B. A second test restricted strictly to records from earlier reviews also reconstructed f in those four. These are timestamps in the historical archive; the two alternative warrants need not have been simultaneously active when first available.

In 54151 the same named action exists in the raw S/K interpretation but this pair was absent and the alternative active decoder did not recover it. This is not proof of impossibility. See retrospective/timing.py and results/posthoc_alternative_accounts.json. The question here is whether the two self-laws give a sufficient, irredundant *account* of a known function, not whether their arrival first made it knowable.

## Preregistered results

Each hypothesis required at least two of six continuing histories. H1 was identification by the earlier pair with explicit countermodels (5/6). H2 required an actual first-shape two-sided open incidence in the P360 review distinguishing **both** single-premise alternatives with the other names held at their actual meanings (4/6). H3 additionally required equality with all other names interpreted as separate free generators, at least one still live (0/6).

History | First shapes | Eligible incidences | Both alternatives separated | Still active | Concrete other-name counterexamples
---|---:|---:|---:|---:|---:
54101 | 26 | 4 | 3 | 0 | 3/3
54113 | 143 | 6 | 3 | 0 | 3/3
54121 | 59 | 7 | 5 | 1 | 4/4
54133 | 43 | 0 | 0 | 0 | 0/0
54139 | 1,225 | 170 | 64 | 8 | 4/4
54151 | 10 | 0 | 0 | 0 | 0/0

There were 187 eligible incidences, all distinct events here. 34 normalized to a constant; 78 preserved one or both alternatives. Among the 75 remaining cases, 58 came from expansion, six from extraction and 11 from revision. None had unresolved comparisons. All 75 failed H3 by giving unequal normal forms when every other name was free. In the first four such cases per history, or all if fewer, **14/14** yielded a concrete closed interpretation changing just one other name to break the new statement while keeping A and B true. This stronger concrete conclusion need not be extended to the untested 61. Of 75, 64 came from one high-volume history. Nine were active and online at the end, three dormant.

## A revealing example of what H2 does and does not say

For history 54121, fresh event 28 in the P360 review was the following shared abstraction. In this history the local names 12 and 19 implement T and B₀, where T u v = v u and B₀ x y z = x (y z):

    f (T (B₀ x)) = B₀ x.

The jointly identified f reduces the left side to (T (B₀ x)) I = I (B₀ x) = B₀ x. The A-only alternative K I gives I, and the B-only alternative gives (T T) (B₀ x), equivalently (B₀ x) T. Neither equals B₀ x as an open term. This is real discrimination under the actual meanings. But replace the other tool T by I, leaving f and B₀ unchanged. A and B still hold; the new left side becomes (B₀ x) I, which eta-reduces to x and is different from B₀ x. Thus those two premises cannot by themselves prove this new equality.

The example has an even simpler limitation. A P20 proof already stated f (T u) = u, so the new equality is an instance at u = B₀ x. It was a first shape, not a new generalization of that fact. The example was selected for clarity after scoring. It was not retained active or dormant, and it has no recorded explicit parent from the selected self-pair.

## Actual construction and retention

Of 1,232 expansions, zero included an explicit ordered slot using the selected pair literals. A separate trace audit found no mention of those exact literals as parents in any of the other lanes either. That does not exclude indirect influence or application of a different equivalent rule. A literal-substitution follow-up found that 7 of the 75 cases were direct instances of earlier proof keys, including the example above. The other 68 had no such direct whole-equation instantiation, which does not exclude contextual or multi-step derivations.

**All nine retained active cases came from revision.** In each, the edited item first appeared earlier in the same review. The other recorded premises were earlier historical proofs. None of these nine was a single literal substitution into an earlier proof. For example in 54139 let Q u v abbreviate (9 (16 u)) v. Event 371 returned

    x (Q 15 y) = Q x y.

An older P188 expansion had established Q u v = f u. At event 1,169 the revised equation was x (f 15) = f x. This is what the actual recorded parents support, not a claimed application of A or B. See retrospective/instances.py, retrospective/revisions.py and results/posthoc_*.

## Provenance and limits

Two separate commitments fixed the protocol and then the earlier substitution table before the new P356→360 interval. Calibration histories 54001 and 54007 continued P316→320 and did not vote. Mature originals used 416.55 worker CPU seconds, exact replay 652.47, and the new comparison assay 5.57. Earlier pairing and alternatives used 23.78. Paired mature archives occupy 27,423,752 bytes. All six new intervals and both pilots passed the required replay; 517 successful feedback records were checked in the six mature histories, including 471 using an earlier actual open proof. Of 576 supplemental reviews, 391 were unresolved and two modified a candidate.

Pure S/K Core was unchanged. The operating path is the 057 repair of 055 with 054 supplemental review after stock revision and the 072 observer. It is not unassisted stock revision. Countermodels, term interpretations and the questions were supplied only to analysis, never proposed to the learner. The independent implementations are verification by the same investigator, not external peer review. See ACCESS.md for separate work on the disjoint pilots.
