# Why the same behavior need not give the same next result

This is an interpretation after registration, outside the confirmatory thresholds. All arithmetic is detached. No rule, target, word, or comparison was inserted into the learner. A local integer names a tool in one history only; it is not an arithmetic constant.

## 54001 versus 54139: knowing the tool is not having the general rule

The active operation at ordinal 5 in the pilot, and ordinal 7 in 54139, has the form x E(x) = 0 E(x). In each case, two actual input equations were D(E(x)) = x and (D y) y = 0 y. The encodings E differ. Removing the second input eliminates that spelling in both histories. But only the pilot still returns another proof.

In 54001 the initial return at ordinal 12 already included (W D) E(x) = x E(x), with the cancellation and the earlier P60 rule (a b) b = W a b as its actual parents. In the challenged call this alternative has ordinal 11 and exactly the same parents. It was **not** invented in response to deletion. In both histories, tool 3 denotes W = λa b. a b b, and W D and local tool 0 have the same action on an open argument. In 54139, however, the corresponding general equation is neither an earlier registered proof nor present in the input pool. Even a literal search for (a b) b on either side of a registered equation in that spelling finds none. This is a reason not to transfer a claim about proof redundancy from the existence of the same function alone. No intervention adding the rule was made; we have not shown adding it would suffice.

Evidence: alternatives.py reads sealed detached archives; pilot_alternatives.json and confirmatory_alternatives.json list the complete direct alternatives after each relevant omission. access.py uses only the exact inputs and the compact earlier proof index; see access.json.

## 54113: a new decomposition, not a first sighting of the parent function

In this world B = 18 = λa b c. a (b c), F(x) = B x, G(x) = (4 18) x = (B B) x, H(x) = (30 18) x, J(x) = (31 18) x. Write FG for F ∘ G, outermost letter first. The native P268 rule FG = H and the P308 rule GF = J are parents, in opposite orders, of the two retained P308 operations:

* #117, J(G x) = G(H x): word GFG.
* #157, H(F x) = F(J x): word FGF.

A P216 critical-pair proof Q(F x) = J′(x) with Q = 4 (1 18) and J′ = 8 (1 18) was **still a carried input** when the new GF = J equation was withdrawn. All four sides of the two equations have the same open normal form. Q is not G: the two give different results on the pre-existing tool 4. Agreement after F does not entail agreement everywhere.

In particular the older proof together with FG = H mathematically gives Q(H x) = J′(G x), an alternative equation for #117. Both sides were checked by two evaluators. Yet this is not an available return under the registered call. The older left side has nine nodes, above the critical-pair input limit of seven; both older laws are also marked processed, so the first round would exclude that old/old pairing. The alternative equation has eleven nodes per side, above the output limit of ten. The new rule has a seven-node left side and is unprocessed. These are overlapping constraints, **not** a causal separation of which individual check matters. There is no claim that all other mathematical derivations are impossible. This example separates membership in a functional repertoire, possession of a particular factorization and actual access under bounded construction.

## A mathematical consequence of the two recorded operation shapes

There is a stronger fact about F and G that does **not** require extrapolating the learner's behavior. Under ordinary beta-eta equality in this pure, untyped calculus, compositions of F and G form a free monoid: every length n has exactly 2^n distinct operations. All words, including words of different lengths, can be separated on **the same earlier named argument**, B. Here is a direct proof for this specific pair.

For an arbitrary function x, F(x) a b = x (a b), and G(x) a b c = x a (b c). Start with two ordered, singleton trees representing the first two arguments of x. Read the word from right to left. F replaces the first leaf of this two-root forest by a sibling pair; G replaces the second leaf by a sibling pair. In both cases all leaves keep their left-to-right order. Induction on word length gives, for the resulting trees U,V on n+2 ordered variables,

    word(x) a₁ … aₙ₊₂ = x U V.

Set x = B. With one more variable z the normal form is λa₁ … aₙ₊₂ z. U (V z). All internal nodes are applications of variables and there is no final eta redex: the final argument is the application V z, not z. The term gives n by its abstraction count and exposes both trees exactly. In a nonempty construction, the last split formed either a sibling pair at leaves 1 and 2 or one at leaves 2 and 3. They cannot both be sibling pairs because they share the middle leaf. Collapse the unique exposed pair in these positions and record which position it used. Induction reconstructs the word in outermost-first order. Thus different words give distinct normal forms even at this one argument. This is a structural argument about the operations, not a claim about arbitrary equality testing or language-level performance.

As a finite cross-check, forest.py compares the tree prediction with the two FKC-077 normalizers on all 127 words of length zero through six, both as open terms and applied to B; the ground decoder round-trips every word. Among 34,477 distinct earlier proof keys with both sides open and the same sole variable through P308 in 54113, the complete-side census found just the following nine operation classes in that finite family, including identity:

| word | first review of a matching equation | number of keys |
| --- | ---: | ---: |
| empty | 4 | 4,224 |
| F | 20 | 426 |
| G | 232 | 18 |
| FF | 52 | 15 |
| FG | 268 | 1 |
| GF | 216 | 2 |
| FFG | 128 | 2 |
| FGF | 308 | 1 |
| GFG | 308 | 1 |

The chronology is not a curriculum. FFG appeared before an equation directly expressing G. The census excludes subterms and alternative arities, and it is not a count of every way to compute those forms. The first matching equations are in forest.json. This proof and enumeration were done by the investigator, not discovered as a general law by the learner. The learner itself returned the concrete identities. There is no evidence for unbounded native growth, and no suggestion that the mathematical fact is new to humans.

## The four partners recombined at P312 without reusing the four returns

This episode was examined **after** observing the untouched continuation, not as a rescue for a negative successor count. family.py reads only that new verified trace for 54139. Another shared abstraction at event 24 is D(E₂(x)) = x, D(x) = 33 x and E₂(x) = (16 x) 19. Its two supporting outer applications are 39637 on local tool 29 (before the new interval) and 51809 on tool 8 (P311). In contrast the P308 case used E₁(x) = 1 (16 x). In lambda notation, with B x a b = x (a b),

    D(g)    = λa. g (K a)
    E₁(x)   = λa. x (a (B x))
    E₂(x)   = λa. x (a T),       T = λa b c d. c.

The payload in one case depends on x, the other is closed. For any well-scoped term R(x,a), the expression E(x) = λa. x (a R(x,a)) satisfies D(E(x)) = λu. x ((K u) R(x,K u)) = λu. x u = x. This is a researcher-side equational explanation using capture-avoiding substitution, not an inference that every argument will terminate under an arbitrary evaluation strategy. The erased payload can still matter off that restricted set of arguments. Indeed E₁ and E₂ differ on named tool 4, as do P₁ = E₁ ∘ D and P₂ = E₂ ∘ D. All four products satisfy Pᵢ ∘ Pⱼ = Pᵢ, as follows from D ∘ Eⱼ = id and is checked on the actual terms.

In the actual P312 proof log, the new equation and the four same older partners are ordered parents of events 49, 51, 52 and 53. Each result is the same one-site transport as before with E₂ in place of E₁. All four keys are missing from the P308 historical key index and active at P312; all 28 pairs among these four outputs and the preceding four have a concrete differing input among the earlier named tools. This is not a complete comparison with the earlier live-operation book, so we do **not** promote these four exploratory cases into the FKC-077 or FKC-078 endpoints. They are siblings made from reused partners, not descendants whose proof trees contain the P308 returns as parents. Nor did the learner state the general erased-payload law above.

See family.json for the exact terms, parent slots, support rows and distinctions. Separately, pairwise.json verifies that every within-history pair of the six registered targets differs on a common concrete input even using only the existing omission certificates. There were no additional model calls in either diagnostic.
