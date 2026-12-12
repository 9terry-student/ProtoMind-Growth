# From repeated stability to exponentially many distinct actions

This theorem applies when the learner's literal equations supply the displayed premises. The researcher derives the theorem. No input alphabet, target equation, decoder or prescribed phenomenon is installed in the learner.

## How to vary the choice at every step

Use FG for composition F after G. Allow literal links AU=I, AV₀=I, B₀U=I, AV₁=I and B₁U=I. They are within one history. For the three-map test require exactly one of V or B to be shared literally. Let

    Pᵢ = Vᵢ A,    Qᵢ = U Bᵢ,    Hᵢ = Bᵢ Vᵢ,    Tᵢ = Qᵢ Pᵢ.

Each of Pᵢ, Qᵢ individually stabilizes after one application. But Tᵢ U = U Hᵢ. The *same* U is the entry and exit between any two choices. Consequently for every bit string w including the empty string,

    A T(w) U(a) = H(w)(a),

where a word stands for composition in the order written. This switches from the single counter of FKC-085 to the question whether the entire order of arbitrarily many choices, not just how many times we applied them, can survive. If different strings on the right are different even for one closed input a, then all T(w) are different for the **one fixed closed input** U(a).

## A criterion that does not extrapolate from finite tests

Assume h₀ and h₁ are the open beta-eta normal forms of H₀(x) and H₁(x) in the pure S/K interpretation. Use only one free variable x. Each hᵢ must contain x, must not equal x, and no x can be the left child of an application. Call these passive contexts. In the syntax of normal forms, a variable is either this free x or a de Bruijn bound index. Use capture-free substitution; the entire context is well scoped, with no references above its root apart from x.

Substituting any passive context (or any closed normal term) in a passive context preserves the normal form. There is no crossing beta redex because we never graft to a function position. For eta: a closed-over-binders graft cannot have as its last argument a variable bound by an enclosing outside lambda. Nor can it appear as exactly such a variable, or remove an outside bound occurrence in a pre-existing function. Inside the graft nothing changes. These arguments also apply when a graft has a free x, since x is not an outside bound variable. Thus the open composite can be taken literally as tree substitution. It stays passive. A nontrivial passive context has a lambda root: at the top no bound variable can head an application, x is not in function position, and a lambda-headed application would reduce.

**Claim.** The two passive contexts generate distinct open actions for all distinct finite binary words if and only if h₀[h₁] and h₁[h₀] are different. Here brackets denote substitution into every occurrence of x.

Proof. It suffices to work with trees. Adjoin the identity context x. Left cancellation holds by looking at a single occurrence of x in the common outer context. Right cancellation also holds: in R[S], the occurrences of the subtree S are exactly the grafts. Indeed S contains x, so any matching subtree must touch a graft. Two intersecting subtrees in a tree are nested; a strictly larger or strictly smaller subtree cannot have size |S|. Erasing each matching subtree to x therefore recovers R.

A common composite R[F]=S[G], with |F|≥|G|, implies F=W[G]. Every occurrence of x in an inserted F lies in an inserted G as well. By subtree nesting and the size assumption, these G trees lie wholly inside F. Replace them by x. This gives the claimed W. It is well scoped, since a graft refers to no enclosing binder. The resulting x is not in function position: for G=x this is already true, and for nontrivial G its lambda root there would have been a redex. No eta redex appears by replacement of a subtree with no references to outside binders. Thus W is passive or the identity. If F≠G then W is nontrivial and |W|<|F| when G is nontrivial.

Commuting h₀,h₁ give an immediate collision 01=10. For the converse suppose some noncommuting pair has a collision, choosing a pair of smallest total tree size. Cancel the longest common suffix of the different binary words by right cancellation. An empty versus nonempty word cannot collide, since size increases under a nontrivial substitution. The two different last letters give the common-composite situation just proved, hence, interchanging roles if necessary, F=W[G]. The pair W,G does not commute, for otherwise F and G commute. Recoding F by the two tokens W,G and G by G is injective: scan the new string from the left; W must be followed by G, while a leading G means G. The old collision thus gives a collision on a smaller noncommuting pair, a contradiction. This proves the claim.

## A stronger notion of inaccessibility than a missing edge

Call a nonidentity passive context an atom if it is not the composite of two nonidentity passive contexts. Every nonidentity passive context has a unique ordered decomposition into atoms. Existence follows by strictly smaller sizes on splitting. If two atomic decompositions ended in different atoms, the common-composite argument forces one atom to split, which is impossible. Cancel the equal final atoms on the right and continue. Thus the complete atom sequence is intrinsic, not a choice of spelling. This is about normal-form contexts, not about unbounded injectivity of raw term syntax.

This also permits an independent commutation check on the atom words: two nonempty strings commute just when both are powers of the same primitive block. Indeed in ab=ba the shorter is a prefix of the longer. Strip one copy of that prefix from the longer, cancel and continue on shorter total length. The final equal nonempty block builds both original words by repetition. Conversely powers of one block commute. To see that their shortest repeating blocks agree, view the infinite repetition of this common block; it has a unique least positive period and every other period is a multiple by division with remainder. This least period divides both word lengths.

Let M be a finite earlier dictionary of certified passive contexts. Even granting *arbitrary* finite composition of its members, including across different observed anchors, cannot introduce a missing atom: concatenation of atomic decompositions is already the atomic decomposition of the product. Thus if a later choice h₁ contains an atom in no member of M, every word over {h₀,h₁} containing that choice is outside the entire earlier compositional closure. With the noncommutation criterion this gives at least 2ⁿ−1 inequivalent new **open** actions at each positive length n. No finite search depth is used in this obstruction. A new atom is a sufficient but not necessary obstruction; absence of this certificate is not proof of attainability.

## One previously named ground marker

Choose an earlier closed normal tool a whose tree is not a subtree of either h₀ or h₁. In h(w)[a], the occurrences of a are exactly the grafts at the free variable. A newly spanning subtree containing a graft is too large to be a. A subtree disjoint from all grafts is within one constant part of one of the two original contexts: every nonconstant inserted context still contains a graft. By construction none of those constant parts equals a. Replacing all occurrences of a by x therefore recovers the entire open context, also for the empty word a itself. Thus the noncommutation criterion gives **2ⁿ inequivalent closed outputs at length n, simultaneously for all n**, witnessed on U(a), using just two choices of two stabilizing maps per step.

If the marker is absent from *all* earlier measured contexts as well, the obstruction to producing an open action transfers to its value on that same ground marker: equality of outputs would recover equal open actions by erasure. Otherwise distinguish the open obstruction from the separation between the new choices on one ground input.

Three different stabilizing maps suffice here: a shared B means Q₀ = Q₁; a shared V means P₀ = P₁. A smaller ground generating set of idempotents could not have 2ⁿ distinct products at 2n applications because adjacent identical actions cancel and at most 4n+1 reduced words remain through that length. This is a lower bound for exponential growth with a fixed idempotent generating set. It is not a lower bound for arbitrary computational models.

If the contexts commute, the same input cannot distinguish 01 from 10 by this mechanism. If the marker search fails or a bound is hit, no absence outside the checked family follows. This argument concerns exact pure S/K consequences, not physical resource scaling, a claim of research priority for the abstract theorem, or the learner having itself named a free monoid or deliberately executed these infinitely many tasks.
