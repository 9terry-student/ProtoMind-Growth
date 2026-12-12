# A derived applicative calculus using only acquired equations

Use application associated to the left. The following hypotheses are literal **universally quantified equations** already present in one history. B, G and W denote individual promoted tools, while κ may be an application tree of promoted tools. The letters below are convenient descriptions by the investigator. No such roles, equations, primitive targets, or names are provided to learning.

    B u v w = u (v w)      G u v = v (u v)
    W u v = u v v          κ u v = u

An observed equation may be written in the other direction. The proof calculus here consists only of using an equation either way with a capture-free first-order term substitution, putting both sides in the same application context, and ordinary equality. In particular there is no need to look inside the named tools, invoke their S/K definitions, simplify with a general lambda evaluator, or assume extensionality.

## Reconstructing the two primitive laws

Abbreviate the following trees:

    T = B G κ            D = B B T
    C = B (T D) D        σ = B (B W) (B C (B B)).

T u v = G (κ u) v = v (κ u v) = v u. Also D u = B (T u). Hence

    C f x y = T D (D f) x y
            = D f D x y
            = T f (D x) y
            = D x f y
            = T x (f y)
            = f y x.

It follows that

    σ f g x = W (C (B B f) g) x
            = C (B B f) g x x
            = B B f x g x
            = f x (g x).

Together with κ x y = x this is the exact pair of primitive laws. Each packaged proof unfolds all abbreviations, names the actual stored key and direction, and records the location and resulting term of each local step. The premises, not the analyst's semantic checks, license every step.

**Consequence.** Replace each K leaf of an arbitrary pure applicative proof by κ and each S leaf by σ, leaving free variables unchanged and preserving application. Every primitive axiom instance becomes a substituted instance of one of the displayed proofs. Substitution, insertion in a context, symmetry and transitivity commute with translation. Induction therefore transports every finite S/K equational derivation using just those primitive rules. This does not license an arbitrary statement about other learned names, or require an arbitrary beta-eta proof to be an S/K equational derivation. Nor does a proof from available equations imply autonomous recognition or online execution of that proof.

## Why countermodels rather than failed searches

Use the algebra of lambda terms modulo beta-eta conversion, with a supply of distinct free generators, and application as the operation. Normally each local name denotes its actual closed S/K meaning. Checking equality on separate free variables gives an open identity by substitution. For a countermodel reinterpret only a specified set of names by closed terms. If every retained equation remains true but the conclusion has distinct beta-eta normal forms at the free generators, the conclusion is **not** an equational consequence of those retained premises. The argument applies at arbitrary derivation depth. The two normalization implementations must agree with each other on each side; a calculation limit is not a separation. The model is an interpretation of the specified equations, not an alternate physical run and not an interpretation required to keep every other observed relationship true.

For the static result, require disjoint named supports for the four heads. Omit each selected law in turn and reinterpret only names in that head by a common closed value. A model must keep the other three, fail the omitted law, and break the displayed K or S equation for this **same** κ,σ translation. This establishes the irredundancy of the selected premises for these formulas; it is not a global minimal-basis theorem.

For development let A be the four-law set, u a member actually used in a later expansion and v its younger partner. For the new child c require both

    A does not entail c,           (A without u) together with v does not entail c,

with countermodels as above. Separately display a contextual proof from u and v, as well as the actual recorded ordered return. This shows a precise sense in which a complete presentation of primitive computation can still acquire information about how additional named expressions are related. No general claim of independence from the full earlier knowledge base is made.
