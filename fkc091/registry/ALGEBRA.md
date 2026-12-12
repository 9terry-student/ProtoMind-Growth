# A lower bound that does not count timeouts as impossibilities

## The question is about compositions, not runtime

Take a finite list G of prior closed meanings and the primitive names K and S. Use binary application only. The size of a tree is its number of leaves; the native stack uses one action per push or application. A single expression of n leaves takes 2n−1 actions in postfix order. Thus the inherited nine-action episode can contain a five-leaf tree, or a four-leaf tree and one more application to or by a single atom. Names represent entire closed meanings. They may be complicated, self-applicative, duplicating or erasing. No charge is made for the complexity of their definitions.

In a control tree charge one for each **occurrence** of a name in G, zero for each literal S or K. Consider all trees with at most one such occurrence; the chosen name may differ from program to program. This permits arbitrary duplication after substitution. In particular S may copy the name during evaluation. The comparison excludes only additional syntactic uses. It does not require two *different* learned names, and does not preclude expressing every result using a larger pure S/K tree.

There are Catalan(n−1) ordered full binary shapes. At size n there are therefore

    Catalan(n−1) 2ⁿ              pure trees
    Catalan(n−1) n 2ⁿ⁻¹ |G|    trees with exactly one learned leaf.

At sizes one through five these are 2, 4, 16, 80, 448 and |G| times 1, 4, 24, 160, 1,120. Enumerate the entire comparator before either new review. For every term with a successful dual normalization store its exact closed beta-eta normal form. Otherwise retain the unreduced application of its already represented children. Such a residual can be fed to a larger context, not simply thrown out: K or another operator might erase it. Each represented child is beta-eta equivalent to the corresponding original subtree, by induction. Congruence preserves equivalence when building its parent. Distinct syntax retaining the same residual can be charged once.

## Cardinality, even if every unresolved expression eventually succeeds

Let R be the set of resolved normal forms and U the set of distinct unresolved **closed expressions** after this computation. Let V be the set of different normal forms actually obtained in the new interval under the stated budget and novelty conditions. A closed residual can represent at most one member of V: if equivalent to two, the two normal forms would be beta-eta equivalent, hence identical by confluence. Therefore at least

    max(0, |V minus R| − |U|)

of the observed values are not beta-eta equivalent to any control expression. Every unresolved residual is charged against the result even if it diverges, equals an already resolved form, or coincides with another residual. This is a mathematical lower bound, not a rate comparison or a statistical correction. It does not, in general, single out *which* values are outside. When U is empty, membership in the complement is exact for each represented value.

For a pooled comparison let Vᵢ be the qualifying set of history i and take the union of the name alphabets, deduplicated by actual beta-eta denotation. A control is allowed to use a name from another history. Deduplicate the observed values in the union too. If all genuinely excluded values belonged only to history j, then the union of all Vᵢ with i different from j could contain no excluded value. A positive bound after omitting each j contradicts every such one-history explanation. The comparator stays fixed at the **full** alphabet even when a history's observations are omitted. This is an exact finite replication bound, not independence of draws.
