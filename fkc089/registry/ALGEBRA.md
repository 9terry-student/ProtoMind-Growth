# What is identified when implementations are hidden?

Here an opaque tool denotes a closed lambda term, considered up to beta-eta equivalence. Open equations have their ordinary universally substitutable interpretation. All positions use the same operation of application. These are mathematical assumptions of the **analyst**. They are not extra axioms or named operators supplied to discovery. In particular an extensional inference here does not assert that a pair of expressions follows by the more restricted literal rewrites used in FKC-088.

## Deduction from empty information about the names

The dictionary starts empty. Its keys are closed syntactic subtrees of the supplied equations, including named leaves. Its entries are exact denotations, not output labels or hidden implementations. Suppose an actual equation, in either direction, reads

    T x₁ … xₖ = E

where T is closed, x₁,…,xₖ are pairwise distinct variables, and E has no other free variables. If E can be built by application from these variables and previously interpreted closed subtrees, determine the meaning of T as the beta-eta normal form of

    λx₁ … xₖ. E.

Indeed apply the equation to fresh distinct variables and abstract them on both sides. On the left, repeated eta contractions remove those arguments because T is closed and they are distinct. Replacing known closed pieces of E by their determined meanings cannot capture an argument. This works when some arguments are absent from E, and for k=0 it is ordinary closed equality. If the syntax also contains a closed subtree U V whose parts have both been determined, its meaning is their application. An opaque compound can already have an interpretation while its component names are unknown.

Iterate in synchronous rounds. A finite set of subtrees implies termination of the **syntax** closure. Induction on the round gives a strong conditional statement: in every interpretation by closed lambda terms satisfying the warranted equations, each resolved name has the recorded beta-eta meaning. No property of an original S/K implementation is a premise of this inference. It does not identify the syntax of a hidden program, recover every name in principle, prove anything from failure to match these shapes, or remove the analyst's background assumption of applicative lambda semantics.

The word direct refers to names resolved in the first round. Later rounds require at least one intervening deduction, possibly about a compound. It does not mean that other kinds of direct inference are impossible. Existence of a model with the reconstructed names is checked separately against the actual closed interpretations.

## A genuine, finite extrapolation test

Write M(i) for the determined meaning of a name and [i] for its opaque old entity identifier. An earlier successful receipt [i] [j] ↦ d identifies an **input** d. This is not knowledge fed into the first deduction. For every other decoded name h freeze the normal forms of both

    (M(i) M(j)) M(h)            M(h) (M(i) M(j))

whenever the corresponding ordered application at the root has no earlier receipt. Exclude d if it is itself a decoded name and take the earliest earlier pair for d to avoid duplicate votes and outcome selection. Keep the exact earlier row and the three names. No historical result ID, primitive implementation or native normalized key is used to compute the predicted term. An old receipt with no output still excludes the root.

Consider the smallest subset C of earlier identifiers containing all directly interpreted names and closed under **every earlier successful receipt**. An operand outside C has no expression by direct names alone whose every application can be witnessed in this old finite ledger. Indeed each such tree reaches C by structural induction; conversely the first round admitting a value builds a finite tree from previous rounds. This is not a theorem about impossibility under free computation or another inference calculus.

The forecast table stores terms in prefix order: l for abstraction, a for application, and an unsigned de Bruijn index followed by a period for a bound variable. For example l0. is the identity. A null answer records a finite normalization limit, not divergence. A later successful comparison requires a row in the new chronological suffix with the exact ordered input pair. We are predicting its mathematical answer, not whether or when the learner chooses it, not its identifier, and not whether a bounded evaluator will finish.
