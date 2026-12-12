# Three acquired equations can distinguish arbitrarily long programs

This is the investigator's theorem. It does not presume a learner knows the argument, names this structure, deliberately alternates anything or has an infinite execution budget. Its hypotheses must be witnessed in each observed history, not supplied to it.

## A one-way link

Use ordinary composition notation FG(x) = F(G(x)). Suppose literal earlier one-hole identities give

    AU = I,     AV = I,     BU = I.

Define P = VA, Q = UB and H = BV. Then P² = P and Q² = Q. Repeating either map alone makes no further change after the first step. Nothing in those equations requires H to be the identity. Indeed, write down all four possible transitions:

    P(U(x)) = V(x)           P(V(x)) = V(x)
    Q(U(x)) = U(x)           Q(V(x)) = U(H(x)).

The first is VAU = V. The last is the definition of H. By induction (PQ)ⁿ = V Hⁿ⁻¹ B for n ≥ 1, hence A(PQ)ⁿU = Hⁿ⁻¹. This already proves that the positive powers of PQ are pairwise different if those of H, including H⁰, are.

## A complete invariant from only two inputs

More is true. Suppose some fixed closed name a has pairwise inequivalent Hⁿ(a), n ≥ 0. As usual, equality of a program means equality of its action, not merely a spelling. Consider any word w under composition of P and Q, including the empty word. Contract each run of identical letters to one, preserving the action by idempotence. Write c for the number of adjacent QP in this alternating word. Put i = 1 when the first letter is P and 0 otherwise, j = 1 when the last letter is Q and 0 otherwise (both zero for the empty word). Then

    A w U(a) = Hᶜ(a)
    B w U(a) = Hᶜ⁺ⁱ(a)
    A w V(a) = Hᶜ⁺ʲ(a).

To see this, process w from the right. The transition V → U is the only one that adds a copy of H. Starting at U it happens once at each QP. Starting at V it happens once more if the rightmost letter is Q. The final decoder A strips either U or V; B adds an extra H precisely when it sees V, which on the initial U branch means the first letter was P.

Since all H-powers at a differ, the three results determine c, i, j. The alternating word has length 2c+i+j: every QP covers two letters and the uncovered letters, if present, are a first P and a last Q. Its length and first letter reconstruct it uniquely, also recognizing the empty word. Therefore

* two words define the same map **if and only if** removing adjacent repeats yields the same word;
* the same two fixed closed inputs U(a), V(a) suffice to distinguish *all* the inequivalent words. If the direct outputs agreed on both, applying any decoder would preserve that equality, contrary to a differing coordinate.

In algebraic terms these maps realize the monoid with generators P and Q and only the two idempotence relations. This is an infinite family, but exactly two reduced nonempty words per positive length. It is not exponentially many inequivalent words per length. A decoder's normal form distinguishes results even if a direct output has not itself been normalized.

## Certifying the power condition without extrapolation

Interpret application and the recorded names by pure S/K in the lambda term quotient modulo beta and eta conversion. Use a single free variable x. Let h be the common open beta-eta normal form of H(x) computed independently in two ways. Require (i) x occurs, (ii) h is not exactly x and (iii) no occurrence of x is the left child of an application. Call this the argument-position condition. Let t be any closed beta-eta normal form.

Replacing all free x in h by t does not introduce beta redexes: any redex crossing a graft would require an inserted function at a left-child occurrence. It cannot introduce an eta redex either. Inside the closed inserted form the binders are unchanged. An enclosing lambda whose body was just x cannot receive an application ending in that lambda's bound variable, because t is closed. For an already present application, an inserted closed form cannot become that bound variable, and replacement of free x cannot remove any existing occurrence of it. Thus the criterion for an enclosing eta contraction cannot become newly true. Use capture-avoiding substitution throughout.

With k positive occurrences of x and d other syntax nodes in h, substitution sends the size s of t to k s + d. We have d ≥ 1 and k ≥ 1. Repeating it therefore yields strictly increasing closed normal forms, distinct modulo beta and eta. At k=1 the growth of these fully expanded forms is linear, at k>1 exponential in the number of H applications. This statement is about mathematical syntax size, not the learner's memory or physical compute. It proves the orbit property for any closed normal a. No finite table of examples is being extrapolated.

If h is instead a nontrivial application headed by x, replacing x by an open neutral x-headed normal form preserves a neutral head and does not introduce beta or eta redexes. The same growth argument supplies an **open** orbit. Closed substitution may have a different effect. This second sufficient condition does not count toward the closed-input criterion. Failure of either syntactic condition is not a proof that the trajectory has finite order.
