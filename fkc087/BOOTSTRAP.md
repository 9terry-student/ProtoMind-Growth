# From having the names to actually knowing the equations

The following are **post hoc** observations on 54001 and 54007 only. The names are local. Neither a new predictor nor a displayed equation was given to the learner.

## A distinction that did not work

For a linear single-variable identity, each side can be read as a word of left and right register steps. We grouped letters by their open action and removed identities. Could a newly returned relation between old letters violate a two-valued character of the entire old word presentation? Assigning bits to letters and requiring equal parities on both sides of each older relation is a linear system. A violated relation would not follow even by arbitrarily many applications of these earlier word identities, because parities are preserved by concatenation. Failing to find such a character proves nothing about unrestricted entailment.

At P304, 54001 had 16,034 earlier linear keys with 569 nonidentity letter meanings, binary rank 440. Of 24 subsequent first linear keys, all 24 used only known letters and none broke the parity constraints. In 54007 there were 26,173 earlier linear keys, 526 letter meanings, rank 431. None of 376 tested old-letter relations broke the constraints. Of 46 using a new letter, 44 broke them; this can happen merely because an instruction is new. The exploratory affine extension over two states tested the all-invertible and least-invertible letter sets and candidate-support closures. It too found zero old-letter counterexamples. This was **not** a search of all transformation models. These finite signatures do not explain the new constructions; we did not keep adding tests to them. See retrospective.affine.probe.

## A result without primitive instructions

Even if we hide literal K and S as individual instructions, much can be recovered. P304 promotion metadata show the following five actions were already named by P4 in 54001 and P7 in 54007:

    W f x = f x x                G f x = x (f x)
    B f g x = f (g x)            E_I f = f I               E_K f = f K

The indices (W,G,B,E_I,E_K) are (3,2,15,5,8) and (3,2,25,5,8). Here I is the identity. Thus I = E_I E_I and κ = E_K I denotes K. All following uses of K in programs stand for named **trees**. To append u v on the right of r, compute B r and recursively append u then v. This implements any right argument made of names. To obtain K x in the register, use B (B x) (κ I): on z this returns B x I, extensionally x. Then G gives a turn. The remaining ingredients compose into S as shown below. Six direct test programs over the named alphabet, with lengths 15,17,63,21,25 and 51, matched in each pilot. This is a statement about the meanings of names. It does not yet use any open equation from the actual proof history. See retrospective.hidden.inspect.

## Stronger: here are the actual acquired equations

At P304 **active open laws themselves** suffice. In both histories we can use κ=(5 8), this time justified by the actual open equation κ x y = x, with no reliance on raw S/K definitions of names. The W, G and B equations above were present too, sometimes written backwards. The four selected laws in order B,G,W,κ had first recorded returns at P96, P36, P60, P8 for 54001 and P152, P32, P96, P4 for 54007. These are dates for particular keys, not the earliest possible presentation. Each W and G law was active but outside the online reducing set at P304.

The following definitions only abbreviate trees of named tools:

    T = B G κ          D = B B T         C = B (T D) D
    σ = B (B W) (B C (B B)).

Using just the four equations with context and substitution gives T u v = v u, D u = B (T u), C f x y = f y x, and **σ f g x = f x (g x)**. This time no eta axiom is needed. The certificate expands every macro into its actual named term and shows each equation step: one for K, twenty for S. Consequently any finite primitive S/K reduction proof has a translated derivation over these names alone. The analyst assembled the demonstration. It does not show that the learner synthesized σ, that its normal online rule engine can run the derivation, or that all other name definitions follow automatically.

For each of the four sources, set the names in that source's closed head to I and leave all other names at their actual values. The three other premises still hold. In each case the displayed K or S equation for this **same translation** fails, with unequal beta-eta normal forms. These are countermodels to entailment, not interventions in the learner. They show that no proof from those remaining three equations alone suffices for that particular conclusion, not that another choice of basis is impossible.

## A later use was not merely a copied formula

In 54007 the W law from P96 and the more recent P304 equation x p = x 13, where p = 2 (8 0), were the exact two parents of P308 event 154, expansion 112. The native result

    (x 13) p = (3 x) p

follows because (x 13) p = (x p) p = (3 x) p. It passed the earlier-register ground separation, but the result did not remain active. If 13 instead denotes K, the four basis laws still hold while the conclusion fails. If 3 instead denotes K, the partner and the other three basis laws still hold while the conclusion fails. Thus neither part of this stated premise set can do the job alone, regardless of proof length. This is not independence from every prior proof or the fixed raw implementation. In 54001 the only direct expansion using the selected four laws returned an already known key. These exploratory facts suggest testing what active knowledge suffices to prove and how its own sources support genuinely later relations.

See results/posthoc_disjoint_basis.json and retrospective.trigger. The initial multi-variable prototype correctly stopped on a disagreement because the unary probe helper substituted the same free slot for all variables. The recorded multi-variable path instead uses the same bounded referee directly on distinct free variables and compares it with the independent S/K machine. This change was confined to post hoc calibration; no primary case uses that path or more than one slot.
