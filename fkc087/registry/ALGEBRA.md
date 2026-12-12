# A second expressive boundary: a fixed one-register language

A useful obstruction in a restricted language can cease to hold in a broader but still very spare one. This is an analyst's comparison, not a claim that a learner stores the following proof, performs this compilation or acquires by receiving its answers.

## The register

The initial register contains an unknown term x. Each instruction uses **one** named closed term c and only the current register value r:

    L_c: r ↦ c r.       R_c: r ↦ r c.

There is no second register and no putting an arbitrary synthesized term into the instruction alphabet. All terms are interpreted by pure S and K, modulo beta and eta after the standard interpretation K = λu v.u, S = λu v w.u w (v w). At P0 allow only the four instructions for S and K. The promoted comparison at P1 adds L and R for actual names in that history's first promotion record. Every program has finite length, not bounded by the length of any acquisition trace.

## Why the four instructions cannot turn x around

Every P0 program admits a head form with a possibly empty lambda prefix, then **free x** applied to zero or more arguments. Start with x. Appending a closed argument preserves this head: it either consumes a leading lambda while leaving the head free, or appends an argument. L_K only introduces an unused binder. L_S sends r to λy z.r z (y z), again retaining the free head. In these cases use fresh binders; neither reductions in arguments nor removal of unused trailing eta applications can turn the head into a bound variable. The argument does not need the arguments themselves to normalize. In particular no such program is convertible to the turn

    F(x) = λu.u x,

or any normal form with a bound head. This is **not** an expressiveness limit of S and K as arbitrary trees. It is a limit of composing these four unary instructions on a single value.

## Why obtaining a turn is sufficient

Every closed pure S/K term T admits a program of the four original instructions that maps r to r T. Inductively the program for a primitive is one right step. For T = U V do

    L_K, L_S, then the right program for U, then the right program for V.

The result is S (K r) U V = r (U V). For a term with l primitive leaves this gives 3l−2 instructions by counting one per leaf and two per internal application. This is an existence bound for a specified code, not optimality.

Consequently **one available turn F permits every open one-variable S/K expression** E(x) as register output, including those that copy x, move it to an argument or discard it. Expand observed names to their actual finite S/K DAGs. Construct the closed term T = [x]E by

    [x]x = S K K;       [x]c = K c when c contains no x;
    [x](a b) = S ([x]a) ([x]b).

One may use [x](a x) = a when x does not occur in a. Induction gives T x = E(x). First compute F(x), then execute the right program for T, obtaining F(x) T = T x. Synthesizing a closed target and injecting it as a new single instruction is forbidden; the program must use only the earlier inventory. In particular all arbitrarily long open products excluded by a narrower dictionary can still have a representation in a register language with a turn. There is no contradiction because the generators and permitted intermediate applications differ.

One sufficient source of the turn is an earlier named tool g whose action is g(x) = λz.z (x z). Indeed g(K x) = λz.z x. It is the semantic equality, not a prescribed name or code, that matters. Existence of a turn is necessary as well as sufficient for the claimed expressive completeness since the turn itself is a one-variable S/K action by the same bracket argument. Failure to find a turn in a finite search over promoted actions will **not** be treated as proof of its absence.

## Representation is not discovery

This translation is deliberately given a target after the target has actually been built. Encoding it does not predict the target, prove equality of its two sides from an earlier knowledge base, force its construction, recover its developmental history or measure whether the learner could afford to find the program. Nor does it ensure a terminating normal form for every S/K expression. A turn can supply expressive closure at a very early time while actual new relations continue to appear later. A statement about genuine knowledge growth needs to separate those effects.
