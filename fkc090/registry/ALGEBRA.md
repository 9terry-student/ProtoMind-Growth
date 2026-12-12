# A tool determined by information about its own application

## A general solution, not an iterative solver

In the algebra of lambda terms modulo beta-eta equality, suppose an acquired open equation has this shape (ordinary variables distinct):

    f x₁ … xₙ = R(f f, x₁,…,xₙ).

Here all occurrences of the one opaque name f on the right are in literal applications (f f); no other names occur. Let Φ(p) = λx₁…xₙ. R(p, x₁,…,xₙ). Then the full solution set of the equation is in bijection with the solutions of

    p = Φ(p) Φ(p).

Indeed any solution f defines p = f f and abstraction and eta give f = Φ(p). In the other direction a fixed point p gives f = Φ(p); substituting this into f f recovers p by the fixed point condition. Thus even if multiple fixed points exist they produce distinct f. The argument is equational and does not iterate, select the least fixed point, impose normalization of every solution, or assume a unique solution without evidence.

An independent earlier proof

    (f f) y₁ … yₘ = D(y₁,…,yₘ)

over fresh distinct variables and no further names specifies p = λy₁…yₘ.D, say P. It follows that the conjunction has a solution exactly when Φ(P) Φ(P) = P, in which case it determines f uniquely as Φ(P). Actual satisfiability can be witnessed by the independently verified closed value of f. The conjunction can be considerably stronger than either of the two statements taken alone.

## Two shapes seen in disjoint pilot histories

1. With f x = x (f f), we have Φ(p) = λx.x p and Φ(p) Φ(p) = p p. Thus every solution corresponds precisely to a self-idempotent p. Identity I is one. A second is p = T T where T = λu v.v u: since T T = λv.v T, (T T) (T T) = (T T) T = T T. This p is not I. The additional equality (f f) x = x selects I. Conversely the extra equality alone permits f = K I, which need not satisfy the recursive equation.

2. With f x y = x ((f f) y) we have Φ(p) = λx y.x (p y). The fixed point condition is p y z = (p y) (p z) for all y,z. Every p = λy z.h y for any closed h satisfies this, providing infinitely many solutions modulo beta-eta equality. They can be distinguished by applying p to two free variables and abstracting the first. The separate statement (f f) x y = x chooses P = K. In particular p = λy z.I is a different allowed value before this extra information. Conversely the extra statement alone allows f = K K.

The source letters are analyst notation. None of these formulas, alternative models or characterizations is provided to learning. A two-law sufficiency or irredundancy claim concerns those two grounded records in this background interpretation only. It neither proves that every other earlier proof permits the same ambiguity nor establishes that the learner itself performed fixed-point analysis.
