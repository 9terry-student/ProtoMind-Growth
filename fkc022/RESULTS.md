# FKC-022 results — A learned construction rule that changes the reachable frontier

The learner inferred a pointwise action law from its own ternary term evidence and used it to certify complete term families at a larger scale. In the same work envelope, direct pair closure never certified the two larger families. A primitive-only learner using the same hypothesis recovered the law cheaply, so the experiment demonstrates the value of the discovered structure and limits the claim that the prior term inventory was indispensable.

## E1. An inductive construction law from native evidence

The generic hypothesis followed one argument at each node of a previously witnessed term to find an anchor projection. For each anchor value `a`, the source terms supplied the corresponding reachable values `D[a]`. The learner treated both argument directions as candidates. With `h` denoting the primitive in the chosen argument order, it looked for an action table `m` such that

```text
h(u, b) = m(u, h(a, b))    for u in D[a] and every carrier value b.
```

The first-argument direction gave fibers `{0}`, `{0,1}`, and `{0,2}`. On each fiber the learned merge retained the nonzero value only if both inputs had that value. The independent proof checked 15 primitive observations and all 17 triples in the fibers. Within each fiber the merge is closed, associative, commutative and idempotent, with the anchor value as its identity. The unspecified pairs `(1,2)` and `(2,1)` cannot arise at a coordinate of one anchored family. This is a law about composing primitive witnesses, not a newly added primitive.

The opposite argument direction supplied an exact counterexample. At anchor 1, free operands 0 and 1 both appear as effect 0. At the reachable state 2 those same operands yield different outputs. Projection-only evidence failed the closure test in both directions. Closing individual carrier fibers directly from the primitive reconstructed the same accepted table and the same rejected direction. It took about 0.07 ms elapsed for the primitive compiler, compared with about 0.26 ms for the already loaded native source. Reopening and authenticating that source took about 11 ms. Native reconstruction of the 64-term source took about 20 ms before compiling it.

## E2. From the law to new complete term families

At each observation coordinate, a term stays in the fiber of its anchor. The factored constructor maintains the witnessed family for each projection. For a newly witnessed right operand, it computes the effect on each anchor. Installed effects can be applied once to the existing states, since they commute and repeated applications are redundant. An effect already in that anchored family can be skipped because the family is closed under merge. Each newly merged state is witnessed by a legitimate primitive composition with a stored right operand.

At saturation every effect of every witnessed term is in each applicable anchored family. Closure under merge and the factor equation then give closure under the original primitive. Projection inclusion and the constructive witnesses give exact equality with the term-generated family. This proof does not depend on the number of observation coordinates.

The generated rank-six field was chosen from three native pools of 48 assignments. Restricting lifted ternary operations to the pools gave 726, 715 and 744 distinct signatures. The learner chose the last pool, and both construction paths received it. The result concerns the complete family of restrictions to that field. The comparative value of the field-selection policy remains unmeasured.

| Scope | Factored result | Paid effect evaluations and merges | Packed primitive result under the common limits |
| --- | --- | ---: | --- |
| Full rank four | Exact, 523 term operations | 7,408 | Exact, 523 operations |
| Full rank five | Exact, 7,706 term operations | 424,055 | Partial, 7,224 operations at 2,000,000 products |
| Generated rank-six field | Exact, 1,944 restrictions | 63,539 | Partial, 1,940 restrictions at 2,000,000 products |
| Full rank six | Partial, 75,000 operations at the shared state cap | 337,188 | Partial, 75,000 operations at the same state cap |

The complete five-argument family contains 5,631 operations that depend on all five arguments. These operations establish a genuine fifth-argument dependence. The new certificates provide a reachable inventory together with a general explanation of why the construction exhausts it.

## Independent controls and cost

The independent checker replayed the 64 native ternary term witnesses, verified the factor equation and its laws, and checked every completed frontier certificate using the original primitive. It separately replayed installed effects and confirmed that all final primitive actions were covered. Direct scalar closure matched the full rank-four certificate. The packed primitive control timed in the experiment shared the bit-plane primitive with the factored implementation.

With its cap lifted in D1, the unchanged primitive control matched the two larger exact semantic digests. Full rank five took 59,382,436 primitive products and 50.39 s elapsed. The generated rank-six field took 3,779,136 products and 2.92 s. Factored construction took 0.443 s and 0.060 s median for those scopes. The independent certificate checks took about 0.835 s and 0.124 s. The witness and action transcripts occupied about 80 kB and 20 kB in compact JSON. All staged CPU and elapsed costs and setup measurements are archived. This is a comparison with the measured primitive enumerator, and it gives no lower bound on other exact algorithms.

The action representation expands what this learner can certify under its tested work limits. The cheap primitive-only reconstruction shows that access to the complete historical ternary inventory was unnecessary for this expansion. The researcher supplied the family of factor hypotheses and the constructive induction mechanism. The learner supplied the successful direction, the action table and the broader constructive certificates. Full rank six remains unresolved under the common storage limit.

[Research reassessment](TAKEOVER_AUDIT.md) · [Registry](registry/) · [Independent readout](results/summary.json) · [Reproduction and handoff](RESUME_HANDOFF.md)
