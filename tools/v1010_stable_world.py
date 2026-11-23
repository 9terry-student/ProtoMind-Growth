"""Feedback-safe E-A2 candidate. The v1 generator and experiments remain archived."""
from itertools import permutations

import numpy as np

from tools.v1010_world import CrossAxisDynamicsSpec


class StableCrossAxisSpec(CrossAxisDynamicsSpec):
    """Require a directed acyclic union of linear and Hinge cross-axis edges.

    In a fixed seed the chosen signed topology is reused at every strength. The
    evaluator knows the true Hinge graph to impose the physics contract; nothing
    about this graph or its topological order is exposed to the learner.
    """
    def __init__(self, seed, regime):
        super().__init__(seed,regime)
        driver=self.axes[0]
        edges={(int(r["k"]),int(r["d"])) for r in self.relations.values() if int(r["k"])!=driver}
        rng=np.random.default_rng(np.random.SeedSequence([int(seed),1010,2]))
        orders=[]
        for order in permutations(self.axes[1:]):
            positions={k:i for i,k in enumerate(order)}
            if all(positions[k]<positions[d] for k,d in edges):
                orders.append(order)
        if not orders:
            raise ValueError("Frozen Hinge graph is not acyclic")
        order=orders[int(rng.integers(len(orders)))]
        pairs=[(order[i],order[j]) for i in range(1,len(order)) for j in range(i)]
        picked=rng.choice(len(pairs),size=3,replace=False)
        signs=rng.choice((-1,1),size=3)
        self.topology=tuple((*pairs[int(i)],int(sign)) for i,sign in zip(picked,signs,strict=True))
        self.offdiag.fill(0.0)
        for dest,source,sign in self.topology:
            self.offdiag[dest,source]=self.strength*sign
        self.bounded_order=(driver,*order)

    def directed_union_is_acyclic(self):
        rank={axis:i for i,axis in enumerate(self.bounded_order)}
        return all(rank[source]<rank[dest] for dest,source,_ in self.topology) and all(
            rank[r["k"]]<rank[r["d"]] for r in self.relations.values()
        )
