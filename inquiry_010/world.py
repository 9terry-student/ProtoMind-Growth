"""External generator. Only a numeric observation interface is sent to the staged learner."""
from dataclasses import dataclass

from world_discovery_b.worlds import stream


def bit(context, col):
    return (context >> col) & 1


def depends(table, bit_axis):
    return any(table[i] != table[i ^ bit_axis] for i in range(4))


def relation(rng):
    while True:
        table = tuple(rng.randrange(2) for _ in range(4))
        if depends(table,1) and depends(table,2):
            return table


@dataclass(frozen=True)
class World:
    ident: str
    family: str
    axes: tuple
    sources: tuple
    alternate: tuple
    target_maps: tuple
    nuisance_tables: tuple
    sealed: tuple

    @classmethod
    def generate(cls, ident, family, nsealed):
        rng = stream(ident, "di10-physical")
        axes = list(range(6))
        rng.shuffle(axes)
        first, second = relation(rng), relation(rng)
        alternate = relation(rng)
        while alternate == first:
            alternate = relation(rng)
        targets = (relation(rng), relation(rng), relation(rng))
        while targets[1] == targets[2]:
            targets = (targets[0], targets[1], relation(rng))
        noise = tuple(tuple(rng.randrange(2) for _ in range(64)) for _ in range(2))
        keys = list(range(64))
        stream(ident, "di10-split").shuffle(keys)
        return cls(ident,family,tuple(axes),(first,second),alternate,targets,noise,tuple(sorted(keys[:nsealed])))

    @property
    def live(self):
        return [x for x in range(64) if x not in self.sealed]

    def factors(self, x, phase):
        a,b,c,d,_,_ = self.axes
        primary = self.alternate if self.family=="revision" and phase==1 else self.sources[0]
        return primary[2*bit(x,a)+bit(x,b)], self.sources[1][2*bit(x,c)+bit(x,d)]

    def probability(self, x, action, phase):
        f,g = self.factors(x,phase)
        if action<2:
            return 0.07+0.86*(f,g)[action]
        if self.family=="noncomposable":
            return 0.1+0.8*self.nuisance_tables[action-2][x]
        subtable = 0 if action==2 else 1+bit(x,self.axes[4])
        return 0.06+0.88*self.target_maps[subtable][2*f+g]

    def observed(self, x, action, phase, rng):
        if x not in self.live:
            raise ValueError("sealed context reached the simulator training path")
        return int(rng.random()<self.probability(x,action,phase))
