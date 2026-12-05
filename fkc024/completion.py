"""One certified partial-completion mechanism for binary constraints."""
from itertools import combinations,product


class BinaryModel:
    def __init__(self,domains,relations):
        self.domains = domains
        self.relations = relations
        dimension = len(domains)
        defaults = []
        for i in range(dimension):
            viable = []
            for x in sorted(domains[i]):
                if all(self.allows(i,x,j,y) for j in range(dimension) if i!=j for y in domains[j]):
                    viable.append(x)
            defaults.append(viable[0] if viable else None)
        self.defaults = defaults

    def allows(self,i,x,j,y):
        return ((x,y) in self.relations[i,j] if i<j else (y,x) in self.relations[j,i])

    def accepts(self,row):
        return all(x in d for x,d in zip(row,self.domains,strict=True)) and all(
            (row[i],row[j]) in pairs for (i,j),pairs in self.relations.items())

    def complete(self,pins):
        if any(x is None for x in self.defaults):
            raise ValueError("The universal fill premise has not been certified")
        items = sorted(pins.items())
        if any(x not in self.domains[i] for i,x in items):
            return None
        if any(not self.allows(i,x,j,y) for (i,x),(j,y) in combinations(items,2)):
            return None
        return tuple(pins.get(i,v) for i,v in enumerate(self.defaults))

    def canonical(self):
        """Exact existential projections from the same completion routine."""
        domains = [{x for x in d if self.complete({i:x}) is not None} for i,d in enumerate(self.domains)]
        pairs = {}
        for i,j in self.relations:
            pairs[i,j] = {(x,y) for x,y in product(domains[i],domains[j])
                          if self.complete({i:x,j:y}) is not None}
        return domains,pairs


def learn(rows,width):
    domains = [set() for _ in range(width)]
    projected = {ij:set() for ij in combinations(range(width),2)}
    for row in rows:
        for i,u in enumerate(row):
            domains[i].add(u)
        for i,j in projected:
            projected[i,j].add((row[i],row[j]))
    m = BinaryModel(domains,projected)
    extra = next((r for r in product(*map(sorted,domains)) if m.accepts(r) and r not in rows),None)
    return m,extra


def serial(m,extra):
    return {"domains":[sorted(d) for d in m.domains],
            "relations":[[i,j,sorted(pairs)] for (i,j),pairs in m.relations.items()],
            "defaults":m.defaults,"extra":extra,
            "certified_completion":extra is None and all(x is not None for x in m.defaults)}
