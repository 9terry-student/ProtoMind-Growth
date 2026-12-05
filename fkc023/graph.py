"""Constructive membership via maximal admissible rooted edge sets."""
from fkc022.learn import oriented


class Representation:
    def __init__(self,k,primitive,points,proof):
        self.side = proof["side"]
        self.fiber = proof["bounds"]
        self.columns = [tuple(c) for c in zip(*points,strict=True)]
        h = oriented(k,primitive,self.side)
        self.available = [sum(1<<p for p,a in enumerate(x) if self.fiber[a][0]!=self.fiber[a][1])
                          for x in self.columns]
        self.edges = {}
        for i,x in enumerate(self.columns):
            for j,y in enumerate(self.columns):
                effect = 0
                for p,(a,b) in enumerate(zip(x,y,strict=True)):
                    lo,hi = self.fiber[a]
                    if h[a*k+b]==hi and hi!=lo:
                        effect |= 1<<p
                self.edges[i,j] = effect

    def query(self,positions,values,heads=None):
        """Return a primitive term or one obstruction for each candidate head."""
        rank = len(self.columns)
        objections = []
        for head in range(rank) if heads is None else heads:
            positive,negative = 0,0
            rejected = False
            for p,v in zip(positions,values,strict=True):
                lo,hi = self.fiber[self.columns[head][p]]
                if v==lo:
                    negative |= 1<<p
                elif v==hi:
                    positive |= 1<<p
                else:
                    objections.append([head,"incompatible_value",p])
                    rejected = True
                    break
            if rejected:
                continue
            parents = {head:None}
            frontier = [head]
            choices = {}
            support = self.available[head]
            for i in frontier:
                available = []
                for j in range(rank):
                    effect = self.edges[i,j]
                    if positive & ~effect:
                        continue
                    available.append(j)
                    support &= effect
                    if j not in parents:
                        parents[j] = i
                        frontier.append(j)
                choices[i] = available
            absent = positive & ~support
            unwanted = negative & support
            if absent or unwanted:
                failed = absent or unwanted
                objections.append([head,"missing_positive" if absent else "forced_nonzero",
                                   (failed & -failed).bit_length()-1])
                continue

            def witness(i):
                state = i
                for j in choices[i]:
                    arg = witness(j) if parents[j]==i else j
                    state = [0,state,arg] if self.side==0 else [0,arg,state]
                return state

            return {"status":"member","head":head,"term":witness(head),
                    "edges":[[i,j] for i in choices for j in choices[i]]}
        return {"status":"nonmember","objections":objections}
