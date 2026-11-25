"""Evaluator-only donor/recipient systems and sensory aliases."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from wdg01a.common import digest


FAMILIES = ("shared_same", "shared_sensor", "changed_same", "changed_sensor", "aliased")
PATHS = ((0, 1), (1, 3), (2, 0), (3, 2))
ROOTS = tuple(int.from_bytes(sha256(f"wdg-development-01c16-transfer-v1:{i}".encode()).digest()[:6], "big")
              for i in range(40))


@dataclass(frozen=True)
class Design:
    index: int
    root: int
    family: str


def design(i):
    return Design(i,ROOTS[i],FAMILIES[i//8])


def sensor(rng):
    q,r = np.linalg.qr(rng.normal(size=(3,3)))
    return (q @ np.diag(np.sign(np.diag(r))*rng.uniform(.75,1.25,3)), rng.uniform(-.19,.19,3))


class World:
    def __init__(self,d,recipient):
        self.stamp = digest(["wdg-development-01c16-transfer-v1",d.root,recipient])
        self.recipient = recipient
        self.changed = recipient and d.family in ("changed_same","changed_sensor")
        self.hidden = recipient and d.family=="aliased"
        self.warp = recipient and d.family in ("shared_sensor","changed_sensor") and d.index%2==1
        self.root = d.root
        rng = np.random.default_rng([self.root,5191])
        self.motion = [np.diag(rng.uniform(.18,.47,3)) + rng.uniform(-.14,.14,(3,3)) for _ in range(5)]
        pivots = np.array([[.8,.68,.63],[-.73,-.69,.70],[-.65,.76,-.71],[.71,-.66,-.73],[.13,.39,-.23]])
        pivots = pivots @ sensor(rng)[0] + rng.uniform(-.15,.15,(5,3))
        self.bias = np.array([p-m@p for m,p in zip(self.motion,pivots,strict=True)])
        self.other = rng.uniform(-.8,.8,(5,3))
        a,b = sensor(rng),sensor(rng)
        self.view = b if recipient and d.family in ("shared_sensor","changed_sensor") else a
        self.steps = 0

    def starts(self,stream,n):
        rng = np.random.default_rng([self.root,310 if self.recipient else 290,stream])
        x = rng.uniform(-1.12,1.12,(n,3))
        if self.hidden:
            x[:,2] = np.abs(x[:,2])
        return x

    def sense(self,x):
        if self.hidden:
            return [float(x[0]),float(x[1]),float(abs(x[2]))]
        w,b = self.view
        y = x @ w+b
        if self.warp:
            y = y + .30*np.tanh(1.45*y) + .085*np.roll(np.tanh(2*y),1)
        return y.tolist()

    def run(self,start,path,sign=1):
        x = np.array(start).copy()
        x[2] *= sign
        trace = [self.sense(x)]
        for j,a in enumerate(path):
            out = self.motion[a] @ x+self.bias[a]
            if self.changed:
                out += .50*np.tanh(2.2*np.roll(x,1)*x+self.other[a])
                if j==1 and path in (PATHS[1],PATHS[3]):
                    out[(a+1)%3] += .43*np.tanh(3*start[0])
            x = out
            trace.append(self.sense(x))
            self.steps += 1
        return trace


def lineage(d):
    return digest(["wdg-development-01c16-transfer-v1",d.root,d.family])
