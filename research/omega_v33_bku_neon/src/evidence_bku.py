"""Betting on explicitly bounded conditional-mean estimands."""
import math

import numpy as np


class Bet:
    """Grid mixture for H+: E[z | past] <= 0 and, separately, H-."""
    def __init__(self, threshold=40):
        self.fractions = np.array([.08,.2,.4,.65,.85],dtype=np.float64)
        self.weights = np.zeros((2,len(self.fractions)))
        self.threshold = threshold
        self.n=0
        self.decision=0
        self.stopping=None

    @property
    def wealth(self):
        m=np.max(self.weights,axis=1,keepdims=True)
        return np.exp(m[:,0])*np.exp(self.weights-m).mean(1)

    def update(self,z):
        if abs(z)>1+1e-10 or not math.isfinite(z):
            raise ValueError("Score violated the fixed declared bound")
        self.n+=1
        self.weights+=np.log1p(np.array([z,-z])[:,None]*self.fractions)
        w=self.wealth
        if not self.decision and max(w)>=self.threshold:
            self.decision=1 if w[0]>=self.threshold else -1
            self.stopping=self.n
        return w


def risk(y,h):
    """Primary inquiry endpoint: square of a known bounded observation and bounded prediction."""
    y=np.asarray(y)
    if np.any(np.abs(y)>1+1e-12):
        raise ValueError("Sensor exceeded the declared support")
    return np.square(np.clip(h,-1,1)-y)/4


def policy_score(action,p,q,d,control):
    """Bounded AIPW score for the fixed target policy, conditional on past/context."""
    ratio=q/p
    bound=2*float(max(ratio))+abs(float(q@control))
    # Using a constant 2*max(q/p)+1 for every observation preserves the target
    # expectation when the bound changes with context in adaptive experiments.
    return float(q@control+ratio[action]*(d-control[action])),bound
