"""Numeric-only exhaustive feedback planning. No evaluator imports."""
from itertools import product
import numpy as np
from track_b_origin.representation import advance

def choose(learner,history,horizon,axis,goal,source=-1):
    seq=np.asarray(list(product(range(5),repeat=horizon)),dtype=np.int64)
    h=np.repeat(history[None],len(seq),axis=0);s=np.full(len(seq),source)
    for a in seq.T:
        pred,s=learner.predict(h,a,s,planning=True);h=advance(h,a,pred)
    return int(seq[int(np.argmin(np.abs(pred[:,axis]-goal))),0])
