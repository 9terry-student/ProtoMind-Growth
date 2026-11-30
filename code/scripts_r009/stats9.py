"""R009 statistics (copied from NOUS_ARCHITECTURE_PRERESEARCH_001 preresearch_001/code/common.py @7de72e4; R008 labels,
INFERIOR (lo > 1) checked before NONINFERIOR as in kcloom.common.verdict)."""
import numpy as np
from math import sqrt
TC = {5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262, 12: 2.201, 15: 2.145, 16: 2.131, 20: 2.093, 24: 2.069, 30: 2.045, 40: 2.023}


def tci(logratios):
    x = np.asarray(logratios, float); n = len(x)
    mu, sd = x.mean(), (x.std(ddof=1) if n > 1 else 0.0); h = TC.get(n, 2.0) * sd / sqrt(n) if n > 1 else 0.0
    return {"n": n, "ratio": float(np.exp(mu)), "lo": float(np.exp(mu - h)), "hi": float(np.exp(mu + h)), "wins": int((x < 0).sum())}


def label(c):
    if c["ratio"] <= 0.8 and c["hi"] < 1: return "SUPPORT"
    if c["hi"] < 1: return "SUPERIOR_SMALL"
    if c["lo"] > 1: return "INFERIOR"
    if c["hi"] < 1.10: return "NONINFERIOR"
    return "UNRESOLVED"


def comp(a, b):
    c = tci(np.log(np.asarray(a)) - np.log(np.asarray(b))); c["label"] = label(c); return c


def fmt(c):
    return f"{c['ratio']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}] {c['wins']}/{c['n']} {c['label']}"
