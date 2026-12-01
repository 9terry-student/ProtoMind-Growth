"""F015-O statistics helpers: per-unit paired differences with 95% t-intervals, Wilson intervals, labels."""
import numpy as np
from scipy.stats import t as tdist, binomtest


def tci(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float); n = len(x)
    if n < 2:
        return dict(n=n, mean=float(x.mean()) if n else None, lo=None, hi=None)
    m = float(x.mean()); se = float(x.std(ddof=1) / np.sqrt(n)); q = float(tdist.ppf(0.975, n - 1))
    return dict(n=n, mean=m, lo=m - q * se, hi=m + q * se)


def wilson(k, n):
    if n == 0:
        return dict(k=0, n=0, p=None, lo=None, hi=None)
    p = k / n; z = 1.96; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return dict(k=int(k), n=int(n), p=float(p), lo=float(c - h), hi=float(c + h))


def sign_test(a, b):
    """paired binary outcomes a, b: discordant counts and two-sided exact binomial p."""
    n10 = int(sum(1 for x, y in zip(a, b) if x and not y)); n01 = int(sum(1 for x, y in zip(a, b) if y and not x))
    p = binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1.0; return dict(a_only=n10, b_only=n01, p=float(p))


def label_lower_better(ci, margin=0.0):
    """for differences d = method - reference where LOWER is better."""
    if ci["hi"] is None:
        return "UNRESOLVED"
    if ci["hi"] < 0:
        return "SUPPORT"
    if ci["hi"] < margin:
        return "NONINFERIOR"
    if ci["lo"] > margin:
        return "INFERIOR"
    return "UNRESOLVED"


def label_higher_better(ci, margin=0.0):
    if ci["lo"] is None:
        return "UNRESOLVED"
    if ci["lo"] > 0:
        return "SUPPORT"
    if ci["lo"] > -margin:
        return "NONINFERIOR"
    if ci["hi"] < -margin:
        return "INFERIOR"
    return "UNRESOLVED"
