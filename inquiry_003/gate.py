"""A fixed-look, per-world/per-policy exact test with predeclared error spending."""
from math import log

if __package__:
    from inquiry_002.evidence import exact_fit, fisher_two_sided, loss
else:
    from prior_evidence import exact_fit, fisher_two_sided, loss


def assess(theory, samples, gate, alpha):
    sizes = [len(side) for side in samples]
    n = min(sizes)
    result = {"verdict": "ABSTAIN", "reason": "UNREPRODUCED", "balanced_n": n,
              "available": sizes, "winner": None, "rejected": None, "ll_margin": None, "fisher_p": None}
    if n < gate["min_pairs"]:
        return result
    counts = [sum(side[:n]) for side in samples]
    gap = (counts[0] - counts[1]) / n
    proposals = theory["pair_probabilities"]
    fits = [[exact_fit(k, n, p) for k, p in zip(counts, candidate)] for candidate in proposals]
    means = [k / n for k in counts]
    scores = [-sum(loss(p, x) * n for p, x in zip(candidate, means)) for candidate in proposals]
    best = max(range(2), key=lambda k: scores[k])
    alt = 1 - best
    delta = proposals[best][0] - proposals[best][1]
    margin = scores[best] - scores[alt]
    value = fisher_two_sided(*counts, n)
    result.update(ones=counts, fits=fits, log_likelihood=scores, ll_margin=margin,
                  fisher_p=value, empirical_gap=gap)
    if value > alpha or abs(gap) < gate["empirical_gap"]:
        result["reason"] = "INSUFFICIENT_SEPARATION"
    elif abs(delta) < gate["model_gap"] or delta * gap <= 0:
        result["reason"] = "PREDICTED_CONTRAST_MISSES"
    elif min(fits[best]) < gate["fit"] or margin < gate["margin"]:
        result["reason"] = "NO_ADEQUATE_WINNER"
    elif best == 1 and min(fits[alt]) > gate["reject"]:
        result["reason"] = "FAVORITE_NOT_REFUTED"
    else:
        result.update(verdict="REVISE" if best else "APPROVE", reason="SCOPED_EVIDENCE",
                      winner=theory["pair"][best], rejected=theory["pair"][alt] if best else None)
    return result


def still_possible(samples, remaining_per_side, gate, alpha):
    top = min(len(side) + remaining_per_side for side in samples)
    for n in range(gate["min_pairs"], top + 1):
        lo = [sum(side[:n]) for side in samples]
        hi = [k + max(0, n - len(side)) for k, side in zip(lo, samples)]
        for a in range(lo[0], hi[0]+1):
            for b in range(lo[1], hi[1]+1):
                if abs(a - b) / n >= gate["empirical_gap"] and fisher_two_sided(a, b, n) <= alpha:
                    return True
    return False
