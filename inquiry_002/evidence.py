"""Predeclared repeated-evidence gate over two independently set conditions."""
from math import comb, log, log1p


def binomial_mass(k, n, p):
    return comb(n, k) * p**k * (1 - p)**(n - k)


def exact_fit(k, n, p):
    observed = binomial_mass(k, n, p)
    return min(1.0, sum(binomial_mass(i, n, p) for i in range(n + 1)
                        if binomial_mass(i, n, p) <= observed + 1e-12))


def fisher_two_sided(a, b, n):
    total = a + b
    possibilities = range(max(0, total - n), min(n, total) + 1)
    observed = comb(n, a) * comb(n, b)
    return sum(comb(n, i) * comb(n, total - i) for i in possibilities
               if comb(n, i) * comb(n, total - i) <= observed) / comb(2 * n, total)


def loss(p, y):
    return -y * log(p) - (1 - y) * log1p(-p)


def assess(plan, outcomes, gate):
    rows = [[row for row in outcomes if row["condition"] == i] for i in range(2)]
    n = gate["n_per_condition"]
    counts = [{"attempted": len(group), "matched": sum(row["matched"] for row in group),
               "ones_matched": sum(row["bit"] for row in group if row["matched"])}
              for group in rows]
    report = {"verdict": "ABSTAIN", "reason": None, "counts": counts,
              "winner": None, "rejected": None, "ll_delta": None, "p_separation": None}
    if any(st["matched"] != n for st in counts):
        report["reason"] = "UNREPRODUCIBLE_CONDITION"
        return report
    a, b = (st["ones_matched"] for st in counts)
    gap = (a - b) / n
    contrast = plan["predictions"]
    p_values = [[exact_fit(k, n, p) for k, p in zip((a, b), row)] for row in contrast]
    scores = [-sum(loss(p, k/n) * n for k, p in zip((a, b), row)) for row in contrast]
    winner = max(range(2), key=lambda i: scores[i])
    loser = 1 - winner
    margin = scores[winner] - scores[loser]
    measured = fisher_two_sided(a, b, n)
    expected_gap = contrast[winner][0] - contrast[winner][1]
    report.update(p_separation=measured, empirical_gap=gap, fit_p=p_values,
                  frozen_log_likelihoods=scores, ll_delta=margin)
    if measured > gate["separation_p_max"] or abs(gap) < gate["observed_gap_min"]:
        report["reason"] = "INSUFFICIENT_SEPARATION"
    elif abs(expected_gap) < gate["predictive_gap_min"] or gap * expected_gap <= 0:
        report["reason"] = "PREDICTED_CONTRAST_MISSES"
    elif margin < gate["log_likelihood_margin_min"] or min(p_values[winner]) < gate["winner_fit_p_min"]:
        report["reason"] = "NO_ADEQUATE_DISTINCT_WINNER"
    elif winner == 1 and min(p_values[loser]) > gate["loser_reject_p_max"]:
        report["reason"] = "PREVIOUS_FAVORITE_NOT_REFUTED"
    else:
        report.update(verdict="REVISE" if winner else "APPROVE", reason="SCOPED_EVIDENCE",
                      winner=plan["models"][winner],
                      rejected=plan["models"][loser] if winner else None)
    return report
