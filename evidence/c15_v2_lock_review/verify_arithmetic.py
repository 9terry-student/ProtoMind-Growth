"""Recompute both reviewers' examples with exact rational arithmetic."""
import hashlib
import json
from fractions import Fraction as Q
from pathlib import Path


def fit(h, y, penalty):
    columns = list(zip(*[(1, z, z*z) for z in h]))
    gram = [[sum(a*b for a, b in zip(x, z)) + penalty * (i == j)
             for j, z in enumerate(columns)] for i, x in enumerate(columns)]
    rhs = [sum(a*b for a, b in zip(x, y)) for x in columns]

    def det(a):
        return sum(a[0][i] * (a[1][(i+1)%3]*a[2][(i+2)%3]
                              - a[1][(i+2)%3]*a[2][(i+1)%3]) for i in range(3))

    return [det([[rhs[i] if j == k else gram[i][j] for j in range(3)]
                 for i in range(3)]) / det(gram) for k in range(3)]


def score(y, predictions):
    mean = Q(sum(y), len(y))
    sst = sum((v-mean)**2 for v in y)
    sse = sum((a-b)**2 for a, b in zip(y, predictions, strict=True))
    return {"SSE": sse, "SST": sst, "R2": 1 - Q(sse, sst)}


def effects(cells):
    a, b, c, d = cells
    return [c-a, d-b, b-a, d-c, d-b-c+a]


def main():
    ridge = {}
    for label, support, query in (("clean", [-1, 0, 1], [-2, 0, 2]),
                                   ("collapsed", [0]*3, [0]*3)):
        coefs = fit(support, [1, 0, 1], Q(1, 10**8))
        predicted = [coefs[0] + coefs[1]*h + coefs[2]*h*h for h in query]
        ridge[label] = {"coefficients": coefs, "predictions": predicted, **score([4, 0, 4], predicted)}
    normal, collapsed = (ridge[k]["R2"] for k in ("clean", "collapsed"))
    initial = [score([0, 1, 2], p) for p in ([1, 2, 2], [1, 1, 3], [0, 2, 2], [0, 1, 2])]
    followup = [effects(list(map(Q, row))) for row in (
        ["0.4", "0.5", "0.6", "0.8"], ["0.2", "0.4", "0.5", "0.6"])]
    assert effects([v["R2"] for v in initial]) == list(map(Q, ["0.5", "1", "0", "0.5", "0.5"]))
    assert followup == [list(map(Q, row)) for row in (
        ["0.2", "0.3", "0.1", "0.2", "0.1"], ["0.3", "0.2", "0.2", "0.1", "-0.1"])]
    assert abs(float(collapsed) - (-1.1250000025)) < 1e-13
    assert abs(float(normal - collapsed) - 2.1250000025) < 1e-13
    root = Path(__file__).resolve().parent.parent / "c15_v2_candidate"
    # Gram matrix for [1, v, v²], v = z/sqrt(2/3).
    condition = ((15 + 3*17**0.5) / (15 - 3*17**0.5))**0.5
    result = {
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(root.glob("REVIEW_*.md"))},
        "method": "stdlib Fraction, Cramer's rule; no executor or reviewer imports",
        "ridge": ridge, "rank": 3, "standardized_condition": condition,
        "clean_minus_collapsed": normal - collapsed,
        "ridge_paired_effects": effects([collapsed, collapsed, normal, normal]),
        "initial": {"scores": initial, "effects": effects([v["R2"] for v in initial])},
        "followup": {"effects": followup, "means": [sum(pair)/2 for pair in zip(*followup)]},
        "known_errata": ["followup collapsed R2", "followup reuse at I=1"],
    }
    print(json.dumps(result, indent=2, default=lambda x: {"exact": str(x), "decimal": float(x)}))


if __name__ == "__main__":
    main()
