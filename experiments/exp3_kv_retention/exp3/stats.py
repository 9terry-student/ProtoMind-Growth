"""Problem-weighted summaries. Rates are fractions; accuracy contrasts are pp."""

from collections import Counter, defaultdict

import numpy as np


_SEEDS = ("F42", "F17", "F123")
# Pairs reported as left-minus-right paired accuracy contrasts when both are present.
_CONTRASTS = (("C", "G"), ("C", "B"), ("CI", "C"), ("K", "C"), ("G", "B"), ("E", "C"), ("I", "A"),
              ("delete", "C"), ("rephase", "delete"), ("recompute", "rephase"), ("gold", "rephase"),
              ("question", "C"), ("HCI", "H"),
              *((f"graft:{g}", ref) for g in ("KV:", "K:", "V:", "V:early", "V:middle", "V:late", "KV:late")
                for ref in ("recompute", "rephase")))


def _number(value):
    return round(float(value), 6)


def _mean(values):
    return _number(np.mean(values)) if len(values) else None


def _paired(left, right):
    ids = [i for i in left if i in right]
    out = {"paired_n": len(ids), "delta_pp": None, "ci95_pp": None}
    if ids:
        delta = np.array([left[i] - right[i] for i in ids]) * 100
        # Resampling counts of identical problem differences is the same bootstrap.
        values, counts = np.unique(delta, return_counts=True)
        draws = np.random.default_rng(304).multinomial(len(ids), counts / len(ids), 2000)
        means = (draws @ values) / len(ids)
        out.update(delta_pp=_mean(delta),
                   ci95_pp=[_number(x) for x in np.percentile(means, [2.5, 97.5])])
    return out


def _condition(rows, scores, baseline):
    retained = [score for i, score in scores.items() if baseline.get(i)]
    data = list(rows.values())
    out = {
        "n": len(data),
        "correct_n": sum(scores.values()),
        "accuracy": _mean(list(scores.values())),
        "failures": dict(Counter(str(r["failure"]) for r in data if r["failure"])),
        "baseline_correct_n": len(retained),
        "retained_n": sum(retained),
        "retention": _mean(retained),
        **_paired(scores, baseline),
    }
    for key in ("steps_ok", "n_steps", "kept", "total", "generated", "effective_forwards", "visible_bytes"):
        values = [r[key] for r in data if r.get(key) is not None]
        out[key] = _mean(values)
    for name, numerator, denominator in (("step_rate", "steps_ok", "n_steps"),
                                         ("kept_rate", "kept", "total")):
        rates = [r[numerator] / r[denominator] for r in data if r[denominator]]
        out[name], out[name + "_n"] = _mean(rates), len(rates)
    for key in ("next_ok", "answer_logp", "cf_hit", "consumed"):
        present = [r[key] for r in data if r.get(key) is not None]
        finite = [v for v in present if np.isfinite(v)]
        out[key], out[key + "_n"] = _mean(finite), len(finite)
        # Rows written by the engine carry non-finite scores as None plus a flag.
        nonfinite = len(present) - len(finite) + sum(bool(r.get(key + "_nonfinite")) for r in data)
        if nonfinite:
            out[key + "_nonfinite"] = nonfinite
    return out


def _stratum(groups):
    scores = {c: {i: int(r["correct"]) for i, r in rows.items()}
              for c, rows in groups.items()}
    baseline = scores.get("A", {})
    out = {c: _condition(rows, scores[c], baseline) for c, rows in groups.items()}
    for left, right in _CONTRASTS:
        if left in scores and right in scores:
            out[f"{left}-{right}"] = _paired(scores[left], scores[right])
    if all(seed in scores for seed in _SEEDS):
        ids = [i for i in scores[_SEEDS[0]] if all(i in scores[s] for s in _SEEDS)]
        means = {i: sum(scores[s][i] for s in _SEEDS) / len(_SEEDS) for i in ids}
        seed_counts = {s: sum(scores[s][i] for i in ids) for s in _SEEDS}
        out["mean(F)"] = {
            "n": len(ids), "accuracy": _mean(list(means.values())),
            "seed_accuracy": {s: _number(n / len(ids)) if ids else None
                              for s, n in seed_counts.items()},
            "seed_sd_pp": _number(100 * np.std(list(seed_counts.values()), ddof=1) / len(ids))
                          if ids else None,
            **_paired(means, baseline),
        }
        if "C" in scores:
            out["C-mean(F)"] = _paired(scores["C"], means)
    return out


def summarize(rows):
    """Return suite -> split -> all / intervened / level / relation:<value> -> condition.

    "intervened" pools every level except L1, which has no completed step to intervene on."""
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        strata = ["all", row["level"]]
        if row["level"] != "L1":
            strata.append("intervened")
        if row.get("relation") is not None:
            strata.append(f"relation:{row['relation']}")
        for name in strata:
            group = grouped[row["suite"], row["split"], name][row["condition"]]
            if row["id"] in group:
                raise ValueError("Duplicate problem and condition within suite/split")
            group[row["id"]] = row
    result = {}
    for (suite, split, name), groups in grouped.items():
        result.setdefault(suite, {}).setdefault(split, {})[name] = _stratum(groups)
    return result
