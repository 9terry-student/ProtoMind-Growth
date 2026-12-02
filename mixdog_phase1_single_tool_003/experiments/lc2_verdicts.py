"""Pure LC2 preregistration adjudication and descriptive statistics."""

from collections import Counter
from math import isfinite, log

from mixdog_phase1_single_tool_003.core.lc2 import STRUCTURE_STATES
from mixdog_phase1_single_tool_003.eval.lc2_eval import mean_ci, rate_ci
from mixdog_phase1_single_tool_003.eval.lc2_worlds import ABELIAN, CONFIRMATION_WORLD, IDENTIFIED_EVAL_WORLDS, WORLD_KEYS

DEV_ROOTS = tuple(range(2300301, 2300325))
SMOKE_ROOT = 2300325
I8 = "SOW8i_s001"
I = tuple(w for w in WORLD_KEYS if w in IDENTIFIED_EVAL_WORLDS and w != I8)
A = tuple(w for w in WORLD_KEYS if w in ABELIAN)
A_HI = "SOW6_abelian_s008"
A_S001 = tuple(w for w in A if w != A_HI)
AFFINE = (*I, I8, *A)
N = ("SOW5_k1_s001", "SOW5_k4_s001")
HIGH_NOISE = ("SOW1_s008", "SOW6_abelian_s008")
G = "SOW4_s001"
BASELINES = ("LC_P1ST002", "LC2_CLOSED", "B2", "ACOR_V3", "DIRECT_KERNEL")
PREDICTION_METRICS = ("k5_nmse", "k8_nmse", "ood_k5_nmse")
MARGIN = log(1.25)
S, F, U = "SUPPORTED", "NOT_SUPPORTED", "INCONCLUSIVE"


def _index(results):
    manifest = results["run"]
    planned = tuple(manifest["roots"])
    if manifest["mode"] == "dev" and planned != DEV_ROOTS:
        raise ValueError("DEV results do not name the exact preregistered roots")
    if manifest["mode"] == "smoke" and planned != (SMOKE_ROOT,):
        raise ValueError("Smoke results do not name the preregistered smoke root")
    rows = {r["root"]: r for r in results["roots"]}
    if len(rows) != len(results["roots"]) or not rows.keys() <= set(planned):
        raise ValueError("Results contain duplicate or unplanned roots")
    return planned, rows


def _arms(index, worlds, arm="LC2"):
    roots, rows = index
    return [rows.get(root, {}).get("worlds", {}).get(w, {}).get("arms", {}).get(arm)
            for w in worlds for root in roots]


def _translation(row):
    if row is None or row["status"] in ("ABSTAIN", "UNAVAILABLE", "UNRESOLVED"):
        return None
    value = (row.get("diagnostics", {}).get("translation") or {}).get("accepted")
    return value if type(value) is bool else None


def _metric(row, name):
    return None if row is None else row.get("metrics", {}).get(name)


def _counts(cells):
    return {"planned": len(cells), "missing": cells.count(None),
            "abstain": sum(c["status"] == "ABSTAIN" for c in cells if c is not None),
            "unavailable": sum(c["status"] == "UNAVAILABLE" for c in cells if c is not None)}


def _is_unresolved(row):
    return row is not None and row["status"] not in ("ABSTAIN", "UNAVAILABLE") and _translation(row) is None


def _translation_counts(cells):
    return {**_counts(cells), "unresolved": sum(_is_unresolved(c) for c in cells)}


def _translation_counts_per_world(index, worlds):
    counts = {w: _translation_counts(_arms(index, (w,))) for w in worlds}
    return {w: {k: c[k] for k in ("abstain", "unavailable", "unresolved")} for w, c in counts.items()}


def _translation_evidence(cells):
    counts = _translation_counts(cells)
    verdicts = [_translation(c) for c in cells]
    resolved = [c is not None for c in verdicts]
    eligible = [c is not None and c["status"] != "ABSTAIN" for c in cells]
    return {
        **counts,
        "resolution_observed_including_abstain": rate_ci(
            [v if c is not None else None for c, v in zip(cells, resolved, strict=True)]),
        "resolution_observed_excluding_abstain": rate_ci(
            [v if e else None for e, v in zip(eligible, resolved, strict=True)]),
        "not_rejected": rate_ci(verdicts),
        "rejected": rate_ci([None if v is None else not v for v in verdicts]),
    }


def _structure_evidence(cells, *, exclude_untested):
    categories = (*STRUCTURE_STATES, "ABSTAIN", "UNAVAILABLE", "UNRESOLVED")
    untested = ("ABSTAIN", "UNAVAILABLE") if exclude_untested else ()
    eligible = [c["status"] if c is not None and c["status"] not in untested else None for c in cells]
    return {**_counts(cells), "statuses": {label: rate_ci([None if s is None else s == label for s in eligible])
                                         for label in categories}}


def _rate_verdict(ci, boundary, *, upper, missing):
    if missing or not ci["n_valid"]:
        return U
    if upper:
        return S if ci["hi"] <= boundary else F if ci["lo"] > boundary else U
    return S if ci["lo"] >= boundary else F if ci["hi"] < boundary else U


def _is_positive(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def _log_pairs(candidate, baseline, metric, *, require_all=False):
    a, b = ([_metric(row, metric) for row in cells] for cells in (candidate, baseline))
    values = [log(x/y) if _is_positive(x) and _is_positive(y) else None for x, y in zip(a, b, strict=True)]
    valid = [v for v in values if v is not None]
    if not valid or (require_all and len(valid) != len(values)):
        return {"n_valid": len(valid), "n_total": len(values), "mean": None, "lo": None, "hi": None}
    center = valid[0]
    result = mean_ci([None if v is None else v-center for v in values])
    for k in ("mean", "lo", "hi"):
        result[k] += center
    return result


def _ni(interval):
    if interval["hi"] is None:
        return "UNDECIDED"
    if interval["hi"] < MARGIN:
        return "NONINFERIOR"
    if interval["lo"] > MARGIN:
        return "INFERIOR"
    return "UNDECIDED"


def _withdrawal(cells, roots):
    rejected = []
    for root, row in zip(roots, cells, strict=True):
        if row is None or row["status"] != "STRUCTURE_REJECTED":
            continue
        d = row["diagnostics"]
        withdrawn = ("slope_claims" in d and d["slope_claims"] is None
                     and d.get("coordinate_claim") is None and d.get("coordinate_claims") is None
                     and _metric(row, "claim_emitted") is False)
        rejected.append({"root": root, "claims_withdrawn": withdrawn, "predictor_kind": d.get("prediction_kind")})
    return {"all_withdrawn": all(r["claims_withdrawn"] for r in rejected) if rejected else None,
            "predictor_kinds": dict(Counter(r["predictor_kind"] or "NOT_RECORDED" for r in rejected)),
            "rejected_runs": rejected}


def _contains_one(claim):
    lo, hi = claim.get("lo"), claim.get("hi")
    lo_ok = type(lo) in (int, float) and isfinite(lo) and lo <= 1.0
    hi_ok = hi is None or (type(hi) in (int, float) and isfinite(hi) and hi >= 1.0)
    return lo_ok and hi_ok


def _unresolved_check(index, worlds):
    roots, rows = index
    per_world = {}
    runs = []
    for world in worlds:
        count = 0
        for root in roots:
            row = rows.get(root, {}).get("worlds", {}).get(world, {}).get("arms", {}).get("LC2")
            if not _is_unresolved(row):
                continue
            count += 1
            claims = row.get("diagnostics", {}).get("slope_claims")
            if isinstance(claims, list) and claims:
                contains_one = all(_contains_one(c) for c in claims)
                flagged = all(c.get("translation_reference_unresolved") is True for c in claims)
            elif isinstance(claims, list):
                contains_one = False
                flagged = False
            else:
                contains_one = None
                flagged = None
            runs.append({
                "world": world, "root": root, "status": row["status"],
                "claim_emitted": _metric(row, "claim_emitted"),
                "contains_one": contains_one, "flagged": flagged,
            })
        per_world[world] = count
    checked = [r for r in runs if r["contains_one"] is not None]
    return {
        "per_world": per_world,
        "total": len(runs),
        "all_emitted_contain_one": all(r["contains_one"] for r in checked) if checked else None,
        "all_emitted_flagged": all(r["flagged"] for r in checked) if checked else None,
        "unresolved_runs": runs,
    }


def adjudicate(results):
    """Return H1–H5 with evidence and descriptive H1-hi, never confirmatory for smoke."""
    index = _index(results)
    a_s001 = _translation_evidence(_arms(index, A_S001))
    a_hi = _translation_evidence(_arms(index, (A_HI,)))
    h1_unresolved = _unresolved_check(index, A_S001)
    h1_hi_unresolved = _unresolved_check(index, (A_HI,))
    i = _translation_evidence(_arms(index, I))
    affine = _arms(index, AFFINE)
    structure = _structure_evidence(affine, exclude_untested=True)
    structure["structure_fit_nonconvergence_count"] = sum(
        row is not None and row["status"] == "STRUCTURE_INCONCLUSIVE"
        and row.get("diagnostics", {}).get("reason") == "structure_fit_nonconvergence" for row in affine
    )
    target = _arms(index, (CONFIRMATION_WORLD,))
    s9 = _structure_evidence(target, exclude_untested=False)
    rejected = s9["statuses"]["STRUCTURE_REJECTED"]["k"]
    prediction = {}
    for world in AFFINE:
        interval = _log_pairs(_arms(index, (world,)), _arms(index, (world,), "LC_P1ST002"),
                              "k5_nmse", require_all=True)
        prediction[world] = {**interval, "assessment": _ni(interval)}
    assessments = {w["assessment"] for w in prediction.values()}
    output = {
        "H1": {**a_s001, "worlds": list(A_S001), "counts_per_world": _translation_counts_per_world(index, A_S001),
               "unresolved_check": h1_unresolved,
               "verdict": _rate_verdict(a_s001["not_rejected"], 0.85, upper=False, missing=a_s001["missing"])},
        "H1_hi": {**a_hi, "world": A_HI,
                  "counts": {"not_rejected": a_hi["not_rejected"]["k"], "rejected": a_hi["rejected"]["k"],
                             "unresolved": a_hi["unresolved"], "abstain": a_hi["abstain"],
                             "unavailable": a_hi["unavailable"], "missing": a_hi["missing"]},
                  "counts_per_world": _translation_counts_per_world(index, (A_HI,)),
                  "unresolved_check": h1_hi_unresolved},
        "H2": {**i, "counts_per_world": _translation_counts_per_world(index, I),
               "verdict": _rate_verdict(i["rejected"], 0.90, upper=False, missing=i["missing"])},
        "H3": {**structure, "verdict": _rate_verdict(structure["statuses"]["STRUCTURE_REJECTED"], 0.05,
                                                   upper=True, missing=structure["missing"])},
        "H4": {**s9, "reject_count_threshold": 17, "verdict": U if s9["missing"] else S if rejected >= 17 else F,
               "withdrawal_check": _withdrawal(target, index[0])},
        "H5": {"per_world": prediction, "margin": MARGIN,
               "verdict": F if "INFERIOR" in assessments else S if assessments == {"NONINFERIOR"} else U},
    }
    if results["run"]["mode"] != "dev":
        for key in ("H1", "H2", "H3", "H4", "H5"):
            output[key]["verdict"] = U
            output[key]["reason"] = "NON_REPORTING"
        for w in prediction.values():
            w["assessment"] = "DESCRIPTIVE_ONLY"
    return output


def _intervals(cells):
    counts = _counts(cells)
    emitted = [c if _metric(c, "claim_emitted") is True else None for c in cells]
    return {
        **counts,
        "scope": "conditional_on_learned_measurement",
        "claim_emission": rate_ci([None if c is None else e is not None
                                   for c, e in zip(cells, emitted, strict=True)]),
        "canonical_coverage_descriptive": mean_ci([_metric(c, "canonical_slope_coverage_descriptive") for c in emitted]),
        "joint_canonical_coverage_descriptive": rate_ci(
            [_metric(c, "canonical_slope_coverage_descriptive_joint") for c in emitted]),
        "reported_interval_width": mean_ci([_metric(c, "reported_interval_width") for c in emitted]),
        "profile_only_given_claim": rate_ci([_metric(c, "profile_only") for c in emitted]),
        "censored_fraction_given_claim": mean_ci([_metric(c, "censored_fraction") for c in emitted]),
        "any_censored_given_claim": rate_ci([_metric(c, "any_censored") for c in emitted]),
        "profile_nonconvergence": rate_ci([_metric(c, "profile_nonconvergence") for c in cells]),
        "profile_nonconvergence_stops": sum(_metric(c, "profile_nonconvergence_stops") or 0 for c in cells),
    }


def _descriptive_world(index, world):
    names = ("LC2", *BASELINES)
    cells = {arm: _arms(index, (world,), arm) for arm in names}
    lc2 = cells["LC2"]
    components = [c.get("diagnostics", {}).get("component_cpu_seconds", {}) if c else {} for c in lc2]
    component_names = sorted({key for part in components for key in part})
    return {
        "translation": _translation_evidence(lc2),
        "structure": _structure_evidence(lc2, exclude_untested=False),
        "intervals": _intervals(lc2) if world in (*I, I8) else None,
        "prediction": {arm: {k: mean_ci([_metric(row, k) for row in rows]) for k in PREDICTION_METRICS}
                       for arm, rows in cells.items()},
        "lc2_vs_baseline_log_ratios": {
            arm: {k: _log_pairs(lc2, cells[arm], k) for k in PREDICTION_METRICS} for arm in BASELINES},
        "fit_cpu_seconds": {arm: mean_ci([row["fit"]["cpu_seconds"] if row and "fit" in row else None for row in rows])
                            for arm, rows in cells.items()},
        "lc2_component_cpu_seconds": {name: mean_ci([part.get(name) for part in components]) for name in component_names},
    }


def descriptive_tables(results):
    """Section 6 tables. None denotes an inapplicable or unavailable observation."""
    index = _index(results)
    worlds = {w: _descriptive_world(index, w) for w in (*WORLD_KEYS, CONFIRMATION_WORLD)}
    return {
        "type_2a_resolution": {**_translation_evidence(_arms(index, A)), "descriptive_lower_bound_target": 0.60,
                               "unresolved_per_world": _unresolved_check(index, A)["per_world"]},
        "h1_hi_sow6_s008": {**_translation_evidence(_arms(index, (A_HI,))), "world": A_HI,
                            "unresolved_check": _unresolved_check(index, (A_HI,))},
        "identified_interval_tables": {w: worlds[w]["intervals"] for w in I},
        "sow8i_translation": {**worlds[I8]["translation"],
                              "false_acceptance_count": worlds[I8]["translation"]["not_rejected"]["k"]},
        "sow5_structure": {w: worlds[w]["structure"] for w in N},
        "high_noise": {w: worlds[w] for w in HIGH_NOISE},
        "sow4_abstain": worlds[G]["structure"]["statuses"]["ABSTAIN"],
        "worlds": worlds,
        "root_cpu_seconds": mean_ci([index[1].get(root, {}).get("cpu_seconds") for root in index[0]]),
    }
