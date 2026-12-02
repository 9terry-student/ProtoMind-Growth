from math import log

import numpy as np
import pytest
from scipy.stats import beta

from mixdog_phase1_single_tool_003.eval.lc2_worlds import CONFIRMATION_WORLD, WORLD_KEYS
from mixdog_phase1_single_tool_003.experiments.lc2_verdicts import (
    A_HI, A_S001, AFFINE, BASELINES, DEV_ROOTS, G, HIGH_NOISE, I, I8, MARGIN, N, SMOKE_ROOT,
    adjudicate, descriptive_tables,
)

ALL_WORLDS = (*WORLD_KEYS, CONFIRMATION_WORLD)
FROZEN_ARMS = ("LC2", *BASELINES)


def _lc2_arm(
    *,
    status="STRUCTURE_WITHIN_TOLERANCE_IN_CLASS",
    trans_accepted=True,
    k5_nmse=0.10,
    slope_claims=None,
    claim_emitted=True,
    prediction_kind="affine",
    cpu=1.0,
):
    if status in ("ABSTAIN", "UNAVAILABLE"):
        trans = None
        claims = None
        emitted = False
    elif status == "STRUCTURE_REJECTED":
        trans = {"accepted": trans_accepted}
        claims = slope_claims
        emitted = claim_emitted if slope_claims is not None else False
    else:
        trans = {"accepted": trans_accepted}
        if slope_claims is None and claim_emitted:
            claims = [{"action": 0, "lo": 0.9, "hi": 1.1, "lower_censored": False, "upper_censored": False}]
            if trans_accepted is None:
                claims[0]["translation_reference_unresolved"] = True
        else:
            claims = slope_claims
        emitted = bool(claims) and claim_emitted
    metrics = {
        "claim_emitted": emitted,
        "k5_nmse": k5_nmse,
        "k8_nmse": k5_nmse * 1.1,
        "ood_k5_nmse": k5_nmse * 1.2,
    }
    if status == "UNAVAILABLE":
        metrics = {"claim_emitted": False}
    elif emitted:
        metrics.update(
            canonical_slope_coverage_descriptive=1.0,
            canonical_slope_coverage_descriptive_joint=True,
            reported_interval_width=0.2,
            profile_only=False,
            censored_fraction=0.0,
            any_censored=False,
        )
    return {
        "status": status,
        "fit": {"cpu_seconds": cpu},
        "diagnostics": {
            "translation": trans,
            "slope_claims": claims,
            "prediction_kind": prediction_kind,
            "component_cpu_seconds": {"measurement": 0.2, "selection": 0.3, "profile": 0.5},
        },
        "metrics": metrics,
    }


def _baseline_arm(k5_nmse=0.10, cpu=0.5):
    return {
        "status": "APPROVED",
        "fit": {"cpu_seconds": cpu},
        "diagnostics": {},
        "metrics": {"k5_nmse": k5_nmse, "k8_nmse": k5_nmse * 1.1, "ood_k5_nmse": k5_nmse * 1.2},
    }


def _make_results(*, mode="dev", roots=None):
    planned = list(DEV_ROOTS if mode == "dev" else [SMOKE_ROOT])
    actual_roots = planned if roots is None else list(roots)
    root_rows = []
    for root in actual_roots:
        worlds = {}
        for w in ALL_WORLDS:
            if w in A_S001 or w == A_HI:
                lc2 = _lc2_arm(trans_accepted=True)
            elif w in I or w == I8:
                lc2 = _lc2_arm(trans_accepted=False)
            elif w == CONFIRMATION_WORLD:
                lc2 = _lc2_arm(status="STRUCTURE_REJECTED", trans_accepted=False, slope_claims=None, claim_emitted=False)
            elif w == G:
                lc2 = _lc2_arm(status="ABSTAIN")
            else:
                lc2 = _lc2_arm(trans_accepted=False)
            arms = {"LC2": lc2, **{arm: _baseline_arm() for arm in BASELINES}}
            worlds[w] = {"arms": arms}
        root_rows.append({"root": root, "worlds": worlds, "cpu_seconds": 100.0})
    return {"run": {"mode": mode, "roots": planned}, "roots": root_rows}


def _set_lc2(results, world, idx, **kwargs):
    results["roots"][idx]["worlds"][world]["arms"]["LC2"] = _lc2_arm(**kwargs)


def test_index_rejects_unplanned_duplicate_or_mismatched_roots():
    bad = _make_results()
    bad["run"]["roots"] = list(DEV_ROOTS[:-1])
    with pytest.raises(ValueError, match="preregistered roots"):
        adjudicate(bad)

    dup = _make_results()
    dup["roots"].append(dup["roots"][0])
    with pytest.raises(ValueError, match="duplicate or unplanned"):
        adjudicate(dup)

    smoke_bad = _make_results(mode="smoke")
    smoke_bad["run"]["roots"] = [2300301]
    with pytest.raises(ValueError, match="smoke root"):
        adjudicate(smoke_bad)


def test_h1_splits_sigma001_from_h1_hi_and_checks_cp_boundaries():
    assert set(A_S001) == {"SOW6_abelian_s001", "SOW7_abelian_s001", "SOW8_abelian_s001", "SOW6t_tanh_s001", "SOW6inc_s001"}
    assert A_HI == "SOW6_abelian_s008"

    # Exactly 110/120 -> SUPPORTED; 109/120 -> INCONCLUSIVE (even if SOW6_s008 is 0/24).
    res = _make_results()
    for i in range(24):
        _set_lc2(res, A_HI, i, trans_accepted=False)
    for idx in range(10):
        _set_lc2(res, A_S001[0], idx, trans_accepted=False)
    out = adjudicate(res)
    assert out["H1"]["not_rejected"]["k"] == 110
    assert out["H1"]["not_rejected"]["n_valid"] == 120
    assert out["H1"]["not_rejected"]["lo"] == pytest.approx(beta.ppf(0.025, 110, 11))
    assert out["H1"]["verdict"] == "SUPPORTED"
    assert "verdict" not in out["H1_hi"]
    assert out["H1_hi"]["counts"] == {
        "not_rejected": 0, "rejected": 24, "unresolved": 0, "abstain": 0, "unavailable": 0, "missing": 0,
    }
    assert out["H1_hi"]["not_rejected"]["hi"] == pytest.approx(beta.ppf(0.975, 1, 24))

    _set_lc2(res, A_S001[0], 10, trans_accepted=False)
    out_109 = adjudicate(res)
    assert out_109["H1"]["not_rejected"]["k"] == 109
    assert out_109["H1"]["verdict"] == "INCONCLUSIVE"

    # 94/120 -> INCONCLUSIVE; 93/120 -> NOT_SUPPORTED.
    for idx in range(11, 24):
        _set_lc2(res, A_S001[0], idx, trans_accepted=False)
    for idx in range(2):
        _set_lc2(res, A_S001[1], idx, trans_accepted=False)
    assert adjudicate(res)["H1"]["not_rejected"]["k"] == 94
    assert adjudicate(res)["H1"]["verdict"] == "INCONCLUSIVE"

    _set_lc2(res, A_S001[1], 2, trans_accepted=False)
    out_93 = adjudicate(res)
    assert out_93["H1"]["not_rejected"]["k"] == 93
    assert out_93["H1"]["verdict"] == "NOT_SUPPORTED"


def test_h1_excludes_abstain_and_unresolved_and_mechanically_checks_unresolved_intervals():
    res = _make_results()
    for idx in range(10):
        _set_lc2(res, A_S001[0], idx, status="ABSTAIN")
    for idx in range(10, 15):
        _set_lc2(res, A_S001[0], idx, trans_accepted=None)
    for idx in range(3):
        _set_lc2(res, A_S001[2], idx, status="UNAVAILABLE")
    _set_lc2(res, A_HI, 0, trans_accepted=None)
    _set_lc2(res, A_HI, 1, status="UNAVAILABLE")
    _set_lc2(res, A_HI, 2, status="ABSTAIN")
    _set_lc2(res, I[0], 0, trans_accepted=None)
    _set_lc2(res, I[0], 1, status="UNAVAILABLE")
    _set_lc2(res, I[0], 2, status="ABSTAIN")

    out = adjudicate(res)
    assert out["H1"]["abstain"] == 10
    assert out["H1"]["unavailable"] == 3
    assert out["H1"]["unresolved"] == 5
    assert out["H1"]["not_rejected"]["n_valid"] == 102
    assert out["H1"]["not_rejected"]["k"] == 102
    assert out["H1"]["counts_per_world"][A_S001[0]] == {"abstain": 10, "unavailable": 0, "unresolved": 5}
    assert out["H1"]["counts_per_world"][A_S001[2]] == {"abstain": 0, "unavailable": 3, "unresolved": 0}
    assert out["H1"]["unresolved_check"]["total"] == 5
    assert out["H1"]["unresolved_check"]["all_emitted_contain_one"] is True
    assert out["H1"]["unresolved_check"]["all_emitted_flagged"] is True
    assert out["H1_hi"]["counts_per_world"] == {A_HI: {"abstain": 1, "unavailable": 1, "unresolved": 1}}
    assert out["H1_hi"]["not_rejected"]["n_valid"] == 21
    assert out["H1_hi"]["unresolved_check"]["all_emitted_contain_one"] is True
    assert out["H2"]["counts_per_world"][I[0]] == {"abstain": 1, "unavailable": 1, "unresolved": 1}
    assert out["H2"]["rejected"]["n_valid"] == 93

    # Break one UNRESOLVED interval so it excludes 1.
    _set_lc2(
        res, A_S001[0], 10, trans_accepted=None,
        slope_claims=[{"action": 0, "lo": 1.1, "hi": 1.4, "translation_reference_unresolved": True}],
    )
    broken = adjudicate(res)
    assert broken["H1"]["unresolved_check"]["all_emitted_contain_one"] is False


def test_h2_boundaries_and_sow8i_exclusion():
    res = _make_results()
    # SOW8i false acceptances must not affect H2.
    for i in range(24):
        _set_lc2(res, I8, i, trans_accepted=True)

    # 93/96 -> SUPPORTED; 92/96 -> INCONCLUSIVE.
    for idx in range(3):
        _set_lc2(res, I[0], idx, trans_accepted=True)
    assert adjudicate(res)["H2"]["rejected"]["k"] == 93
    assert adjudicate(res)["H2"]["verdict"] == "SUPPORTED"

    _set_lc2(res, I[0], 3, trans_accepted=True)
    assert adjudicate(res)["H2"]["rejected"]["k"] == 92
    assert adjudicate(res)["H2"]["verdict"] == "INCONCLUSIVE"

    # 80/96 -> INCONCLUSIVE; 79/96 -> NOT_SUPPORTED.
    for idx in range(4, 16):
        _set_lc2(res, I[0], idx, trans_accepted=True)
    assert adjudicate(res)["H2"]["rejected"]["k"] == 80
    assert adjudicate(res)["H2"]["verdict"] == "INCONCLUSIVE"

    _set_lc2(res, I[0], 16, trans_accepted=True)
    assert adjudicate(res)["H2"]["rejected"]["k"] == 79
    assert adjudicate(res)["H2"]["verdict"] == "NOT_SUPPORTED"


def test_h3_boundaries_and_abstain_exclusion():
    res = _make_results()
    # 6/264 -> SUPPORTED; 7/264 -> INCONCLUSIVE.
    for idx in range(6):
        _set_lc2(res, AFFINE[0], idx, status="STRUCTURE_REJECTED", trans_accepted=False, claim_emitted=False)
    assert adjudicate(res)["H3"]["statuses"]["STRUCTURE_REJECTED"]["k"] == 6
    assert adjudicate(res)["H3"]["statuses"]["STRUCTURE_REJECTED"]["n_valid"] == 264
    assert adjudicate(res)["H3"]["verdict"] == "SUPPORTED"

    _set_lc2(res, AFFINE[0], 6, status="STRUCTURE_REJECTED", trans_accepted=False, claim_emitted=False)
    assert adjudicate(res)["H3"]["verdict"] == "INCONCLUSIVE"

    # 21/264 -> INCONCLUSIVE; 22/264 -> NOT_SUPPORTED.
    for idx in range(7, 21):
        _set_lc2(res, AFFINE[0], idx, status="STRUCTURE_REJECTED", trans_accepted=False, claim_emitted=False)
    assert adjudicate(res)["H3"]["verdict"] == "INCONCLUSIVE"

    _set_lc2(res, AFFINE[0], 21, status="STRUCTURE_REJECTED", trans_accepted=False, claim_emitted=False)
    assert adjudicate(res)["H3"]["verdict"] == "NOT_SUPPORTED"

    # ABSTAIN and UNAVAILABLE ran no structure test, so both leave the H3 denominator and are counted.
    res2 = _make_results()
    for idx in range(24):
        _set_lc2(res2, AFFINE[1], idx, status="ABSTAIN")
    _set_lc2(res2, AFFINE[2], 0, status="UNAVAILABLE")
    for i in (1, 2):
        _set_lc2(res2, AFFINE[2], i, status="STRUCTURE_INCONCLUSIVE")
    res2["roots"][1]["worlds"][AFFINE[2]]["arms"]["LC2"]["diagnostics"]["reason"] = "structure_fit_nonconvergence"
    h3 = adjudicate(res2)["H3"]
    assert h3["abstain"] == 24
    assert h3["unavailable"] == 1
    assert h3["statuses"]["STRUCTURE_REJECTED"]["n_valid"] == 239
    assert h3["statuses"]["STRUCTURE_INCONCLUSIVE"]["k"] == 2
    assert h3["structure_fit_nonconvergence_count"] == 1


def test_h4_17_of_24_rule_missing_roots_and_withdrawal_check():
    res = _make_results()
    for idx in range(17):
        _set_lc2(res, CONFIRMATION_WORLD, idx, status="STRUCTURE_REJECTED", trans_accepted=False,
                 slope_claims=None, claim_emitted=False, prediction_kind="nonlinear" if idx < 10 else "affine")
    for idx in range(17, 24):
        _set_lc2(res, CONFIRMATION_WORLD, idx, status="STRUCTURE_INCONCLUSIVE", trans_accepted=False)

    h4 = adjudicate(res)["H4"]
    assert h4["statuses"]["STRUCTURE_REJECTED"]["k"] == 17
    assert h4["verdict"] == "SUPPORTED"
    assert h4["withdrawal_check"]["all_withdrawn"] is True
    assert h4["withdrawal_check"]["predictor_kinds"] == {"nonlinear": 10, "affine": 7}

    # 16/24 -> NOT_SUPPORTED (even with ABSTAIN on remaining runs).
    _set_lc2(res, CONFIRMATION_WORLD, 16, status="ABSTAIN")
    assert adjudicate(res)["H4"]["verdict"] == "NOT_SUPPORTED"

    # Non-withdrawn slope claims fail the mechanical withdrawal check.
    _set_lc2(res, CONFIRMATION_WORLD, 0, status="STRUCTURE_REJECTED", trans_accepted=False,
             slope_claims=[{"action": 0, "lo": 0.9, "hi": 1.1}], claim_emitted=True)
    assert adjudicate(res)["H4"]["withdrawal_check"]["all_withdrawn"] is False

    # Missing root -> INCONCLUSIVE.
    partial = _make_results(roots=DEV_ROOTS[:-1])
    assert adjudicate(partial)["H4"]["verdict"] == "INCONCLUSIVE"


def test_h5_bootstrap_exactness_margin_and_verdict_aggregation():
    res = _make_results()
    ratios = np.linspace(0.0, 0.40, 24)
    for i, r in enumerate(ratios):
        res["roots"][i]["worlds"][AFFINE[0]]["arms"]["LC2"]["metrics"]["k5_nmse"] = float(0.1 * np.exp(r))
        res["roots"][i]["worlds"][AFFINE[0]]["arms"]["LC_P1ST002"]["metrics"]["k5_nmse"] = 0.1

    out = adjudicate(res)
    boot = np.random.default_rng(2300502).integers(24, size=(2000, 24))
    lo, hi = np.quantile(ratios[boot].mean(axis=1), [0.025, 0.975])
    cell = out["H5"]["per_world"][AFFINE[0]]
    assert cell["mean"] == pytest.approx(float(ratios.mean()))
    assert cell["lo"] == pytest.approx(float(lo))
    assert cell["hi"] == pytest.approx(float(hi))
    assert cell["assessment"] == "UNDECIDED"
    assert out["H5"]["margin"] == pytest.approx(log(1.25))
    assert out["H5"]["verdict"] == "INCONCLUSIVE"

    # Exact 1.25 ratio on all 24 roots -> lo == hi == log(1.25) -> UNDECIDED, not NONINFERIOR.
    res_eq = _make_results()
    for i in range(24):
        res_eq["roots"][i]["worlds"][AFFINE[0]]["arms"]["LC2"]["metrics"]["k5_nmse"] = 0.125
        res_eq["roots"][i]["worlds"][AFFINE[0]]["arms"]["LC_P1ST002"]["metrics"]["k5_nmse"] = 0.1
    assert adjudicate(res_eq)["H5"]["per_world"][AFFINE[0]]["assessment"] == "UNDECIDED"
    assert adjudicate(res_eq)["H5"]["verdict"] == "INCONCLUSIVE"

    # All 11 NONINFERIOR -> SUPPORTED.
    assert adjudicate(_make_results())["H5"]["verdict"] == "SUPPORTED"

    # One INFERIOR world overrides another UNDECIDED world -> NOT_SUPPORTED.
    for i in range(24):
        res_eq["roots"][i]["worlds"][AFFINE[1]]["arms"]["LC2"]["metrics"]["k5_nmse"] = 0.20
        res_eq["roots"][i]["worlds"][AFFINE[1]]["arms"]["LC_P1ST002"]["metrics"]["k5_nmse"] = 0.10
    h5_inf = adjudicate(res_eq)["H5"]
    assert h5_inf["per_world"][AFFINE[1]]["assessment"] == "INFERIOR"
    assert h5_inf["verdict"] == "NOT_SUPPORTED"

    # Non-positive or missing metric -> UNDECIDED -> INCONCLUSIVE.
    res_zero = _make_results()
    res_zero["roots"][0]["worlds"][AFFINE[0]]["arms"]["LC2"]["metrics"]["k5_nmse"] = 0.0
    h5_zero = adjudicate(res_zero)["H5"]
    assert h5_zero["per_world"][AFFINE[0]]["assessment"] == "UNDECIDED"
    assert h5_zero["verdict"] == "INCONCLUSIVE"


def test_smoke_mode_is_never_confirmatory_and_descriptive_tables_cover_section6():
    smoke = _make_results(mode="smoke")
    verdicts = adjudicate(smoke)
    for key in ("H1", "H2", "H3", "H4", "H5"):
        assert verdicts[key]["verdict"] == "INCONCLUSIVE"
        assert verdicts[key]["reason"] == "NON_REPORTING"
    assert "verdict" not in verdicts["H1_hi"]
    assert {w["assessment"] for w in verdicts["H5"]["per_world"].values()} == {"DESCRIPTIVE_ONLY"}

    dev = _make_results()
    dev["roots"][0]["worlds"][I[0]]["arms"]["LC2"]["metrics"].update(
        profile_nonconvergence=True, profile_nonconvergence_stops=2,
    )
    dev["roots"][1]["worlds"][I[0]]["arms"]["LC2"]["metrics"].update(
        censored_fraction=1.0, any_censored=True, profile_nonconvergence=False, profile_nonconvergence_stops=0,
    )
    tables = descriptive_tables(dev)
    assert tables["type_2a_resolution"]["descriptive_lower_bound_target"] == 0.60
    assert tables["type_2a_resolution"]["not_rejected"]["n_valid"] == 144
    assert set(tables["identified_interval_tables"]) == set(I)
    intervals = tables["identified_interval_tables"][I[0]]
    assert intervals["any_censored_given_claim"]["k"] == 1
    assert intervals["profile_nonconvergence"]["k"] == 1
    assert intervals["profile_nonconvergence_stops"] == 2
    assert tables["sow8i_translation"]["false_acceptance_count"] == 0
    assert set(tables["sow5_structure"]) == set(N)
    assert set(tables["high_noise"]) == set(HIGH_NOISE)
    assert tables["sow4_abstain"]["k"] == 24
    assert set(tables["worlds"][I[0]]["prediction"]) == set(FROZEN_ARMS)
    assert set(tables["worlds"][I[0]]["lc2_vs_baseline_log_ratios"]) == set(BASELINES)
    assert tables["root_cpu_seconds"]["mean"] == pytest.approx(100.0)
