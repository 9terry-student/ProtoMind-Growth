"""Regression tests for Defect #5 (CODEX_QUOTA vs ORDINARY_USAGE_NOT_EXPLICITLY_ALLOWED)
and provider error classification.
"""

from __future__ import annotations

from datetime import datetime, timezone

from pm_autonomous.quota import classify_codex_admission, classify_provider_error, reset_plan


def _receipt(
    *,
    observed_unix: float,
    ordinary_allowed,
    primary_used: float,
    primary_reset: int,
    secondary_used: float = 12.0,
    secondary_reset: int = 2000000000,
    spend_control: bool = False,
):
    return {
        "source": "codex_app_server:account/rateLimits/read",
        "observed_at": datetime.fromtimestamp(observed_unix, timezone.utc).isoformat(),
        "limits": {
            "ordinaryUsageAllowed": ordinary_allowed,
            "rateLimits": {
                "limitId": "codex",
                "spendControlReached": spend_control,
                "primary": {"usedPercent": primary_used, "resetsAt": primary_reset},
                "secondary": {"usedPercent": secondary_used, "resetsAt": secondary_reset},
            },
        },
    }


def test_defect5_exhausted_quota_with_ordinary_allowed_false_classifies_as_exhausted() -> None:
    """Reproduces exact 2026-11-16 Windows RECEIPT.json structure where 100% quota flipped ordinaryUsageAllowed=False."""
    now = 1794834950.0
    receipt = _receipt(
        observed_unix=now - 5.0,
        ordinary_allowed=False,
        primary_used=100,
        primary_reset=1794836687,
    )
    res = classify_codex_admission(receipt, now=now)
    assert not res.allowed
    assert res.category == "CODEX_QUOTA"
    assert res.reason == "EXHAUSTED"
    assert res.auto_resume_eligible is True
    assert res.reset_plan is not None
    assert res.reset_plan["not_before_unix"] == 1794836688


def test_ordinary_usage_denied_when_quota_remaining_does_not_schedule_reset() -> None:
    now = 1794834950.0
    receipt = _receipt(
        observed_unix=now - 5.0,
        ordinary_allowed=False,
        primary_used=35.0,
        primary_reset=1794836687,
    )
    res = classify_codex_admission(receipt, now=now)
    assert not res.allowed
    assert res.category == "ORDINARY_USAGE_DENIED"
    assert res.auto_resume_eligible is False
    assert res.reset_plan is None


def test_spend_control_gate_blocked() -> None:
    now = 1794834950.0
    receipt = _receipt(
        observed_unix=now - 5.0,
        ordinary_allowed=True,
        primary_used=20.0,
        primary_reset=1794836687,
        spend_control=True,
    )
    res = classify_codex_admission(receipt, now=now)
    assert not res.allowed
    assert res.category == "PAID_GATE_BLOCKED"
    assert res.auto_resume_eligible is False


def test_stale_and_unknown_receipts_fail_closed() -> None:
    now = 1794834950.0
    stale = _receipt(
        observed_unix=now - 120.0,
        ordinary_allowed=True,
        primary_used=10.0,
        primary_reset=1794836687,
    )
    assert classify_codex_admission(stale, now=now).reason == "STALE_PROVIDER_RECEIPT"
    assert classify_codex_admission({"source": "other"}, now=now).reason == "UNKNOWN_PROVIDER"

    nan_usage = _receipt(
        observed_unix=now - 2.0,
        ordinary_allowed=True,
        primary_used=float("nan"),
        primary_reset=1794836687,
    )
    assert classify_codex_admission(nan_usage, now=now).reason == "UNKNOWN_USAGE"
    assert reset_plan(nan_usage, now=now) is None


def test_available_free_subscription_passes() -> None:
    now = 1794834950.0
    ok = _receipt(
        observed_unix=now - 2.0,
        ordinary_allowed=True,
        primary_used=42.0,
        primary_reset=1794836687,
    )
    res = classify_codex_admission(ok, now=now)
    assert res.allowed is True
    assert res.reason == "FREE_SUBSCRIPTION_AVAILABLE"


def test_provider_error_classification_distinct() -> None:
    assert classify_provider_error("429 temporary", confirmed_failure=False, completed=False, has_answer=False) == "UNKNOWN_OUTCOME"
    assert classify_provider_error("Plus rate limit reached", confirmed_failure=True, completed=False, has_answer=False) == "CODEX_QUOTA"
    assert classify_provider_error("ordinary usage not allowed", confirmed_failure=True, completed=False, has_answer=False) == "ORDINARY_USAGE_DENIED"
    assert classify_provider_error("HTTP 503", confirmed_failure=True, completed=False, has_answer=False) == "TRANSIENT_FAILURE"
