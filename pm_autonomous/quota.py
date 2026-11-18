"""Codex and provider quota classification, reset scheduling, and failure triage.

Fixes Defect #5 from existing Windows Codex install:
Previously `core.codex_admission()` checked `limits.get('ordinaryUsageAllowed') is not True`
BEFORE checking `rateLimits.primary/secondary.usedPercent >= 100`. Because ChatGPT Plus quota
exhaustion (primary.usedPercent == 100, rateLimitReachedType == 'rate_limit_reached') also flips
`limits.ordinaryUsageAllowed` to False, real quota exhaustion was misclassified as
`ORDINARY_USAGE_NOT_EXPLICITLY_ALLOWED`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
import time
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class QuotaAdmission:
    allowed: bool
    category: str
    reason: str
    auto_resume_eligible: bool
    reset_plan: Optional[Dict[str, Any]] = None


def _parse_observed_timestamp(receipt: Dict[str, Any], now: float, max_age_seconds: float = 60.0) -> Optional[float]:
    raw = receipt.get("observed_at")
    if not isinstance(raw, str):
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    ts = dt.timestamp()
    if not (0.0 <= now - ts <= max_age_seconds):
        return None
    return ts


def extract_codex_bucket(limits: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    by_id = limits.get("rateLimitsByLimitId")
    bucket = (by_id.get("codex") if isinstance(by_id, dict) else None) or limits.get("rateLimits")
    if not isinstance(bucket, dict):
        return None
    return bucket


def reset_plan(receipt: Dict[str, Any], now: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """Compute deterministic reset schedule strictly from exhausted quota windows."""
    now_ts = time.time() if now is None else float(now)
    if receipt.get("source") != "codex_app_server:account/rateLimits/read":
        return None
    if _parse_observed_timestamp(receipt, now_ts) is None:
        return None

    limits = receipt.get("limits")
    if not isinstance(limits, dict):
        return None
    bucket = extract_codex_bucket(limits)
    if not isinstance(bucket, dict) or bucket.get("limitId") != "codex":
        return None
    if bucket.get("spendControlReached"):
        return None

    blocked: List[Dict[str, Any]] = []
    for key in ("primary", "secondary"):
        window = bucket.get(key)
        if not isinstance(window, dict):
            return None
        used = window.get("usedPercent")
        if type(used) not in (float, int) or not math.isfinite(used):
            return None
        if used >= 100:
            reset_at = window.get("resetsAt")
            if type(reset_at) is not int or reset_at <= now_ts:
                return None
            blocked.append(
                {
                    "window": key,
                    "used_percent": float(used),
                    "reset_at_unix": reset_at,
                }
            )
    if not blocked:
        return None
    max_reset = max(item["reset_at_unix"] for item in blocked)
    return {
        "reset_at_unix": max_reset,
        "not_before_unix": max_reset + 1,
        "reset_at_utc": datetime.fromtimestamp(max_reset, timezone.utc).isoformat(),
        "blocked_windows": blocked,
    }


def classify_codex_admission(receipt: Dict[str, Any], now: Optional[float] = None) -> QuotaAdmission:
    """Strictly separate exhausted quota, paid/spend gates, ordinary-usage denial, stale receipts, and unknown responses."""
    now_ts = time.time() if now is None else float(now)

    if not isinstance(receipt, dict) or receipt.get("source") != "codex_app_server:account/rateLimits/read":
        return QuotaAdmission(False, "UNKNOWN_OUTCOME", "UNKNOWN_PROVIDER", False)

    if "observed_at" not in receipt:
        return QuotaAdmission(False, "UNKNOWN_OUTCOME", "INVALID_PROVIDER_TIME", False)

    try:
        dt = datetime.fromisoformat(str(receipt["observed_at"]).replace("Z", "+00:00"))
    except Exception:
        return QuotaAdmission(False, "UNKNOWN_OUTCOME", "INVALID_PROVIDER_TIME", False)
    if dt.tzinfo is None or not (0.0 <= now_ts - dt.timestamp() <= 60.0):
        return QuotaAdmission(False, "TRANSIENT_FAILURE", "STALE_PROVIDER_RECEIPT", False)

    limits = receipt.get("limits")
    if not isinstance(limits, dict):
        return QuotaAdmission(False, "UNKNOWN_OUTCOME", "UNKNOWN_LIMITS_PAYLOAD", False)

    bucket = extract_codex_bucket(limits)
    if not isinstance(bucket, dict) or bucket.get("limitId") != "codex":
        return QuotaAdmission(False, "UNKNOWN_OUTCOME", "LIMIT_BUCKET_UNKNOWN", False)

    if bucket.get("spendControlReached"):
        return QuotaAdmission(False, "PAID_GATE_BLOCKED", "SPEND_CONTROL_REACHED", False)

    # 1. Inspect rate-limit windows FIRST so real quota exhaustion (usedPercent >= 100)
    # is never masked by ordinaryUsageAllowed turning False when rate_limit_reached fires.
    exhausted_windows = []
    for name in ("primary", "secondary"):
        window = bucket.get(name)
        if not isinstance(window, dict):
            return QuotaAdmission(False, "UNKNOWN_OUTCOME", "UNKNOWN_LIMIT_WINDOW", False)
        used = window.get("usedPercent")
        if type(used) not in (int, float) or not math.isfinite(used):
            return QuotaAdmission(False, "UNKNOWN_OUTCOME", "UNKNOWN_USAGE", False)
        if used >= 100:
            exhausted_windows.append(name)

    if exhausted_windows:
        plan = reset_plan(receipt, now=now_ts)
        return QuotaAdmission(
            allowed=False,
            category="CODEX_QUOTA",
            reason="EXHAUSTED",
            auto_resume_eligible=plan is not None,
            reset_plan=plan,
        )

    # 2. Only when quota is NOT exhausted, inspect ordinaryUsageAllowed.
    ordinary_allowed = limits.get("ordinaryUsageAllowed")
    if ordinary_allowed is False:
        return QuotaAdmission(
            allowed=False,
            category="ORDINARY_USAGE_DENIED",
            reason="ORDINARY_USAGE_DENIED_NOT_QUOTA_EXHAUSTED",
            auto_resume_eligible=False,
            reset_plan=None,
        )
    if ordinary_allowed is not True:
        return QuotaAdmission(
            allowed=False,
            category="UNKNOWN_OUTCOME",
            reason="ORDINARY_USAGE_FLAG_MISSING_OR_INVALID",
            auto_resume_eligible=False,
            reset_plan=None,
        )

    return QuotaAdmission(
        allowed=True,
        category="ALLOWED",
        reason="FREE_SUBSCRIPTION_AVAILABLE",
        auto_resume_eligible=False,
        reset_plan=None,
    )


def codex_admission(receipt: Dict[str, Any], now: Optional[float] = None) -> Tuple[bool, str]:
    """Backwards-compatible tuple helper returning (allowed, reason)."""
    res = classify_codex_admission(receipt, now=now)
    return res.allowed, res.reason


def classify_provider_error(
    message: str,
    *,
    confirmed_failure: bool,
    completed: bool,
    has_answer: bool,
) -> str:
    """Classify runtime turn errors without obscuring unknown outcomes or retrying unconfirmed calls."""
    if not confirmed_failure or completed or has_answer:
        return "UNKNOWN_OUTCOME"
    text = (message or "").lower()
    if any(tok in text for tok in ("ordinary usage not allowed", "ordinary_usage_denied")):
        return "ORDINARY_USAGE_DENIED"
    if any(tok in text for tok in ("spend control", "billing", "payment required", "402")):
        return "PAID_GATE_BLOCKED"
    if any(tok in text for tok in ("usage limit reached", "usage limit has been reached", "quota exceeded", "quota reached",
                                "limit reached", "insufficient_quota", "plus_rate_limit_reached")):
        return "CODEX_QUOTA"
    if any(tok in text for tok in ("429", "temporar", "timeout", "timed out", "500", "502", "503", "504", "econn", "network")):
        return "TRANSIENT_FAILURE"
    return "PROVIDER_FAILURE"
