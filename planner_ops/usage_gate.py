"""Hash-chained local usage & call-count observation gate + provider limit inspection.

IMPORTANT HONESTY BOUNDARY:
Local software usage accounting enforces dispatch & observation gates ONLY.
It does NOT claim or guarantee an external provider dollar spending ceiling.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from .runtime_pins import (
    assert_regular_single_link,
    atomic_write_json,
    sha256_json,
)


@dataclass(frozen=True)
class UsageLimits:
    max_calls_per_wake: int = 2
    max_calls_per_day: int = 8
    max_total_calls: int = 40
    max_input_tokens_per_call: int = 40_000
    max_output_tokens_per_call: int = 9_000
    max_total_tokens_per_day: int = 250_000


def inspect_provider_limits(codex_home: Path | None = None) -> dict:
    """Inspect local Codex auth configuration without exposing secrets.

    Reports honestly whether a locally verifiable provider spend cap exists.
    """
    home = codex_home or (Path(os.environ.get("USERPROFILE", str(Path.home()))) / ".codex")
    auth_file = home / "auth.json"
    auth_mode = "unknown"
    has_api_key = False
    if auth_file.is_file():
        try:
            data = json.loads(auth_file.read_bytes())
            auth_mode = str(data.get("auth_mode") or "unknown")
            has_api_key = bool(data.get("OPENAI_API_KEY"))
        except (OSError, ValueError):
            auth_mode = "unreadable"

    if auth_mode == "chatgpt" and not has_api_key:
        provider_limit_kind = "server_side_subscription_rolling_rate_limit"
        verifiable_spend_cap = False
        note = (
            "ChatGPT subscription auth uses OpenAI server-side rolling rate-limit windows; "
            "no locally verifiable API dollar hard cap is exposed. Local usage_gate enforces "
            "dispatch and token observation ceilings only and does NOT guarantee an external billing cap."
        )
    elif has_api_key:
        provider_limit_kind = "api_key_external_billing_unverified_locally"
        verifiable_spend_cap = False
        note = (
            "API key mode detected; external OpenAI organization/project hard spend caps cannot "
            "be cryptographically verified from the local host. Local usage_gate enforces dispatch "
            "and token observation ceilings only."
        )
    else:
        provider_limit_kind = "unverified"
        verifiable_spend_cap = False
        note = (
            "Provider authentication/limit state could not be verified locally. "
            "Local software accounting never guarantees an external provider spending ceiling."
        )

    return {
        "auth_mode": auth_mode,
        "has_api_key": has_api_key,
        "provider_limit_kind": provider_limit_kind,
        "provider_spend_cap_locally_verifiable": verifiable_spend_cap,
        "local_gate_guarantees_provider_spend_cap": False,
        "note": note,
    }


class UsageLedger:
    """Append-only hash-chained usage ledger stored in Planner's audit directory."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.entries: list[dict] = []
        self._load_and_verify()

    @property
    def head(self) -> str | None:
        return self.entries[-1]["sha256"] if self.entries else None

    def _load_and_verify(self) -> None:
        if not (self.path.exists() or self.path.is_symlink()):
            self.entries = []
            return
        raw = assert_regular_single_link(self.path, max_bytes=4_000_000)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, list):
            raise RuntimeError("TAMPER_DETECTED: usage_ledger.json is not a JSON list")
        prev: str | None = None
        verified: list[dict] = []
        for idx, item in enumerate(data, start=1):
            if not isinstance(item, dict) or set(item.keys()) != {"index", "previous", "body", "sha256"}:
                raise RuntimeError(f"TAMPER_DETECTED: malformed usage_ledger entry at index {idx}")
            envelope = {"index": idx, "previous": prev, "body": item["body"]}
            expected = sha256_json(envelope)
            if item["index"] != idx or item["previous"] != prev or item["sha256"] != expected:
                raise RuntimeError(f"TAMPER_DETECTED: usage_ledger hash mismatch at index {idx}")
            verified.append(item)
            prev = expected
        self.entries = verified

    def _today_utc(self) -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def summary(self, *, day_utc: str | None = None) -> dict:
        day = day_utc or self._today_utc()
        today_entries = [e["body"] for e in self.entries if e["body"].get("day_utc") == day]
        all_bodies = [e["body"] for e in self.entries]
        # Track provider cooldown rejections separately so scheduled cooldown wakes
        # do not permanently exhaust productive call budgets while still remaining audited.
        productive_today = [b for b in today_entries if b.get("status") != "PROVIDER_QUOTA_WAIT"]
        productive_all = [b for b in all_bodies if b.get("status") != "PROVIDER_QUOTA_WAIT"]
        quota_today = [b for b in today_entries if b.get("status") == "PROVIDER_QUOTA_WAIT"]
        return {
            "day_utc": day,
            "calls_today": len(productive_today),
            "total_calls": len(productive_all),
            "provider_quota_waits_today": len(quota_today),
            "provider_quota_waits_total": len(all_bodies) - len(productive_all),
            "input_tokens_today": sum(int(b.get("input_tokens", 0)) for b in productive_today),
            "output_tokens_today": sum(int(b.get("output_tokens", 0)) for b in productive_today),
            "total_tokens_today": sum(
                int(b.get("input_tokens", 0)) + int(b.get("output_tokens", 0)) for b in productive_today
            ),
            "cumulative_input_tokens": sum(int(b.get("input_tokens", 0)) for b in productive_all),
            "cumulative_output_tokens": sum(int(b.get("output_tokens", 0)) for b in productive_all),
            "ledger_entries": len(self.entries),
            "ledger_head": self.head,
        }

    def check_dispatch_allowed(
        self,
        limits: UsageLimits,
        *,
        calls_this_wake: int,
        day_utc: str | None = None,
    ) -> tuple[bool, str | None, dict]:
        stats = self.summary(day_utc=day_utc)
        if calls_this_wake >= limits.max_calls_per_wake:
            return False, f"per_wake_call_limit_reached ({calls_this_wake}/{limits.max_calls_per_wake})", stats
        if stats["calls_today"] >= limits.max_calls_per_day:
            return False, f"daily_call_limit_reached ({stats['calls_today']}/{limits.max_calls_per_day})", stats
        if stats["total_calls"] >= limits.max_total_calls:
            return False, f"cumulative_call_limit_reached ({stats['total_calls']}/{limits.max_total_calls})", stats
        if stats["total_tokens_today"] >= limits.max_total_tokens_per_day:
            return (
                False,
                f"daily_token_observation_limit_reached ({stats['total_tokens_today']}/{limits.max_total_tokens_per_day})",
                stats,
            )
        return True, None, stats

    def record_call(
        self,
        *,
        task_id: str,
        role: str,
        status: str,
        usage: dict | None = None,
        job_receipt: dict | None = None,
        day_utc: str | None = None,
    ) -> dict:
        usage = usage or {}
        job_receipt = job_receipt or {}
        now = datetime.now(timezone.utc)
        body = {
            "timestamp_utc": now.isoformat(),
            "day_utc": day_utc or now.strftime("%Y-%m-%d"),
            "task_id": task_id,
            "role": role,
            "status": status,
            "input_tokens": int(usage.get("input_tokens", 0)),
            "cached_input_tokens": int(usage.get("cached_input_tokens", 0)),
            "output_tokens": int(usage.get("output_tokens", 0)),
            "reasoning_output_tokens": int(usage.get("reasoning_output_tokens", 0)),
            "wall_seconds": round(float(job_receipt.get("wall_seconds", 0.0)), 4),
            "cpu_seconds": round(float(job_receipt.get("cpu_seconds", 0.0)), 4),
            "peak_committed_bytes": int(job_receipt.get("peak_committed_bytes", 0)),
        }
        envelope = {"index": len(self.entries) + 1, "previous": self.head, "body": body}
        entry = {**envelope, "sha256": sha256_json(envelope)}
        self.entries.append(entry)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self.path, self.entries, indent=2)
        return entry

    def check_observed_call_tokens(self, usage: dict, limits: UsageLimits) -> None:
        in_tok = int(usage.get("input_tokens", 0))
        out_tok = int(usage.get("output_tokens", 0))
        if in_tok > limits.max_input_tokens_per_call:
            raise RuntimeError(
                f"OBSERVED_TOKEN_BUDGET_EXCEEDED: input_tokens {in_tok} > {limits.max_input_tokens_per_call}"
            )
        if out_tok > limits.max_output_tokens_per_call:
            raise RuntimeError(
                f"OBSERVED_TOKEN_BUDGET_EXCEEDED: output_tokens {out_tok} > {limits.max_output_tokens_per_call}"
            )

    def limits_dict(self, limits: UsageLimits) -> dict:
        return asdict(limits)
