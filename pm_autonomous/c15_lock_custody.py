"""Dry-run only: exercise the proposed custody protocol with inert string IDs."""
import hashlib
import hmac
import re

from .core import canonical, digest


PARTITIONS = {"development": "developer", "confirmation": "confirm_executor",
              "reproduction": "independent_reproducer"}
HISTORY = {"development", "confirmation", "followup"}
DOMAINS = ("environment", "learning", "support", "query", "development-selection", "development-evaluation")
ID = re.compile(r"c15-custody-fixture-[a-z0-9-]+")
KEY = b"published deterministic C15 synthetic custody test only"


def seal(history, assignments, spec_sha256):
    if set(history) != HISTORY or set(assignments) != set(PARTITIONS):
        raise ValueError("complete prior categories and three disjoint partitions are required")
    if any(len(rows) != 5 for rows in assignments.values()):
        raise ValueError("each new partition requires five world IDs")
    if not re.fullmatch(r"[0-9a-f]{64}", spec_sha256):
        raise ValueError("a spec digest is required")
    past = [item for rows in history.values() for item in rows]
    future = [item for rows in assignments.values() for item in rows]
    if any(not isinstance(x, str) or not ID.fullmatch(x) for x in past + future):
        raise ValueError("only inert synthetic fixture IDs are allowed")
    if len(set(future)) != 15 or set(future) & set(past):
        raise ValueError("duplicate new world or prior world reuse")
    private = {p: {"schema": "C15_SYNTHETIC_CUSTODY_ONLY", "partition": p, "world_ids": list(rows),
                   "spec_sha256": spec_sha256, "history_sha256": digest(history),
                   "salt": f"public-fixed-synthetic-salt-{p}"} for p, rows in assignments.items()}
    public = {p: digest(manifest) for p, manifest in private.items()}
    return public, private


def dry_run_authorization(partition, commitment, lock_sha256):
    return hmac.new(KEY, canonical(["synthetic-release", partition, commitment, lock_sha256]).encode(),
                    hashlib.sha256).hexdigest()


def release(partition, role, public, private, lock_sha256, authorization):
    if role != PARTITIONS.get(partition):
        raise PermissionError("role may access only its assigned partition")
    if not lock_sha256 or not hmac.compare_digest(
            authorization or "", dry_run_authorization(partition, public[partition], lock_sha256)):
        raise PermissionError("synthetic approval missing or unbound")
    manifest = private[partition]
    if (digest(manifest) != public[partition] or manifest["schema"] != "C15_SYNTHETIC_CUSTODY_ONLY"
            or manifest["partition"] != partition or manifest["spec_sha256"] != lock_sha256):
        raise ValueError("manifest is unsealed or release is for a different design")
    return manifest, {"partition": partition, "role": role, "manifest_sha256": digest(manifest),
                      "synthetic_only": True, "official_ledger_allowed": False}


def stream_labels(world_id):
    if not ID.fullmatch(world_id):
        raise ValueError("synthetic fixture IDs required")
    return {domain: f"dry-run/c15/{world_id}/{domain}" for domain in DOMAINS}


def guard_destination(scope, connected_to_official_ledger):
    if scope != "SYNTHETIC_ONLY" or connected_to_official_ledger:
        raise PermissionError("synthetic custody refuses official dispatch or ledger writes")
