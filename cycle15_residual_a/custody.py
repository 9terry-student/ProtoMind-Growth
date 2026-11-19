"""Validate inert approval envelopes and expose the unresolved official boundary."""
from .trust import SHA, canonical, digest

PARTITIONS = ("development", "confirmation", "reproduction")
ROLES = {"development": "developer", "confirmation": "confirm_executor",
         "reproduction": "independent_reproducer"}
BLOCKED = "BLOCKED_EXTERNAL_CUSTODY"


def public_receipt(spec_sha, inventory_sha, commitments, auditor):
    if set(commitments) != set(PARTITIONS) or not auditor:
        raise ValueError("all partitions and the inventory reviewer are required")
    if any(not SHA.fullmatch(value) for value in (spec_sha, inventory_sha, *commitments.values())):
        raise ValueError("invalid custody digest")
    if len(set(commitments.values())) != len(PARTITIONS):
        raise ValueError("partition commitments must be distinct")
    return {"scope": "SYNTHETIC_INTERFACE_ONLY", "lock_sha256": spec_sha,
            "inventory_commitment_sha256": inventory_sha, "partitions": commitments,
            "reviewer_label": auditor, "official_status": BLOCKED}


def request_release(receipt, partition, role, recipient, approval):
    """A dry-run request binds scope and identity without releasing any seed material."""
    if (partition not in ROLES or role != ROLES[partition] or not recipient
            or receipt["scope"] != "SYNTHETIC_INTERFACE_ONLY"):
        raise PermissionError("invalid synthetic partition recipient")
    expected = {"scope": "SYNTHETIC_INTERFACE_ONLY", "partition": partition, "role": role,
                "recipient": recipient, "commitment": receipt["partitions"][partition],
                "lock_sha256": receipt["lock_sha256"], "inventory_commitment_sha256":
                    receipt["inventory_commitment_sha256"]}
    if approval != expected:
        raise PermissionError("approval does not bind this release")
    return {"request_sha256": digest(canonical(expected)), "official_status": BLOCKED,
            "official_seed_release": False}
