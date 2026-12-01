"""G-PR3-1 development / timing run on dev roots 990101-990102 (excluded from reported results; charged to line g1)."""
from exp_g1 import run, DEV_ROOTS  # noqa: F401


def jobs():
    return [dict(id=f"g1dev_{r}", root=r, cap_s=2400) for r in DEV_ROOTS]
