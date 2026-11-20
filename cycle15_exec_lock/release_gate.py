"""Current handoff boundary, called before any new evaluation domain is materialized."""


def require_fresh_admission():
    raise PermissionError("EXECUTABLE_LOCK_PENDING: no authority adapter or release authorization")
