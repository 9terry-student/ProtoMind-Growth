"""Registered policy and architecture combinations. PE and LP are crossed with cells."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Arm:
    policy: str
    learn: bool = True
    generate: bool = False


ARMS = {
    "random_persistence": Arm("random", False),
    "random_noncell": Arm("random"),
    "error_noncell": Arm("error"),
    "progress_noncell": Arm("progress"),
    "random_cells": Arm("random", generate=True),
    "error_cells": Arm("error", generate=True),
    "progress_cells": Arm("progress", generate=True),
    "progress_disabled": Arm("progress"),
}

