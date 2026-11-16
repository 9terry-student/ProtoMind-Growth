"""Decoupled source pinning & provenance audit.

Fixes Defect #3: Original providers/sdk.mjs pinned EVERY *.mjs file in ContraMamba's directories
(including test_*.mjs, fixture_sdk.mjs, director-turn.mjs). Updating any unrelated CM test or
internal file immediately triggered PIN_DRIFT in ProtoMind.

This module pins ONLY:
1. Explicitly declared ProtoMind-owned adapter files (`pm_files`).
2. Optional declared external interface contract files (`contract_files`), never globbing whole trees.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from ..core import canonical, load_json, once_write_json, sha_file


@dataclass(frozen=True)
class PinVerificationResult:
    ok: bool
    drifted: Dict[str, Dict[str, Optional[str]]]
    pins: Dict[str, str]


def compute_contract_pins(
    pm_files: Iterable[Path],
    *,
    contract_files: Iterable[Path] = (),
) -> Dict[str, str]:
    pins: Dict[str, str] = {}
    for raw_path in list(pm_files) + list(contract_files):
        p = Path(raw_path).resolve()
        if not p.is_file():
            raise RuntimeError(f"INTEGRITY_FAILURE:missing pinned file {p}")
        pins[p.as_posix()] = sha_file(p)
    return dict(sorted(pins.items()))


def verify_contract_pins(
    pin_file: Path,
    *,
    pm_files: Iterable[Path],
    contract_files: Iterable[Path] = (),
    create_if_missing: bool = False,
) -> PinVerificationResult:
    actual = compute_contract_pins(pm_files, contract_files=contract_files)
    if not pin_file.exists():
        if not create_if_missing:
            raise RuntimeError(f"PREFLIGHT_REQUIRED:{pin_file}")
        once_write_json(pin_file, actual)
        return PinVerificationResult(ok=True, drifted={}, pins=actual)

    expected: Dict[str, str] = load_json(pin_file)
    drifted: Dict[str, Dict[str, Optional[str]]] = {}
    all_keys = sorted(set(expected.keys()) | set(actual.keys()))
    for key in all_keys:
        if expected.get(key) != actual.get(key):
            drifted[key] = {"expected": expected.get(key), "actual": actual.get(key)}
    return PinVerificationResult(ok=(len(drifted) == 0), drifted=drifted, pins=actual)
