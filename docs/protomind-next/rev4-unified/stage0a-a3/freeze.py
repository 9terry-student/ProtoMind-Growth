"""Regenerate the A3 manifest after intentional source changes; no DEV access."""
import hashlib
import json
from pathlib import Path

base = Path(__file__).resolve().parent / "stage0a"
files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(base.glob("*.py"))}
manifest = {
    "stage": "Research006_Stage0a_A3",
    "revision": "A3 engineering supplement",
    "scientific_contract": "A2 frozen thresholds and estimand",
    "A2_package_sha256": "d1bf2dfa2ad75cb26e0507ec8de06e3fd12b8d27f759a03deeb188a8071a1490",
    "A2_notebook_sha256": "de6eda41b9d8add316a482dc4fedd45c87f1ee237c9424215237fbb3c6b6eec0",
    "files": files,
}
(base / "FROZEN_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
