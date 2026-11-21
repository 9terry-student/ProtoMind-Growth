"""Strict zero-bypass verifier for Planner runtime binaries and WSL dependencies.

Verifies exact SHA-256 pins against planner_ops/upstream_manifest.json without
ever bypassing a pin mismatch. If any binary or WSL package differs, fails closed
with exact expected vs actual hash/version so the operator investigates the cause.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

PACKAGE_PARENT = Path(__file__).resolve().parent.parent.parent
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from planner_ops.runtime_pins import (
    MANIFEST_PATH,
    RUNTIME_DIR,
    load_manifest,
    verify_planner_runtime_pins,
)

EXPECTED_WSL_PACKAGES = {
    "bubblewrap": "0.11.1-1",
    "libseccomp2": "2.6.0-2ubuntu5",
    "python3.14": "3.14.4-1",
    "util-linux": "2.41.3-3ubuntu2",
    "rust-coreutils": "0.8.0-0ubuntu3",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_windows_binaries(
    *,
    manifest: dict,
    python_path: Path,
    codex_path: Path,
) -> dict:
    expected_py = manifest["windows_runtime_environment"]["python_sha256"].lower()
    expected_codex = manifest["windows_runtime_environment"]["codex_sha256"].lower()

    results: dict[str, dict] = {}
    for label, path, expected in (
        ("python", python_path, expected_py),
        ("codex", codex_path, expected_codex),
    ):
        if not path.is_file():
            results[label] = {
                "path": str(path),
                "exists": False,
                "expected_sha256": expected,
                "actual_sha256": None,
                "match": False,
                "status": "MISSING",
            }
            continue
        actual = _sha256(path).lower()
        match = actual == expected
        results[label] = {
            "path": str(path),
            "exists": True,
            "expected_sha256": expected,
            "actual_sha256": actual,
            "match": match,
            "status": "PASS" if match else "PIN_MISMATCH",
        }
    return results


def verify_wsl_environment(
    *,
    manifest: dict,
    wsl_distro: str = "Ubuntu",
) -> dict:
    wsl_bins = manifest["wsl_runtime_environment"]["binaries"]
    probe_script = f"""
import hashlib, json, pathlib, platform, subprocess
expected_bins = {json.dumps(wsl_bins)}
expected_pkgs = {json.dumps(EXPECTED_WSL_PACKAGES)}
out = {{"python_version": platform.python_version(), "kernel": platform.release(), "binaries": {{}}, "packages": {{}}}}
for key, meta in expected_bins.items():
    p = pathlib.Path(key)
    if not p.exists():
        out["binaries"][key] = {{"exists": False, "expected_sha256": meta["sha256"], "actual_sha256": None, "match": False, "status": "MISSING"}}
        continue
    rp = p.resolve()
    actual = hashlib.sha256(rp.read_bytes()).hexdigest()
    match = (actual == meta["sha256"])
    out["binaries"][key] = {{
        "exists": True,
        "resolved": str(rp),
        "expected_sha256": meta["sha256"],
        "actual_sha256": actual,
        "match": match,
        "status": "PASS" if match else "PIN_MISMATCH",
    }}
for pkg, exp_ver in expected_pkgs.items():
    proc = subprocess.run(["/usr/bin/dpkg-query", "-W", "-f=${{Version}}", pkg], capture_output=True, text=True)
    actual_ver = proc.stdout.strip() if proc.returncode == 0 else None
    out["packages"][pkg] = {{
        "expected_version": exp_ver,
        "actual_version": actual_ver,
        "match": (actual_ver == exp_ver),
        "status": "PASS" if (actual_ver == exp_ver) else ("MISSING" if actual_ver is None else "VERSION_MISMATCH"),
    }}
print(json.dumps(out))
"""
    proc = subprocess.run(
        ["wsl.exe", "-d", wsl_distro, "--cd", "/tmp", "--exec", "/usr/bin/python3", "-"],
        input=probe_script.encode("utf-8"),
        capture_output=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        return {
            "distro": wsl_distro,
            "available": False,
            "status": "WSL_UNAVAILABLE",
            "stderr": proc.stderr.decode("utf-8", errors="replace")[:400],
        }
    data = json.loads(proc.stdout.decode("utf-8").strip().splitlines()[-1])
    bins_ok = all(v["match"] for v in data["binaries"].values())
    pkgs_ok = all(v["match"] for v in data["packages"].values())
    return {
        "distro": wsl_distro,
        "available": True,
        "status": "PASS" if (bins_ok and pkgs_ok) else "PIN_MISMATCH",
        **data,
    }


def verify_all_runtime_dependencies(
    *,
    runtime_dir: Path = RUNTIME_DIR,
    manifest_path: Path = MANIFEST_PATH,
    python_path: Path | None = None,
    codex_path: Path | None = None,
    wsl_distro: str = "Ubuntu",
    require_machine_wide_paths: bool = False,
) -> dict:
    manifest = load_manifest(manifest_path)
    runtime_pins = verify_planner_runtime_pins(runtime_dir)

    if require_machine_wide_paths:
        target_py = python_path or Path(r"C:\Program Files\Python313\python.exe")
        target_codex = codex_path or Path(r"C:\ProgramData\ProtoMindPlanner\bin\codex.exe")
    else:
        target_py = python_path or Path(sys.executable).resolve()
        target_codex = codex_path or Path(manifest["windows_runtime_environment"]["codex_executable"])

    win_check = verify_windows_binaries(manifest=manifest, python_path=target_py, codex_path=target_codex)
    wsl_check = verify_wsl_environment(manifest=manifest, wsl_distro=wsl_distro)

    all_ok = (
        win_check["python"]["match"]
        and win_check["codex"]["match"]
        and wsl_check.get("status") == "PASS"
    )
    return {
        "verdict": "PASS" if all_ok else "FAIL",
        "require_machine_wide_paths": require_machine_wide_paths,
        "runtime_pins": runtime_pins,
        "windows_binaries": win_check,
        "wsl_environment": wsl_check,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify pinned Python, Codex CLI, and WSL Ubuntu hashes")
    parser.add_argument("--runtime-dir", type=Path, default=None)
    parser.add_argument("--python-path", type=Path, default=None)
    parser.add_argument("--codex-path", type=Path, default=None)
    parser.add_argument("--wsl-distro", default="Ubuntu")
    parser.add_argument("--machine-wide", action="store_true", help="Verify C:\\Program Files\\Python313, C:\\ProgramData\\ProtoMindPlanner\\bin\\codex.exe, and installed runtime")
    args = parser.parse_args(argv)

    default_rt = Path(r"C:\ProgramData\ProtoMindPlanner\runtime\planner_ops\runtime") if args.machine_wide else RUNTIME_DIR
    result = verify_all_runtime_dependencies(
        runtime_dir=args.runtime_dir or default_rt,
        python_path=args.python_path,
        codex_path=args.codex_path,
        wsl_distro=args.wsl_distro,
        require_machine_wide_paths=args.machine_wide,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
