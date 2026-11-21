"""Cryptographic runtime pins, path-boundary guards, and anti-swap helpers."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes as ct
from ctypes import wintypes as wt
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess

PACKAGE_ROOT = Path(__file__).resolve().parent
RUNTIME_DIR = PACKAGE_ROOT / "runtime"
MANIFEST_PATH = PACKAGE_ROOT / "upstream_manifest.json"

# Verbatim hashes of the isolated Path-A Planner runtime.
EXPECTED_PLANNER_PY_SHA256 = "af1b5ef204ea5698bc0d5c99aed2129da846425f772dd91df551a591ef3dbb95"
EXPECTED_RUN_SH_SHA256 = "9c5e6c35af7ae874a74875067d4cba4acc3cc7a2da4b8ffb43a7c890f6a4a36f"

# Official research & executor roots that Planner must NEVER write to or overlap with.
FORBIDDEN_WRITE_ROOTS = (
    Path(r"C:\pm-ag-workspace\research"),
    Path(r"C:\pm-ag-workspace\ProtoMind-Growth-worktree"),
    Path(r"C:\pm-autonomous-research"),
    Path(r"C:\pm-e0-development"),
    Path(r"C:\pm-codex-orchestrator"),
)

FILE_ATTRIBUTE_REPARSE_POINT = 0x00000400
INVALID_FILE_ATTRIBUTES = 0xFFFFFFFF
INVALID_HANDLE_VALUE = ct.c_void_p(-1).value
LOAD_LIBRARY_SEARCH_SYSTEM32 = 0x00000800


def canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(value: object) -> str:
    return sha256_bytes(canonical_json(value).encode("utf-8"))


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def load_kernel32() -> ct.WinDLL:
    if os.name != "nt":
        raise RuntimeError("Windows kernel32 is unavailable on this platform")
    sys32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "kernel32.dll"
    return ct.WinDLL(str(sys32), use_last_error=True, winmode=LOAD_LIBRARY_SEARCH_SYSTEM32)


def is_reparse_point(path: Path) -> bool:
    if os.name != "nt":
        return path.is_symlink()
    k32 = load_kernel32()
    get_attrs = k32.GetFileAttributesW
    get_attrs.argtypes = [wt.LPCWSTR]
    get_attrs.restype = wt.DWORD
    attrs = get_attrs(str(path))
    if attrs == INVALID_FILE_ATTRIBUTES:
        return False
    return bool(attrs & FILE_ATTRIBUTE_REPARSE_POINT)


def assert_no_reparse_ancestors(path: Path, *, stop_at: Path | None = None) -> None:
    """Reject symlinks and NTFS junctions/reparse points along path and parents."""
    current = path
    limit = stop_at.resolve() if stop_at is not None else None
    visited: set[Path] = set()
    while True:
        if current in visited:
            break
        visited.add(current)
        if current.exists() or current.is_symlink():
            if current.is_symlink() or is_reparse_point(current):
                raise RuntimeError(f"PATH_BOUNDARY: symlink or reparse point rejected: {current}")
        if limit is not None and current == limit:
            break
        parent = current.parent
        if parent == current:
            break
        current = parent


def assert_regular_single_link(path: Path, *, max_bytes: int | None = None) -> bytes:
    """Verify path is a regular non-reparse file with st_nlink == 1, then read bytes."""
    assert_no_reparse_ancestors(path)
    st = os.lstat(path)
    if not stat.S_ISREG(st.st_mode):
        raise RuntimeError(f"UNSAFE_FILE: not a regular file: {path}")
    if st.st_nlink != 1:
        raise RuntimeError(f"UNSAFE_FILE: hardlink count {st.st_nlink} != 1: {path}")
    if max_bytes is not None and st.st_size > max_bytes:
        raise RuntimeError(f"UNSAFE_FILE: file exceeds {max_bytes} bytes: {path}")
    raw = path.read_bytes()
    if max_bytes is not None and len(raw) > max_bytes:
        raise RuntimeError(f"UNSAFE_FILE: read bytes exceed {max_bytes}: {path}")
    return raw


def _normalized_case(path: Path) -> Path:
    resolved = path.resolve()
    if os.name == "nt":
        return Path(os.path.normcase(str(resolved)))
    return resolved


def assert_disjoint_from_official(path: Path, *, extra_forbidden: tuple[Path, ...] = ()) -> None:
    """Reject any path that equals, is inside, or contains an official/runtime root."""
    assert_no_reparse_ancestors(path)
    target = _normalized_case(path)
    for forbidden in (*FORBIDDEN_WRITE_ROOTS, RUNTIME_DIR, *extra_forbidden):
        ref = _normalized_case(forbidden)
        if target == ref or target.is_relative_to(ref) or ref.is_relative_to(target):
            raise RuntimeError(f"PATH_BOUNDARY: writable path {path} overlaps protected root {forbidden}")


def assert_mutually_disjoint(*dirs: Path) -> None:
    normed = [(d, _normalized_case(d)) for d in dirs]
    for i, (orig_a, a) in enumerate(normed):
        for orig_b, b in normed[i + 1 :]:
            if a == b or a.is_relative_to(b) or b.is_relative_to(a):
                raise RuntimeError(f"PATH_BOUNDARY: directories must not overlap: {orig_a} vs {orig_b}")


@contextmanager
def pin_readonly_file(path: Path):
    """Hold an OS read-only handle with FILE_SHARE_READ (no write/delete share) on Windows."""
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            yield fd
        finally:
            os.close(fd)
        return

    k32 = load_kernel32()
    create_file = k32.CreateFileW
    create_file.argtypes = [
        wt.LPCWSTR, wt.DWORD, wt.DWORD, ct.c_void_p, wt.DWORD, wt.DWORD, wt.HANDLE,
    ]
    create_file.restype = wt.HANDLE
    close_handle = k32.CloseHandle
    close_handle.argtypes = [wt.HANDLE]
    close_handle.restype = wt.BOOL

    # GENERIC_READ=0x80000000, FILE_SHARE_READ=0x1, OPEN_EXISTING=3, FILE_ATTRIBUTE_NORMAL=0x80
    handle = create_file(str(path), 0x80000000, 0x1, None, 3, 0x80, None)
    if handle in (0, None, INVALID_HANDLE_VALUE):
        raise OSError(ct.get_last_error(), f"Failed to pin file read-only: {path}")
    try:
        yield handle
    finally:
        close_handle(handle)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write bytes to path, rejecting symlinks/reparse points."""
    assert_no_reparse_ancestors(path.parent)
    if path.exists() or path.is_symlink():
        if path.is_symlink() or is_reparse_point(path):
            raise RuntimeError(f"UNSAFE_WRITE: target is symlink/reparse point: {path}")
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def atomic_write_json(path: Path, value: object, *, indent: int | None = 2) -> None:
    if indent is None:
        text = canonical_json(value) + "\n"
    else:
        text = json.dumps(value, ensure_ascii=False, indent=indent, sort_keys=True) + "\n"
    atomic_write_bytes(path, text.encode("utf-8"))


def load_manifest(manifest_path: Path = MANIFEST_PATH) -> dict:
    raw = assert_regular_single_link(manifest_path, max_bytes=256_000)
    return json.loads(raw.decode("utf-8"))


def verify_planner_runtime_pins(runtime_dir: Path = RUNTIME_DIR) -> dict:
    """Verify exact SHA-256 of preserved planner.py and run.sh before execution."""
    planner_py = runtime_dir / "planner.py"
    run_sh = runtime_dir / "run.sh"
    planner_raw = assert_regular_single_link(planner_py, max_bytes=256_000)
    run_sh_raw = assert_regular_single_link(run_sh, max_bytes=64_000)
    planner_sha = sha256_bytes(planner_raw)
    run_sh_sha = sha256_bytes(run_sh_raw)
    if planner_sha != EXPECTED_PLANNER_PY_SHA256:
        raise RuntimeError(
            f"RUNTIME_PIN_MISMATCH: planner.py sha256 {planner_sha} != expected {EXPECTED_PLANNER_PY_SHA256}"
        )
    if run_sh_sha != EXPECTED_RUN_SH_SHA256:
        raise RuntimeError(
            f"RUNTIME_PIN_MISMATCH: run.sh sha256 {run_sh_sha} != expected {EXPECTED_RUN_SH_SHA256}"
        )
    return {
        "runtime_dir": str(runtime_dir.resolve()),
        "planner_py_sha256": planner_sha,
        "run_sh_sha256": run_sh_sha,
    }


def resolve_codex_executable(explicit_path: Path | None = None) -> Path:
    if explicit_path is not None:
        return explicit_path.resolve()
    env_override = os.environ.get("PROTOMIND_PLANNER_CODEX_PATH")
    if env_override:
        return Path(env_override).resolve()
    if MANIFEST_PATH.is_file():
        manifest = load_manifest()
        pinned = manifest.get("windows_runtime_environment", {}).get("codex_executable")
        if pinned and Path(pinned).is_file():
            return Path(pinned).resolve()
    which = shutil.which("codex")
    if which:
        return Path(which).resolve()
    if os.name == "nt":
        ps = subprocess.run(
            [
                "powershell.exe", "-NoProfile", "-Command",
                "$p = Get-AppxPackage -Name OpenAI.Codex | Select-Object -First 1; "
                "if ($p) { Join-Path $p.InstallLocation 'app\\resources\\codex.exe' }",
            ],
            capture_output=True, text=True, timeout=15, check=False,
        )
        candidate = ps.stdout.strip()
        if candidate and Path(candidate).is_file():
            return Path(candidate).resolve()
    raise RuntimeError("CODEX_NOT_FOUND: unable to resolve pinned codex.exe")


def verify_codex_pin(codex_path: Path, expected_sha256: str | None = None) -> dict:
    """Verify codex.exe is a regular single-link file matching the pinned SHA-256."""
    if expected_sha256 is None:
        manifest = load_manifest()
        expected_sha256 = manifest["windows_runtime_environment"]["codex_sha256"]
    assert_no_reparse_ancestors(codex_path)
    st = os.lstat(codex_path)
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        raise RuntimeError(f"CODEX_PIN_MISMATCH: unsafe executable file: {codex_path}")
    actual_sha = sha256_file(codex_path)
    if actual_sha.lower() != expected_sha256.lower():
        raise RuntimeError(
            f"CODEX_PIN_MISMATCH: {codex_path} sha256 {actual_sha} != expected {expected_sha256}"
        )
    return {"codex_path": str(codex_path), "codex_sha256": actual_sha}


def windows_to_wsl_path(path: Path) -> str:
    resolved = path.resolve()
    posix = resolved.as_posix()
    if len(posix) >= 3 and posix[1:3] == ":/":
        return f"/mnt/{posix[0].lower()}/{posix[3:]}"
    return posix
