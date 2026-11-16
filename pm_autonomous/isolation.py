"""OS-agnostic AST inspection & read-only CPU isolation runner."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict

from .adapters.base import PlatformAdapter
from .core import atomic_write_json, once_write_json, sha_file


def equivalent(a: Any, b: Any, *, rel_tol: float = 1e-7, abs_tol: float = 1e-10) -> bool:
    """ContraMamba recursive numeric/structure equivalence verifier.

    Distinct bool vs int handling; finite float comparison within tolerance.
    """
    if type(a) in (float, int) and type(b) in (float, int):
        return (
            math.isfinite(a)
            and math.isfinite(b)
            and math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)
        )
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equivalent(a[k], b[k], rel_tol=rel_tol, abs_tol=abs_tol) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(equivalent(x, y, rel_tol=rel_tol, abs_tol=abs_tol) for x, y in zip(a, b))
    return a == b

ALLOWED_IMPORTS: frozenset[str] = frozenset({"json", "math", "collections", "decimal", "hashlib", "sys"})
FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "type",
        "input",
        "breakpoint",
        "__import__",
    }
)


def inspect_source(source: str) -> bool:
    """Reject forbidden imports, dynamic reflection, private attributes, and non-PM harness names."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_IMPORTS:
                    raise RuntimeError(f"FORBIDDEN_OPERATION:import:{alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module not in ALLOWED_IMPORTS:
                raise RuntimeError(f"FORBIDDEN_OPERATION:import_from:{node.module}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise RuntimeError(f"FORBIDDEN_OPERATION:private:{node.attr}")
        elif isinstance(node, ast.Name) and (
            node.id in FORBIDDEN_NAMES or (node.id.startswith("__") and node.id != "__name__")
        ):
            raise RuntimeError(f"FORBIDDEN_OPERATION:name:{node.id}")
    if any(
        isinstance(node, ast.FunctionDef) and node.name in ("analyze_row", "analyze_records")
        for node in tree.body
    ):
        raise RuntimeError("MAMBA_FIXED_HARNESS_NOT_PM")
    return True


ISOLATED_HARNESS_CODE = r"""
import builtins, collections, decimal, hashlib, json, math, pathlib, sys

code_path = pathlib.Path(sys.argv[1]).resolve()
input_path = pathlib.Path(sys.argv[2]).resolve()
expected = sys.argv[3]
source_bytes = code_path.read_bytes()
code = compile(source_bytes, str(code_path), "exec")
sys.argv = [str(code_path), str(input_path), expected]

class BoundedOutput:
    def __init__(self, stream):
        self.stream = stream
        self.remaining = 2 * 1024 * 1024
    def write(self, text):
        self.remaining -= len(text.encode("utf-8"))
        if self.remaining < 0:
            raise RuntimeError("CPU_OUTPUT_LIMIT")
        return self.stream.write(text)
    def flush(self):
        return self.stream.flush()

class ReadOnlyModuleProxy:
    def __init__(self, name, mapping):
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_mapping", dict(mapping))
    def __getattr__(self, item):
        m = object.__getattribute__(self, "_mapping")
        if item not in m:
            raise AttributeError("CPU_MODULE_ATTRIBUTE_DENIED:" + object.__getattribute__(self, "_name") + "." + item)
        return m[item]
    def __setattr__(self, key, value):
        raise PermissionError("CPU_MODULE_MUTATION_DENIED")

sys.stdout = BoundedOutput(sys.stdout)
sys.stderr = BoundedOutput(sys.stderr)

def audit(event, args):
    if event == "open":
        path, mode, flags = args
        if not isinstance(mode, str) or any(c in mode for c in "wax+"):
            raise PermissionError("CPU_READ_ONLY")
        if not isinstance(flags, int) or flags & (1 | 2 | 64 | 512 | 1024):
            raise PermissionError("CPU_READ_ONLY_FLAGS")
        if not isinstance(path, str) or pathlib.Path(path).resolve() != input_path:
            raise PermissionError("CPU_INPUT_READ_DENIED")
    if event.startswith(("socket.", "subprocess.", "ctypes.", "winreg.")) or event in {
        "os.system", "os.spawn", "os.posix_spawn", "os.exec", "os.startfile",
        "os.fork", "os.remove", "os.rmdir", "os.mkdir", "os.rename",
        "os.replace", "os.truncate", "os.chmod", "os.link", "os.symlink",
        "os.listdir", "os.scandir", "os.chdir",
    }:
        raise PermissionError("CPU_SIDE_EFFECT_DENIED:" + event)

sys.addaudithook(audit)

BUILTINS = {
    "__build_class__": builtins.__build_class__,
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "filter": filter, "float": float, "int": int,
    "isinstance": isinstance, "len": len, "list": list, "map": map,
    "max": max, "min": min, "next": next, "object": object, "open": open, "pow": pow,
    "print": print, "range": range, "round": round, "set": set,
    "sorted": sorted, "str": str, "sum": sum, "super": super, "tuple": tuple, "zip": zip,
    "Exception": Exception, "RuntimeError": RuntimeError, "ValueError": ValueError,
}

MODULES = {
    "json": ReadOnlyModuleProxy("json", {"loads": json.loads, "dumps": json.dumps}),
    "math": ReadOnlyModuleProxy("math", {k: getattr(math, k) for k in ("isfinite", "isclose", "sqrt", "exp", "log", "fabs", "floor", "ceil")}),
    "collections": ReadOnlyModuleProxy("collections", {"Counter": collections.Counter, "defaultdict": collections.defaultdict}),
    "decimal": ReadOnlyModuleProxy("decimal", {"Decimal": decimal.Decimal, "getcontext": decimal.getcontext}),
    "hashlib": ReadOnlyModuleProxy("hashlib", {"sha256": hashlib.sha256}),
    "sys": ReadOnlyModuleProxy("sys", {"argv": sys.argv}),
}

def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0 or name not in MODULES:
        raise ImportError("CPU_IMPORT_DENIED:" + str(name))
    return MODULES[name]

BUILTINS["__import__"] = safe_import
exec(code, {"__builtins__": BUILTINS, "__name__": "__main__"})
"""


def run_isolated_source(
    *,
    source: str,
    input_path: Path,
    output_path: Path,
    work_dir: Path,
    adapter: PlatformAdapter,
    python_exe: str = sys.executable,
    timeout: int = 30,
) -> Dict[str, Any]:
    """Execute untrusted pure-Python analysis source inside strict isolated CPU sandbox."""
    inspect_source(source)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    code_path = work_dir / "analysis.py"
    if code_path.exists() and code_path.read_text(encoding="utf-8") != source:
        raise RuntimeError("INTEGRITY_FAILURE:source conflict")
    if not code_path.exists():
        code_path.write_text(source, encoding="utf-8", newline="\n")

    harness_path = work_dir / "_cpu_harness.py"
    if not harness_path.exists() or harness_path.read_text(encoding="utf-8") != ISOLATED_HARNESS_CODE:
        harness_path.write_text(ISOLATED_HARNESS_CODE, encoding="utf-8", newline="\n")

    input_sha = sha_file(input_path)
    env = adapter.isolated_subprocess_env()
    proc = subprocess.run(
        [python_exe, "-I", "-S", "-X", "utf8", str(harness_path), str(code_path), str(input_path), input_sha],
        cwd=work_dir,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
    )
    atomic_write_json(
        work_dir / "EXECUTION.json",
        {
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "source_sha256": sha_file(code_path),
            "input_sha256": input_sha,
        },
    )
    if proc.returncode != 0:
        raise RuntimeError(f"TRANSIENT_FAILURE:CPU_CODE:{proc.stderr[-700:]}")
    value = json.loads(proc.stdout)
    if value.get("input_sha256") != input_sha:
        raise RuntimeError("INTEGRITY_FAILURE:analysis input sha256 mismatch")
    once_write_json(output_path, value)
    return value
