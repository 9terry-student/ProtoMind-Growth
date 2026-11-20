"""Build a pending fixture manifest after authoring, outside the sealed run path."""
import sys
from pathlib import Path

root = Path("cycle15_exec_lock").resolve()
sys.path.insert(0, str(root))
from runner import MANIFEST, hash_bytes, runtime_receipt
from wire import canonical

files = {path.relative_to(root).as_posix(): hash_bytes(path.read_bytes())
         for path in root.rglob("*") if path.is_file() and path.name != MANIFEST}
body = canonical({"scope": "EXECUTABLE_LOCK_PENDING", "runtime": runtime_receipt(), "files": files}) + b"\n"
(root / MANIFEST).write_bytes(body)
print(hash_bytes(body))
