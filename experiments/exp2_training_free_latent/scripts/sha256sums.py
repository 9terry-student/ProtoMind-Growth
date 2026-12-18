"""python scripts/sha256sums.py <root> <out_file>: sha256 of every file under root (sorted, posix paths)."""
import hashlib
import sys
from pathlib import Path

root, out = Path(sys.argv[1]), Path(sys.argv[2])
lines = []
for p in sorted(root.rglob("*")):
    if p.is_file() and p.resolve() != out.resolve() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts:
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        lines.append(f"{h}  {p.relative_to(root).as_posix()}")
out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
print(len(lines), "files")
