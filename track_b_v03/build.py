"""Release code-only Kaggle notebook and embedded, byte-verified source."""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import zipfile

NAME = "ProtoMind_TrackB_Origin_v0.3"
NOTEBOOK = "KAGGLE_"+NAME+"_T4x2.ipynb"


def build(output):
    root = Path(__file__).resolve().parents[1]
    selected = [p for pkg in ("track_b_origin", "track_b_v02", "track_b_v03")
                for p in (root/pkg).rglob("*") if p.is_file() and p.suffix in (".py", ".md", ".txt")]
    selected += [root/name for name in ("README.md", "README_v02.md", "PROTOCOL.json", "PROTOCOL_v02.json")]
    files = {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(selected)}
    output.mkdir(exist_ok=True, parents=True)
    source = output/(NAME+"_Source.zip")
    with zipfile.ZipFile(source, "w") as z:
        for path, data in files.items():
            z.writestr(zipfile.ZipInfo(path, (2026, 11, 6, 0, 0, 0)), data,
                       compress_type=zipfile.ZIP_DEFLATED)
    packed = source.read_bytes()
    bootstrap = f"""import base64, hashlib, io, os, sys, zipfile
from pathlib import Path
OUT = Path(os.environ.get('ORIGIN_OUTPUT', '/kaggle/working')).resolve()
ROOT = OUT / 'origin_v03_source'
PAYLOAD_SHA = {sha256(packed).hexdigest()!r}
FILE_SHA = {dict((p, sha256(data).hexdigest()) for p,data in files.items())!r}
PACKED = {base64.b64encode(packed).decode()!r}
raw = base64.b64decode(PACKED, validate=True)
if hashlib.sha256(raw).hexdigest() != PAYLOAD_SHA:
    raise ValueError('Embedded ZIP SHA-256 mismatch')
with zipfile.ZipFile(io.BytesIO(raw)) as z:
    if set(z.namelist()) != set(FILE_SHA) or z.testzip() is not None:
        raise ValueError('Unexpected or corrupt archive files')
    for path, digest in FILE_SHA.items():
        if hashlib.sha256(z.read(path)).hexdigest() != digest:
            raise ValueError('Embedded file SHA-256 mismatch: '+path)
    z.extractall(ROOT)
sys.path.insert(0, str(ROOT))
print('Embedded source verified', PAYLOAD_SHA, flush=True)
"""
    code = [
        bootstrap,
        "from track_b_v03.kaggle_runtime import run\narchive = run(ROOT, OUT, PAYLOAD_SHA)\n",
        "from track_b_v02.kaggle_runtime import upload_result\nupload_result(archive, OUT)\n",
    ]
    cells = [dict(cell_type="code", id=f"origin-v03-{i}", metadata={}, execution_count=None, outputs=[],
                  source=body.splitlines(keepends=True)) for i, body in enumerate(code)]
    notebook = dict(nbformat=4, nbformat_minor=5, cells=cells,
                    metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                  language_info=dict(name="python"), accelerator="GPU"))
    (output/NOTEBOOK).write_text(json.dumps(notebook, indent=1)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
