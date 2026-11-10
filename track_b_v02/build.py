"""Create a verified source payload and a code-only Kaggle notebook."""
import argparse
import base64
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

from .kaggle_runtime import NAME

NOTEBOOK = "KAGGLE_"+NAME+"_T4x2.ipynb"


def build(output):
    root = Path(__file__).resolve().parents[1]
    selected = [
        *root.glob("track_b_origin/**/*.py"), *root.glob("track_b_v02/**/*.py"),
        root/"track_b_origin"/"README.md", root/"track_b_origin"/"requirements.txt", root/"README.md",
        root/"PROTOCOL.json",
    ]
    files = {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(selected)}
    with io.BytesIO() as payload:
        with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED) as z:
            for path, data in files.items():
                z.writestr(zipfile.ZipInfo(path, (2026, 11, 6, 0, 0, 0)), data, compress_type=zipfile.ZIP_DEFLATED)
        packed = payload.getvalue()
    output.mkdir(exist_ok=True, parents=True)
    (output/(NAME+"_Source.zip")).write_bytes(packed)
    bootstrap = (
        "import base64, hashlib, io, os, sys, zipfile\n"
        "from pathlib import Path\n"
        "os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')\n"
        "OUT = Path(os.environ.get('ORIGIN_OUTPUT', '/kaggle/working')).resolve()\n"
        "ROOT = OUT / 'origin_v02_source'\n"
        f"PAYLOAD_SHA = {sha256(packed).hexdigest()!r}\n"
        f"FILE_SHA = {dict((p, sha256(raw).hexdigest()) for p, raw in files.items())!r}\n"
        f"PACKED = {base64.b64encode(packed).decode()!r}\n"
        "raw = base64.b64decode(PACKED, validate=True)\n"
        "if hashlib.sha256(raw).hexdigest() != PAYLOAD_SHA:\n"
        "    raise ValueError('Embedded ZIP SHA-256 mismatch')\n"
        "with zipfile.ZipFile(io.BytesIO(raw)) as z:\n"
        "    if set(z.namelist()) != set(FILE_SHA):\n"
        "        raise ValueError('Unexpected archive files')\n"
        "    for path, digest in FILE_SHA.items():\n"
        "        if hashlib.sha256(z.read(path)).hexdigest() != digest:\n"
        "            raise ValueError('Embedded file SHA-256 mismatch: '+path)\n"
        "    z.extractall(ROOT)\n"
        "sys.path.insert(0, str(ROOT))\n"
        "print('Embedded source verified', PAYLOAD_SHA, flush=True)\n"
    )
    code = [
        bootstrap,
        "from track_b_v02.kaggle_runtime import run\narchive = run(ROOT, OUT, PAYLOAD_SHA)\n",
        "from track_b_v02.kaggle_runtime import upload_result\nupload_result(archive, OUT)\n",
    ]
    cells = [dict(cell_type="code", id=f"origin-v02-{i}", metadata={}, execution_count=None, outputs=[],
                  source=body.splitlines(keepends=True)) for i, body in enumerate(code)]
    notebook = dict(nbformat=4, nbformat_minor=5, cells=cells,
                    metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                  language_info=dict(name="python"), accelerator="GPU"))
    (output/NOTEBOOK).write_text(json.dumps(notebook, indent=1)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
