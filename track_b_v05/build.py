"""Generate deterministic Source ZIP and a code-only, hash-verified Kaggle notebook."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import zipfile

NAME = "ProtoMind_TrackB_Origin_v0.5"
NOTEBOOK = "KAGGLE_"+NAME+"_T4x2.ipynb"


def build(legacy, output):
    output.mkdir(exist_ok=True,parents=True)
    root = Path(__file__).resolve().parent.parent
    files = {}
    with zipfile.ZipFile(legacy) as previous:
        for name in previous.namelist():
            if name.split("/")[0] in {"track_b_origin","track_b_v02","track_b_v03","track_b_v04"} and not name.endswith("/"):
                files[name]=previous.read(name)
    for p in (root/"track_b_v05").rglob("*"):
        if p.is_file() and p.suffix in (".py",".md",".json") and "__pycache__" not in p.parts:
            files[p.relative_to(root).as_posix()] = p.read_bytes()
    archive = output/(NAME+"_Source.zip")
    with zipfile.ZipFile(archive,"w") as z:
        for path, data in sorted(files.items()):
            z.writestr(zipfile.ZipInfo(path,(2026,11,6,0,0,0)),data,compress_type=zipfile.ZIP_DEFLATED)
    raw = archive.read_bytes()
    payload = hashlib.sha256(raw).hexdigest()
    code = [f"""import base64, hashlib, io, os, sys, zipfile
from pathlib import Path
OUT = Path(os.environ.get("ORIGIN_OUTPUT", "/kaggle/working")).resolve()
ROOT = OUT / "origin_v05_source"
PAYLOAD_SHA = {payload!r}
FILES = {dict((path, hashlib.sha256(data).hexdigest()) for path,data in sorted(files.items()))!r}
raw = base64.b64decode({base64.b64encode(raw).decode()!r}, validate=True)
if hashlib.sha256(raw).hexdigest() != PAYLOAD_SHA:
    raise ValueError("PAYLOAD_SHA_MISMATCH")
with zipfile.ZipFile(io.BytesIO(raw)) as source:
    if set(source.namelist()) != set(FILES):
        raise ValueError("SOURCE_MANIFEST_MISMATCH")
    for path, digest in FILES.items():
        if hashlib.sha256(source.read(path)).hexdigest() != digest:
            raise ValueError("SOURCE_FILE_MISMATCH: "+path)
    source.extractall(ROOT)
sys.path.insert(0, str(ROOT))
print("Embedded source verified", PAYLOAD_SHA, flush=True)
""",
        "from track_b_v05.kaggle_runtime import run\narchive = run(ROOT, OUT, PAYLOAD_SHA)\n",
        "from track_b_v02.kaggle_runtime import upload_result\nupload_result(archive, OUT)\n"]
    cells = [dict(cell_type="code",id=f"origin-v05-{i}",metadata={},execution_count=None,outputs=[],
                  source=text.splitlines(keepends=True)) for i,text in enumerate(code)]
    metadata = dict(kernelspec=dict(display_name="Python 3",language="python",name="python3"),
                    language_info=dict(name="python"),accelerator="GPU")
    (output/NOTEBOOK).write_text(json.dumps(dict(nbformat=4,nbformat_minor=5,metadata=metadata,
                                           cells=cells),indent=1)+"\n",encoding="utf-8")
    print(payload)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("legacy",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    build(args.legacy,args.output)

