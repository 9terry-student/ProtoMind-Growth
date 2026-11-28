"""Build deterministic A3 ZIP and self-contained Kaggle notebook from the frozen tree."""
import base64
import hashlib
import io
import json
import textwrap
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
PACKAGE = "R006_STAGE0A_A3_SOURCE.zip"
NOTEBOOK = "R006_STAGE0A_KAGGLE_CPU_A3.ipynb"


def cell(kind, text, cell_id):
    value = dict(cell_type=kind, id=cell_id, metadata={}, source=text.splitlines(keepends=True))
    if kind == "code":
        value.update(execution_count=None, outputs=[])
    return value


def build():
    frozen = json.loads((HERE / "stage0a/FROZEN_MANIFEST.json").read_bytes())
    archive = io.BytesIO()
    with ZipFile(archive, "w", ZIP_DEFLATED) as file:
        for name in sorted([*(f"stage0a/{name}" for name in frozen["files"]),
                            "stage0a/FROZEN_MANIFEST.json", "test_a3_faults.py"]):
            data = (HERE / name).read_bytes()
            if name.removeprefix("stage0a/") in frozen["files"]:
                assert hashlib.sha256(data).hexdigest() == frozen["files"][Path(name).name], name
            info = ZipInfo(name)
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            file.writestr(info, data)
    blob = archive.getvalue()
    digest = hashlib.sha256(blob).hexdigest()
    (HERE / PACKAGE).write_bytes(blob)
    markdown = """# Research 006 Stage 0a A3
Accelerator **None** · CPU FP64 · PROCS 4 · MILESTONE off.

Attach one private Kaggle Dataset containing the original R4-1 ZIP or its three numbered parts.
Set DATASET_DIR to that dataset root if auto-discovery finds more than one input.
Run all cells. The two archived root 276001 family jobs gate all remaining jobs and are retained
for the full verdict. The last cell prints the result ZIP path and SHA-256. Download it under Outputs
even on engineering hold. The code is embedded and no extra Kaggle Input is required.
"""
    config = """from pathlib import Path

DATASET_DIR = None  # e.g. Path('/kaggle/input/.../r41-raw')
PROCS = 4
MILESTONE = 'off'
"""
    wrapped = "\n".join(textwrap.wrap(base64.b64encode(blob).decode(), 100))
    code = 'SOURCE_SHA256 = ' + repr(digest) + '\nSOURCE_B64 = """\n' + wrapped + '\n"""\n'
    code += '''
import base64
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import traceback
from zipfile import ZipFile, ZIP_DEFLATED

RAW = 'PM_ASTRA_NEXT_REV4_R41_DEV_RESULTS.zip'
PARTS = [f'{RAW}.part{i:02d}' for i in (1, 2, 3)]
output = Path(tempfile.mkdtemp(prefix='R006_A3_', dir='/kaggle/working'))
work = output / 'attempts'
log = output / 'notebook_launcher.log'
package = output / 'source'
returncode = None

def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()

def input_args():
    roots = {Path(DATASET_DIR)} if DATASET_DIR is not None else {
        p.parent for name in (RAW, PARTS[0]) for p in Path('/kaggle/input').rglob(name)
    }
    choices = []
    for root in sorted(roots):
        if (root / RAW).is_file():
            choices.append(['--raw', str(root / RAW)])
        elif all((root / name).is_file() for name in PARTS):
            choices.append(['--parts', str(root)])
    if len(choices) != 1:
        raise ValueError('Select one dataset directory with the full ZIP or all three parts')
    return choices[0]

try:
    payload = base64.b64decode(''.join(SOURCE_B64.split()), validate=True)
    if hashlib.sha256(payload).hexdigest() != SOURCE_SHA256:
        raise ValueError('Embedded A3 source SHA-256 mismatch')
    package.mkdir()
    with ZipFile(io.BytesIO(payload)) as codezip:
        codezip.extractall(package)
    argv = [sys.executable, '-B', '-m', 'stage0a.run_all', *input_args(), '--work',
            str(work), '--procs', str(PROCS), '--milestone', MILESTONE]
    with log.open('w', encoding='utf-8') as file:
        file.write(repr(argv) + '\\n')
        file.flush()
        returncode = subprocess.run(argv, cwd=package, stdout=file, stderr=subprocess.STDOUT,
                                    env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''}).returncode
    if returncode:
        raise RuntimeError(f'Stage 0a launcher exit {returncode}')
    if len(list(work.glob('R006_STAGE0A_A3_*/R006_STAGE0A_A3_RESULTS.zip'))) != 1:
        raise ValueError('Missing or ambiguous runner result archive')
except (Exception, KeyboardInterrupt):
    with log.open('a', encoding='utf-8') as file:
        file.write(traceback.format_exc())
    raise
finally:
    results = list(work.glob('R006_STAGE0A_A3_*/R006_STAGE0A_A3_RESULTS.zip'))
    if len(results) == 1:
        result = results[0]
    else:
        result = output / 'R006_STAGE0A_A3_LAUNCH_HOLD.zip'
        status = output / 'STAGE0A_STATUS.json'
        status.write_text(json.dumps({'status': 'STAGE0A_ENGINEERING_HOLD',
                                      'STAGE0A_PASS': False, 'full_scientific_verdict': False,
                                      'launcher_returncode': returncode, 'expected_source_sha256': SOURCE_SHA256},
                                     indent=2), encoding='utf-8')
        files = [status, log] if log.is_file() else [status]
        excluded = {RAW}
        files.extend(p for p in work.rglob('*') if p.is_file() and p.name not in excluded
                     and 'source' not in p.relative_to(work).parts)
        table = {p.relative_to(output).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p)) for p in files}
        with ZipFile(result, 'w', ZIP_DEFLATED) as file:
            for p in files:
                file.write(p, p.relative_to(output).as_posix())
            file.writestr('RESULTS_MANIFEST.json', json.dumps(table, indent=2))
    if log.is_file():
        print(log.read_text(encoding='utf-8', errors='replace')[-12000:])
    print('Results:', result, 'SHA-256:', sha(result), flush=True)
'''
    nb = dict(
        nbformat=4,
        nbformat_minor=5,
        metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                      language_info=dict(name="python"),
                      kaggle=dict(accelerator="none", isGpuEnabled=False, isInternetEnabled=False)),
        cells=[cell("markdown", markdown, "a3-instructions"), cell("code", config, "a3-config"),
               cell("code", code, "a3-execute")],
    )
    (HERE / NOTEBOOK).write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(PACKAGE, digest)
    print(NOTEBOOK, hashlib.sha256((HERE / NOTEBOOK).read_bytes()).hexdigest())


if __name__ == "__main__":
    build()
