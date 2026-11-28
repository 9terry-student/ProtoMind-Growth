"""Validate the notebook's embedded bytes and two launcher failures on local CPU."""
import ast
import base64
import hashlib
import json
import tempfile
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

from stage0a.common import jdump
from build_release import NOTEBOOK, PACKAGE

here = Path(__file__).resolve().parent
notebook = json.loads((here / NOTEBOOK).read_text(encoding="utf-8"))
cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
for index, source in enumerate(cells):
    compile(source, f"Cell {index}", "exec")
assigns = ast.parse(cells[-1]).body[:2]
digest, encoded = (ast.literal_eval(node.value) for node in assigns)
payload = base64.b64decode("".join(encoded.split()), validate=True)
assert payload == (here / PACKAGE).read_bytes()
assert hashlib.sha256(payload).hexdigest() == digest
results = dict(embedded_bytes_identical=True, compiled_cells=len(cells), cases={})
for case in ("missing_input", "child_verify_failure"):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        work, input_dir = root / "working", root / "input"
        work.mkdir()
        input_dir.mkdir()
        if case == "child_verify_failure":
            (input_dir / "PM_ASTRA_NEXT_REV4_R41_DEV_RESULTS.zip").write_bytes(b"wrong-bytes")
        source = cells[-1].replace("'/kaggle/working'", repr(str(work))).replace("'/kaggle/input'", repr(str(input_dir)))
        namespace = {}
        exec(cells[0], namespace)
        with redirect_stdout(StringIO()) as out:
            try:
                exec(source, namespace)
            except (RuntimeError, ValueError) as error:
                assert ("launcher exit" if case == "child_verify_failure" else "Select one dataset") in str(error)
            else:
                raise AssertionError("failure path did not fail")
        archives = list(work.rglob("*.zip"))
        assert len(archives) == 1
        with ZipFile(archives[0]) as file:
            members = set(file.namelist())
            man = json.loads(file.read("RESULTS_MANIFEST.json"))
            assert members == set(man) | {"RESULTS_MANIFEST.json"}
            for name, evidence in man.items():
                raw = file.read(name)
                assert len(raw) == evidence["bytes"] and hashlib.sha256(raw).hexdigest() == evidence["sha256"]
            status = json.loads(file.read("STAGE0A_STATUS.json"))
            assert status["status"] == "STAGE0A_ENGINEERING_HOLD" and not status["full_scientific_verdict"]
            if case == "child_verify_failure":
                assert json.loads(file.read("steps.json"))["verify"]["returncodes"] == [1]
        assert "SHA-256:" in out.getvalue()
        results["cases"][case] = dict(passed=True, status=status["status"], archived=sorted(members))
jdump(here / "A3_NOTEBOOK_VALIDATION.json", results)
print("embedded SHA and two local notebook launch failures verified")
