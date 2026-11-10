"""Strict two-device Kaggle runner with per-process logs and a recoverable ZIP."""
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import traceback
import zipfile

from track_b_origin.persistence import write_json
from track_b_v02.kaggle_runtime import digest
from .build import NAME


def worker(folder, indices):
    base = [sys.executable, "-m", "track_b_v03.run", "--device", "cuda:0",
            "--out", str(folder/"confirm"), "--resume"]
    commands = [
        ("tests", [sys.executable, "-m", "pytest", "-q", "track_b_origin/tests", "track_b_v02/tests",
                   "track_b_v03/tests", "--junitxml="+str(folder/"tests.xml")]),
        ("interrupt", [*base, "--seed-index", indices[0], "--environment", "E0", "--stop-at", "3"]),
        ("resume", [*base, "--seed-index", *indices]),
    ]
    statuses = {}
    for name, command in commands:
        print(name, flush=True)
        statuses[name] = subprocess.run(command, check=False).returncode
        write_json(folder/"worker_status.json", statuses)
    return int(any(statuses.values()))


def run(root, output, payload_sha):
    import torch

    evidence = output/"origin_v03_workers"
    evidence.mkdir(exist_ok=True, parents=True)
    status = dict(payload_sha256=payload_sha, torch=str(torch.__version__), cuda=torch.version.cuda,
                  initial_cells=0, pretrained_weights=0, workers={}, experiment="STARTED")
    workers = {}
    try:
        devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        status["devices"] = devices
        status["device_properties"] = [str(torch.cuda.get_device_properties(i)) for i in range(len(devices))]
        if len(devices) != 2 or not all("Tesla T4" in name for name in devices):
            raise RuntimeError("TESLA_T4_X2_REQUIRED")
        for i, indices in enumerate((["0","2"], ["1"])):
            folder = evidence/f"gpu_{i}"
            folder.mkdir(exist_ok=True)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(i), "ORIGIN_CUDA_TEST": "1",
                   "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
            with (folder/"worker.log").open("ab") as log:
                workers[i] = subprocess.Popen([sys.executable, "-m", "track_b_v03.kaggle_runtime",
                                                str(folder), *indices], cwd=root, env=env,
                                               stdout=log, stderr=subprocess.STDOUT)
            status["workers"][str(i)] = {"seeds": indices, "name": devices[i]}
        for i, process in workers.items():
            status["workers"][str(i)]["exit_code"] = process.wait()
        status["experiment"] = "PASS" if all(p.returncode == 0 for p in workers.values()) else "PARTIAL_FAILURE"
    except Exception:
        status["experiment"] = "PARTIAL_FAILURE"
        (evidence/"launcher_failure.log").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        for i, process in workers.items():
            status["workers"][str(i)]["exit_code"] = process.wait()
        write_json(evidence/"gpu_execution_status.json", status)
        paths = sorted(p for p in evidence.rglob("*") if p.is_file() and p.name != "file_hashes.json")
        write_json(evidence/"file_hashes.json", {p.relative_to(evidence).as_posix(): digest(p) for p in paths})
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        archive = output/f"{NAME}_GPU_Results_{stamp}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
            for path in [*paths, evidence/"file_hashes.json"]:
                z.write(path, path.relative_to(evidence))
        write_json(output/"gpu_archive_receipt.json", dict(name=archive.name, sha256=digest(archive),
                                                          experiment=status["experiment"]))
    print(status, flush=True)
    return archive


if __name__ == "__main__":
    raise SystemExit(worker(Path(sys.argv[1]), sys.argv[2:]))
