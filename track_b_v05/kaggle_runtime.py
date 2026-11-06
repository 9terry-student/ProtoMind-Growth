"""Kaggle execution, dual independent GPU workers and preserved failure evidence."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import traceback
import zipfile

from track_b_origin.persistence import write_json

NAME = "ProtoMind_TrackB_Origin_v0.5"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def worker(folder, seeds):
    base = [sys.executable, "-m", "track_b_v05.experiment"]
    gpu = [*base, "--out", str(folder/"cuda"), "--device", "cuda:0"]
    commands = {
        "tests": [sys.executable, "-m", "pytest", "-q", "track_b_origin/tests", "track_b_v02/tests",
                  "track_b_v03/tests", "track_b_v04/tests", "track_b_v05/tests", "--junitxml="+str(folder/"tests.xml")],
        "checkpoint": [*gpu, "--seed", seeds[0], "--environment", "E5", "--stop"],
        "resume_and_confirm": [*gpu, "--seed", *seeds, "--resume"],
        "cpu_shadow": [*base, "--out", str(folder/"cpu"), "--seed", *seeds],
        "cross_device": [sys.executable, "-m", "track_b_v05.compare", str(folder/"cpu"),
                         str(folder/"cuda"), str(folder/"cross_device.json")],
        "cuda_repeat": [*base, "--out", str(folder/"cuda_repeat"), "--device", "cuda:0",
                        "--seed", seeds[0], "--environment", "E5"],
        "compare_cuda_repeat": [sys.executable, "-m", "track_b_v05.compare", str(folder/"cuda_repeat"),
                               str(folder/"cuda"), str(folder/"cuda_repeat.json"), "--left-device", "cuda:0"],
    }
    # Only the repeated seed/environment is present in the left directory.
    statuses = {}
    for key, command in commands.items():
        with (folder/(key+".log")).open("wb") as log:
            statuses[key] = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
        write_json(folder/"worker_status.json", statuses)
    return int(any(statuses.values()))


def run(root, output, source_hash):
    import torch

    evidence = output/"origin_v05_workers"
    evidence.mkdir(parents=True, exist_ok=True)
    status = dict(source_sha256=source_hash, torch=str(torch.__version__), cuda=torch.version.cuda, workers={})
    processes = {}
    try:
        devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        status["devices"] = devices
        status["device_properties"] = [str(torch.cuda.get_device_properties(i)) for i in range(len(devices))]
        if len(devices) != 2 or any("Tesla T4" not in name for name in devices):
            raise RuntimeError("TESLA_T4_X2_REQUIRED")
        for i, seeds in enumerate((("0", "2"), ("1",))):
            folder = evidence/f"gpu_{i}"
            folder.mkdir(exist_ok=True)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(i), "ORIGIN_CUDA_TEST": "1",
                   "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                   "MKL_NUM_THREADS": "1", "PYTHONPATH": str(root)}
            with (folder/"launcher.log").open("wb") as log:
                processes[i] = subprocess.Popen(
                    [sys.executable, "-m", "track_b_v05.kaggle_runtime", str(folder), *seeds],
                    cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
            status["workers"][i] = dict(seeds=seeds)
    except Exception:
        (evidence/"launcher_failure.log").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        for i, process in processes.items():
            status["workers"][i]["exit_code"] = process.wait()
        status["experiment"] = ("PASS" if len(processes)==2 and all(p.returncode==0 for p in processes.values())
                                else "PARTIAL_FAILURE")
        write_json(evidence/"gpu_execution_status.json", status)
        files = sorted(p for p in evidence.rglob("*") if p.is_file() and p.name != "file_hashes.json")
        manifest = evidence/"file_hashes.json"
        write_json(manifest, {p.relative_to(evidence).as_posix(): digest(p) for p in files})
        archive = output/(NAME+"_GPU_Results.zip")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
            for path in [*files, manifest]:
                z.write(path, path.relative_to(evidence))
        write_json(output/"gpu_archive_receipt.json", dict(name=archive.name, sha256=digest(archive),
                                                          experiment=status["experiment"]))
    print(status, flush=True)
    return archive


if __name__ == "__main__":
    raise SystemExit(worker(Path(sys.argv[1]), sys.argv[2:]))
