"""Run two isolated Kaggle workers, preserving partial outputs and upload status."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import traceback
import zipfile

from track_b_origin.persistence import write_json


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def worker(folder, indices):
    base = [sys.executable, "-m", "track_b_v04.run", "--device", "cuda:0", "--out", str(folder/"cuda")]
    commands = {
        "tests": [sys.executable, "-m", "pytest", "-q", "track_b_origin/tests", "track_b_v02/tests",
                  "track_b_v03/tests", "track_b_v04/tests", "--junitxml="+str(folder/"tests.xml")],
        "interrupt": [*base, "--seed-index", indices[0], "--environment", "E0", "--stop-at", "3"],
        "resume": [*base, "--seed-index", *indices, "--resume"],
        "cpu_shadow": [sys.executable, "-m", "track_b_v04.run", "--out", str(folder/"cpu"),
                       "--seed-index", *indices, "--shadow", "--resume"],
        "compare": [sys.executable, "-m", "track_b_v04.compare", str(folder/"cpu"), str(folder/"cuda"),
                    str(folder/"comparison.json"), "--transplant", "cuda:0"],
    }
    status = {}
    for name, args in commands.items():
        print(name, flush=True)
        status[name] = subprocess.run(args, check=False).returncode
        write_json(folder/"worker_status.json", status)
    return int(any(status.values()))


def run(root, output, payload_sha):
    import torch

    evidence = output/"origin_v04_workers"
    evidence.mkdir(parents=True, exist_ok=True)
    status = dict(payload_sha256=payload_sha, torch=str(torch.__version__), cuda=torch.version.cuda,
                  workers={}, experiment="STARTED")
    workers = {}
    try:
        devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        status["devices"] = devices
        status["device_properties"] = [str(torch.cuda.get_device_properties(i)) for i in range(len(devices))]
        if len(devices)!=2 or any("Tesla T4" not in name for name in devices):
            raise RuntimeError("TESLA_T4_X2_REQUIRED")
        for i, indices in enumerate((["0","2"],["1"])):
            folder = evidence/f"gpu_{i}"
            folder.mkdir(exist_ok=True)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES":str(i), "ORIGIN_CUDA_TEST":"1",
                   "CUBLAS_WORKSPACE_CONFIG":":4096:8", "OPENBLAS_NUM_THREADS":"1",
                   "OMP_NUM_THREADS":"1", "MKL_NUM_THREADS":"1"}
            with (folder/"worker.log").open("wb") as log:
                workers[i] = subprocess.Popen(
                    [sys.executable,"-m","track_b_v04.kaggle_runtime",str(folder),*indices],
                    cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
            status["workers"][str(i)] = dict(indices=indices, device=devices[i])
        for i, process in workers.items():
            status["workers"][str(i)]["exit_code"] = process.wait()
        status["experiment"] = "PASS" if all(p.returncode==0 for p in workers.values()) else "PARTIAL_FAILURE"
    except Exception:
        status["experiment"] = "PARTIAL_FAILURE"
        (evidence/"launcher_failure.log").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        for i, process in workers.items():
            status["workers"][str(i)]["exit_code"] = process.wait()
        write_json(evidence/"gpu_execution_status.json", status)
        files = sorted(p for p in evidence.rglob("*") if p.is_file() and p.name!="file_hashes.json")
        manifest = evidence/"file_hashes.json"
        write_json(manifest, {p.relative_to(evidence).as_posix():digest(p) for p in files})
        archive = output/"ProtoMind_TrackB_Origin_v0.4_GPU_Results.zip"
        with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            for path in [*files,manifest]:
                z.write(path,path.relative_to(evidence))
        write_json(output/"gpu_archive_receipt.json",dict(name=archive.name, sha256=digest(archive),
                                                         experiment=status["experiment"]))
    print(status, flush=True)
    return archive


if __name__=="__main__":
    raise SystemExit(worker(Path(sys.argv[1]),sys.argv[2:]))
