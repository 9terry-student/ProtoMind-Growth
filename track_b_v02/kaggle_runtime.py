"""Kaggle worker orchestration with independent device processes and resumable archives."""
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import traceback
import zipfile

from track_b_origin.persistence import write_json

NAME = "ProtoMind_TrackB_Origin_v0.2"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def worker(folder, indices):
    from .experiment import SEEDS
    statuses = {}
    commands = [
        ("regressions", [sys.executable, "-m", "pytest", "-q", "track_b_origin/tests", "track_b_v02/tests",
                         "--junitxml="+str(folder/"regressions.xml")])
    ]
    seed = indices[0]
    model, environment = SEEDS[int(seed)]
    for label, module, arm in [("origin", "track_b_v02.run", "active"),
                               ("legacy", "track_b_origin.tools.run", "progress_cells")]:
        root = folder/label
        base = [sys.executable, "-m", module, "--out", str(root), "--device", "cuda:0", "--resume"]
        pre = root/f"E0-{arm}-m{model}-e{environment}"/"checkpoint.pt"
        if not pre.exists():
            commands.append((label+"_interrupt", [*base, "--seed-index", seed, "--environment", "E0",
                                                   "--arm", arm, "--stop-at", "181"]))
        commands.append((label, [*base, "--seed-index", *indices]))
    for name, command in commands:
        statuses[name] = subprocess.run(command, check=False).returncode
        write_json(folder/"worker_status.json", statuses)
    return int(any(statuses.values()))


def run(root, output, payload_sha):
    import torch

    output.mkdir(exist_ok=True, parents=True)
    checkpoint_root = output/"origin_v02_workers"
    checkpoint_root.mkdir(exist_ok=True)
    status = {"payload_sha256": payload_sha, "torch": str(torch.__version__), "cuda": torch.version.cuda,
              "workers": {}, "experiment": "STARTED", "pretrained_weights": 0, "initial_cells": 0}
    workers = {}
    try:
        devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        status["devices"] = devices
        if len(devices) != 2 or not all("T4" in name for name in devices):
            raise RuntimeError("TESLA_T4_X2_REQUIRED")
        for i, seeds in enumerate((["0", "2"], ["1"])):
            folder = checkpoint_root/f"gpu_{i}"
            folder.mkdir(exist_ok=True)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(i), "ORIGIN_CUDA_TEST": "1",
                   "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
            with (folder/"worker.log").open("ab") as log:
                workers[i] = subprocess.Popen([sys.executable, "-m", "track_b_v02.kaggle_runtime",
                                               str(folder), *seeds], cwd=root, env=env,
                                              stdout=log, stderr=subprocess.STDOUT)
            status["workers"][str(i)] = {"seed_indices": seeds, "device_name": devices[i]}
        for i, process in workers.items():
            status["workers"][str(i)]["exit_code"] = process.wait()
        status["experiment"] = "PASS" if all(p.returncode == 0 for p in workers.values()) else "PARTIAL_FAILURE"
    except Exception:
        status["experiment"] = "PARTIAL_FAILURE"
        (checkpoint_root/"launcher_failure.log").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        for i, process in workers.items():
            if process.poll() is None:
                status["workers"][str(i)]["exit_code"] = process.wait()
        write_json(checkpoint_root/"gpu_execution_status.json", status)
        files = sorted(p for p in checkpoint_root.rglob("*") if p.is_file() and p.name != "file_hashes.json")
        write_json(checkpoint_root/"file_hashes.json", {p.relative_to(checkpoint_root).as_posix(): digest(p) for p in files})
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        archive = output/f"{NAME}_GPU_Results_{stamp}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
            for path in [*files, checkpoint_root/"file_hashes.json"]:
                z.write(path, path.relative_to(checkpoint_root))
        write_json(output/"gpu_archive_receipt.json",
                   dict(name=archive.name, sha256=digest(archive), experiment=status["experiment"]))
    print(status, flush=True)
    return archive


def upload_result(archive, output):
    from track_b_origin.tools.drive import credentials, official_folder, upload

    try:
        auth = credentials(kaggle=True)
        folder = official_folder(auth)
        result = {"status": "PASS", "receipt": upload(auth, folder["id"], archive)}
    except RuntimeError as exc:
        result = {"status": "FAILED", "reason": str(exc)}
    except Exception:
        result = {"status": "FAILED", "reason": "UPLOAD_UNEXPECTED_ERROR"}
    write_json(output/"drive_upload_status.json", result)
    print("Drive upload:", result["status"], result.get("reason", ""), flush=True)


if __name__ == "__main__":
    raise SystemExit(worker(Path(sys.argv[1]), sys.argv[2:]))
