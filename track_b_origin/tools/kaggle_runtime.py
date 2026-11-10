"""Entry point imported by the generated Kaggle notebook."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import zipfile

from track_b_origin.persistence import write_json


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(root, output, payload_sha, *, steps=1024):
    import torch

    output.mkdir(exist_ok=True, parents=True)
    checkpoint_root = output/"origin_workers"
    checkpoint_root.mkdir(exist_ok=True)
    status = {"payload_sha256": payload_sha, "torch": str(torch.__version__),
              "cuda": torch.version.cuda, "workers": {}, "experiment": "STARTED"}
    workers = {}
    try:
        devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        status["devices"] = devices
        if len(devices) != 2 or not all("T4" in name for name in devices):
            raise RuntimeError("TESLA_T4_X2_REQUIRED")
        worker_code = (
            "import subprocess,sys\n"
            "from pathlib import Path\n"
            "out=Path(sys.argv[1]); indices=sys.argv[2:]; steps=indices.pop(0)\n"
            "test=subprocess.run([sys.executable,'-m','pytest','-q','track_b_origin/tests',"
            "'--junitxml='+str(out/'tests.xml')],check=False).returncode\n"
            "command=[sys.executable,'-m','track_b_origin.tools.run','--device','cuda:0',"
            "'--out',str(out),'--steps',steps,'--seed-index',*indices,'--resume']\n"
            "pre=out/'E0-progress_cells-m137-e2101'/'checkpoint.pt'\n"
            "first=0\n"
            "if '0' in indices and not pre.exists():\n"
            "    first=subprocess.run(command+['--seed-index','0','--environment','E0','--arm',"
            "'progress_cells','--stop-at','181'],check=False).returncode\n"
            "suite=subprocess.run(command,check=False).returncode\n"
            "print({'test':test,'checkpoint_phase':first,'suite':suite},flush=True)\n"
            "sys.exit(bool(test or first or suite))\n"
        )
        for i, seeds in enumerate((["0", "2"], ["1"])):
            folder = checkpoint_root/f"gpu_{i}"
            folder.mkdir(exist_ok=True)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(i), "ORIGIN_CUDA_TEST": "1",
                   "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "OPENBLAS_NUM_THREADS": "1",
                   "OMP_NUM_THREADS": "1"}
            with (folder/"worker.log").open("ab") as log:
                workers[i] = subprocess.Popen([sys.executable, "-c", worker_code,
                                               str(folder), str(steps), *seeds],
                                              cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
            status["workers"][str(i)] = {"seed_indices": seeds, "device_name": devices[i]}
        for i, process in workers.items():
            status["workers"][str(i)]["exit_code"] = process.wait()
        status["experiment"] = "PASS" if all(p.returncode == 0 for p in workers.values()) else "PARTIAL_FAILURE"
    except Exception:
        status["experiment"] = "PARTIAL_FAILURE"
        (checkpoint_root/"launcher_failure.log").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        for process in workers.values():
            if process.poll() is None:
                process.wait()
        write_json(checkpoint_root/"gpu_execution_status.json", status)
        files = sorted(path for path in checkpoint_root.rglob("*") if path.is_file()
                       and path.name != "file_hashes.json")
        hashes = {path.relative_to(checkpoint_root).as_posix(): sha(path) for path in files}
        write_json(checkpoint_root/"file_hashes.json", hashes)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        archive = output/f"ProtoMind_TrackB_Origin_v0.1_GPU_Results_{stamp}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
            for path in [*files, checkpoint_root/"file_hashes.json"]:
                z.write(path, path.relative_to(checkpoint_root))
        write_json(output/"gpu_archive_receipt.json",
                   dict(name=archive.name, sha256=sha(archive), experiment=status["experiment"]))
    print(json.dumps(status), flush=True)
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

