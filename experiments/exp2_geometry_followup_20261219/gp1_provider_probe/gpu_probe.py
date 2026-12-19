import os
import subprocess
import threading
import time

t0 = time.time()
threading.Timer(200, os._exit, (3,)).start()
print("start_epoch", t0, flush=True)
print(subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv"],
                     capture_output=True, text=True).stdout, flush=True)
for i in range(40):
    line = f"{i} {time.time() - t0:.1f}"
    print(line, flush=True)
    with open("/kaggle/working/beats.txt", "a") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())
    time.sleep(5)
