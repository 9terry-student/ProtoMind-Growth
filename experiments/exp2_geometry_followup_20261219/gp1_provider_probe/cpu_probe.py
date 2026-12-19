import os
import time

t0 = time.time()
print("start_epoch", t0, flush=True)
for i in range(90):
    line = f"{i} {time.time() - t0:.1f}"
    print(line, flush=True)
    with open("/kaggle/working/beats.txt", "a") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())
    time.sleep(10)
print("done", time.time() - t0, flush=True)
