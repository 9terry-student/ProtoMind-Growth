"""wait for the first queue (K2, Q, L) to exit, then run F (8 workers, line 2.5 CPU-h)."""
import sys, time, subprocess, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import budget12 as B
pid = int(sys.argv[1])
while B.pid_alive(pid):
    time.sleep(15)
with open(os.path.join(B.RUNS, "f_runner.log"), "w") as f:
    subprocess.call([sys.executable, "scripts_r012/runner12.py", "f", "--workers", "8", "--exp-budget-h", "2.5"], stdout=f, stderr=subprocess.STDOUT)
