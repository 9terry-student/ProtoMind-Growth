"""wait for the K runner to exit, then run K2, Q and L (sequential, 8 workers each)."""
import sys, time, subprocess, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import budget12 as B
pid = int(sys.argv[1])
while B.pid_alive(pid):
    time.sleep(15)
for exp, line in (("k2", "3.9"), ("q", "2.0"), ("l", "6.0")):
    with open(os.path.join(B.RUNS, f"{exp}_runner.log"), "w") as f:
        subprocess.call([sys.executable, "scripts_r012/runner12.py", exp, "--workers", "8", "--exp-budget-h", line], stdout=f, stderr=subprocess.STDOUT)
