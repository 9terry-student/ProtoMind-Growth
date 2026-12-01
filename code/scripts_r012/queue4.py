"""R012 queue 4: wait for the first Q2 runner, then Q2 (rest; line 1.5 = remaining Q line) and LRF (line 3.0, part of the
remaining L line), cap 600 s, workers chosen so that reservations fit the lines (D12-06)."""
import sys, time, subprocess, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import budget12 as B
pid = int(sys.argv[1])
while B.pid_alive(pid):
    time.sleep(15)
for exp, line, workers in (("q2", "1.5", 4), ("lrf", "3.0", 8)):
    with open(os.path.join(B.RUNS, f"{exp}_runner2.log"), "w") as f:
        subprocess.call([sys.executable, "scripts_r012/runner12.py", exp, "--workers", str(workers), "--cap", "600", "--exp-budget-h", line],
                        stdout=f, stderr=subprocess.STDOUT)
