"""R012 queue 2 (after the line-accounting stop, D12-06): wait for the running Q runner, then Q (rest), K2 (rest), L, F,
each with job cap 600 s (observed max ~110 s) so that open reservations (workers x cap) fit the experiment lines."""
import sys, time, subprocess, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import budget12 as B
pid = int(sys.argv[1])
while B.pid_alive(pid):
    time.sleep(15)
for exp, line, workers in (("q", "2.0", 8), ("k2", "3.9", 8), ("l", "6.0", 8), ("f", "2.5", 6)):
    with open(os.path.join(B.RUNS, f"{exp}_runner2.log"), "w") as f:
        subprocess.call([sys.executable, "scripts_r012/runner12.py", exp, "--workers", str(workers), "--cap", "600", "--exp-budget-h", line],
                        stdout=f, stderr=subprocess.STDOUT)
