"""R012 queue 3: extensions Q2 (D12-05 realisation) and LRF (D12-07 refactoring), cap 600 s."""
import sys, subprocess, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import budget12 as B
for exp, line, workers in (("q2", "1.0", 6), ("lrf", "1.5", 8)):
    with open(os.path.join(B.RUNS, f"{exp}_runner.log"), "w") as f:
        subprocess.call([sys.executable, "scripts_r012/runner12.py", exp, "--workers", str(workers), "--cap", "600", "--exp-budget-h", line],
                        stdout=f, stderr=subprocess.STDOUT)
