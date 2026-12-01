"""line check before launch: expected CPU + workers x cap <= line (F014O budget rule; R013 lesson F13-07)."""
import sys, json, importlib, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
exp, est_s, workers, cap, line_h = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
n = len(importlib.import_module(f"exp_{exp}").jobs()); need = (n * est_s + workers * cap) / 3600
print(f"{exp}: {n} jobs x {est_s:.0f}s + {workers} x {cap:.0f}s = {need:.2f} h <= line {line_h} h : {'OK' if need <= line_h else 'EXCEEDS'}")
sys.exit(0 if need <= line_h else 1)
