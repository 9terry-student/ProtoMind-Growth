"""runner self-test: cap enforcement (soft and hard), failure accounting."""
import time
import budget10 as B


def jobs():
    return [dict(id="ok_short", kind="spin", sec=2, cap_s=20), dict(id="soft_cap", kind="spin_check", sec=60, cap_s=6),
            dict(id="hard_cap", kind="spin", sec=60, cap_s=5), dict(id="fail", kind="fail", cap_s=10)]


def run(job):
    if job["kind"] == "fail":
        raise RuntimeError("intentional")
    t0 = time.process_time(); x = 0
    while time.process_time() - t0 < job["sec"]:
        x += 1
        if job["kind"] == "spin_check" and x % 100000 == 0:
            B.STATE["iters"] = x; B.check()
    return dict(iters=x)
